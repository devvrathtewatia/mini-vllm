"""
distributed/router.py
Async round-robin load balancer for the ML inference cluster.
Maintains a registry of worker addresses, routes requests to workers in order,
and health-checks them periodically.

A failed request is not retried, because the worker may already have started it.
A worker that can't be reached gets no further requests until a health check
succeeds. A slow request returns 504 and leaves the worker's health unchanged.

Run:
    python -m distributed.router --workers http://localhost:8001 http://localhost:8002 --port 8080

Then send requests to the router at http://localhost:8080/generate
"""
import argparse
import asyncio
import os
import sys
import time
from itertools import cycle
from typing import List

import aiohttp
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from server.disconnect import ClientDisconnectedError, cancel_on_disconnect

app = FastAPI(title="ML Inference Router")


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 50


class RouterState:
    """Holds the live worker registry and health status."""
    def __init__(self, worker_urls: List[str]):
        self.all_workers = worker_urls
        self.healthy_workers: List[str] = []  # filled by the first health check
        self._cycle = iter([])
        self._lock = asyncio.Lock()
        self.request_timeout_s = 60.0
        self.health_interval_s = 5.0
        self.health_checked = False  # True once every worker has been checked
        self.session: aiohttp.ClientSession | None = None
        self.health_task: asyncio.Task | None = None
        # Per-worker stats
        self.stats = {url: {"requests": 0, "errors": 0, "timeouts": 0, "total_latency_ms": 0.0}
                      for url in worker_urls}

    def next_worker(self) -> str:
        """Round-robin: return next healthy worker URL."""
        if not self.healthy_workers:
            raise RuntimeError("No healthy workers available")
        return next(self._cycle)

    def record(self, url: str, latency_ms: float):
        self.stats[url]["requests"] += 1
        self.stats[url]["total_latency_ms"] += latency_ms

    def record_error(self, url: str):
        self.stats[url]["errors"] += 1

    def record_timeout(self, url: str):
        self.stats[url]["timeouts"] += 1
        self.record_error(url)

    def mark_unhealthy(self, url: str):
        if url in self.healthy_workers:
            self.healthy_workers.remove(url)
            # Rebuild cycle from current healthy workers
            self._cycle = cycle(self.healthy_workers) if self.healthy_workers else iter([])
            print(f"[Router] Worker {url} marked UNHEALTHY. Active: {len(self.healthy_workers)}")

    def mark_healthy(self, url: str):
        if url not in self.healthy_workers:
            self.healthy_workers.append(url)
            self._cycle = cycle(self.healthy_workers)
            print(f"[Router] Worker {url} marked HEALTHY. Active: {len(self.healthy_workers)}")


state: RouterState = None


async def check_workers():
    """Check each worker's /health endpoint once."""
    for url in state.all_workers:
        try:
            async with state.session.get(
                f"{url}/health", timeout=aiohttp.ClientTimeout(total=3)
            ) as resp:
                healthy = resp.status == 200
        except Exception:
            healthy = False
        if healthy:
            state.mark_healthy(url)
        else:
            state.mark_unhealthy(url)
    state.health_checked = True


async def health_check_loop():
    while True:
        await check_workers()
        await asyncio.sleep(state.health_interval_s)


@app.on_event("startup")
async def startup():
    # One session for the router's lifetime, so connections to workers are reused.
    # The default limit of 100 connections would add a hidden queue in the router.
    state.session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0))
    state.health_task = asyncio.create_task(health_check_loop())
    print(f"[Router] Started. Workers: {state.all_workers}")


@app.on_event("shutdown")
async def shutdown():
    state.health_task.cancel()
    await asyncio.gather(state.health_task, return_exceptions=True)
    await state.session.close()


@app.get("/ready")
async def ready():
    """200 if the router can serve requests now, 503 if it can't."""
    if not state.health_checked:
        raise HTTPException(status_code=503, detail="Workers have not been checked yet")
    if not state.healthy_workers:
        raise HTTPException(status_code=503, detail="No healthy workers available")
    return {"status": "ready", "healthy_workers": state.healthy_workers}


@app.get("/health")
async def health():
    """The router process is running. Use /ready to ask if it can serve requests."""
    return {
        "status": "ok",
        "healthy_workers": state.healthy_workers,
        "all_workers": state.all_workers,
        "worker_stats": state.stats,
    }


@app.post("/generate")
async def generate(req: GenerateRequest, request: Request):
    """Route to next available worker and return result."""
    if not state.health_checked:
        raise HTTPException(status_code=503, detail="Workers have not been checked yet")
    if not state.healthy_workers:
        raise HTTPException(status_code=503, detail="No healthy workers available")
    try:
        # If the client leaves, closing the worker connection frees its queue place
        return await cancel_on_disconnect(request, forward(state.next_worker(), req))
    except ClientDisconnectedError as e:
        raise HTTPException(status_code=499, detail=str(e))  # nobody receives this


async def forward(worker_url: str, req: GenerateRequest) -> dict:
    start = time.perf_counter()

    try:
        async with state.session.post(
            f"{worker_url}/generate",
            json={"prompt": req.prompt, "max_new_tokens": req.max_new_tokens},
            timeout=aiohttp.ClientTimeout(total=state.request_timeout_s),
        ) as resp:
            if resp.status != 200:
                state.record_error(worker_url)
                # Keep Retry-After, which marks a full queue rather than a fault
                headers = {k: v for k, v in resp.headers.items() if k.lower() == "retry-after"}
                raise HTTPException(status_code=resp.status, detail=await resp.text(), headers=headers)
            result = await resp.json()
            latency = (time.perf_counter() - start) * 1000
            state.record(worker_url, latency)
            # Tag with router info
            result["routed_to"] = worker_url
            result["router_latency_ms"] = latency
            return result
    except asyncio.TimeoutError:
        # Before ClientError, because some aiohttp timeouts are both. One slow
        # request doesn't mean the worker is down; the health check decides that.
        state.record_timeout(worker_url)
        raise HTTPException(
            status_code=504,
            detail=f"Worker {worker_url} did not respond within {state.request_timeout_s:g} s",
        )
    except aiohttp.ClientError as e:
        state.record_error(worker_url)
        state.mark_unhealthy(worker_url)
        raise HTTPException(status_code=503, detail=f"Worker {worker_url} unreachable: {e}")


@app.get("/stats")
async def stats():
    """Per-worker request statistics."""
    summary = {}
    for url, s in state.stats.items():
        avg_lat = (s["total_latency_ms"] / s["requests"]) if s["requests"] > 0 else 0
        summary[url] = {**s, "avg_latency_ms": round(avg_lat, 2)}
    return {"workers": summary, "healthy": state.healthy_workers}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ML Inference Router")
    parser.add_argument("--workers", nargs="+",
                        default=["http://localhost:8001", "http://localhost:8002"],
                        help="List of worker URLs")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    state = RouterState(args.workers)
    uvicorn.run(app, host="0.0.0.0", port=args.port)
