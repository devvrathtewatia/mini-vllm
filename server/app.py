from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from typing import List, Optional
import os
import sys
import time

import torch
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response

from .model import InvalidRequestError, get_engine
from .batching import DynamicBatcher, QueueFullError, ShuttingDownError
from .disconnect import ClientDisconnectedError, cancel_on_disconnect


def _read_proc_self_status() -> dict:
    """Read key metrics from /proc/self/status (Linux only)."""
    result = {}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                key, _, val = line.partition(":\t")
                result[key.strip()] = val.strip()
    except FileNotFoundError:
        pass
    return result


def get_peak_memory() -> dict:
    """Highest RAM and GPU memory use of this process so far, in MB."""
    peak_ram = None
    if sys.platform == "linux":
        peak_ram = int(_read_proc_self_status()["VmHWM"].split()[0]) * 1024 / 1e6
    else:
        try:
            import psutil
            memory = psutil.Process().memory_info()
            peak_ram = getattr(memory, "peak_wset", None)  # Windows only
            peak_ram = peak_ram / 1e6 if peak_ram else None
        except ImportError:
            pass
    peak_vram = torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else None
    return {"peak_ram_mb": peak_ram, "peak_vram_mb": peak_vram}


def get_os_metrics() -> dict:
    """Return live OS-level process metrics. /proc on Linux, psutil fallback on Windows."""
    pid = os.getpid()
    if sys.platform == "linux":
        status = _read_proc_self_status()
        return {
            "platform": "linux",
            "pid": pid,
            "rss_kb": status.get("VmRSS", "N/A"),
            "vmpeak_kb": status.get("VmPeak", "N/A"),
            "vmsize_kb": status.get("VmSize", "N/A"),
            "threads": status.get("Threads", "N/A"),
            "voluntary_ctx_switches": status.get("voluntary_ctxt_switches", "N/A"),
            "nonvoluntary_ctx_switches": status.get("nonvoluntary_ctxt_switches", "N/A"),
        }
    else:
        try:
            import psutil
            proc = psutil.Process(pid)
            mem = proc.memory_info()
            ctx = proc.num_ctx_switches()
            return {
                "platform": sys.platform,
                "pid": pid,
                "rss_kb": f"{mem.rss // 1024} kB",
                "vmsize_kb": f"{mem.vms // 1024} kB",
                "threads": proc.num_threads(),
                "voluntary_ctx_switches": ctx.voluntary,
                "nonvoluntary_ctx_switches": ctx.involuntary,
            }
        except ImportError:
            return {"platform": sys.platform, "pid": pid, "note": "install psutil for non-Linux metrics"}

app = FastAPI(title="ML Inference System", description="High-Performance LLM Inference Server")

class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 50

class GenerateResponse(BaseModel):
    text: str
    latency_ms: float
    tokens_generated: int
    finish_reason: str
    # Server-side timings. The response is sent only when the whole batch is done,
    # so ttft_ms is when the first token existed, not when the client saw it.
    queue_ms: float
    ttft_ms: float
    tpot_ms: Optional[float]  # mean time per token after the first
    held_ms: float            # finished, but waiting for the rest of its batch

class BatchGenerateRequest(BaseModel):
    prompts: List[str]
    max_new_tokens: int = 50

class BatchGenerateResponse(BaseModel):
    texts: List[str]
    latency_ms: float
    tokens_generated: List[int]

# Prometheus Metrics
REQUEST_COUNT = Counter("inference_requests_total", "Total number of requests")
REQUEST_ERRORS = Counter("inference_request_errors_total", "Failed calls by reason", ["reason"])
TOKEN_COUNT = Counter("inference_tokens_generated_total", "Total number of tokens generated")
REQUEST_LATENCY = Histogram(
    "inference_request_latency_seconds", 
    "Request latency in seconds",
    buckets=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
)

# Global batcher instance
batcher: DynamicBatcher = None

@app.on_event("startup")
async def startup_event():
    global batcher
    # Preload the model on startup so the first request isn't slow
    engine = get_engine()
    
    # Initialize the batcher with the engine's batch generation function
    # By default, wait max 20ms and group up to 8 requests
    batcher = DynamicBatcher(
        engine_generate_batch_fn=engine.generate_batch,
        max_batch_size=int(os.getenv("MAX_BATCH_SIZE", "8")),
        timeout_ms=int(os.getenv("BATCH_TIMEOUT_MS", "20")),
        max_queue_size=int(os.getenv("MAX_QUEUE_SIZE", "128")),
        validate_fn=engine.validate,
    )
    batcher.start()

@app.on_event("shutdown")
async def shutdown_event():
    global batcher
    if batcher:
        await batcher.stop()

@app.get("/health")
async def health_check():
    return {"status": "ok", "model_loaded": batcher is not None}

@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint"""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.get("/sys/info")
async def sys_info():
    """
    Live OS-level process metrics (Linux: /proc/self/status, Windows: psutil).
    Shows: RSS memory, virtual memory peak, thread count, context switches.
    """
    return {**get_os_metrics(), **get_peak_memory()}

def _to_http_error(e: Exception) -> HTTPException:
    """Map a failed request to a status code and count it."""
    if isinstance(e, InvalidRequestError):
        reason, status, headers = "invalid", 400, None
    elif isinstance(e, QueueFullError):
        reason, status, headers = "queue_full", 503, {"Retry-After": "1"}
    elif isinstance(e, ShuttingDownError):
        reason, status, headers = "shutting_down", 503, None
    elif isinstance(e, ClientDisconnectedError):
        reason, status, headers = "disconnected", 499, None  # nobody receives this
    else:
        reason, status, headers = "internal", 500, None
    REQUEST_ERRORS.labels(reason=reason).inc()
    return HTTPException(status_code=status, detail=str(e), headers=headers)


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest, request: Request):
    REQUEST_COUNT.inc()
    try:
        # Latency runs from joining the queue to completion
        done = await cancel_on_disconnect(
            request, batcher.process_request(req.prompt, req.max_new_tokens)
        )
    except Exception as e:
        raise _to_http_error(e)

    result, latency = done.result, done.latency_ms
    n = len(result.token_ids)
    last_token_ms = (result.last_token_at - done.enqueued_at) * 1000
    ttft_ms = (result.first_token_at - done.enqueued_at) * 1000
    TOKEN_COUNT.inc(n)
    REQUEST_LATENCY.observe(latency / 1000)
    return GenerateResponse(
        text=result.text,
        latency_ms=latency,
        tokens_generated=n,
        finish_reason=result.finish_reason,
        queue_ms=done.queue_ms,
        ttft_ms=ttft_ms,
        tpot_ms=(last_token_ms - ttft_ms) / (n - 1) if n > 1 else None,
        held_ms=latency - last_token_ms,
    )

@app.post("/batch_generate", response_model=BatchGenerateResponse)
async def batch_generate(req: BatchGenerateRequest, request: Request):
    """Several prompts in one call. They share the queue with /generate."""
    REQUEST_COUNT.inc(len(req.prompts))
    start_time = time.perf_counter()
    try:
        outcomes = await cancel_on_disconnect(
            request, batcher.process_many(req.prompts, req.max_new_tokens)
        )
    except Exception as e:
        raise _to_http_error(e)

    for done in outcomes:
        TOKEN_COUNT.inc(len(done.result.token_ids))
        REQUEST_LATENCY.observe(done.latency_ms / 1000)
    return BatchGenerateResponse(
        texts=[done.result.text for done in outcomes],
        latency_ms=(time.perf_counter() - start_time) * 1000,
        tokens_generated=[len(done.result.token_ids) for done in outcomes],
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server.app:app", host="0.0.0.0", port=8000, reload=True)
