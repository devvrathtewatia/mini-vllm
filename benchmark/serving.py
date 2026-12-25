"""Experiments B and C: batching, concurrency and random arrivals over HTTP.

Every measured repeat gets a fresh server process and a warm-up, and repeats
alternate between configurations. Every request is saved, including failures.

  batch-size    maximum batch 1..16 with the wait window held constant
  wait-window   wait window 0..100 ms with the maximum batch held constant
  concurrency   1..64 clients that each wait for a reply before sending again
  arrival-rate  requests arrive at random times at a fixed average rate,
                whether or not the server keeps up

Usage: python -m benchmark.serving --out benchmark/results/my-machine
       python -m benchmark.serving --experiments batch-size --requests 20 --repeats 1
"""
import argparse
import asyncio
import os
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request
import json
from pathlib import Path
from typing import Dict, List, Optional

import aiohttp

from benchmark.common import MODEL_NAME, ROOT, Job, environment, make_workload, save

SERVER_FIELDS = ("queue_ms", "ttft_ms", "tpot_ms", "held_ms", "tokens_generated", "finish_reason")


def experiments(names: List[str]) -> List[Dict]:
    base = {"max_batch": 8, "wait_ms": 20, "max_queue": 128, "concurrency": 16, "rate": None}
    grid = {
        "batch-size": [{"max_batch": b} for b in (1, 2, 4, 8, 16)],
        # Few clients, so batches don't fill at once and the window matters
        "wait-window": [{"wait_ms": w, "concurrency": 4} for w in (0, 5, 20, 50, 100)],
        "concurrency": [{"concurrency": c} for c in (1, 2, 4, 8, 16, 32, 64)],
        "arrival-rate": [{"rate": r, "concurrency": None} for r in (0.5, 1, 2, 4)],
    }
    return [{"experiment": n, **base, **change} for n in names for change in grid[n]]


async def send(session, url: str, job: Job, scheduled: Optional[float] = None) -> Dict:
    """Send one request. Never raises: a failure is a result too."""
    start = scheduled if scheduled is not None else time.perf_counter()
    record = {"prompt_tokens": job.prompt_tokens, "max_new_tokens": job.max_new_tokens, "ok": False}
    try:
        async with session.post(
            f"{url}/generate", json={"prompt": job.prompt, "max_new_tokens": job.max_new_tokens}
        ) as response:
            record["status"] = response.status
            if response.status == 200:
                body = await response.json()
                record.update({k: body[k] for k in SERVER_FIELDS})
                record["ok"] = True
            else:
                record["error"] = (await response.text())[:200]
    except Exception as e:
        record["error"] = repr(e)[:200]
    record["latency_ms"] = (time.perf_counter() - start) * 1000
    return record


async def closed_loop(session, url: str, jobs: List[Job], concurrency: int) -> List[Dict]:
    pending = iter(jobs)
    records = []

    async def client():
        for job in pending:
            records.append(await send(session, url, job))

    await asyncio.gather(*(client() for _ in range(concurrency)))
    return records


async def open_loop(session, url: str, jobs: List[Job], rate: float, seed: int) -> List[Dict]:
    rng = random.Random(seed)
    due = time.perf_counter()
    tasks = []
    for job in jobs:
        due += rng.expovariate(rate)
        await asyncio.sleep(max(0.0, due - time.perf_counter()))
        # Latency counts from the planned time, so a slow client can't hide delay
        tasks.append(asyncio.create_task(send(session, url, job, scheduled=due)))
    return await asyncio.gather(*tasks)


async def measure(url: str, config: Dict, jobs: List[Job], seed: int, timeout_s: float) -> Dict:
    timeout = aiohttp.ClientTimeout(total=timeout_s)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
        start = time.perf_counter()
        if config["rate"]:
            records = await open_loop(session, url, jobs, config["rate"], seed)
        else:
            records = await closed_loop(session, url, jobs, config["concurrency"])
        return {"seconds": time.perf_counter() - start, "requests": records}


def get_json(url: str) -> Dict:
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.load(response)


class Server:
    """The real server in its own process, so peak memory belongs to one configuration."""

    def __init__(self, config: Dict, port: int):
        self.url = f"http://127.0.0.1:{port}"
        self.env = {
            **os.environ,
            "MODEL_NAME": MODEL_NAME,
            "MAX_BATCH_SIZE": str(config["max_batch"]),
            "BATCH_TIMEOUT_MS": str(config["wait_ms"]),
            "MAX_QUEUE_SIZE": str(config["max_queue"]),
        }
        self.command = [sys.executable, "-m", "uvicorn", "server.app:app",
                        "--port", str(port), "--log-level", "warning"]

    def __enter__(self):
        try:
            get_json(f"{self.url}/health")
        except (urllib.error.URLError, OSError):
            pass
        else:
            raise RuntimeError(f"something is already running at {self.url}; choose another --port")
        self.process = subprocess.Popen(self.command, cwd=ROOT, env=self.env, stdout=subprocess.DEVNULL)
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"server exited with code {self.process.returncode}")
            try:
                get_json(f"{self.url}/health")
                return self
            except (urllib.error.URLError, OSError):
                time.sleep(0.5)
        self.__exit__()
        raise RuntimeError("server did not start within 180 s")

    def __exit__(self, *_):
        self.process.terminate()
        try:
            self.process.wait(timeout=40)
        except subprocess.TimeoutExpired:
            self.process.kill()

    def peak_memory(self) -> Dict:
        info = get_json(f"{self.url}/sys/info")
        return {"peak_ram_mb": info.get("peak_ram_mb"), "peak_vram_mb": info.get("peak_vram_mb")}


def describe(config: Dict) -> str:
    load = f"{config['rate']} req/s" if config["rate"] else f"{config['concurrency']} clients"
    return f"{config['experiment']}: batch {config['max_batch']}, wait {config['wait_ms']} ms, {load}"


def main():
    names = ["batch-size", "wait-window", "concurrency", "arrival-rate"]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("benchmark/results/latest"))
    parser.add_argument("--experiments", nargs="+", choices=names, default=names)
    parser.add_argument("--requests", type=int, default=100, help="per repeat; at least 3 per client are sent")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--port", type=int, default=8099)
    parser.add_argument("--timeout", type=float, default=300, help="seconds before a request counts as failed")
    args = parser.parse_args()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    env = environment()

    for name in args.experiments:
        configurations = [{"config": c, "peak_ram_mb": None, "peak_vram_mb": None, "repeats": []}
                          for c in experiments([name])]
        for repeat in range(args.repeats):
            # Each repeat visits every configuration, in alternating order. A computer
            # that slowly speeds up or slows down then affects all of them alike.
            for entry in configurations if repeat % 2 == 0 else reversed(configurations):
                config = entry["config"]
                count = max(args.requests, 3 * (config["concurrency"] or 0))
                with Server(config, args.port) as server:
                    warm_up = make_workload(tokenizer, 2 * config["max_batch"], seed=999)
                    asyncio.run(measure(server.url, {**config, "rate": None, "concurrency": config["max_batch"]},
                                        warm_up, 0, args.timeout))
                    # The same seed for every configuration: they all face the same work
                    jobs = make_workload(tokenizer, count, seed=repeat)
                    run = asyncio.run(measure(server.url, config, jobs, repeat, args.timeout))
                    memory = server.peak_memory()
                entry["repeats"].append(run)
                for key, value in memory.items():
                    if value is not None:
                        entry[key] = max(value, entry[key] or 0)
                ok = sum(r["ok"] for r in run["requests"])
                print(f"{describe(config)}, repeat {repeat + 1} -> {ok / run['seconds']:.2f} req/s, "
                      f"{ok}/{count} ok", flush=True)
            # Save after every round, so an interrupted run keeps its data
            save(args.out / f"{name}.json", {"environment": env, "configurations": configurations})


if __name__ == "__main__":
    main()
