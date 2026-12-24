""""
distributed/run_cluster.py
Launches a local distributed inference cluster: N worker nodes + 1 router.
Each worker loads the model from scratch (simulates separate machine processes).
The router performs health-check polling and round-robin routing.

Usage:
    python distributed/run_cluster.py --workers 2 --base-port 8001 --router-port 8080

Then hit the router:
    curl -X POST http://localhost:8080/generate
         -H 'Content-Type: application/json'
         -d '{"prompt": "Hello, distributed world!", "max_new_tokens": 30}'

Check per-worker stats at:
    curl http://localhost:8080/stats
"""
import argparse
import subprocess
import sys
import time
import os
import signal

import requests


DEFAULT_STARTUP_TIMEOUT_S = 300  # the first run downloads the model


def wait_for_ok(url: str, max_wait: float, proc: subprocess.Popen) -> bool:
    """Poll url until it returns 200, the process exits, or time runs out."""
    deadline = time.monotonic() + max_wait
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            if requests.get(url, timeout=2).status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(1)
    return False


def stop_all(procs: list):
    """Stop every process that is still running."""
    for proc in procs:
        if proc.poll() is None:
            proc.terminate()
    for proc in procs:
        try:
            proc.wait(timeout=35)  # a worker may take 30 s to finish its last batch
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def launch_cluster(
    num_workers: int,
    base_port: int,
    router_port: int,
    startup_timeout: float = DEFAULT_STARTUP_TIMEOUT_S,
) -> int:
    """Run the cluster until Ctrl+C. Returns the exit code: 1 if startup failed."""
    procs = []
    worker_urls = []

    print(f"\n{'='*55}")
    print(f"  Launching ML Inference Cluster")
    print(f"  Workers: {num_workers}  |  Router: :{router_port}")
    print(f"{'='*55}\n")

    try:
        # ── Launch worker processes ──────────────────────────────────────────
        for i in range(num_workers):
            port = base_port + i
            worker_id = f"worker-{i+1}"
            worker_urls.append(f"http://localhost:{port}")

            env = os.environ.copy()
            env["WORKER_ID"] = worker_id
            env["WORKER_PORT"] = str(port)

            print(f"[Cluster] Starting {worker_id} on port {port}...")
            procs.append(subprocess.Popen(
                [sys.executable, "-m", "distributed.worker", "--port", str(port), "--worker-id", worker_id],
                env=env
            ))

        # ── Wait for workers to be healthy ───────────────────────────────────
        print(f"\n[Cluster] Waiting up to {startup_timeout:g} s for each worker...")
        for url, proc in zip(worker_urls, procs):
            if not wait_for_ok(f"{url}/health", startup_timeout, proc):
                print(f"  ✗ {url} — FAILED to start. Stopping the cluster.")
                return 1
            print(f"  ✔ {url} — healthy")

        # ── Launch router ────────────────────────────────────────────────────
        print(f"\n[Cluster] Starting router on port {router_port}...")
        router_url = f"http://localhost:{router_port}"
        router_proc = subprocess.Popen(
            [sys.executable, "-m", "distributed.router",
             "--port", str(router_port), "--workers", *worker_urls]
        )
        procs.append(router_proc)
        # /health only says the router is running; /ready says it has a healthy worker
        if not wait_for_ok(f"{router_url}/ready", startup_timeout, router_proc):
            print("  ✗ Router FAILED to become ready. Stopping the cluster.")
            return 1
        print(f"  ✔ Router — ready at {router_url}")

        if any(proc.poll() is not None for proc in procs):
            print("  ✗ A process exited during startup. Stopping the cluster.")
            return 1

        # ── Cluster summary ──────────────────────────────────────────────────
        print(f"\n{'='*55}")
        print(f"  Cluster is UP!")
        print(f"{'='*55}")
        print(f"  Router (send requests here): {router_url}/generate")
        print(f"  Worker stats:                {router_url}/stats")
        for url in worker_urls:
            print(f"  Worker health:               {url}/health")
        print(f"\n  Press Ctrl+C to shut down the cluster.\n")

        for proc in procs:
            proc.wait()
        return 0
    except KeyboardInterrupt:
        print("\n[Cluster] Shutting down...")
        return 0
    finally:
        stop_all(procs)
        print("[Cluster] Stopped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch distributed ML inference cluster")
    parser.add_argument("--workers", type=int, default=2, help="Number of worker nodes")
    parser.add_argument("--base-port", type=int, default=8001, help="Starting port for workers")
    parser.add_argument("--router-port", type=int, default=8080, help="Router port")
    parser.add_argument("--startup-timeout", type=float, default=DEFAULT_STARTUP_TIMEOUT_S,
                        help="Seconds to wait for each worker to be healthy and the router to be ready")
    args = parser.parse_args()

    sys.exit(launch_cluster(args.workers, args.base_port, args.router_port, args.startup_timeout))
