"""Mini-vLLM benchmark: counts only successful requests. Standard library only.
Usage: start the server, then  python bench_minivllm.py [url]
Run once with max_batch_size=8 and once with max_batch_size=1 to compare."""
import json, sys, time, statistics, platform, urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000/generate"
REQUESTS, CONCURRENCY, NEW_TOKENS = 200, 16, 30
PROMPTS = ["Hello", "The future of AI is", "Explain in one line why testing matters for software"]

def call(i):
    body = json.dumps({"prompt": PROMPTS[i % 3], "max_new_tokens": NEW_TOKENS}).encode()
    req = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=300) as r:   # raises on HTTP errors
            tokens = json.load(r)["tokens_generated"]
    except Exception as e:
        return None, 0, repr(e)
    return time.perf_counter() - start, tokens, None

for i in range(5):                      # warm-up, not measured
    call(i)
t0 = time.perf_counter()
with ThreadPoolExecutor(CONCURRENCY) as pool:
    results = list(pool.map(call, range(REQUESTS)))
total = time.perf_counter() - t0
lat = sorted(t for t, _, _ in results if t is not None)
tokens = sum(n for _, n, _ in results)
errors = [e for _, _, e in results if e]
if errors or not lat:
    sys.exit(f"INVALID RUN: {len(errors)}/{REQUESTS} failed, e.g. {errors[:1]}")
print(f"{platform.processor() or platform.machine()} | {REQUESTS} requests, concurrency {CONCURRENCY}, up to {NEW_TOKENS} new tokens")
print(f"req/s {len(lat)/total:.2f} | tokens/s {tokens/total:.1f} | "
      f"p50 {statistics.median(lat):.2f}s | p95 {lat[int(0.95*len(lat))-1]:.2f}s")
