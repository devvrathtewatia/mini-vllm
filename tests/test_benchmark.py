"""The benchmark must not reward failures or lose requests."""
import asyncio

import aiohttp
import pytest
from aiohttp import web

from benchmark.common import Job
from benchmark.report import summarise
from benchmark.serving import closed_loop, experiments, open_loop, send

GOOD = {"queue_ms": 1.0, "ttft_ms": 3.0, "tpot_ms": 2.0, "held_ms": 4.0, "tokens_generated": 5,
        "finish_reason": "length"}


def with_server(handler, use):
    """Run use(session, url) against a small real HTTP server."""
    async def main():
        app = web.Application()
        app.router.add_post("/generate", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        try:
            async with aiohttp.ClientSession() as session:
                return await use(session, f"http://127.0.0.1:{port}")
        finally:
            await runner.cleanup()
    return asyncio.run(asyncio.wait_for(main(), 20))


def configuration(requests, seconds=2.0):
    return {"repeats": [{"seconds": seconds, "requests": requests}], "peak_ram_mb": 1.0, "peak_vram_mb": None}


def test_server_errors_give_zero_throughput():
    async def fail(request):
        return web.json_response({"detail": "boom"}, status=500)

    records = with_server(fail, lambda s, u: closed_loop(s, u, [Job("x", 1, 5)] * 20, 4))
    assert [r["status"] for r in records] == [500] * 20
    summary = summarise(configuration(records))
    assert (summary["rps"], summary["tps"], summary["failed_pct"]) == (0, 0, 100)
    assert summary["latency_p50"] is None


def test_connection_failure_is_recorded_not_raised():
    async def main():
        async with aiohttp.ClientSession() as session:
            return await send(session, "http://127.0.0.1:1", Job("x", 1, 5))
    record = asyncio.run(main())
    assert not record["ok"] and record["error"]


def test_every_job_is_sent_once_within_the_concurrency_limit():
    seen, active, peak = [], 0, 0

    async def ok(request):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        seen.append((await request.json())["prompt"])
        await asyncio.sleep(0.01)
        active -= 1
        return web.json_response(GOOD)

    jobs = [Job(str(i), 1, 5) for i in range(30)]
    records = with_server(ok, lambda s, u: closed_loop(s, u, jobs, 4))
    assert sorted(seen, key=int) == [str(i) for i in range(30)]
    assert all(r["ok"] for r in records)
    assert peak == 4


def test_random_arrivals_do_not_wait_for_replies():
    async def slow(request):
        await asyncio.sleep(0.5)
        return web.json_response(GOOD)

    async def use(session, url):
        start = asyncio.get_running_loop().time()
        records = await open_loop(session, url, [Job("x", 1, 5)] * 20, rate=200, seed=0)
        return records, asyncio.get_running_loop().time() - start

    records, seconds = with_server(slow, use)
    assert len(records) == 20
    assert seconds < 2  # one at a time would take 10 s


def test_summary_counts_real_tokens_and_only_successes():
    ok = {"ok": True, "latency_ms": 12.0, **GOOD, "tpot_ms": 1.0}
    failed = {"ok": False, "latency_ms": 9999.0}
    summary = summarise(configuration([ok, ok, ok, failed]))
    assert summary["rps"] == 1.5
    assert summary["tps"] == 7.5
    assert summary["failed_pct"] == 25
    assert summary["latency_p50"] == 12
    assert summary["latency_p99"] is None  # 3 requests are too few for a p99
    assert summary["parts"] == {"Queue": 1, "Prefill": 2, "Decode": 4, "Held for batch": 4}


@pytest.mark.parametrize("name,key", [
    ("batch-size", "max_batch"), ("wait-window", "wait_ms"), ("concurrency", "concurrency")])
def test_each_experiment_changes_one_thing(name, key):
    configs = experiments([name])
    others = [{k: v for k, v in c.items() if k != key} for c in configs]
    assert all(o == others[0] for o in others)
    assert len({c[key] for c in configs}) == len(configs)
