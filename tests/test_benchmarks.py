"""Failures must invalidate a speed run, and count as data in an overload run."""
import asyncio

import pytest
from aiohttp import web

from benchmark.benchmark import Results, report, run_benchmark
from benchmark.compare_transport import latency_reduction_pct


def bench(handler, requests=20):
    """Run the benchmark against a small real HTTP server."""
    async def main():
        app = web.Application()
        app.router.add_post("/generate", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        try:
            return await run_benchmark(4, requests, f"http://127.0.0.1:{port}/generate", 30)
        finally:
            await runner.cleanup()
    return asyncio.run(asyncio.wait_for(main(), 20))


async def ok(request):
    return web.json_response({"tokens_generated": 7})


async def queue_full(request):
    return web.json_response({"detail": "queue is full"}, status=503, headers={"Retry-After": "1"})


async def shutting_down(request):
    return web.json_response({"detail": "server is shutting down"}, status=503)


def test_successful_run_counts_real_tokens(capsys):
    results = bench(ok)
    assert len(results.latencies_ms) == 20
    assert results.tokens == 140  # not 20 * max_tokens
    assert report(results, overload=False)
    assert "Throughput" in capsys.readouterr().out


@pytest.mark.parametrize("overload", [False, True])
def test_unexpected_failure_invalidates_every_kind_of_run(overload, capsys):
    results = bench(shutting_down)
    assert len(results.failures) == 20 and results.rejected == 0
    assert not report(results, overload)
    out = capsys.readouterr().out
    assert "INVALID RUN" in out and "Throughput" not in out


def test_one_failure_is_enough_to_invalidate(capsys):
    assert not report(Results([1.0] * 99, 99, 0, ["boom"], 1.0), overload=False)
    assert "Throughput" not in capsys.readouterr().out


def test_rejections_are_data_only_in_overload_mode(capsys):
    calls = 0

    async def half(request):
        nonlocal calls
        calls += 1
        return await (ok if calls % 2 else queue_full)(request)

    results = bench(half)
    assert (len(results.latencies_ms), results.rejected, results.failures) == (10, 10, [])
    assert not report(results, overload=False)
    assert "Throughput" not in capsys.readouterr().out
    assert report(results, overload=True)
    assert "Rejected:        50.0%" in capsys.readouterr().out


def test_nothing_accepted_is_invalid_even_in_overload_mode():
    assert not report(bench(queue_full), overload=True)


def test_transport_sign():
    assert latency_reduction_pct(http_p50=100, grpc_p50=80) == 20   # gRPC faster
    assert latency_reduction_pct(http_p50=80, grpc_p50=100) == -25  # HTTP faster
