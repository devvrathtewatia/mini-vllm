"""Scheduler behaviour, with a fake engine. No request may be left hanging."""
import asyncio
import threading

import pytest

from server.batching import DynamicBatcher, QueueFullError, ShuttingDownError


def run(coro):
    # A hang fails the test instead of blocking the suite
    return asyncio.run(asyncio.wait_for(coro, timeout=10))


class GatedEngine:
    """Blocks inside generate_batch until released, and records each batch."""

    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.batches = []

    def __call__(self, prompts, limits):
        self.batches.append(list(zip(prompts, limits)))
        self.started.set()
        assert self.release.wait(10)
        return [f"{p}:{n}" for p, n in zip(prompts, limits)]

    async def wait_started(self):
        assert await asyncio.to_thread(self.started.wait, 5)


def echo(prompts, limits):
    return [f"{p}:{n}" for p, n in zip(prompts, limits)]


def test_each_request_gets_its_own_limit_and_result():
    batches = []

    def engine(prompts, limits):
        batches.append(limits)
        return echo(prompts, limits)

    async def main():
        b = DynamicBatcher(engine, max_batch_size=3, timeout_ms=1000)
        b.start()
        out = await asyncio.gather(*(b.process_request(p, n) for p, n in [("a", 3), ("b", 60), ("c", 7)]))
        await b.stop()
        return [done.result for done in out]

    assert run(main()) == ["a:3", "b:60", "c:7"]
    assert batches == [[3, 60, 7]]


def test_full_queue_rejects_at_once_and_keeps_accepted_requests():
    async def main():
        engine = GatedEngine()
        b = DynamicBatcher(engine, max_batch_size=1, timeout_ms=0, max_queue_size=2)
        b.start()
        running = asyncio.create_task(b.process_request("running", 1))
        await engine.wait_started()
        queued = [asyncio.create_task(b.process_request(f"q{i}", 1)) for i in range(2)]
        await asyncio.sleep(0)
        with pytest.raises(QueueFullError):
            await b.process_request("extra", 1)
        engine.release.set()
        assert [d.result for d in await asyncio.gather(running, *queued)] == ["running:1", "q0:1", "q1:1"]
        await b.stop()

    run(main())


def test_process_many_is_all_or_nothing():
    async def main():
        b = DynamicBatcher(echo, max_queue_size=2)
        with pytest.raises(QueueFullError):
            await b.process_many(["a", "b", "c"], 1)
        assert b.queue.empty()

    run(main())


def test_engine_failure_reaches_every_caller_and_the_batcher_recovers():
    calls = []

    def engine(prompts, limits):
        calls.append(prompts)
        if len(calls) == 1:
            raise RuntimeError("boom")
        return echo(prompts, limits)

    async def main():
        b = DynamicBatcher(engine, max_batch_size=2, timeout_ms=1000)
        b.start()
        out = await asyncio.gather(*(b.process_request(p, 1) for p in "ab"), return_exceptions=True)
        assert [str(e) for e in out] == ["boom", "boom"]
        assert [d.result for d in await b.process_many(["c", "d"], 1)] == ["c:1", "d:1"]
        await b.stop()

    run(main())


def test_wrong_number_of_results_is_an_error():
    async def main():
        b = DynamicBatcher(lambda prompts, limits: [], timeout_ms=0)
        b.start()
        with pytest.raises(RuntimeError, match="0 results for 1"):
            await b.process_request("a", 1)
        await b.stop()

    run(main())


def test_invalid_request_never_joins_a_batch():
    def validate(prompt, limit):
        if limit > 10:
            raise ValueError("too long")

    async def main():
        b = DynamicBatcher(echo, max_batch_size=2, timeout_ms=20, validate_fn=validate)
        b.start()
        out = await asyncio.gather(b.process_request("good", 5), b.process_request("bad", 11), return_exceptions=True)
        assert out[0].result == "good:5"
        assert str(out[1]) == "too long"
        await b.stop()

    run(main())


def test_stop_finishes_the_running_batch_and_fails_the_queue():
    async def main():
        engine = GatedEngine()
        b = DynamicBatcher(engine, max_batch_size=1, timeout_ms=0)
        b.start()
        running = asyncio.create_task(b.process_request("running", 1))
        await engine.wait_started()
        queued = asyncio.create_task(b.process_request("queued", 1))
        await asyncio.sleep(0)
        stopping = asyncio.create_task(b.stop())
        with pytest.raises(ShuttingDownError):
            await queued
        with pytest.raises(ShuttingDownError):
            await b.process_request("late", 1)
        engine.release.set()
        assert (await running).result == "running:1"
        await stopping
        assert len(engine.batches) == 1

    run(main())


def test_stop_gives_up_on_a_stuck_batch_after_the_grace_period():
    async def main():
        engine = GatedEngine()
        b = DynamicBatcher(engine, max_batch_size=1, timeout_ms=0)
        b.start()
        running = asyncio.create_task(b.process_request("stuck", 1))
        await engine.wait_started()
        await b.stop(grace_period_s=0.05)
        with pytest.raises(ShuttingDownError):
            await running
        engine.release.set()

    run(main())


def test_stop_while_a_batch_is_still_filling():
    async def main():
        b = DynamicBatcher(echo, max_batch_size=8, timeout_ms=5000)
        b.start()
        waiting = asyncio.create_task(b.process_request("a", 1))
        await asyncio.sleep(0.05)
        await b.stop()
        with pytest.raises(ShuttingDownError):
            await waiting

    run(main())


def test_request_whose_caller_left_is_not_run():
    async def main():
        engine = GatedEngine()
        b = DynamicBatcher(engine, max_batch_size=1, timeout_ms=0)
        b.start()
        first = asyncio.create_task(b.process_request("first", 1))
        await engine.wait_started()
        gone = asyncio.create_task(b.process_request("gone", 1))
        await asyncio.sleep(0)
        gone.cancel()
        last = asyncio.create_task(b.process_request("last", 1))
        await asyncio.sleep(0)
        engine.release.set()
        await asyncio.gather(first, last)
        assert [batch[0][0] for batch in engine.batches] == ["first", "last"]
        await b.stop()

    run(main())


def test_cancelled_waiting_requests_free_their_places_at_once():
    async def main():
        engine = GatedEngine()
        b = DynamicBatcher(engine, max_batch_size=1, timeout_ms=0, max_queue_size=2)
        b.start()
        running = asyncio.create_task(b.process_request("running", 1))
        await engine.wait_started()
        leaving = [asyncio.create_task(b.process_request(f"leaving{i}", 1)) for i in range(2)]
        await asyncio.sleep(0)
        with pytest.raises(QueueFullError):
            await b.process_request("refused", 1)

        for task in leaving:
            task.cancel()
        await asyncio.gather(*leaving, return_exceptions=True)
        assert b.queue.empty()  # while the first request is still running
        accepted = [asyncio.create_task(b.process_request(f"new{i}", 1)) for i in range(2)]
        await asyncio.sleep(0)
        engine.release.set()
        assert [d[0] for d in await asyncio.gather(running, *accepted)] == [
            "running:1", "new0:1", "new1:1"]
        assert [batch[0][0] for batch in engine.batches] == ["running", "new0", "new1"]
        await b.stop()

    run(main())


def test_cancelling_one_waiting_request_keeps_the_others_in_order():
    async def main():
        b = DynamicBatcher(echo, max_batch_size=3, timeout_ms=1000)
        tasks = [asyncio.create_task(b.process_request(p, 1)) for p in "abcd"]
        await asyncio.sleep(0)
        tasks[1].cancel()
        await asyncio.gather(tasks[1], return_exceptions=True)
        b.start()
        out = await asyncio.gather(tasks[0], tasks[2], tasks[3])
        assert [r[0] for r in out] == ["a:1", "c:1", "d:1"]
        await b.stop()

    run(main())


def test_cancellation_after_inference_starts_does_not_affect_the_batch():
    async def main():
        engine = GatedEngine()
        b = DynamicBatcher(engine, max_batch_size=2, timeout_ms=1000)
        b.start()
        stays = asyncio.create_task(b.process_request("stays", 1))
        leaves = asyncio.create_task(b.process_request("leaves", 1))
        await engine.wait_started()
        leaves.cancel()
        with pytest.raises(asyncio.CancelledError):
            await leaves
        engine.release.set()
        assert (await stays)[0] == "stays:1"
        assert (await b.process_request("next", 1))[0] == "next:1"
        await b.stop()

    run(main())


@pytest.mark.parametrize("fail", [False, True])
def test_queue_capacity_recovers_after_success_and_failure(fail):
    def engine(prompts, limits):
        if fail:
            raise RuntimeError("boom")
        return echo(prompts, limits)

    async def main():
        b = DynamicBatcher(engine, max_batch_size=2, timeout_ms=0, max_queue_size=4)
        b.start()
        for _ in range(3):  # each round needs the whole queue
            out = await asyncio.gather(b.process_many(list("abcd"), 1), return_exceptions=True)
            assert isinstance(out[0], RuntimeError) == fail
            assert b.queue.empty()
        await b.stop()

    run(main())


def test_zero_window_batches_everything_already_waiting():
    batches = []

    def engine(prompts, limits):
        batches.append(prompts)
        return echo(prompts, limits)

    async def main():
        b = DynamicBatcher(engine, max_batch_size=4, timeout_ms=0)
        # Queue first and start afterwards, so timing can't affect the result
        waiting = asyncio.create_task(b.process_many(list("abcdef"), 1))
        await asyncio.sleep(0)
        assert b.queue.qsize() == 6
        b.start()
        await waiting
        await b.stop()

    run(main())
    assert batches == [list("abcd"), list("ef")]
