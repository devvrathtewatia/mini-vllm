"""Router behaviour against small real HTTP workers."""
import asyncio
import contextlib

import httpx
import pytest
from aiohttp import web

import distributed.router as router


class FakeWorker:
    def __init__(self):
        self.delay = 0.0
        self.status = 200
        self.headers = {}
        self.healthy = True
        self.served = 0
        self.cancelled = 0
        self.peers = set()

    async def start(self):
        app = web.Application()
        app.router.add_post("/generate", self.generate)
        app.router.add_get("/health", self.health)
        self.runner = web.AppRunner(app, handler_cancellation=True)
        await self.runner.setup()
        await web.TCPSite(self.runner, "127.0.0.1", 0).start()
        self.url = f"http://127.0.0.1:{self.runner.addresses[0][1]}"

    async def generate(self, request):
        self.served += 1
        self.peers.add(request.transport.get_extra_info("peername"))
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        return web.json_response({"text": "hi", "latency_ms": 1.0}, status=self.status, headers=self.headers)

    async def health(self, request):
        return web.json_response({}, status=200 if self.healthy else 500)


@contextlib.asynccontextmanager
async def cluster(count=2):
    workers = [FakeWorker() for _ in range(count)]
    for w in workers:
        await w.start()
    router.state = router.RouterState([w.url for w in workers])
    router.state.health_interval_s = 3600  # tests run checks themselves
    await router.startup()
    transport = httpx.ASGITransport(app=router.app)
    try:
        while not router.state.health_checked:  # the first check runs at startup
            await asyncio.sleep(0.01)
        async with httpx.AsyncClient(transport=transport, base_url="http://router") as client:
            yield workers, client
    finally:
        await router.shutdown()
        for w in workers:
            await w.runner.cleanup()


def run(test):
    asyncio.run(asyncio.wait_for(test(), timeout=20))


async def generate(client):
    return await client.post("/generate", json={"prompt": "x", "max_new_tokens": 1})


def test_round_robin_order_over_reused_connections():
    async def test():
        async with cluster(3) as (workers, client):
            routed = [(await generate(client)).json()["routed_to"] for _ in range(6)]
            assert routed == [w.url for w in workers] * 2
            assert all(len(w.peers) == 1 for w in workers)  # one connection each
    run(test)


def test_unhealthy_worker_is_skipped_and_rejoins_after_recovery():
    async def test():
        async with cluster(2) as (workers, client):
            workers[0].healthy = False
            await router.check_workers()
            assert {(await generate(client)).json()["routed_to"] for _ in range(4)} == {workers[1].url}
            workers[0].healthy = True
            await router.check_workers()
            assert {(await generate(client)).json()["routed_to"] for _ in range(4)} == {w.url for w in workers}
    run(test)


def test_unreachable_worker_is_removed_and_the_request_is_not_retried():
    async def test():
        async with cluster(2) as (workers, client):
            await workers[0].runner.cleanup()
            assert (await generate(client)).status_code == 503
            assert workers[1].served == 0
            assert router.state.healthy_workers == [workers[1].url]
            assert (await generate(client)).status_code == 200
    run(test)


def test_no_healthy_workers():
    async def test():
        async with cluster(1) as (workers, client):
            assert (await client.get("/ready")).status_code == 200
            workers[0].healthy = False
            await router.check_workers()
            assert (await generate(client)).status_code == 503
            assert (await client.get("/ready")).status_code == 503
            assert (await client.get("/health")).status_code == 200
    run(test)


def test_not_ready_before_the_first_health_check():
    async def test():
        async with cluster(1) as (_, client):
            router.state.health_checked = False
            assert (await client.get("/ready")).status_code == 503
    run(test)


def test_timeout_is_504_counted_and_leaves_health_alone():
    async def test():
        async with cluster(1) as (workers, client):
            workers[0].delay = 5
            router.state.request_timeout_s = 0.1
            assert (await generate(client)).status_code == 504
            stats = (await client.get("/stats")).json()["workers"][workers[0].url]
            assert (stats["timeouts"], stats["errors"], stats["requests"]) == (1, 1, 0)
            assert router.state.healthy_workers == [workers[0].url]
            workers[0].delay = 0
            assert (await generate(client)).status_code == 200
    run(test)


def test_worker_status_and_retry_after_are_passed_on():
    async def test():
        async with cluster(1) as (workers, client):
            workers[0].status, workers[0].headers = 503, {"Retry-After": "1"}
            response = await generate(client)
            assert response.status_code == 503 and response.headers["retry-after"] == "1"
            assert router.state.healthy_workers == [workers[0].url]
    run(test)


def test_health_task_finds_failures_by_itself_and_stops_on_shutdown():
    async def test():
        async with cluster(1) as (workers, _):
            router.state.health_task.cancel()
            router.state.health_interval_s = 0.01
            router.state.health_task = asyncio.create_task(router.health_check_loop())
            workers[0].healthy = False
            while router.state.healthy_workers:
                await asyncio.sleep(0.01)
            workers[0].healthy = True
            while not router.state.healthy_workers:
                await asyncio.sleep(0.01)
            task, session = router.state.health_task, router.state.session
        assert task.cancelled() and session.closed
    run(test)


def test_client_disconnect_cancels_the_worker_request():
    async def test():
        async with cluster(1) as (workers, _):
            workers[0].delay = 10

            class Request:
                async def receive(self):
                    while not workers[0].served:
                        await asyncio.sleep(0.01)
                    return {"type": "http.disconnect"}

            with pytest.raises(router.HTTPException) as error:
                await router.generate(router.GenerateRequest(prompt="x"), Request())
            assert error.value.status_code == 499
            while not workers[0].cancelled:
                await asyncio.sleep(0.01)
            assert router.state.healthy_workers == [workers[0].url]
    run(test)


def test_no_generation_before_the_first_health_check_completes():
    async def test():
        worker, slow = FakeWorker(), FakeWorker()
        release = asyncio.Event()

        async def slow_health(request):
            await release.wait()
            return web.json_response({})

        slow.health = slow_health
        for w in (worker, slow):
            await w.start()
        router.state = router.RouterState([worker.url, slow.url])
        assert router.state.healthy_workers == []

        await router.startup()
        transport = httpx.ASGITransport(app=router.app)
        try:
            async with httpx.AsyncClient(transport=transport, base_url="http://router") as client:
                assert (await generate(client)).status_code == 503
                # Still refused when one worker has passed but the check isn't finished
                while not router.state.healthy_workers:
                    await asyncio.sleep(0.01)
                assert (await generate(client)).status_code == 503
                assert (await client.get("/ready")).status_code == 503
                assert (await client.get("/health")).status_code == 200
                assert worker.served == slow.served == 0

                release.set()
                while not router.state.health_checked:
                    await asyncio.sleep(0.01)
                assert (await client.get("/ready")).status_code == 200
                assert (await generate(client)).status_code == 200
        finally:
            await router.shutdown()
            for w in (worker, slow):
                await w.runner.cleanup()
    run(test)
