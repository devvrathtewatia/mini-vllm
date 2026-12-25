"""HTTP status codes, response fields and metrics, with a fake engine."""
import json
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import uvicorn
from fastapi.testclient import TestClient

import server.app as app_module
from server.model import GenerationResult, InvalidRequestError


class FakeEngine:
    def __init__(self):
        self.gate = threading.Event()
        self.gate.set()
        self.calls = 0

    def validate(self, prompt, max_new_tokens):
        if not prompt:
            raise InvalidRequestError("empty prompt")

    def generate_batch(self, prompts, limits):
        self.calls += 1
        assert self.gate.wait(10)
        if "explode" in prompts:
            raise RuntimeError("boom")
        start = time.perf_counter()
        time.sleep(0.1)
        # One word of text, several tokens: word counting would get this wrong
        return [GenerationResult("oneword", list(range(n)), 1, "length", start, start + 0.08) for n in limits]


@pytest.fixture
def engine():
    return FakeEngine()


@pytest.fixture
def client(engine, monkeypatch):
    monkeypatch.setattr(app_module, "get_engine", lambda: engine)
    monkeypatch.setenv("MAX_BATCH_SIZE", "1")
    monkeypatch.setenv("MAX_QUEUE_SIZE", "2")
    with TestClient(app_module.app) as c:
        yield c


def metric(client, name):
    for line in client.get("/metrics").text.splitlines():
        if line.startswith(name + " "):
            return float(line.split()[-1])
    return 0.0


def test_token_count_is_real_tokens_not_words(client):
    before = metric(client, "inference_tokens_generated_total")
    body = client.post("/generate", json={"prompt": "hi", "max_new_tokens": 9}).json()
    assert body["tokens_generated"] == 9
    assert body["finish_reason"] == "length"
    assert metric(client, "inference_tokens_generated_total") - before == 9


def test_timings_add_up(client):
    body = client.post("/generate", json={"prompt": "hi", "max_new_tokens": 9}).json()
    assert body["tpot_ms"] == pytest.approx(80 / 8, abs=0.01)
    assert 0 <= body["queue_ms"] <= body["ttft_ms"]
    assert body["held_ms"] >= 15  # the fake engine returns 20 ms after its last token
    assert body["ttft_ms"] + 8 * body["tpot_ms"] + body["held_ms"] == pytest.approx(body["latency_ms"], abs=0.01)
    one = client.post("/generate", json={"prompt": "hi", "max_new_tokens": 1}).json()
    assert one["tpot_ms"] is None


def test_error_status_codes(client):
    assert client.post("/generate", json={"prompt": ""}).status_code == 400
    assert client.post("/generate", json={"prompt": "explode"}).status_code == 500
    assert client.post("/batch_generate", json={"prompts": ["a", ""]}).status_code == 400


def test_overload_returns_503_and_health_still_answers(client, engine):
    engine.gate.clear()
    with ThreadPoolExecutor(4) as pool:
        try:
            running = pool.submit(client.post, "/generate", json={"prompt": "a"})
            deadline = time.monotonic() + 5
            while engine.calls == 0 and time.monotonic() < deadline:
                time.sleep(0.01)
            queued = pool.submit(client.post, "/batch_generate", json={"prompts": ["b", "c"]})
            while app_module.batcher.queue.qsize() < 2 and time.monotonic() < deadline:
                time.sleep(0.01)

            rejected = client.post("/generate", json={"prompt": "d"})
            assert rejected.status_code == 503
            assert rejected.headers["retry-after"] == "1"
            assert client.get("/health").status_code == 200
        finally:
            engine.gate.set()
        assert running.result().status_code == 200
        assert queued.result().json()["texts"] == ["oneword", "oneword"]


def wait_until(condition):
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def test_client_disconnect_frees_its_queue_place(engine, monkeypatch):
    # Needs real sockets: the test client can't drop a connection
    monkeypatch.setattr(app_module, "get_engine", lambda: engine)
    monkeypatch.setenv("MAX_BATCH_SIZE", "1")
    monkeypatch.setenv("MAX_QUEUE_SIZE", "2")
    server = uvicorn.Server(uvicorn.Config(app_module.app, port=0, log_level="error"))
    thread = threading.Thread(target=server.run)
    thread.start()
    engine.gate.clear()
    connections = []

    def send(prompt):
        body = json.dumps({"prompt": prompt}).encode()
        port = server.servers[0].sockets[0].getsockname()[1]
        connection = socket.create_connection(("127.0.0.1", port))
        connection.sendall(
            b"POST /generate HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\n"
            b"Content-Length: %d\r\n\r\n%s" % (len(body), body))
        connections.append(connection)
        return connection

    try:
        wait_until(lambda: server.started)
        send("running")
        wait_until(lambda: engine.calls == 1)
        waiting = [send("a"), send("b")]
        wait_until(lambda: app_module.batcher.queue.qsize() == 2)
        for connection in waiting:
            connection.close()
        wait_until(lambda: app_module.batcher.queue.empty())
        assert engine.calls == 1  # freed while the first request was still running
    finally:
        engine.gate.set()
        for connection in connections:
            connection.close()
        server.should_exit = True
        thread.join(10)
    assert engine.calls == 1  # the abandoned requests never reached the engine
