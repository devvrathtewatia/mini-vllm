"""The launcher must not report a cluster that isn't working."""
import subprocess
import sys

import pytest
import requests

import distributed.run_cluster as launcher

RUNNING = [sys.executable, "-c", "import time; time.sleep(60)"]
EXITS = [sys.executable, "-c", "raise SystemExit(3)"]


@pytest.fixture
def started(monkeypatch):
    """Replace the real commands with stand-ins and record the processes."""
    procs = []
    real_popen = subprocess.Popen

    def fake_popen(command, **kwargs):
        proc = real_popen(launcher.test_commands[len(procs)])
        procs.append(proc)
        return proc

    monkeypatch.setattr(launcher.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(launcher.time, "sleep", lambda s: None)
    yield procs
    for proc in procs:
        proc.kill()
        proc.wait()


def answer(monkeypatch, handler):
    monkeypatch.setattr(launcher.requests, "get", handler)


class Healthy:
    status_code = 200


@pytest.mark.parametrize("failing", ["exits", "never healthy"])
def test_worker_failure_stops_everything(started, monkeypatch, capsys, failing):
    monkeypatch.setattr(launcher, "test_commands",
                        [RUNNING, EXITS if failing == "exits" else RUNNING], raising=False)

    def get(url, timeout):
        if ":9001" in url:
            return Healthy()
        raise requests.ReadTimeout  # not a ConnectionError, so it used to escape

    answer(monkeypatch, get)
    assert launcher.launch_cluster(2, 9001, 9000, startup_timeout=0.5) == 1
    assert len(started) == 2  # the router was never started
    assert all(proc.poll() is not None for proc in started)
    assert "Cluster is UP" not in capsys.readouterr().out


def test_router_failure_stops_the_workers(started, monkeypatch, capsys):
    monkeypatch.setattr(launcher, "test_commands", [RUNNING, RUNNING, EXITS], raising=False)

    def get(url, timeout):
        if ":9000" in url:
            raise requests.ConnectionError
        return Healthy()

    answer(monkeypatch, get)
    assert launcher.launch_cluster(2, 9001, 9000, startup_timeout=5) == 1
    assert all(proc.poll() is not None for proc in started)
    assert "Cluster is UP" not in capsys.readouterr().out


def test_ctrl_c_after_startup_stops_everything(started, monkeypatch, capsys):
    monkeypatch.setattr(launcher, "test_commands", [RUNNING, RUNNING], raising=False)
    answer(monkeypatch, lambda url, timeout: Healthy())
    real_print = print

    def interrupt(*args, **kwargs):
        real_print(*args, **kwargs)
        if args and "Press Ctrl+C" in str(args[0]):
            raise KeyboardInterrupt

    monkeypatch.setattr("builtins.print", interrupt)
    assert launcher.launch_cluster(1, 9001, 9000, startup_timeout=5) == 0
    assert all(proc.poll() is not None for proc in started)
    assert "Cluster is UP" in capsys.readouterr().out


class NotReady:
    status_code = 503


@pytest.mark.parametrize("becomes_ready", [True, False])
def test_launcher_waits_for_router_readiness_not_health(started, monkeypatch, capsys, becomes_ready):
    monkeypatch.setattr(launcher, "test_commands", [RUNNING, RUNNING], raising=False)
    router_polls = []

    def get(url, timeout):
        if url.endswith("/health"):
            return Healthy()  # true for the worker, and for the router too
        assert url == "http://localhost:9000/ready"
        assert "Cluster is UP" not in capsys.readouterr().out
        router_polls.append(url)
        return Healthy() if becomes_ready and len(router_polls) == 4 else NotReady()

    answer(monkeypatch, get)
    real_print = print

    def interrupt(*args, **kwargs):
        real_print(*args, **kwargs)
        if args and "Press Ctrl+C" in str(args[0]):
            raise KeyboardInterrupt

    monkeypatch.setattr("builtins.print", interrupt)
    code = launcher.launch_cluster(1, 9001, 9000, startup_timeout=5 if becomes_ready else 0.3)
    out = capsys.readouterr().out
    if becomes_ready:
        assert (code, len(router_polls)) == (0, 4)
        assert "Cluster is UP" in out
    else:
        assert code == 1 and len(router_polls) > 1
        assert "Cluster is UP" not in out
    assert all(proc.poll() is not None for proc in started)
