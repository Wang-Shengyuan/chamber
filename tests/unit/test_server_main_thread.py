"""`serve_main_thread` / `MainThreadExecutor`: HTTP on a daemon thread, every adapter call
on the main thread (Isaac Sim's requirement), signals handled on the main thread."""

import json
import os
import signal
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from chamber.runtime.dummy import DummyWorld
from chamber.runtime.server import (
    READY_PREFIX,
    ExecutorStoppedError,
    MainThreadExecutor,
    WorldHTTPServer,
    serve_main_thread,
)
from chamber.runtime.world import Action, ObserveRequest


class ThreadRecordingWorld(DummyWorld):
    """DummyWorld that records which thread ran each adapter call."""

    def __init__(self, **kw: Any) -> None:
        self.threads: list[tuple[str, str]] = []
        super().__init__(**kw)

    def _note(self, name: str) -> None:
        self.threads.append((name, threading.current_thread().name))

    def spec(self):  # noqa: ANN201
        self._note("spec")
        return super().spec()

    def observe(self, req: ObserveRequest | None = None):  # noqa: ANN201
        self._note("observe")
        return super().observe(req)

    def act(self, action: Action):  # noqa: ANN201
        self._note("act")
        return super().act(action)

    def finish(self):  # noqa: ANN201
        self._note("finish")
        return super().finish()

    def reset(self, seed: int):  # noqa: ANN201
        if hasattr(self, "threads"):
            self._note("reset")
        return super().reset(seed)


def _request(port: int, method: str, path: str, body: Any = None) -> tuple[int, Any]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method)
    req.add_header("Content-Type", "application/json")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def _run_main_thread_server(
    world: Any, client, *, idle=None, reset_budget: int = 0, **kw: Any
) -> tuple[MainThreadExecutor, list[Any], list[str]]:
    """Run `serve_main_thread` on this (main) thread; `client(port, executor)` on a thread."""
    errors: list[Any] = []
    lines: list[str] = []

    class Stream:
        def write(self, text: str) -> int:
            lines.append(text)
            return len(text)

        def flush(self) -> None:
            pass

    executor = MainThreadExecutor()

    def on_ready(server: WorldHTTPServer) -> None:
        def body() -> None:
            try:
                client(server.port, executor)
            except BaseException as exc:  # noqa: BLE001 - reported to the test
                errors.append(exc)
                executor.stop()

        threading.Thread(target=body, name="test-client", daemon=True).start()

    serve_main_thread(
        world,
        port=0,
        reset_budget=reset_budget,
        ready_stream=Stream(),
        idle=idle,
        executor=executor,
        on_ready=on_ready,
        **kw,
    )
    return executor, errors, lines


def test_every_adapter_call_runs_on_the_main_thread(tmp_path: Path) -> None:
    assert threading.current_thread() is threading.main_thread()
    world = ThreadRecordingWorld(seed=3, artifacts_dir=tmp_path / "artifacts")
    world.threads.clear()
    seen: dict[str, Any] = {}

    def client(port: int, executor: MainThreadExecutor) -> None:
        seen["health"] = _request(port, "GET", "/health")
        seen["spec"] = _request(port, "GET", "/spec")
        seen["observe"] = _request(port, "POST", "/observe", {"cameras": []})
        gx, gy = world.goal
        for _ in range(gx):
            seen["act"] = _request(port, "POST", "/act", {"tool": "move", "args": {"dx": 1}})
        for _ in range(gy):
            seen["act"] = _request(port, "POST", "/act", {"tool": "move", "args": {"dy": 1}})
        seen["hold"] = _request(port, "POST", "/hold", {"seconds": 0.1})
        seen["bad"] = _request(port, "POST", "/act", {"tool": "teleport"})
        seen["reset"] = _request(port, "POST", "/reset", {"seed": 4})
        seen["finish"] = _request(port, "POST", "/finish")
        executor.stop()

    executor, errors, lines = _run_main_thread_server(world, client, reset_budget=1)
    assert errors == []
    assert any(line.startswith(READY_PREFIX) for line in lines)
    assert seen["health"][0] == 200 and seen["spec"][0] == 200
    assert seen["act"][0] == 200 and seen["hold"][0] == 200
    assert seen["bad"][0] == 400  # Adapter errors still map to HTTP codes.
    assert seen["reset"][0] == 200 and seen["finish"][0] == 200
    names = {name for name, _ in world.threads}
    assert {"spec", "observe", "act", "reset", "finish"} <= names
    main = threading.main_thread().name
    assert {thread for _, thread in world.threads} == {main}
    assert executor.executed >= 8


def test_idle_tick_runs_on_the_main_thread_between_requests(tmp_path: Path) -> None:
    world = DummyWorld(seed=1, artifacts_dir=tmp_path / "a")
    ticks: list[str] = []

    def idle() -> None:
        ticks.append(threading.current_thread().name)

    def client(port: int, executor: MainThreadExecutor) -> None:
        deadline = time.monotonic() + 5
        while len(ticks) < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert _request(port, "POST", "/observe", {"cameras": []})[0] == 200
        executor.stop()

    _, errors, _ = _run_main_thread_server(world, client, idle=idle, idle_interval_s=0.005)
    assert errors == []
    assert len(ticks) >= 3 and set(ticks) == {threading.main_thread().name}


def test_sigterm_is_handled_on_the_main_thread_and_restores_handlers(tmp_path: Path) -> None:
    world = DummyWorld(seed=1, artifacts_dir=tmp_path / "a")
    before = signal.getsignal(signal.SIGTERM)

    def client(port: int, _executor: MainThreadExecutor) -> None:
        assert _request(port, "GET", "/health")[0] == 200
        os.kill(os.getpid(), signal.SIGTERM)  # Delivered to (and handled on) the main thread.

    started = time.monotonic()
    executor, errors, _ = _run_main_thread_server(world, client)
    assert errors == [] and executor.stopping
    assert time.monotonic() - started < 10
    assert signal.getsignal(signal.SIGTERM) == before


def test_calls_after_stop_get_503_and_finish_record_is_written(tmp_path: Path) -> None:
    world = DummyWorld(seed=2, artifacts_dir=tmp_path / "artifacts")
    executor = MainThreadExecutor()
    server = WorldHTTPServer(world, executor=executor)
    executor.stop()
    status, body = server.dispatch("POST", "/observe", {"cameras": []})
    assert status == 503 and "shutting down" in body["error"]
    assert server.dispatch("GET", "/health", None)[0] == 200  # Never queued.
    server.server_close()

    # finish through the main thread writes the signed record as usual.
    world2 = DummyWorld(seed=2, artifacts_dir=tmp_path / "artifacts2")

    def client(port: int, executor: MainThreadExecutor) -> None:
        assert _request(port, "POST", "/finish")[0] == 200
        executor.stop()

    _, errors, _ = _run_main_thread_server(world2, client)
    assert errors == [] and (tmp_path / "artifacts2" / "episode_record.json").is_file()


def test_executor_call_semantics() -> None:
    executor = MainThreadExecutor()
    results: dict[str, Any] = {}

    def worker() -> None:
        results["value"] = executor.call(
            lambda a, b: (a + b, threading.current_thread().name), 2, 3
        )
        try:
            executor.call(lambda: 1 / 0)
        except ZeroDivisionError as exc:
            results["error"] = exc
        results["inline"] = executor.call(lambda: executor.call(lambda: "nested"))
        executor.stop()

    thread = threading.Thread(target=worker)
    thread.start()
    executor.run(idle_interval_s=0.005)
    thread.join(5)
    assert results["value"] == (5, threading.current_thread().name)
    assert isinstance(results["error"], ZeroDivisionError)
    assert results["inline"] == "nested"  # A call from the running thread runs inline.
    with pytest.raises(ExecutorStoppedError):
        executor.call(lambda: None)


def test_pending_jobs_fail_when_the_loop_stops() -> None:
    executor = MainThreadExecutor()
    outcome: dict[str, Any] = {}
    gate = threading.Event()

    def worker() -> None:
        gate.set()
        try:
            executor.call(lambda: "never")
        except ExecutorStoppedError as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=worker)
    thread.start()
    gate.wait(5)
    time.sleep(0.05)  # The job is queued; the loop stops before draining it.
    executor.run(should_stop=lambda: True)
    thread.join(5)
    assert isinstance(outcome.get("error"), ExecutorStoppedError)
