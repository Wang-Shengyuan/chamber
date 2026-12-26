"""Loopback HTTP server exposing a `WorldAdapter` at `127.0.0.1:$CHAMBER_WORLD_PORT`.

Stdlib only (`http.server`), so it runs inside any engine image that has
Chamber installed. All adapter calls are serialized by one lock: concurrent
requests queue up and `/act` returns only after the action is applied.

Endpoints: `GET /health`, `GET /spec`, `POST /observe`, `POST /act`,
`POST /hold`, `POST /finish`, and `POST /reset` only when `reset_budget > 0`.

Main-thread mode (`serve_main_thread`, for engines such as Isaac Sim whose app must own
the process's main thread): the HTTP server runs on a daemon thread and every route that
touches the adapter (`spec`, `observe`, `act`, `hold`, `finish`, `reset`) is queued to a
`MainThreadExecutor` drained by the main thread, which also keeps signal handling.

Agent tracks (`chamber.sdk.track`): `/act` and `/hold` with a tool outside
the active track's allowlist answer 403 (`ToolNotAllowedError`) without
touching the adapter; `/spec` lists only allowed tools; every executed tool
is recorded for the signed `EpisodeRecord.used_tools`.

Step recording (`chamber.runtime.recording`, opt-in via `$CHAMBER_RECORD_STEPS=1`):
every `/act` and `/hold` call, executed, blocked (403) or failed, is appended to
`<artifacts>/trajectory/steps.jsonl` with its frames; `/finish` finalizes the episode
meta, and so does server shutdown when the agent never finished (a kept failure
sample). A recording I/O error disables recording and never fails the episode.
"""

import json
import os
import queue
import signal
import sys
import threading
from collections.abc import Callable
from concurrent.futures import Future
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import IO, Any

from pydantic import BaseModel, ValidationError

from chamber.runtime.recording import StepRecorder, recording_enabled
from chamber.sdk.record import claim_process_secret, process_secret
from chamber.sdk.track import TrackPolicy, TrackSession, install_session
from chamber.sdk.world import (
    WORLD_HOST,
    Action,
    EpisodeRecord,
    FinishAck,
    HoldRequest,
    ObserveRequest,
    ResetRequest,
    ToolNotAllowedError,
    WorldAdapter,
    WorldError,
    WorldFinishedError,
    resolve_artifacts_dir,
)

READY_PREFIX = "CHAMBER_WORLD_READY"
MAX_BODY_BYTES = 1 << 20


class _HttpError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


class ExecutorStoppedError(RuntimeError):
    """The main-thread executor stopped before (or while) running a call."""


class MainThreadExecutor:
    """Runs submitted calls on the thread that drives `run()` (the process's main thread).

    `call()` from any other thread enqueues `(fn, args)` on a `queue.Queue` and blocks for
    the result (the callee's exception is re-raised in the caller); a call made on the
    running thread itself executes inline. `run()` drains the queue until `stop()`,
    invoking `idle()` (e.g. Kit's `app.update()`) whenever no job arrived for
    `idle_interval_s`. `stop()` only sets a flag, so it is safe from a signal handler.
    """

    def __init__(self) -> None:
        self._jobs: queue.Queue[tuple[Callable[..., Any], tuple[Any, ...], Future[Any]]] = (
            queue.Queue()
        )
        self._stopping = False
        self._thread: threading.Thread | None = None
        self.executed = 0

    @property
    def stopping(self) -> bool:
        return self._stopping

    def stop(self) -> None:
        self._stopping = True

    def call(self, fn: Callable[..., Any], *args: Any) -> Any:
        if self._thread is not None and threading.current_thread() is self._thread:
            return fn(*args)
        if self._stopping:
            raise ExecutorStoppedError("world is shutting down")
        future: Future[Any] = Future()
        self._jobs.put((fn, args, future))
        return future.result()

    def run(
        self,
        *,
        idle: Callable[[], None] | None = None,
        idle_interval_s: float = 0.02,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        self._thread = threading.current_thread()
        try:
            while not self._stopping and not (should_stop is not None and should_stop()):
                try:
                    fn, args, future = self._jobs.get(timeout=idle_interval_s)
                except queue.Empty:
                    if idle is not None:
                        idle()
                    continue
                if not future.set_running_or_notify_cancel():
                    continue
                try:
                    future.set_result(fn(*args))
                except BaseException as exc:  # noqa: BLE001 - handed to the caller
                    future.set_exception(exc)
                self.executed += 1
        finally:
            self._stopping = True
            self._thread = None
            self._drain()

    def _drain(self) -> None:
        while True:
            try:
                _, _, future = self._jobs.get_nowait()
            except queue.Empty:
                return
            if future.set_running_or_notify_cancel():
                future.set_exception(ExecutorStoppedError("world is shutting down"))


class WorldHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        adapter: WorldAdapter,
        *,
        host: str = WORLD_HOST,
        port: int = 0,
        reset_budget: int = 0,
        default_seed: int = 0,
        track: TrackPolicy | None = None,
        executor: MainThreadExecutor | None = None,
        record_steps: bool | None = None,
        artifacts_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        if host != WORLD_HOST:
            raise ValueError(f"World server must bind to {WORLD_HOST}, not {host!r}")
        self.adapter = adapter
        # Main-thread mode: adapter-touching routes run on the executor's thread.
        self.executor = executor
        self.lock = threading.Lock()
        self.reset_budget = reset_budget
        self.default_seed = default_seed
        self.finished = False
        self.record: EpisodeRecord | None = None
        self._world_spec = adapter.spec()
        # The session is what `write_episode_record` stamps into the signed record.
        self.track = install_session(TrackSession(track or TrackPolicy.from_env()))
        enabled = recording_enabled() if record_steps is None else record_steps
        self.recorder = self._make_recorder(artifacts_dir) if enabled else None
        super().__init__((host, port), _Handler)

    # ------------------------------------------------------------------ recording

    def _make_recorder(self, artifacts_dir: str | os.PathLike[str] | None) -> StepRecorder | None:
        target = artifacts_dir or getattr(self.adapter, "artifacts_dir", None)
        seed = getattr(self.adapter, "seed", self.default_seed)
        try:
            return StepRecorder(
                resolve_artifacts_dir(target),
                world_spec=self._world_spec,
                track=self.track.policy.track,
                seed=seed if isinstance(seed, int) else self.default_seed,
                secret=process_secret(),
            )
        except OSError as exc:
            print(f"chamber: step recording disabled: {exc}", file=sys.stderr, flush=True)
            return None

    def _rec(self, method: str, *args: Any, **kwargs: Any) -> None:
        """Call `self.recorder.<method>`; any recording error turns recording off, nothing else."""
        if self.recorder is None:
            return
        try:
            getattr(self.recorder, method)(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - recording must never fail the episode
            print(f"chamber: step recording disabled: {exc}", file=sys.stderr, flush=True)
            self.recorder = None

    def _frames_obs(self, obs: Any) -> Any:
        """`obs` with every camera rendered (for the recording; `observe` never advances)."""
        if obs.images_png_b64 or not self._world_spec.cameras:
            return obs
        full = self.adapter.observe(ObserveRequest())
        return obs.model_copy(update={"images_png_b64": full.images_png_b64})

    def close_recording(self, reason: str = "world server stopped before finish()") -> None:
        """Finalize an unfinished recording (a failure sample); idempotent."""
        self._rec("finalize", None, reason=reason)

    def server_close(self) -> None:
        self.close_recording()
        super().server_close()

    @property
    def port(self) -> int:
        return self.server_address[1]

    # ------------------------------------------------------------------ routes

    def handle_health(self, _body: Any) -> dict[str, Any]:
        return {
            "status": "ok",
            "world_id": self._world_spec.world_id,
            "finished": self.finished,
            "track": self.track.policy.track,
        }

    def handle_spec(self, _body: Any) -> BaseModel:
        spec = self.adapter.spec()
        policy = self.track.policy
        if policy.tools is None:
            return spec
        return spec.model_copy(update={"tools": [t for t in spec.tools if policy.allows(t.name)]})

    def handle_observe(self, body: Any) -> BaseModel:
        req = ObserveRequest.model_validate(body or {})
        before = self.adapter.observe(ObserveRequest(cameras=[]))
        obs = self.adapter.observe(req)
        if (obs.step, obs.sim_time_s) != (before.step, before.sim_time_s):
            raise _HttpError(500, "WorldAdapter invariant violated: observe() advanced time")
        return obs

    def handle_act(self, body: Any) -> BaseModel:
        return self._act(Action.model_validate(body))

    def handle_hold(self, body: Any) -> BaseModel:
        req = HoldRequest.model_validate(body)
        return self._act(Action(tool="hold", hold_seconds=req.seconds))

    def handle_finish(self, _body: Any) -> BaseModel:
        if self.record is None:
            self.record = self.adapter.finish()
            self.finished = True
            self._rec("finalize", self.record)
        record = self.record
        if not self._world_spec.blind:
            return record
        return FinishAck(
            world_id=record.world_id,
            finished=record.finished,
            total_steps=record.total_steps,
            sim_time_s=record.sim_time_s,
            frames_saved=record.frames_saved,
        )

    def handle_reset(self, body: Any) -> BaseModel:
        if self.reset_budget <= 0:
            raise _HttpError(404, "Not found")
        req = ResetRequest.model_validate(body or {})
        self.reset_budget -= 1
        self.finished = False
        self.record = None
        seed = self.default_seed if req.seed is None else req.seed
        obs = self.adapter.reset(seed)
        self._rec("reset", self._frames_obs(obs), seed)
        return obs

    def _act(self, action: Action) -> BaseModel:
        policy = self.track.policy
        if not policy.allows(action.tool):
            exc = ToolNotAllowedError(
                f"Tool {action.tool!r} is not allowed on the {policy.track!r} track; "
                f"allowed: {sorted(policy.tools or ())}"
            )
            self._rec("record", action, None, allowed=False, error=exc)
            raise exc
        if self.finished:
            raise WorldFinishedError("Episode already finished; act() is rejected")
        cameras = action.cameras
        if cameras is not None:
            known = [c.name for c in self._world_spec.cameras]
            unknown = sorted(set(cameras) - set(known))
            if unknown:
                message = f"Unknown camera(s) {unknown}; available: {known}"
                self._rec("record", action, None, allowed=True, error=message)
                raise _HttpError(400, message)
        before = self.adapter.observe(ObserveRequest(cameras=[]))
        if self.recorder is not None and self.recorder.needs_initial:
            self._rec("record_initial", self._frames_obs(before))
        try:
            obs = self.adapter.act(action)
        except WorldError as exc:  # Invalid args, budget exhausted, ...: logged, re-raised.
            self._rec("record", action, None, allowed=True, error=exc)
            raise
        except Exception as exc:
            self._rec("record_crash", action, exc)
            raise
        if obs.step <= before.step or obs.sim_time_s < before.sim_time_s:
            raise _HttpError(500, "WorldAdapter invariant violated: act() did not advance step")
        self.track.record_use(action.tool)
        if self.recorder is not None:
            self._rec("record", action, self._frames_obs(obs), allowed=True)
        if cameras is not None and set(obs.images_png_b64) - set(cameras):
            images = {c: v for c, v in obs.images_png_b64.items() if c in cameras}
            obs = obs.model_copy(update={"images_png_b64": images})
        return obs

    def dispatch(self, method: str, path: str, body: Any) -> tuple[int, Any]:
        routes: dict[tuple[str, str], Callable[[Any], Any]] = {
            ("GET", "/health"): self.handle_health,
            ("GET", "/spec"): self.handle_spec,
            ("POST", "/observe"): self.handle_observe,
            ("POST", "/act"): self.handle_act,
            ("POST", "/hold"): self.handle_hold,
            ("POST", "/finish"): self.handle_finish,
        }
        if self.reset_budget > 0:
            routes[("POST", "/reset")] = self.handle_reset
        handler = routes.get((method, path))
        if handler is None:
            known_paths = {p for _, p in routes}
            status = 405 if path in known_paths else 404
            return status, {"error": HTTPStatus(status).phrase}
        try:
            with self.lock:
                if self.executor is None or handler == self.handle_health:
                    result = handler(body)
                else:
                    result = self.executor.call(handler, body)
        except ExecutorStoppedError as exc:
            return 503, {"error": str(exc)}
        except ValidationError as exc:
            return 400, {"error": "invalid request", "detail": exc.errors(include_url=False)}
        except WorldError as exc:
            return exc.status, {"error": str(exc), "type": type(exc).__name__}
        except _HttpError as exc:
            return exc.status, {"error": exc.message}
        if isinstance(result, BaseModel):
            result = result.model_dump(mode="json")
        return 200, result


class _Handler(BaseHTTPRequestHandler):
    server: WorldHTTPServer
    protocol_version = "HTTP/1.1"
    # Headers and body are two writes; without TCP_NODELAY, Nagle + the client's delayed
    # ACK can stall every loopback response by tens of milliseconds.
    disable_nagle_algorithm = True

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def _send(self, status: int, payload: Any) -> None:
        data = json.dumps(payload, default=str).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _read_body(self) -> Any:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY_BYTES:
            raise _HttpError(413, "Request body too large")
        if length == 0:
            return None
        try:
            return json.loads(self.rfile.read(length))
        except json.JSONDecodeError as exc:
            raise _HttpError(400, f"Invalid JSON body: {exc}") from None

    def _handle(self, method: str) -> None:
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        try:
            body = self._read_body() if method == "POST" else None
        except _HttpError as exc:
            self._send(exc.status, {"error": exc.message})
            return
        status, payload = self.server.dispatch(method, path, body)
        self._send(status, payload)

    def do_GET(self) -> None:  # noqa: N802
        self._handle("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._handle("POST")


def serve(
    adapter: WorldAdapter,
    *,
    port: int,
    reset_budget: int = 0,
    default_seed: int = 0,
    ready_stream: IO[str] | None = sys.stdout,
) -> None:
    """Serve `adapter` until SIGTERM/SIGINT. Prints `CHAMBER_WORLD_READY port=<n>`."""
    claim_process_secret()  # Idempotent; engines' mains claim it earlier.
    server = WorldHTTPServer(
        adapter,
        port=port,
        reset_budget=reset_budget,
        default_seed=default_seed,
        track=TrackPolicy.from_env(),
    )

    def _stop(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    if ready_stream is not None:
        print(f"{READY_PREFIX} port={server.port}", file=ready_stream, flush=True)
    try:
        server.serve_forever(poll_interval=0.1)
    finally:
        server.server_close()


def serve_main_thread(
    adapter: WorldAdapter,
    *,
    port: int,
    reset_budget: int = 0,
    default_seed: int = 0,
    ready_stream: IO[str] | None = sys.stdout,
    idle: Callable[[], None] | None = None,
    idle_interval_s: float = 0.02,
    executor: MainThreadExecutor | None = None,
    install_signals: bool = True,
    on_ready: Callable[[WorldHTTPServer], None] | None = None,
) -> MainThreadExecutor:
    """Serve `adapter` with every adapter call on the calling (main) thread.

    The HTTP server runs on a daemon thread; SIGTERM/SIGINT (handled on the main thread)
    stop the executor loop, then the server is shut down. Prints
    `CHAMBER_WORLD_READY port=<n>`; returns the executor (its `executed` count) on stop.
    """
    claim_process_secret()  # Idempotent; engines' mains claim it earlier.
    executor = executor or MainThreadExecutor()
    server = WorldHTTPServer(
        adapter,
        port=port,
        reset_budget=reset_budget,
        default_seed=default_seed,
        track=TrackPolicy.from_env(),
        executor=executor,
    )
    previous: dict[int, Any] = {}
    if install_signals:

        def _stop(_signum: int, _frame: Any) -> None:
            executor.stop()  # Only sets a flag: safe while the main thread is anywhere.

        for signum in (signal.SIGTERM, signal.SIGINT):
            previous[signum] = signal.signal(signum, _stop)
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.1},
        name="chamber-world-http",
        daemon=True,
    )
    thread.start()
    if ready_stream is not None:
        print(f"{READY_PREFIX} port={server.port}", file=ready_stream, flush=True)
    if on_ready is not None:
        on_ready(server)
    try:
        executor.run(idle=idle, idle_interval_s=idle_interval_s)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    return executor


__all__ = [
    "READY_PREFIX",
    "ExecutorStoppedError",
    "MainThreadExecutor",
    "WorldHTTPServer",
    "serve",
    "serve_main_thread",
]
