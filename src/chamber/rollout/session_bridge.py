"""The Warm World RPC bridge: a checked-out warm worker, served to one episode's agent.

Track 1 of Chamber's VLM RL rollouts (physical coding / code-as-policy, `harness=
"mini-swe-agent"`) lets a coding agent write and run Python against the simulator. The
agent never gets the worker itself: each episode gets a `WarmWorldBridge`, a tiny loopback
HTTP server (`127.0.0.1:0`, a fresh random bearer token) on top of the worker the episode
checked out from the `WarmWorldPool`, and a copy of the stdlib-only `chamber_session`
client in its workspace (`install_client`). The agent's scripts then call:

* `GET  /state`  -> the current observation summary: `instruction`, `proprio`,
  `action_dim`, `action_low`, `action_high`, `step`, `max_steps`, `cameras`, `done`;
* `POST /snapshot` -> the same summary plus metric depth for one or all cameras;
* `POST /render` -> the current camera PNGs (base64, also written to `renders/` of the
  workspace); `chamber_session`'s `render(inline=True)` prints them as mini-swe-agent's
  multimodal tag so they reach the VLM as `image_url` parts;
* `POST /step`   -> one action or an action chunk (clipped to the bounds, validated against
  `action_dim`); the executed actions are recorded;
* `POST /step_chunk` executes the `actions` list under the same limits as `/step`.
* `POST /reset`  -> back to the episode's fixed `seed`, executed actions cleared (iterate on
  a trajectory in milliseconds, never a cold boot);
* `POST /submit` -> the submission: the given `actions` replayed from the `seed` (default:
  the actions executed since the last reset); the world is locked afterwards, so the state
  the episode grades with `worker.verify()` (after the agent exits) is exactly the
  submitted trajectory's.

The HTTP server runs on its own thread and hands every world call to the event loop that
owns the worker (`asyncio.run_coroutine_threadsafe`), one request at a time; the loop
itself only awaits the agent process, so nothing deadlocks. A rejected op
(`invalid_action` before stepping) is a 400 for the agent and leaves the world intact; any
other failure of a world call (the worker crashed, timed out) is recorded in `crash`, ends
the bridge's service, and the episode raises it once the agent is gone (the pool then
replaces the worker). Import-light: stdlib + `chamber.rollout.protocol` / `wire` (no numpy,
no torch, no Harbor, no SkyRL).
"""

import array
import asyncio
import base64
import hmac
import json
import secrets
import shutil
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from chamber.rollout.action_spec import ActionSpec, ObservationSpec
from chamber.rollout.protocol import reset_metadata
from chamber.rollout.wire import WorkerCallError

#: The client module copied into each episode's workspace.
CLIENT_MODULE = "chamber_session.py"
CLIENT_SOURCE = Path(__file__).with_name(CLIENT_MODULE)
URL_ENV = "CHAMBER_SESSION_URL"
TOKEN_ENV = "CHAMBER_SESSION_TOKEN"
RENDERS_DIR = "renders"
#: Largest request body the bridge reads (an action list of thousands of steps fits).
MAX_BODY_BYTES = 16 << 20


def agent_options(
    options: Mapping[str, Any] | None = None, *, stop_on_success: bool = False
) -> dict[str, Any]:
    """Coding agents replay to submission. Host-driven tools can stop on native success."""
    return {
        **(options or {}),
        "_chamber_agent_session": True,
        "_chamber_stop_on_success": stop_on_success,
    }


def _sensor_json(value: Any) -> Any:
    """Preserve matrix shape and full precision for structured public sensors."""
    if isinstance(value, Mapping):
        return {k: _sensor_json(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_sensor_json(v) for v in value]
    return value.tolist() if hasattr(value, "tolist") else value


def _snapshot_metadata(observation: Mapping[str, Any]) -> dict[str, Any]:
    """Only the documented sensor fields are public, never simulator annotations."""
    data = {}
    if "cameras_meta" in observation:
        fields = ("width", "height", "intrinsics", "extrinsics", "convention", "axes")
        data["cameras_meta"] = {
            name: {k: camera[k] for k in fields if k in camera}
            for name, camera in observation["cameras_meta"].items()
        }
    if "robot_state" in observation:
        state = observation["robot_state"]
        robot = {k: state[k] for k in ("frame", "base_pose") if k in state}
        if "arms" in state:
            fields = ("joint_positions", "gripper_position", "gripper_command", "ee_pose")
            robot["arms"] = {
                name: {k: arm[k] for k in fields if k in arm} for name, arm in state["arms"].items()
            }
        data["robot_state"] = robot
    return _sensor_json(data)


def install_client(workspace: Path) -> Path:
    """Copy the stdlib-only `chamber_session` client into `workspace`; returns its path."""
    target = Path(workspace) / CLIENT_MODULE
    shutil.copyfile(CLIENT_SOURCE, target)
    return target


class BridgeRequestError(Exception):
    """A request the bridge refuses (HTTP `status`); the world is untouched."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class WorldCrashed(Exception):
    """A world call failed for a reason other than a rejected op (see `WarmWorldBridge.crash`)."""


#: `array` typecodes of the numeric wire dtypes (`wire.decode` without numpy).
_ARRAY_CODES = {
    "float64": "d", "float32": "f", "int64": "q", "int32": "i", "int16": "h", "int8": "b",
    "uint8": "B", "bool": "B",
}  # fmt: skip


def _floats(value: Any) -> list[float]:
    """A flat float list of a wire array: a numpy array, a list, or the numpy-free
    `{"dtype", "shape", "data"}` form `wire.decode` returns on a host without numpy."""
    if isinstance(value, dict) and "dtype" in value and "data" in value:
        dtype = str(value["dtype"]).lstrip("<>=|")
        code = _ARRAY_CODES.get(dtype)
        if code is None:
            raise ValueError(f"unsupported wire dtype {value['dtype']!r}")
        arr = array.array(code)
        arr.frombytes(bytes(value["data"]))
        if str(value["dtype"]).startswith(">"):
            arr.byteswap()
        return [float(x) for x in arr]
    return [float(x) for x in (value.tolist() if hasattr(value, "tolist") else value)]


def _images(observation: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in observation.items() if getattr(v, "ndim", 0) == 3}


@dataclass
class BridgeStats:
    """What the agent did to the world through the bridge."""

    calls: int = 0
    sim_steps: int = 0
    sim_step_sec: float = 0.0
    resets: int = 0
    renders: int = 0
    rejected_actions: int = 0
    submissions: int = 0
    by_endpoint: dict[str, int] = field(default_factory=dict)


class WarmWorldBridge:
    """One episode's loopback RPC server over a checked-out warm worker (module docstring).

    Use as an async context manager (or `start()` / `await stop()`), after the worker was
    reset to `seed` (`observation` is that reset's observation).
    """

    def __init__(
        self,
        worker: Any,
        *,
        seed: int,
        observation: Mapping[str, Any],
        workspace: Path,
        options: Mapping[str, Any] | None = None,
        loop: asyncio.AbstractEventLoop | None = None,
        call_timeout_s: float = 600.0,
    ) -> None:
        self.worker = worker
        self.seed = int(seed)
        self.options = agent_options(options)
        self.workspace = Path(workspace)
        self.call_timeout_s = float(call_timeout_s)
        self.token = secrets.token_urlsafe(32)
        self.stats = BridgeStats()
        self.crash: BaseException | None = None
        self.executed: list[list[float]] = []
        self.submitted: list[list[float]] | None = None
        self._loop = loop
        self._lock = threading.Lock()
        self._closed = False
        self._httpd: HTTPServer | None = None
        self._thread: threading.Thread | None = None
        extra = dict(getattr(getattr(worker, "capabilities", None), "extra", {}) or {})
        self.max_chunk = int(getattr(getattr(worker, "capabilities", None), "max_chunk", 500))
        self.max_steps = extra.get("max_steps")
        caps = getattr(worker, "capabilities", None)
        self.replayable = bool(extra.get("replayable", getattr(caps, "replayable", True)))
        self.meta: dict[str, Any] = {}
        self.snapshot_id = 0
        self._initial(observation)

    # ------------------------------------------------------------------ lifecycle

    @property
    def url(self) -> str:
        if self._httpd is None:
            raise RuntimeError("bridge not started")
        return f"http://127.0.0.1:{self._httpd.server_address[1]}"

    def env(self) -> dict[str, str]:
        """The variables `chamber_session.connect()` reads."""
        return {URL_ENV: self.url, TOKEN_ENV: self.token}

    def start(self) -> "WarmWorldBridge":
        if self._httpd is not None:
            return self
        self._loop = self._loop or asyncio.get_running_loop()
        bridge = self

        class Handler(_Handler):
            pass

        Handler.bridge = bridge
        self._httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.05},
            name="chamber-session-bridge",
            daemon=True,
        )
        self._thread.start()
        return self

    async def stop(self) -> None:
        """Stop serving (waits for an in-flight request, which may still use the loop)."""
        self._closed = True
        httpd, self._httpd = self._httpd, None
        if httpd is None:
            return
        await asyncio.to_thread(httpd.shutdown)
        httpd.server_close()
        if self._thread is not None:
            await asyncio.to_thread(self._thread.join, 5.0)

    async def __aenter__(self) -> "WarmWorldBridge":
        return self.start()

    async def __aexit__(self, *exc: object) -> None:
        await self.stop()

    async def ensure_submitted_state(self) -> bool:
        """Make the worker hold exactly the submitted trajectory (replayed if it drifted).

        Call after `stop()`, before `worker.verify()`. Returns whether a replay ran."""
        if self.submitted is None or self.executed == self.submitted:
            return False
        self._require_replay()
        await self._replay_async(self.submitted)
        return True

    # ------------------------------------------------------------------ world calls

    def _world(self, make: Callable[[], Awaitable[Any]], *, applied: int = 0) -> Any:
        """Run a worker coroutine on the worker's loop (called from the server thread)."""
        if self.crash is not None:
            raise WorldCrashed(f"the world crashed earlier: {self.crash}")
        assert self._loop is not None
        future = asyncio.run_coroutine_threadsafe(make(), self._loop)
        t = time.monotonic()
        try:
            return future.result(self.call_timeout_s)
        except BaseException as exc:
            if isinstance(exc, WorkerCallError) and exc.retryable and not applied:
                raise
            self.stats.sim_steps += getattr(exc, "applied_steps", 0)
            if isinstance(exc, WorkerCallError) and applied:
                # An HTTP request may span several worker chunks. Retrying the whole
                # request would apply its already committed prefix twice.
                exc = WorkerCallError(
                    str(exc),
                    error_kind="infra_error" if exc.error_kind == "infra_error" else "env_unstable",
                    applied_steps=applied + exc.applied_steps,
                )
            future.cancel()
            self.crash = exc
            raise WorldCrashed(f"{type(exc).__name__}: {exc}") from exc
        finally:
            self.stats.sim_step_sec += time.monotonic() - t

    def _initial(self, observation: Mapping[str, Any]) -> None:
        extra = getattr(getattr(self.worker, "capabilities", None), "extra", {}) or {}
        self.action = ActionSpec.from_info({**extra, **observation})
        cameras = list(_images(observation))
        self.reset_info = reset_metadata(observation.get("info"), self.seed)
        public = observation.get("public_info") or {}
        self.meta = {
            "instruction": str(observation.get("instruction") or "complete the task"),
            **self.action.metadata(),
            "observation_spec": observation.get("observation_spec")
            or extra.get("observation_spec")
            or ObservationSpec(cameras).to_dict(),
            "info": {
                k: public[k]
                for k in ("control_hz", "control_mode", "frame", "units")
                if k in public and isinstance(public[k], str | int | float)
            },
        }
        robot = observation.get("robot_spec") or extra.get("robot_spec")
        if robot:
            self.meta["robot_spec"] = _sensor_json(robot)
        self._observe(observation, done=False, steps=0)

    def _observe(self, observation: Mapping[str, Any], *, done: bool, steps: int) -> None:
        self.observation = dict(observation)
        self.step_count = int(observation.get("step", steps))
        self.done = bool(done or observation.get("done", False))
        # Session-local counter avoids disclosing earlier users of a warm worker.
        self.snapshot_id += 1

    def _reset(self) -> None:
        obs = self._world(lambda: self.worker.reset(self.seed, self.options))
        self.stats.resets += 1
        self.executed = []
        self._initial(obs)

    def _execute(self, rows: list[list[float]]) -> int:
        """Step `rows` (in chunks of `max_chunk`); returns how many steps were applied."""
        applied = 0
        for start in range(0, len(rows), max(1, self.max_chunk)):
            part = rows[start : start + max(1, self.max_chunk)]
            if len(part) == 1:
                res = self._world(lambda part=part: self.worker.step(part[0]), applied=applied)
            else:
                res = self._world(lambda part=part: self.worker.step_chunk(part), applied=applied)
            # Blind sessions can spend public replay steps after the SDK has stopped.
            steps = int(res.steps)
            self.executed += part[:steps]
            applied += steps
            self.stats.sim_steps += int(getattr(res, "applied_steps", steps))
            self._observe(
                res.observation,
                done=res.done,
                steps=self.step_count + steps,
            )
            if res.done or steps < len(part):
                break
        return applied

    async def _replay_async(self, rows: list[list[float]]) -> None:
        obs = await self.worker.reset(self.seed, self.options)
        self.executed = []
        self._initial(obs)
        for start in range(0, len(rows), max(1, self.max_chunk)):
            part = rows[start : start + max(1, self.max_chunk)]
            res = await (
                self.worker.step(part[0]) if len(part) == 1 else self.worker.step_chunk(part)
            )
            self.executed += part[: int(res.steps)]
            self._observe(res.observation, done=res.done, steps=len(self.executed))
            if res.done or int(res.steps) < len(part):
                break

    # ------------------------------------------------------------------ endpoints

    def _rows(self, value: Any) -> list[list[float]]:
        """An action or action chunk as clipped, validated rows."""
        if not isinstance(value, list) or not value:
            raise BridgeRequestError(400, "an action is a non-empty JSON list of numbers")
        rows = value if all(isinstance(v, list) for v in value) else [value]
        try:
            return [self.action.clip(row) for row in rows]
        except (TypeError, ValueError) as exc:
            raise BridgeRequestError(400, str(exc)) from exc

    def summary(self) -> dict[str, Any]:
        proprio = self.observation.get("proprio")
        return {
            **self.meta,
            "proprio": [round(x, 5) for x in _floats(proprio)] if proprio is not None else None,
            "step": self.step_count,
            "max_steps": self.max_steps,
            "cameras": sorted(_images(self.observation)),
            "done": self.done,
            "snapshot_id": self.snapshot_id,
            **_snapshot_metadata(self.observation),
            "replayable": self.replayable,
            "executed_steps": len(self.executed),
            "submitted": self.submitted is not None,
        }

    def _snapshot(self, camera: str | None) -> dict[str, Any]:
        depths = self.observation.get("depths", {})
        if camera is not None:
            if camera not in depths:
                raise BridgeRequestError(400, "depth unavailable for this camera")
            depths = {camera: depths[camera]}
        return {
            **self.summary(),
            "depths": {
                name: {
                    "shape": list(d.shape),
                    "dtype": "float32",
                    "data": base64.b64encode(d.tobytes()).decode("ascii"),
                }
                for name, d in depths.items()
            },
        }

    def _require_replay(self) -> None:
        if not self.replayable:
            raise BridgeRequestError(
                409,
                "This world is not replayable from a seed. Use save_trajectory() without "
                "actions to submit the current execution.",
            )

    def _locked(self) -> None:
        if self.submitted is not None:
            raise BridgeRequestError(409, "the trajectory was submitted; the world is locked")

    def handle(self, method: str, path: str, body: Mapping[str, Any]) -> dict[str, Any]:
        """One request (on the server thread, serialized)."""
        if self._closed:
            raise BridgeRequestError(503, "the episode is over")
        with self._lock:
            if self.crash is not None:
                raise WorldCrashed(f"the world crashed earlier: {self.crash}")
            self.stats.calls += 1
            self.stats.by_endpoint[path] = self.stats.by_endpoint.get(path, 0) + 1
            if (method, path) == ("GET", "/state"):
                return self.summary()
            if method != "POST":
                raise BridgeRequestError(404, f"no endpoint {method} {path}")
            if path == "/render":
                return self._render(body.get("camera"))
            if path == "/snapshot":
                return self._snapshot(body.get("camera"))
            if path in ("/step", "/step_chunk"):
                self._locked()
                rows = self._rows(body.get("action" if path == "/step" else "actions"))
                try:
                    steps = self._execute(rows)
                except WorkerCallError as exc:
                    self.stats.rejected_actions += 1
                    raise BridgeRequestError(400, "the simulator rejected the action") from exc
                return {"steps": steps, **self.summary()}
            if path == "/reset":
                self._locked()
                self._reset()
                return self.summary()
            if path == "/submit":
                self._locked()
                actions = body.get("actions")
                if actions is not None:
                    self._require_replay()
                    rows = self._rows(actions) if actions else []
                    self._reset()
                    try:
                        self._execute(rows)
                    except WorkerCallError as exc:
                        self.stats.rejected_actions += 1
                        raise BridgeRequestError(400, "the simulator rejected the replay") from exc
                self.submitted = list(self.executed)
                self.stats.submissions += 1
                return {"submitted_steps": len(self.submitted), **self.summary()}
            raise BridgeRequestError(404, f"no endpoint {method} {path}")

    def render(self, camera: Any = None) -> dict[str, Any]:
        """The current camera PNGs (`POST /render`'s reply), e.g. the episode's initial views."""
        with self._lock:
            return self._render(camera)

    def _render(self, camera: Any) -> dict[str, Any]:
        from chamber.sdk.frames import frame_png

        frames = _images(self.observation)
        if camera is not None:
            if camera not in frames:
                raise BridgeRequestError(400, f"no camera {camera!r}; cameras: {sorted(frames)}")
            frames = {camera: frames[camera]}
        out_dir = self.workspace / RENDERS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        images = []
        self.stats.renders += 1
        for name, frame in sorted(frames.items()):
            png = frame_png(frame)
            rel = f"{RENDERS_DIR}/step{self.step_count:04d}_{self.stats.renders:03d}_{name}.png"
            (self.workspace / rel).write_bytes(png)
            images.append(
                {"camera": name, "path": rel, "png_base64": base64.b64encode(png).decode()}
            )
        return {"step": self.step_count, "snapshot_id": self.snapshot_id, "images": images}


class _Handler(BaseHTTPRequestHandler):
    bridge: WarmWorldBridge
    protocol_version = "HTTP/1.1"

    def _reply(self, status: int, payload: Mapping[str, Any]) -> None:
        data = json.dumps(payload).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            # A command can exit while its world call is in flight. The operation
            # already finished, and the disconnected client cannot receive a 500.
            self.close_connection = True

    def _serve(self, method: str) -> None:
        bridge = self.bridge
        auth = self.headers.get("Authorization", "")
        if not hmac.compare_digest(auth.encode(), f"Bearer {bridge.token}".encode()):
            self._reply(401, {"error": "bad or missing session token"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY_BYTES:
            self._reply(413, {"error": "request too large"})
            return
        try:
            raw = self.rfile.read(length) if length else b""
            body = json.loads(raw) if raw else {}
            if not isinstance(body, dict):
                raise BridgeRequestError(400, "the body must be a JSON object")
            self._reply(200, bridge.handle(method, self.path.split("?", 1)[0], body))
        except json.JSONDecodeError as exc:
            self._reply(400, {"error": f"bad JSON: {exc}"})
        except BridgeRequestError as exc:
            payload = {"error": str(exc)}
            if isinstance(exc.__cause__, WorkerCallError):
                payload.update(error_kind=exc.__cause__.error_kind, applied_steps=0)
            self._reply(exc.status, payload)
        except WorldCrashed:
            self._reply(
                500,
                {
                    "error": "the simulator failed",
                    "error_kind": getattr(bridge.crash, "error_kind", "infra_error"),
                    "applied_steps": getattr(bridge.crash, "applied_steps", 0),
                },
            )
        except Exception:  # noqa: BLE001 - never disclose host exceptions
            self._reply(500, {"error": "session request failed"})

    def do_GET(self) -> None:  # noqa: N802 - http.server's name
        self._serve("GET")

    def do_POST(self) -> None:  # noqa: N802 - http.server's name
        self._serve("POST")

    def log_message(self, *args: Any) -> None:
        pass


__all__ = [
    "BridgeRequestError",
    "BridgeStats",
    "WarmWorldBridge",
    "WorldCrashed",
    "install_client",
]
