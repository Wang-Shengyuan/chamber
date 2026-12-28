"""A tiny binary pipe protocol between the rollout pool and simulator worker processes.

A worker is any executable (in any Python, e.g. an engine's own 3.11 conda env) that runs
`serve_worker(handler)`; this module is stdlib-only (numpy is used when present) so it
imports inside engine venvs without the rest of Chamber.

Frame = 4-byte big-endian header length + UTF-8 JSON header + the raw blobs it lists
(`"_blobs": [len, ...]`). Arrays (anything with `dtype`, `shape` and `tobytes()`) travel
as blobs, never as JSON lists, so camera frames cost one memcpy.

Requests are `{"op": "reset" | "step" | "step_chunk" | "verify" | "reset_batch" |
"step_batch" | "verify_batch" | "close", ...}`; replies are `{"ok": true, ...}` or
`{"ok": false, "error": "...", "error_kind": ..., "applied_steps": ...}`.
The worker's first frame is `{"op": "hello",
"capabilities": {...}, "boot_sec": ...}`. The worker's stdout is reserved for frames:
`serve_worker` redirects anything else printed to stdout to stderr.
"""

import asyncio
import contextlib
import json
import math
import os
import re
import shutil
import signal
import struct
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from typing import IO, Any

from chamber.rollout.protocol import (
    ErrorKind,
    RolloutError,
    StepResult,
    VerifyResult,
    WorkerCapabilities,
)
from chamber.sdk.subprocess_env import subprocess_env

_LEN = struct.Struct(">I")
MAX_HEADER = 64 * 1024 * 1024
MAX_PAYLOAD = 1024**3  # Aggregate binary bytes, including all cameras and lanes.

# Scoped to one execute() call, including plugins issuing multiple worker RPCs.
step_timings: ContextVar[dict[str, float] | None] = ContextVar("step_timings", default=None)


class WorkerCrashedError(RolloutError):
    """The worker process is gone or out of sync: EOF, a dead process, a failed start, a
    broken frame, or a call cut short (timeout, cancellation) after its request was sent."""

    error_kind: ErrorKind = "infra_error"
    applied_steps = 0
    boot_cause: str | None = None


def _valid_progress(steps: Any, lanes: Any) -> bool:
    return (
        type(steps) is int
        and steps >= 0
        and (
            lanes is None
            or (isinstance(lanes, list) and all(type(n) is int and n >= 0 for n in lanes))
        )
    )


class WorkerCallError(RolloutError):
    """Structured worker failure. Only pre-step validation failures are retryable."""

    def __init__(
        self,
        message: str,
        *,
        error_kind: ErrorKind = "env_unstable",
        remote_type: str | None = None,
        applied_steps: int = 0,
        applied_steps_by_env: list[int] | None = None,
    ) -> None:
        super().__init__(message)
        self.error_kind = error_kind
        self.remote_type = remote_type
        self.applied_steps = applied_steps
        self.applied_steps_by_env = applied_steps_by_env

    @property
    def retryable(self) -> bool:
        lanes = self.applied_steps_by_env
        return (
            self.error_kind == "invalid_action"
            and _valid_progress(self.applied_steps, lanes)
            and self.applied_steps == 0
            and not any(lanes or ())
        )


class InvalidActionError(WorkerCallError, ValueError):
    """An invalid input detected before entering the environment."""

    def __init__(self, message: str, **kwargs: Any) -> None:
        super().__init__(message, error_kind="invalid_action", **kwargs)


def breaks_world(exc: BaseException) -> bool:
    """Only a confirmed pre-physics rejection leaves a failed worker safe to reuse."""
    return not (isinstance(exc, WorkerCallError) and exc.retryable)


# --------------------------------------------------------------------------- codec


def _is_array(value: Any) -> bool:
    return hasattr(value, "dtype") and hasattr(value, "shape") and hasattr(value, "tobytes")


def encode(value: Any, blobs: list[bytes]) -> Any:
    """JSON-able structure with arrays replaced by `{"__nd__": i, dtype, shape}` refs."""
    if _is_array(value) and getattr(value, "ndim", 1) > 0:
        blobs.append(value.tobytes())
        return {"__nd__": len(blobs) - 1, "dtype": str(value.dtype), "shape": list(value.shape)}
    if _is_array(value):  # numpy scalar
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): encode(v, blobs) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [encode(v, blobs) for v in value]
    if isinstance(value, bytes):
        blobs.append(value)
        return {"__bytes__": len(blobs) - 1}
    return value


def decode(value: Any, blobs: Sequence[bytes]) -> Any:
    if isinstance(value, dict):
        if "__nd__" in value:
            raw = blobs[value["__nd__"]]
            try:
                import numpy as np
            except ImportError:  # pragma: no cover - every engine env has numpy
                return {"dtype": value["dtype"], "shape": value["shape"], "data": raw}
            return np.frombuffer(raw, dtype=value["dtype"]).reshape(value["shape"]).copy()
        if "__bytes__" in value:
            return bytes(blobs[value["__bytes__"]])
        return {k: decode(v, blobs) for k, v in value.items()}
    if isinstance(value, list):
        return [decode(v, blobs) for v in value]
    return value


def _validate_lengths(lengths: Any) -> None:
    if not isinstance(lengths, list) or any(type(n) is not int or n < 0 for n in lengths):
        raise ValueError("frame _blobs must be a list of non-negative integer lengths")
    if sum(lengths) > MAX_PAYLOAD:
        raise ValueError(f"frame payload exceeds {MAX_PAYLOAD} bytes")


def pack_frame(message: Mapping[str, Any]) -> bytes:
    blobs: list[bytes] = []
    body = encode(message, blobs)
    lengths = [len(b) for b in blobs]
    _validate_lengths(lengths)
    header = json.dumps({**body, "_blobs": lengths}).encode()
    if len(header) > MAX_HEADER:
        raise ValueError(f"frame header of {len(header)} bytes exceeds {MAX_HEADER}")
    return b"".join([_LEN.pack(len(header)), header, *blobs])


def _parse_header(header_bytes: bytes) -> tuple[dict[str, Any], list[int]]:
    header = json.loads(header_bytes)
    if not isinstance(header, dict):
        raise ValueError("frame header must be an object")
    lengths = header.pop("_blobs", [])
    _validate_lengths(lengths)
    return header, lengths


def read_frame_sync(stream: IO[bytes]) -> dict[str, Any] | None:
    def read(n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = stream.read(n - len(buf))
            if not chunk:
                raise EOFError("pipe closed mid-frame")
            buf += chunk
        return bytes(buf)

    raw = stream.read(_LEN.size)
    if not raw:
        return None
    if len(raw) < _LEN.size:
        raw += read(_LEN.size - len(raw))
    (n,) = _LEN.unpack(raw)
    if n > MAX_HEADER:
        raise ValueError(f"frame header of {n} bytes exceeds {MAX_HEADER}")
    header, lengths = _parse_header(read(n))
    return decode(header, [read(k) for k in lengths])


async def read_frame(reader: asyncio.StreamReader) -> dict[str, Any] | None:
    try:
        raw = await reader.readexactly(_LEN.size)
    except asyncio.IncompleteReadError:
        return None
    (n,) = _LEN.unpack(raw)
    if n > MAX_HEADER:
        raise ValueError(f"frame header of {n} bytes exceeds {MAX_HEADER}")
    header, lengths = _parse_header(await reader.readexactly(n))
    blobs = [await reader.readexactly(k) for k in lengths]
    return decode(header, blobs)


# --------------------------------------------------------------------------- worker side


def _step_result(reply: Mapping[str, Any]) -> StepResult:
    return StepResult(
        observation=reply.get("observation", {}),
        reward=float(reply.get("reward", 0.0)),
        done=bool(reply.get("done", False)),
        steps=int(reply.get("steps", reply.get("applied_steps", 1))),
        terminated=bool(reply.get("terminated", False)),
        truncated=bool(reply.get("truncated", False)),
        end_reason=reply.get("end_reason"),
        applied_steps=int(reply.get("applied_steps", reply.get("steps", 1))),
        info=dict(reply.get("info", {})),
    )


def _jsonable_step(result: Any) -> dict[str, Any]:
    # Normalize legacy dictionaries too, preserving any handler-specific keys.
    if isinstance(result, StepResult):
        return vars(result).copy()
    return {**result, **vars(_step_result(result))}


def _jsonable_verify(result: Any) -> dict[str, Any]:
    if isinstance(result, VerifyResult):
        return vars(result).copy()
    return dict(result)


_HELLO_MAGIC = b"\x00CHMBR01"


def serve_worker(
    handler: Any, *, capabilities: Mapping[str, Any], boot_started: float, fast_exit: bool = False
) -> int:
    """Run the worker loop on the calling (main) thread until `close` or EOF.

    `handler` implements `reset(seed, options)`, `step(action)`, `step_chunk(actions)`,
    `verify()`, `close()` and, when `capabilities["vectorized"]`, `reset_batch`,
    `step_batch`, `verify_batch`. Step results may be `StepResult`s or plain dicts.
    `handler` may also be a zero-argument factory (a class, or a callable without `reset`):
    it is called after stdout is redirected, so a chatty engine boot is safe.
    With `fast_exit=True`, exit the process after a successful `close()` and stream
    flushes, bypassing atexit hooks and native destructors.
    """
    out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)  # Stray prints from engine libraries must never corrupt the frame pipe.
    sys.stdout = sys.stderr
    inp = os.fdopen(os.dup(0), "rb", buffering=0)
    if isinstance(handler, type) or (callable(handler) and not hasattr(handler, "reset")):
        handler = handler()

    def send(message: Mapping[str, Any]) -> None:
        out.write(pack_frame(message))

    out.write(_HELLO_MAGIC)
    send(
        {
            "op": "hello",
            "capabilities": dict(capabilities),
            "boot_sec": time.monotonic() - boot_started,
            "pid": os.getpid(),
        }
    )
    while True:
        msg = read_frame_sync(inp)
        if msg is None:
            break
        op = msg.get("op")
        reply = {}
        try:
            if op == "close":
                send({"ok": True})
                break
            target = handler.for_lane(msg["lane"]) if "lane" in msg else handler
            if op == "reset":
                reply = {"observation": target.reset(msg.get("seed", 0), msg.get("options") or {})}
            elif msg.get("profile_step") and op in ("step", "step_chunk"):
                spans = {}
                started = time.monotonic()
                actions = [msg["action"]] if op == "step" else msg["actions"]
                if hasattr(target, "profile_step"):
                    result = target.profile_step(actions, spans)
                else:
                    result = (
                        target.step(msg["action"]) if op == "step" else target.step_chunk(actions)
                    )
                reply = _jsonable_step(result)
                spans["worker_ms"] = (time.monotonic() - started) * 1000
                reply["_step_timings"] = spans
            elif op == "step":
                reply = _jsonable_step(target.step(msg["action"]))
            elif op == "step_chunk":
                reply = _jsonable_step(target.step_chunk(msg["actions"]))
            elif op == "verify":
                reply = _jsonable_verify(target.verify())
            elif op == "reset_batch":
                reply = {
                    "observations": handler.reset_batch(msg["seeds"], msg.get("options") or {})
                }
            elif op == "step_batch":
                reply = {"results": [_jsonable_step(r) for r in handler.step_batch(msg["actions"])]}
            elif op == "verify_batch":
                reply = {"results": [_jsonable_verify(r) for r in handler.verify_batch()]}
            else:
                raise ValueError(f"unknown op {op!r}")
            send({"ok": True, **reply})
        except Exception as exc:  # noqa: BLE001 - reported to the pool, which decides
            per_env = getattr(exc, "applied_steps_by_env", None)
            if per_env is None and op == "step_batch":
                if "results" in reply:
                    per_env = [r["applied_steps"] for r in reply["results"]]
                elif isinstance(exc, InvalidActionError) and exc.retryable:
                    # The typed preflight rejection covers the entire submitted batch.
                    per_env = [0] * len(msg["actions"])
            send(
                {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "error_type": type(exc).__name__,
                    "error_kind": getattr(exc, "error_kind", "env_unstable"),
                    "applied_steps": getattr(exc, "applied_steps", reply.get("applied_steps", 0)),
                    **({"applied_steps_by_env": per_env} if per_env is not None else {}),
                }
            )
    try:
        handler.close()
    finally:
        out.flush()
    if fast_exit:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    return 0


# --------------------------------------------------------------------------- pool side


def _resolve_timeout(
    timeout_s: float | None, fallback_s: float, *, name: str, env_var: str
) -> float:
    source = name
    value: float | str = fallback_s
    if timeout_s is not None:
        value = timeout_s
    elif env_var in os.environ:
        source = env_var
        value = os.environ[source]
    error = f"{source} must be finite and > 0, got {value!r}"
    try:
        seconds = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(error) from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(error)
    return seconds


def resolve_reset_timeout(reset_timeout_s: float | None, fallback_s: float) -> float:
    """Explicit reset budget, then the host environment, then the task or call default."""
    return _resolve_timeout(
        reset_timeout_s,
        fallback_s,
        name="reset_timeout_s",
        env_var="CHAMBER_RESET_TIMEOUT_S",
    )


def resolve_verify_timeout(verify_timeout_s: float | None, fallback_s: float) -> float:
    """Explicit verify budget, then the host environment, then the task or call default."""
    return _resolve_timeout(
        verify_timeout_s,
        fallback_s,
        name="verify_timeout_s",
        env_var="CHAMBER_VERIFY_TIMEOUT_S",
    )


class _ScalarWireOps:
    """Shared request/response conversion for a whole worker or one lane."""

    worker_id: str
    capabilities: WorkerCapabilities
    reset_timeout_s: float
    verify_timeout_s: float | None = None

    async def call(
        self, message: Mapping[str, Any], timeout_s: float | None = None
    ) -> dict[str, Any]:
        raise NotImplementedError

    _step = staticmethod(_step_result)

    @staticmethod
    def _verify(reply: Mapping[str, Any]) -> VerifyResult:
        return VerifyResult(
            float(reply["reward"]),
            bool(reply["success"]),
            dict(reply.get("breakdown", {})),
            dict(reply.get("native_scores") or {}),
        )

    async def reset(self, seed: int, options: Mapping[str, Any] | None = None) -> dict[str, Any]:
        reply = await self.call(
            {"op": "reset", "seed": seed, "options": dict(options or {})},
            timeout_s=self.reset_timeout_s,
        )
        obs = reply["observation"]
        if "action_spec" in obs:
            keys = (
                "action_spec",
                "observation_spec",
                "robot_spec",
                "action_dim",
                "action_low",
                "action_high",
            )
            updated = {k: obs[k] for k in keys if k in obs}
            self.capabilities = replace(
                self.capabilities, extra={**self.capabilities.extra, **updated}
            )
        return obs

    async def step(self, action: Any) -> StepResult:
        return self._step(await self.call({"op": "step", "action": action}))

    async def step_chunk(self, actions: Sequence[Any]) -> StepResult:
        return self._step(await self.call({"op": "step_chunk", "actions": list(actions)}))

    async def verify(self) -> VerifyResult:
        return self._verify(await self.call({"op": "verify"}, timeout_s=self.verify_timeout_s))


_EXCEPTION = re.compile(r"^[\w.]*(?:Error|Exception|Exit|Interrupt):")
_DIAGNOSTIC = re.compile(
    r"error|fatal|failed|missing|cannot|can't|could not|not found|not set|no such|no module|"
    r"denied|bwrap:|undefined symbol|segmentation fault",
    re.I,
)
_PRIVATE_DIAGNOSTIC = re.compile(
    r"=|://|[{}]|\bauth\b|authorization|bearer|cookie|password|passwd|credential|secret|token|"
    r"(?:api|access|private)[_ -]?key|\b(?:sk-|gh[pousr]_|github_pat_|AKIA)[\w-]+",
    re.IGNORECASE,
)


def _boot_diagnostic(log: IO[bytes], start: int, env: Mapping[str, str]) -> str | None:
    """Inspect only this launch's tail. Prefer the exception over shutdown chatter."""
    try:
        # Keep the child's stderr write-only. Don't follow a replacement file
        # or block on a pipe if the pathname changed during the launch.
        original = os.fstat(log.fileno())
        fd = os.open(log.name, os.O_RDONLY | os.O_NONBLOCK)
        try:
            if not os.path.samestat(original, os.fstat(fd)):
                return None
            offset = max(start, original.st_size - 8192)
            data = os.pread(fd, 8192, offset)
        finally:
            os.close(fd)
    except OSError:
        return None
    if offset > start:
        data = data.partition(b"\n")[2]  # A partial line can lack its credential label.
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", data.decode(errors="replace"))
    fallback = None
    for line in reversed(text.splitlines()):
        line = " ".join(line.split())
        if not line or not line.isprintable():
            continue
        exception = _EXCEPTION.match(line)
        if _PRIVATE_DIAGNOSTIC.search(line):
            if exception:
                return exception[0] + " [redacted]"
            continue
        if not exception and (fallback or not _DIAGNOSTIC.search(line)):
            continue
        # A launcher may echo a host credential supplied through its own arguments.
        if any(
            value and value in line and _PRIVATE_DIAGNOSTIC.search(name)
            for name, value in os.environ.items()
        ):
            return exception[0] + " [redacted]" if exception else None
        for value in env.values():
            if len(value) >= 4:
                line = line.replace(value, "<env>")
        if exception:
            return line[:300]
        fallback = line[:300]
    return fallback


class SubprocessWorldWorker(_ScalarWireOps):
    """A `WorldWorker` / `BatchedWorldWorker` backed by a `serve_worker` child process.

    The child runs in its own session (process group), so `close()` can reap whatever the
    engine forked and nothing outlives the pool. Both reset operations use
    `reset_timeout_s`, else `$CHAMBER_RESET_TIMEOUT_S`, else `call_timeout_s`.
    """

    def __init__(
        self,
        worker_id: str,
        command: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | os.PathLike[str] | None = None,
        log_path: str | os.PathLike[str] | None = None,
        startup_timeout_s: float = 300.0,
        call_timeout_s: float = 120.0,
        reset_timeout_s: float | None = None,
        verify_timeout_s: float | None = None,
        close_timeout_s: float = 30.0,
        private_shm: bool = False,
    ) -> None:
        self.worker_id = worker_id
        self.command = list(command)
        self.env = subprocess_env(env) if env is not None else None
        self.private_shm = private_shm
        self.cwd = cwd
        self.log_path = Path(log_path) if log_path else None
        self.startup_timeout_s = startup_timeout_s
        self.call_timeout_s = call_timeout_s
        self.reset_timeout_s = resolve_reset_timeout(reset_timeout_s, call_timeout_s)
        self.verify_timeout_s = resolve_verify_timeout(verify_timeout_s, call_timeout_s)
        self.close_timeout_s = close_timeout_s
        self.capabilities = WorkerCapabilities()
        self.boot_sec = 0.0
        self.child_boot_sec = 0.0
        self.pid: int | None = None
        self.reset_generation = 0
        self.reset_completed = False
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._log: IO[bytes] | None = None
        self._scratch: Path | None = None
        self._closing = asyncio.Lock()

    async def start(self) -> None:
        t0 = time.monotonic()
        log_start = 0
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = open(self.log_path, "ab")  # noqa: SIM115 - closed in close()
            log_start = os.fstat(self._log.fileno()).st_size
        # Direct callers can pass an inherited environment, or mutate it before start.
        # The Linux supervisor must never receive host credentials, even briefly.
        env = subprocess_env(self.env)
        root = env.get("CHAMBER_SCRATCH_DIR") or env.get("TMPDIR")
        try:
            if root:
                Path(root).mkdir(parents=True, exist_ok=True)
            scratch = Path(tempfile.mkdtemp(prefix="chamber-", dir=root)).resolve()
            self._scratch = scratch
            env.update(
                CHAMBER_WORKER_SCRATCH=str(scratch),
                TMPDIR=str(scratch),
                TMP=str(scratch),
                TEMP=str(scratch),
            )
            env.setdefault("XDG_CACHE_HOME", str(scratch / "cache"))
            env.setdefault(
                "CHAMBER_GPU_INDEX", env.get("CUDA_VISIBLE_DEVICES", "").split(",")[0] or "0"
            )
            command = self.command
            if self.private_shm:
                from chamber.rollout.launch import bind_bwrap_env

                command = bind_bwrap_env(command, env)
            if sys.platform == "linux":
                supervisor = Path(__file__).with_name("_supervisor.py")
                command = [sys.executable, "-I", "-S", str(supervisor), str(os.getpid()), *command]
            self._proc = await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=self._log if self._log is not None else asyncio.subprocess.DEVNULL,
                env=env,
                cwd=self.cwd,
                start_new_session=True,
                limit=MAX_HEADER,
            )
        except BaseException:
            await self.kill()
            raise
        self.pid = self._proc.pid
        assert self._proc.stdout is not None
        try:

            async def _read_hello() -> dict[str, Any] | None:
                assert self._proc is not None and self._proc.stdout is not None
                try:
                    preamble = await self._proc.stdout.readuntil(_HELLO_MAGIC)
                except asyncio.IncompleteReadError as exc:
                    if self._log is not None and exc.partial:
                        self._log.write(exc.partial)
                        self._log.flush()
                    return None
                chatter = preamble[: -len(_HELLO_MAGIC)]
                if self._log is not None and chatter:
                    self._log.write(chatter)
                    self._log.flush()
                return await read_frame(self._proc.stdout)

            hello = await asyncio.wait_for(_read_hello(), self.startup_timeout_s)
        except (TimeoutError, OSError) as exc:
            await self.kill()
            raise WorkerCrashedError(f"{self.worker_id}: handshake failed: {exc}") from exc
        except BaseException:
            await self.kill()
            raise
        if not hello or hello.get("op") != "hello":
            cause = _boot_diagnostic(self._log, log_start, env) if self._log is not None else None
            await self.kill()
            # Inline scripts and other command arguments can contain credentials.
            command = self.command[:3] if self.command[1:2] == ["-m"] else self.command[:1]
            detail = f": {cause}" if cause else ""
            error = WorkerCrashedError(
                f"{self.worker_id}: no hello from {command}{detail} (see {self.log_path})"
            )
            if cause and not cause.endswith((": [redacted]", ": <env>")):
                error.boot_cause = cause
            raise error
        try:
            self.capabilities = WorkerCapabilities.from_dict(hello.get("capabilities", {}))
            self.child_boot_sec = float(hello.get("boot_sec", 0.0))
        except Exception:
            await self.kill()
            raise
        self.boot_sec = time.monotonic() - t0

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def call(
        self, message: Mapping[str, Any], timeout_s: float | None = None
    ) -> dict[str, Any]:
        if not self.alive:
            await self.kill()
            raise WorkerCrashedError(f"{self.worker_id} is not running")
        assert (
            self._proc is not None
            and self._proc.stdin is not None
            and self._proc.stdout is not None
        )
        async with self._lock:
            spans = step_timings.get()
            if spans is not None and message.get("op") in ("step", "step_chunk"):
                message = {**message, "profile_step": True}
                started = time.monotonic()
            else:
                spans = None
            if message.get("op") in ("reset", "reset_batch"):
                self.reset_generation += 1
                self.reset_completed = False
            written = False
            try:
                self._proc.stdin.write(pack_frame(message))
                written = True
                await self._proc.stdin.drain()
                reply = await asyncio.wait_for(
                    read_frame(self._proc.stdout), timeout_s or self.call_timeout_s
                )
            except BaseException as exc:
                # A request is in the pipe and its reply was not consumed (timeout,
                # cancellation, broken frame): the next caller would read a stale reply.
                # The worker is poisoned; kill it so it can only be replaced.
                if written or isinstance(exc, OSError):
                    await asyncio.shield(self.kill())
                if (
                    (written or isinstance(exc, OSError))
                    and isinstance(exc, Exception)
                    and not isinstance(exc, RolloutError)
                ):
                    raise WorkerCrashedError(
                        f"{self.worker_id}: {message.get('op')} failed mid-call "
                        f"({type(exc).__name__}: {exc}); worker killed"
                    ) from exc
                raise
        if reply is None:
            rc = self._proc.returncode
            await self.kill()
            raise WorkerCrashedError(f"{self.worker_id} exited (rc={rc}); see {self.log_path}")
        if not isinstance(reply, dict) or type(reply.get("ok")) is not bool:
            await self.kill()
            raise WorkerCrashedError(f"{self.worker_id}: invalid worker response status")
        if spans is not None:
            elapsed = (time.monotonic() - started) * 1000
            # Never subtract timestamps from different processes. Old workers
            # can report round-trip only, not the transport residual.
            spans["worker_roundtrip_ms"] = spans.get("worker_roundtrip_ms", 0) + elapsed
            if child := reply.pop("_step_timings", None):
                child["worker_ipc_ms"] = max(0.0, elapsed - child["worker_ms"])
                for key, value in child.items():
                    spans[key] = spans.get(key, 0) + value
        if not reply.pop("ok"):
            steps = reply.get("applied_steps")
            lanes = reply.get("applied_steps_by_env")
            kind = reply.get("error_kind", "env_unstable")
            rejected_batch = message.get("op") == "step_batch" and kind == "invalid_action"
            if not _valid_progress(steps, lanes) or (
                rejected_batch and (lanes is None or len(lanes) != len(message["actions"]))
            ):
                await self.kill()
                raise WorkerCrashedError(f"{self.worker_id}: invalid worker step counts")
            action = message.get("op") in ("step", "step_chunk", "step_batch")
            if kind == "invalid_action" and not action:
                kind = "env_unstable"
            raise WorkerCallError(
                f"{self.worker_id}: {reply.get('error')}",
                error_kind=kind,
                remote_type=reply.get("error_type"),
                applied_steps=steps,
                applied_steps_by_env=lanes,
            )
        if message.get("op") in ("reset", "reset_batch"):
            self.reset_completed = True
        return reply

    async def reset_batch(
        self, seeds: Sequence[int], options: Mapping[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        return (
            await self.call(
                {"op": "reset_batch", "seeds": list(seeds), "options": dict(options or {})},
                timeout_s=self.reset_timeout_s,
            )
        )["observations"]

    async def step_batch(self, actions: Sequence[Sequence[Any]]) -> list[StepResult]:
        return [
            self._step(r)
            for r in (await self.call({"op": "step_batch", "actions": list(actions)}))["results"]
        ]

    async def verify_batch(self) -> list[VerifyResult]:
        return [self._verify(r) for r in (await self.call({"op": "verify_batch"}))["results"]]

    def abort(self) -> bool:
        if self.alive:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(self.pid, signal.SIGKILL)
                return True
        return False

    async def kill(self) -> None:
        async with self._closing:
            await self._teardown()

    async def _teardown(self) -> None:
        proc = self._proc
        if proc is not None:
            # Group membership, not the leader's exit code, determines liveness.
            with contextlib.suppress(ProcessLookupError):
                deadline = time.monotonic() + 1.5
                sig: int = signal.SIGTERM
                while time.monotonic() < deadline:
                    # macOS can report EPERM while the last group member is exiting.
                    # Retry until ESRCH or the deadline. A denied SIGKILL still fails.
                    with contextlib.suppress(PermissionError):
                        os.killpg(proc.pid, sig)
                        sig = 0
                    await asyncio.sleep(0.025)
                os.killpg(proc.pid, signal.SIGKILL)
            # Close our pipe ends so the transport is released on this loop, not at GC.
            if proc.stdin is not None:
                proc.stdin.close()
            if proc.stdout is not None:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(proc.stdout.read(), 2.0)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(proc.wait(), 2.0)
            # Inherited pipes can delay wait() after exit. A missing return code,
            # however, means the pool must retain this process and its leases.
            if proc.returncode is None:
                raise WorkerCrashedError(f"{self.worker_id}: process exit unconfirmed")
            transport = getattr(proc, "_transport", None)  # Release now, not at GC.
            if transport is not None:
                transport.close()
        if self._log is not None:
            self._log.close()
            self._log = None
        self._proc = None
        if self._scratch is not None:
            await asyncio.to_thread(shutil.rmtree, self._scratch, ignore_errors=True)
            self._scratch = None

    async def close(self) -> None:
        try:
            if self.alive:
                await asyncio.wait_for(self.call({"op": "close"}), self.close_timeout_s)
                assert self._proc is not None
                # Process.wait() may wait for inherited pipes even after the
                # leader exited. Do not spend the grace period on a helper.
                async with asyncio.timeout(self.close_timeout_s):
                    while self.alive:
                        await asyncio.sleep(0.025)
        except (RolloutError, TimeoutError, OSError):
            pass
        finally:
            # Release pipes, logs and any surviving helpers even after an immediate exit.
            await self.kill()


class LaneWorker(_ScalarWireOps):
    """A scalar view. The process owner serializes all frames and owns teardown."""

    def __init__(self, parent: SubprocessWorldWorker, lane: int):
        self.parent = parent
        self.lane = lane
        self.worker_id = f"{parent.worker_id}/lane-{lane}"
        self.boot_sec = parent.boot_sec
        self.capabilities = replace(parent.capabilities, num_envs=1, independent_lanes=False)
        self.reset_timeout_s = parent.reset_timeout_s
        self.verify_timeout_s = parent.verify_timeout_s
        self.pid = parent.pid

    async def call(self, message, timeout_s=None):
        return await self.parent.call({**message, "lane": self.lane}, timeout_s)

    async def start(self):
        pass

    async def close(self):
        pass


__all__ = [
    "SubprocessWorldWorker",
    "WorkerCallError",
    "WorkerCrashedError",
    "breaks_world",
    "decode",
    "encode",
    "pack_frame",
    "read_frame",
    "read_frame_sync",
    "serve_worker",
]
