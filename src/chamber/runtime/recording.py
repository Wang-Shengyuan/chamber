"""Opt-in full-step trajectory recording (`$CHAMBER_RECORD_STEPS=1` / `capture.record_steps`).

The world server (`chamber.runtime.server`) records every tool call it receives, whether
it was executed, rejected by the track allowlist (HTTP 403) or failed, into
`<CHAMBER_ARTIFACTS_DIR>/trajectory/`:

* `steps.jsonl`: one JSON line per tool call (appended and flushed on every call).
* `frames/step_<NNNN>_<camera>.png`: the camera frames after call `NNNN`
  (`step_0000_*` is the observation before the first call).
* `episode_meta.json`: task / world / track metadata and the outcome so far. It is
  rewritten atomically on every call, so a killed world still leaves a valid
  `outcome = "failure"` episode; `finish()` (or server shutdown) finalizes it.
* `trajectory.sig` (only when the world holds the per-trial record secret):
  `hmac-sha256` over the digests of `steps.jsonl` and `episode_meta.json`, so a pack
  can tell a world-written trajectory from one the agent edited.

The signed `episode_record.json` stays the grading source of truth; the trajectory is
training data ("environment as data"), and failure episodes are kept as such.
"""

import base64
import contextlib
import hashlib
import json
import os
import re
import tempfile
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from chamber.sdk.world import (
    RECORD_STEPS_ENV,
    TRAJECTORY_DIR_NAME,
    Action,
    EpisodeRecord,
    Observation,
    WorldSpec,
)
from chamber.spec.digest import file_sha256

STEPS_NAME = "steps.jsonl"
META_NAME = "episode_meta.json"
FRAMES_DIR_NAME = "frames"
TRAJECTORY_SIG_NAME = "trajectory.sig"
RECORDING_VERSION = "chamber.trajectory/1"
SUCCESS_THRESHOLD = 1.0

Outcome = Literal["success", "failure", "error"]

_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def recording_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """`$CHAMBER_RECORD_STEPS` is set to a truthy value."""
    raw = (os.environ if environ is None else environ).get(RECORD_STEPS_ENV, "")
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _numeric_vector(value: Any) -> list[float] | None:
    if not isinstance(value, list | tuple) or not value:
        return None
    if all(isinstance(v, int | float) and not isinstance(v, bool) for v in value):
        return [float(v) for v in value]
    return None


def action_vector(action: Action) -> list[float] | list[list[float]] | None:
    """The continuous action of a call: `step` -> one vector, `step_chunk` -> vectors."""
    single = _numeric_vector(action.args.get("action"))
    if single is not None:
        return single
    chunk = action.args.get("actions")
    if isinstance(chunk, list) and chunk:
        vectors = [_numeric_vector(v) for v in chunk]
        if all(v is not None for v in vectors):
            return vectors  # type: ignore[return-value]
    return None


def flatten_proprio(proprio: Mapping[str, Any]) -> tuple[list[float], list[str]]:
    """Numeric proprio values in key order (lists expanded) and their names."""
    values: list[float] = []
    names: list[str] = []
    for key, value in proprio.items():
        if isinstance(value, int | float):  # bool included (as 0.0 / 1.0).
            values.append(float(value))
            names.append(key)
        elif isinstance(value, list | tuple):
            flat = _flatten(value)
            if flat is not None:
                values += flat
                names += [f"{key}.{i}" for i in range(len(flat))]
    return values, names


def _flatten(value: Any) -> list[float] | None:
    out: list[float] = []
    for v in value:
        if isinstance(v, list | tuple):
            sub = _flatten(v)
            if sub is None:
                return None
            out += sub
        elif isinstance(v, int | float):
            out.append(float(v))
        else:
            return None
    return out


def _reward_delta(info: Mapping[str, Any]) -> float | None:
    for key in ("reward", "reward_delta"):
        value = info.get(key)
        if isinstance(value, int | float) and not isinstance(value, bool):
            return float(value)
    return None


def outcome_of(metrics: Mapping[str, Any] | None, threshold: float = SUCCESS_THRESHOLD) -> Outcome:
    """`success` when `metrics["success"] >= threshold`, else `failure`."""
    value = (metrics or {}).get("success", 0.0)
    try:
        return "success" if float(value) >= threshold else "failure"
    except (TypeError, ValueError):
        return "failure"


def _atomic_write(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _real_dir(path: Path) -> None:
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        path.unlink()
    path.mkdir(parents=True, exist_ok=True)


def _error_entry(error: BaseException | str | None) -> dict[str, str] | None:
    if error is None:
        return None
    if isinstance(error, BaseException):
        return {"type": type(error).__name__, "message": str(error)}
    return {"type": "error", "message": error}


def _env_json(name: str) -> Any:
    raw = os.environ.get(name)
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


class StepRecorder:
    """Appends one `steps.jsonl` line per tool call and keeps `episode_meta.json` current."""

    def __init__(
        self,
        artifacts_dir: str | os.PathLike[str],
        *,
        world_spec: WorldSpec,
        track: str,
        seed: int | None,
        metadata: Mapping[str, Any] | None = None,
        secret: str | None = None,
    ) -> None:
        self.root = Path(artifacts_dir) / TRAJECTORY_DIR_NAME
        self.frames_dir = self.root / FRAMES_DIR_NAME
        # The agent can write the artifacts dir: never follow a planted symlink.
        _real_dir(self.root)
        _real_dir(self.frames_dir)
        self._lock = threading.Lock()
        self._secret = secret
        self._steps_hash = hashlib.sha256()
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
        self._steps = os.fdopen(os.open(self.root / STEPS_NAME, flags, 0o644), "wb")
        self.n_calls = 0
        self.n_executed = 0
        self.n_blocked = 0
        self.closed = False
        self._error: str | None = None
        self._initial: dict[str, Any] | None = None
        world_config = _env_json("CHAMBER_WORLD_CONFIG") or {}
        self.meta: dict[str, Any] = {
            "recording_version": RECORDING_VERSION,
            "task_id": os.environ.get("CHAMBER_TASK_ID") or world_spec.world_id,
            "world_id": world_spec.world_id,
            "engine": os.environ.get("CHAMBER_ENGINE"),
            "seed": seed,
            "track": track,
            "instruction": world_spec.task_text,
            "embodiment": os.environ.get("CHAMBER_EMBODIMENT"),
            "action_space": os.environ.get("CHAMBER_ACTION_SPACE"),
            "proprio_layout": os.environ.get("CHAMBER_PROPRIO_LAYOUT"),
            "clock": world_spec.clock,
            "max_steps": world_spec.max_steps,
            "blind": world_spec.blind,
            "cameras": [c.model_dump(mode="json") for c in world_spec.cameras],
            "tools": [t.name for t in world_spec.tools],
            "action_schema": world_spec.action_schema,
            "world_config": world_config,
            "started_at": time.time(),
            "finished_at": None,
            "n_steps": 0,
            "n_calls": 0,
            "n_blocked": 0,
            "world_step": 0,
            "sim_time_s": 0.0,
            "finished": False,
            "finalized": False,
            "success": False,
            "rewards": {},
            "outcome": "failure",  # Until finish() says otherwise: a kept failure sample.
            "error": None,
            "initial_observation": None,
            "files": {"steps": STEPS_NAME, "frames_dir": FRAMES_DIR_NAME},
        }
        if metadata:
            self.meta |= dict(metadata)
        self._write_meta()

    # ------------------------------------------------------------------ frames

    def _save_frames(self, index: int, obs: Observation | None) -> list[str]:
        if obs is None:
            return []
        paths = []
        for camera, b64 in sorted(obs.images_png_b64.items()):
            rel = f"{FRAMES_DIR_NAME}/step_{index:04d}_{_SAFE.sub('_', camera)}.png"
            try:
                data = base64.b64decode(b64, validate=True)
            except ValueError:
                continue
            _atomic_write(self.root / rel, data)
            paths.append(rel)
        return paths

    @staticmethod
    def _obs_fields(obs: Observation | None) -> dict[str, Any]:
        if obs is None:
            return {"proprio": None, "obs_summary": None}
        return {
            "proprio": obs.proprio,
            "obs_summary": {
                "step": obs.step,
                "sim_time_s": obs.sim_time_s,
                "done": obs.done,
                "info": obs.info,
                "cameras": sorted(obs.images_png_b64),
            },
        }

    # ------------------------------------------------------------------ recording

    @property
    def needs_initial(self) -> bool:
        return self._initial is None and not self.closed

    def record_initial(self, obs: Observation) -> None:
        """The observation before the first call (`frames/step_0000_*`)."""
        with self._lock:
            if self.closed or self._initial is not None:
                return
            self._initial = {
                "world_step": obs.step,
                "sim_time_s": obs.sim_time_s,
                "frame_paths": self._save_frames(0, obs),
                **self._obs_fields(obs),
            }
            self.meta["initial_observation"] = self._initial
            self._write_meta()

    def record(
        self,
        action: Action,
        obs: Observation | None,
        *,
        allowed: bool,
        error: BaseException | str | None = None,
    ) -> dict[str, Any] | None:
        """Append one call (executed when `obs` is given) and refresh the episode meta."""
        with self._lock:
            if self.closed:
                return None
            self.n_calls += 1
            index = self.n_calls
            executed = obs is not None
            if executed:
                self.n_executed += 1
            if not allowed:
                self.n_blocked += 1
            vector = action_vector(action)
            entry: dict[str, Any] = {
                "step_index": index,
                "world_step": obs.step if obs else None,
                "sim_time_s": obs.sim_time_s if obs else None,
                "tool": action.tool,
                "args": action.args,
                "hold_seconds": action.hold_seconds,
                "action": vector,
                **self._obs_fields(obs),
                "frame_paths": self._save_frames(index, obs),
                "reward_delta": _reward_delta(obs.info) if obs else None,
                "info": obs.info if obs else {},
                "done": obs.done if obs else None,
                "allowed": allowed,
                "executed": executed,
                "error": _error_entry(error),
                "wall_time": time.time(),
            }
            line = (json.dumps(entry, sort_keys=True, default=str) + "\n").encode()
            self._steps.write(line)
            self._steps.flush()
            self._steps_hash.update(line)
            self.meta |= {
                "n_steps": self.n_executed,
                "n_calls": self.n_calls,
                "n_blocked": self.n_blocked,
            }
            if obs is not None:
                self.meta |= {"world_step": obs.step, "sim_time_s": obs.sim_time_s}
            self._write_meta()
            return entry

    def record_crash(self, action: Action, exc: BaseException) -> None:
        """The adapter raised an unexpected exception: the episode is an `error`."""
        self._error = f"{type(exc).__name__}: {exc}"
        self.record(action, None, allowed=True, error=exc)
        with self._lock:
            self.meta |= {"outcome": "error", "error": self._error}
            if not self.closed:
                self._write_meta()

    def finalize(self, record: EpisodeRecord | None = None, *, reason: str | None = None) -> None:
        """Close the episode: with the trusted record (finish) or without (timeout, kill)."""
        with self._lock:
            if self.closed:
                return
            if record is not None:
                outcome: Outcome = outcome_of(record.metrics)
                self.meta |= {
                    "finished": record.finished,
                    "success": outcome == "success",
                    "rewards": record.metrics,
                    "world_step": record.total_steps,
                    "sim_time_s": record.sim_time_s,
                    "keyframes": record.frames_saved,
                }
            else:
                outcome = "failure"
                self.meta["end_reason"] = reason or "finish() was never called"
            if self._error is not None:
                outcome = "error"
            self.meta |= {
                "outcome": outcome,
                "finalized": True,
                "finished_at": time.time(),
                "n_steps": self.n_executed,
                "n_calls": self.n_calls,
                "n_blocked": self.n_blocked,
            }
            with contextlib.suppress(OSError):
                self._steps.flush()
                os.fsync(self._steps.fileno())
            self._write_meta()
            self._steps.close()
            self.closed = True

    def reset(self, obs: Observation, seed: int) -> None:
        """An in-episode `/reset`: logged as a `reset` line; the next frames follow it."""
        self.record(Action(tool="reset", args={"seed": seed}), obs, allowed=True)
        with self._lock:
            self.meta["seed"] = seed

    # ------------------------------------------------------------------ files

    def _write_meta(self) -> None:
        data = (json.dumps(self.meta, indent=2, sort_keys=True, default=str) + "\n").encode()
        _atomic_write(self.root / META_NAME, data)
        if self._secret:
            from chamber.sdk.record import sign_record_bytes

            digests = trajectory_digest_payload(self._steps_hash.hexdigest(), data)
            sig = sign_record_bytes(digests, self._secret)
            _atomic_write(self.root / TRAJECTORY_SIG_NAME, (sig + "\n").encode())


def trajectory_digest_payload(steps_sha256: str, meta_bytes: bytes) -> bytes:
    """The bytes `trajectory.sig` signs: the two file digests, canonically."""
    payload = {"meta_sha256": hashlib.sha256(meta_bytes).hexdigest(), "steps_sha256": steps_sha256}
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


def verify_trajectory(trajectory_dir: Path, secret: str | None) -> bool | None:
    """True / False when `trajectory.sig` can be checked with `secret`, None otherwise."""
    import hmac

    from chamber.sdk.record import sign_record_bytes

    sig_path = Path(trajectory_dir) / TRAJECTORY_SIG_NAME
    steps = Path(trajectory_dir) / STEPS_NAME
    meta = Path(trajectory_dir) / META_NAME
    if not secret or not sig_path.is_file() or not steps.is_file() or not meta.is_file():
        return None
    payload = trajectory_digest_payload(file_sha256(steps), meta.read_bytes())
    expected = sign_record_bytes(payload, secret)
    return hmac.compare_digest(sig_path.read_text().strip(), expected)


__all__ = [
    "FRAMES_DIR_NAME",
    "META_NAME",
    "RECORDING_VERSION",
    "RECORD_STEPS_ENV",
    "STEPS_NAME",
    "SUCCESS_THRESHOLD",
    "TRAJECTORY_DIR_NAME",
    "TRAJECTORY_SIG_NAME",
    "StepRecorder",
    "action_vector",
    "flatten_proprio",
    "outcome_of",
    "recording_enabled",
    "trajectory_digest_payload",
    "verify_trajectory",
]
