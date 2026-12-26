"""Typed `WorldAdapter` protocol and the wire models shared by server, client and MCP proxy.

Two invariants every adapter must honor:

* `observe()` never advances `step` or `sim_time_s`.
* `act()` blocks until the action has been applied, then advances `step` and
  `sim_time_s`. `hold` is an action: `Action(tool="hold", hold_seconds=s)`.

`finish()` is idempotent. It writes the trusted `EpisodeRecord` (full metrics)
to the artifacts dir for the verifier; what the agent sees is decided by the
server (`blind` worlds only get a sanitized ack).
"""

import json
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from chamber.spec.wire import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_TRACK,
    DEFAULT_WORLD_PORT,
    EPISODE_RECORD_NAME,
    HOLD_TOOL,
    MCP_PROXY_CMD,
    RECORD_STEPS_ENV,
    TRAJECTORY_DIR_NAME,
    WORLD_HOST,
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CameraSpec(_Strict):
    name: str = Field(min_length=1)
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    channels: Literal[1, 3, 4] = 3


class ToolSpec(_Strict):
    """One declarative action the world accepts (`Action.tool == name`)."""

    name: str = Field(min_length=1)
    description: str = ""
    parameters_schema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )


class WorldSpec(_Strict):
    """What the world tells the agent about itself (`GET /spec`).

    Success semantics: every built-in adapter grades `metrics.success` on the
    *terminal* state at `finish()` (`success_at_finish`); `success_ever` /
    `first_success_step` record whether the goal held at *any* control step.
    Verifiers choose which one counts (the shipped examples grade `terminal`).
    `tools` is filtered to the active track's allowlist by the server.
    """

    world_id: str
    task_text: str
    clock: Literal["step", "realtime"] = "step"
    max_steps: int = Field(ge=1)
    cameras: list[CameraSpec] = Field(default_factory=list)
    action_schema: dict[str, Any] = Field(default_factory=dict)
    tools: list[ToolSpec] = Field(default_factory=list)
    blind: bool = True


class ObserveRequest(_Strict):
    cameras: list[str] | None = None
    include_depth: bool = False


class Action(_Strict):
    tool: str = Field(min_length=1)
    args: dict[str, Any] = Field(default_factory=dict)
    hold_seconds: float | None = Field(default=None, ge=0.0)
    # Cameras to render into the returned observation (None = all, [] = none).
    cameras: list[str] | None = None

    @property
    def is_hold(self) -> bool:
        return self.tool == HOLD_TOOL


class HoldRequest(_Strict):
    seconds: float = Field(ge=0.0)


class ResetRequest(_Strict):
    seed: int | None = None


class Observation(_Strict):
    step: int = Field(ge=0)
    sim_time_s: float = Field(ge=0.0)
    images_png_b64: dict[str, str] = Field(default_factory=dict)
    proprio: dict[str, Any] = Field(default_factory=dict)
    info: dict[str, Any] = Field(default_factory=dict)
    done: bool = False


class EpisodeStepRecord(_Strict):
    step: int
    sim_time_s: float
    action: Action
    info: dict[str, Any] = Field(default_factory=dict)


class EpisodeRecord(_Strict):
    """The trusted record the world writes (HMAC-signed) at `finish()`.

    `track` and `used_tools` are stamped by `write_episode_record` from the
    world process's `TrackSession` (`chamber.sdk.track`).
    """

    world_id: str
    seed: int
    total_steps: int
    sim_time_s: float
    finished: bool
    metrics: dict[str, Any] = Field(default_factory=dict)
    frames_saved: list[str] = Field(default_factory=list)
    steps: list[EpisodeStepRecord] = Field(default_factory=list)
    track: str = DEFAULT_TRACK
    used_tools: list[str] = Field(default_factory=list)


class FinishAck(_Strict):
    """What a `blind` world returns to the agent from `/finish`: no metrics."""

    world_id: str
    finished: bool
    total_steps: int
    sim_time_s: float
    frames_saved: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- errors


class WorldError(Exception):
    """Base class for adapter errors that map onto HTTP status codes."""

    status: int = 400


class InvalidActionError(WorldError):
    status = 400


class WorldFinishedError(WorldError):
    status = 409


class StepBudgetExceededError(WorldError):
    status = 409


class ToolNotAllowedError(WorldError):
    """The active agent track's allowlist does not include this tool (never executed)."""

    status = 403


# --------------------------------------------------------------------------- protocol


@runtime_checkable
class WorldAdapter(Protocol):
    def spec(self) -> WorldSpec: ...

    def reset(self, seed: int) -> Observation: ...

    def observe(self, req: ObserveRequest | None = None) -> Observation: ...

    def act(self, action: Action) -> Observation: ...

    def finish(self) -> EpisodeRecord: ...


def write_episode_record(artifacts_dir: str | os.PathLike[str], record: "EpisodeRecord") -> Path:
    """Write the trusted record (and its HMAC signature when the world holds a secret).

    Every engine writes its record through this, so signing is automatic; the
    secret comes from `chamber.sdk.record.claim_process_secret()`.
    """
    from chamber.sdk.record import process_secret, write_signed_record
    from chamber.sdk.track import current_session

    session = current_session()
    # Stamped in place, so the record the adapter returns matches the signed bytes.
    record.track = session.policy.track
    record.used_tools = session.used_tools
    payload = (json.dumps(record.model_dump(mode="json"), indent=2) + "\n").encode()
    return write_signed_record(Path(artifacts_dir), payload, process_secret())


def resolve_artifacts_dir(explicit: str | os.PathLike[str] | None = None) -> Path:
    """`explicit` > `$CHAMBER_ARTIFACTS_DIR` > `/logs/artifacts`."""
    value = explicit or os.environ.get("CHAMBER_ARTIFACTS_DIR") or DEFAULT_ARTIFACTS_DIR
    return Path(value)


def resolve_world_port(explicit: int | None = None) -> int:
    if explicit is not None:
        return explicit
    raw = os.environ.get("CHAMBER_WORLD_PORT")
    return int(raw) if raw else DEFAULT_WORLD_PORT


class SingleThreadAdapter:
    """Runs a world adapter's construction and every call on one dedicated thread.

    OpenGL/EGL contexts are current on the thread that created them, but the
    world server handles each request on a new thread; rendering from another
    thread silently returns garbage frames. This wrapper pins them together.
    """

    def __init__(self, factory: Callable[[], Any]) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chamber-sim")
        self.adapter = self._pool.submit(factory).result()

    def _call(self, name: str, *args: Any) -> Any:
        return self._pool.submit(getattr(self.adapter, name), *args).result()

    def spec(self) -> WorldSpec:
        return self._call("spec")

    def reset(self, seed: int) -> Observation:
        return self._call("reset", seed)

    def observe(self, req: ObserveRequest | None = None) -> Observation:
        return self._call("observe", req)

    def act(self, action: Action) -> Observation:
        return self._call("act", action)

    def finish(self) -> EpisodeRecord:
        return self._call("finish")

    def close(self) -> None:
        close = getattr(self.adapter, "close", None)
        try:
            if close is not None:
                self._pool.submit(close).result()
        finally:
            self._pool.shutdown(wait=False)


__all__ = [
    "DEFAULT_ARTIFACTS_DIR",
    "DEFAULT_WORLD_PORT",
    "EPISODE_RECORD_NAME",
    "HOLD_TOOL",
    "MCP_PROXY_CMD",
    "RECORD_STEPS_ENV",
    "TRAJECTORY_DIR_NAME",
    "WORLD_HOST",
    "Action",
    "CameraSpec",
    "EpisodeRecord",
    "EpisodeStepRecord",
    "FinishAck",
    "HoldRequest",
    "InvalidActionError",
    "ObserveRequest",
    "Observation",
    "ResetRequest",
    "SingleThreadAdapter",
    "StepBudgetExceededError",
    "ToolNotAllowedError",
    "ToolSpec",
    "WorldAdapter",
    "WorldError",
    "WorldFinishedError",
    "WorldSpec",
    "resolve_artifacts_dir",
    "resolve_world_port",
    "write_episode_record",
]
