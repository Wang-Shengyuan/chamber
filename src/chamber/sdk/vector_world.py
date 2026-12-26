"""`VectorControlWorld`: the Chamber `WorldAdapter` contract for control-vector worlds.

Engine-neutral (no simulator imports): MuJoCo, SAPIEN / ManiSkill3 and Isaac Sim packs all
build on it. A benchmark subclasses it and implements a handful of hooks (`_setup`,
`_load`, `_control`, `_frames`, `_proprio`, `_metrics`); the base class owns everything
Chamber guarantees:

* `observe()` only reads cached frames and state, so it never advances physics.
* `act()` applies whole control steps before returning: `step(action, repeat)`,
  `step_chunk(actions)` (many steps in one HTTP round trip) and `hold`
  (the subclass's hold action for `seconds`). Each control step advances
  `step` by 1 and `sim_time_s` by `control_dt`; the step budget is in control steps.
* `finish()` writes keyframe PNGs, an optional rollout MP4 and the trusted
  `episode_record.json` (with the adapter's ground-truth `metrics`) to the
  artifacts dir. What the agent sees of it is decided by the server (`blind`).

Frames are `H x W x 3` uint8 arrays (anything with `.shape` and `.tobytes()`).
`coerce_number` is the action-value check subclasses reuse for their own tools.
"""

import base64
import math
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from chamber.sdk.config import WorldConfig
from chamber.sdk.frames import frame_png
from chamber.sdk.world import (
    Action,
    CameraSpec,
    EpisodeRecord,
    EpisodeStepRecord,
    InvalidActionError,
    Observation,
    ObserveRequest,
    StepBudgetExceededError,
    ToolSpec,
    WorldFinishedError,
    WorldSpec,
    resolve_artifacts_dir,
    write_episode_record,
)

STEP_TOOL = "step"
CHUNK_TOOL = "step_chunk"
MAX_REPEAT = 50
MAX_CHUNK = 500
MAX_STORED_FRAMES = 2000
_TOLERANCE = 1e-6


def coerce_number(value: Any) -> float:
    """One action value as a finite float (bools are not numbers); else `InvalidActionError`."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InvalidActionError(f"action values must be numbers, got {value!r}")
    if not math.isfinite(value):
        raise InvalidActionError(f"action values must be finite, got {value!r}")
    return float(value)


class VectorControlWorld(ABC):
    """Base class for any simulator world driven by a fixed-size control vector."""

    action_dim: int = 0
    action_names: tuple[str, ...] = ()
    action_low: float = -1.0
    action_high: float = 1.0
    # Rollout log cap (frames of the primary camera); past it the stride doubles.
    max_logged_frames: int = MAX_STORED_FRAMES

    def __init__(
        self,
        config: WorldConfig,
        *,
        seed: int = 0,
        max_steps: int = 300,
        blind: bool = True,
        artifacts_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        if self.action_dim < 1:
            raise TypeError(f"{type(self).__name__} must set action_dim")
        if not config.cameras:
            raise ValueError(f"{type(self).__name__} needs at least one camera")
        self.config = config
        self.max_steps = int(max_steps)
        self.blind = bool(blind)
        self.artifacts_dir = resolve_artifacts_dir(artifacts_dir)
        self.record: EpisodeRecord | None = None
        self._setup()
        self.reset(seed)

    @classmethod
    def from_config(cls, config: WorldConfig, **kwargs: Any) -> "VectorControlWorld":
        return cls(config, **kwargs)

    # ------------------------------------------------------------------ hooks

    @property
    @abstractmethod
    def world_id(self) -> str: ...

    @property
    @abstractmethod
    def task_text(self) -> str: ...

    @property
    @abstractmethod
    def control_dt(self) -> float:
        """Simulated seconds per control step."""

    @abstractmethod
    def _setup(self) -> None:
        """Build the simulator once (model, renderer)."""

    @abstractmethod
    def _load(self, seed: int) -> None:
        """Put the simulator in the episode's initial state and render its frames."""

    @abstractmethod
    def _control(self, action: list[float]) -> None:
        """Apply one control step (advances physics) and refresh the cached frames."""

    @abstractmethod
    def _frames(self) -> dict[str, Any]:
        """Cached upright RGB frames by camera name; must not touch physics."""

    @abstractmethod
    def _proprio(self) -> dict[str, Any]:
        """Agent-visible robot state (no task-success information)."""

    @abstractmethod
    def _metrics(self) -> dict[str, Any]:
        """Trusted ground-truth metrics for the episode record; include `success`."""

    def _info(self) -> dict[str, Any]:
        """Agent-visible extra info; never task success in a blind world."""
        return {}

    def _hold_action(self) -> list[float]:
        return [0.0] * self.action_dim

    def _after_control(self) -> None:
        """Called after every control step (e.g. to track success)."""
        return None

    def close(self) -> None:
        """Release simulator resources."""
        return None

    # ------------------------------------------------------------------ spec

    def _tool_specs(self) -> list[ToolSpec]:
        dim = self.action_dim
        names = f" ({', '.join(self.action_names)})" if self.action_names else ""
        vector = {
            "type": "array",
            "items": {"type": "number", "minimum": self.action_low, "maximum": self.action_high},
            "minItems": dim,
            "maxItems": dim,
        }
        return [
            ToolSpec(
                name=STEP_TOOL,
                description=f"Apply one {dim}-d control action{names} for `repeat` control "
                f"steps of {self.control_dt:g} s each.",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "action": vector,
                        "repeat": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": MAX_REPEAT,
                            "default": 1,
                        },
                    },
                    "required": ["action"],
                    "additionalProperties": False,
                },
            ),
            ToolSpec(
                name=CHUNK_TOOL,
                description=f"Apply a sequence of {dim}-d actions, one per control step, in a "
                "single call (stops early when the step budget runs out).",
                parameters_schema={
                    "type": "object",
                    "properties": {
                        "actions": {
                            "type": "array",
                            "items": vector,
                            "minItems": 1,
                            "maxItems": MAX_CHUNK,
                        }
                    },
                    "required": ["actions"],
                    "additionalProperties": False,
                },
            ),
        ]

    def spec(self) -> WorldSpec:
        cameras = []
        for name in self.config.cameras:
            height, width = self.config.hw(name)
            cameras.append(CameraSpec(name=name, width=width, height=height))
        return WorldSpec(
            world_id=self.world_id,
            task_text=self.task_text,
            clock="step",
            max_steps=self.max_steps,
            cameras=cameras,
            action_schema={
                "type": "control_vector",
                "dim": self.action_dim,
                "names": list(self.action_names),
                "low": self.action_low,
                "high": self.action_high,
                "control_dt_s": self.control_dt,
            },
            tools=self._tool_specs(),
            blind=self.blind,
        )

    # ------------------------------------------------------------------ episode

    def reset(self, seed: int) -> Observation:
        self.seed = int(seed)
        self.step = 0
        self.sim_time_s = 0.0
        self.finished = False
        self.record = None
        self.steps: list[EpisodeStepRecord] = []
        self._frame_log: list[tuple[int, Any]] = []
        self._frame_stride = 1
        self._load(self.seed)
        self._capture()
        return self.observe()

    def observe(self, req: ObserveRequest | None = None) -> Observation:
        names = list(self.config.cameras)
        if req is not None and req.cameras is not None:
            unknown = sorted(set(req.cameras) - set(names))
            if unknown:
                raise InvalidActionError(f"Unknown camera(s) {unknown}; available: {names}")
            names = list(req.cameras)
        images: dict[str, str] = {}
        if names:
            frames = self._frames()
            images = {n: base64.b64encode(frame_png(frames[n])).decode() for n in names}
        return Observation(
            step=self.step,
            sim_time_s=round(self.sim_time_s, 9),
            images_png_b64=images,
            proprio=self._proprio(),
            info=self._info(),
            done=self.step >= self.max_steps,
        )

    def _vector(self, value: Any) -> list[float]:
        if not isinstance(value, list | tuple) or len(value) != self.action_dim:
            raise InvalidActionError(
                f"action must be a list of {self.action_dim} numbers, got {value!r}"
            )
        vec = [coerce_number(v) for v in value]
        low, high = self.action_low - _TOLERANCE, self.action_high + _TOLERANCE
        if any(v < low or v > high for v in vec):
            raise InvalidActionError(
                f"action values must be in [{self.action_low}, {self.action_high}], got {vec}"
            )
        return vec

    def _controls(self, action: Action) -> list[list[float]]:
        if action.is_hold:
            seconds = action.hold_seconds
            if seconds is None:
                seconds = coerce_number(action.args.get("seconds", 0.0))
            if seconds < 0:
                raise InvalidActionError("hold seconds must be >= 0")
            return [self._hold_action()] * max(1, round(seconds / self.control_dt))
        if action.tool == STEP_TOOL:
            unknown = set(action.args) - {"action", "repeat"}
            if unknown:
                raise InvalidActionError(f"step got unknown argument(s) {sorted(unknown)}")
            repeat = action.args.get("repeat", 1)
            if isinstance(repeat, bool) or not isinstance(repeat, int):
                raise InvalidActionError(f"repeat must be an integer, got {repeat!r}")
            if not 1 <= repeat <= MAX_REPEAT:
                raise InvalidActionError(f"repeat must be in [1, {MAX_REPEAT}], got {repeat}")
            return [self._vector(action.args.get("action"))] * repeat
        if action.tool == CHUNK_TOOL:
            unknown = set(action.args) - {"actions"}
            if unknown:
                raise InvalidActionError(f"step_chunk got unknown argument(s) {sorted(unknown)}")
            actions = action.args.get("actions")
            if not isinstance(actions, list) or not 1 <= len(actions) <= MAX_CHUNK:
                raise InvalidActionError(f"actions must be a list of 1..{MAX_CHUNK} action vectors")
            return [self._vector(a) for a in actions]
        known = [STEP_TOOL, CHUNK_TOOL, "hold"]
        raise InvalidActionError(f"Unknown tool {action.tool!r}; available: {known}")

    def act(self, action: Action) -> Observation:
        if self.finished:
            raise WorldFinishedError("Episode already finished")
        if self.step >= self.max_steps:
            raise StepBudgetExceededError(f"Step budget of {self.max_steps} exhausted")
        controls = self._controls(action)
        applied = controls[: self.max_steps - self.step]
        for vec in applied:
            self._control(vec)
            self.step += 1
            self.sim_time_s = self.step * self.control_dt
            self._after_control()
            self._capture()
        self.steps.append(
            EpisodeStepRecord(
                step=self.step,
                sim_time_s=round(self.sim_time_s, 9),
                action=action,
                info={"control_steps": len(applied), "truncated": len(applied) < len(controls)},
            )
        )
        # Render (and PNG-encode) only the cameras the caller asked for.
        return self.observe(
            None if action.cameras is None else ObserveRequest(cameras=action.cameras)
        )

    # ------------------------------------------------------------------ capture

    def _capture(self) -> None:
        if self.step % self._frame_stride:
            return
        frame = self._frames()[self.config.cameras[0]]
        self._frame_log.append((self.step, frame.copy() if hasattr(frame, "copy") else frame))
        if len(self._frame_log) > self.max_logged_frames:
            self._frame_log = self._frame_log[::2]
            self._frame_stride *= 2

    def _keyframe_indices(self) -> list[int]:
        n, k = len(self._frame_log), self.config.keyframes
        if k <= 0 or n == 0:
            return []
        if k == 1 or n == 1:
            return [n - 1]
        return sorted({round(i * (n - 1) / (k - 1)) for i in range(min(k, n))})

    def _write_video(self, out: Path) -> tuple[str | None, str | None]:
        name = f"rollout_{self.config.cameras[0]}.mp4"
        try:
            import imageio.v2 as imageio  # Optional: needs imageio-ffmpeg.

            fps = max(1, round(1.0 / self.control_dt))
            with imageio.get_writer(out / name, fps=fps, macro_block_size=1) as writer:
                for _, frame in self._frame_log:
                    writer.append_data(frame)
        except Exception as exc:  # noqa: BLE001 - the video is best effort
            return None, f"{type(exc).__name__}: {exc}"
        return name, None

    def finish(self) -> EpisodeRecord:
        if self.record is not None:
            return self.record
        self.finished = True
        out = Path(self.artifacts_dir)
        (out / "keyframes").mkdir(parents=True, exist_ok=True)
        primary = self.config.cameras[0]
        saved: list[str] = []
        for i in self._keyframe_indices():
            step, frame = self._frame_log[i]
            rel = f"keyframes/{primary}_step_{step:04d}.png"
            (out / rel).write_bytes(frame_png(frame))
            saved.append(rel)
        frames = self._frames()
        for camera in self.config.cameras[1:]:
            rel = f"keyframes/{camera}_final_step_{self.step:04d}.png"
            (out / rel).write_bytes(frame_png(frames[camera]))
            saved.append(rel)
        metrics = dict(self._metrics())
        if self.config.rollout_mp4 and self._frame_log:
            video, error = self._write_video(out)
            if video:
                saved.append(video)
            if error:
                metrics["video_error"] = error
        metrics |= {
            "steps": self.step,
            "max_steps": self.max_steps,
            "sim_time_s": round(self.sim_time_s, 9),
        }
        record = EpisodeRecord(
            world_id=self.world_id,
            seed=self.seed,
            total_steps=self.step,
            sim_time_s=round(self.sim_time_s, 9),
            finished=True,
            metrics=metrics,
            frames_saved=saved,
            steps=self.steps,
        )
        write_episode_record(out, record)
        self.record = record
        return record


__all__ = [
    "CHUNK_TOOL",
    "MAX_CHUNK",
    "MAX_REPEAT",
    "MAX_STORED_FRAMES",
    "STEP_TOOL",
    "VectorControlWorld",
    "coerce_number",
]
