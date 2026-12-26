"""`BoxPushWorld`: a task-local, pure-Python planar pushing world (no pack, no engine code).

The task names it as `world.entry = "world/world.py:BoxPushWorld"`. Chamber's world
process imports this file read-only from the task's `world/` dir and serves the class
through the standard `WorldAdapter` protocol (`chamber.runtime.world`).

A 1 m x 1 m table seen from above: a red square pusher (half-size `pusher_half`), a blue
box (half-size `box_half`) and a green goal disc. Each control step moves the pusher by
`[dx, dy] * max_step` m (`chamber.planar.delta/1`, +y up); a pusher that overlaps the box
pushes it out along the axis of least penetration (quasi-static, no friction or rotation),
and the box stops at the table edge. The episode succeeds when the box centre ends within
`goal_tol` of the goal at `finish()`.

Tools: `step` (one action, `repeat` steps), `step_chunk` (many actions) and `hold`.
The agent sees the image and its own pusher position (`proprio.ee_pos`); never the box
position, the distance or the score (`blind`).
"""

import base64
import math
import os
import random
from pathlib import Path
from typing import Any

from chamber.runtime.png import encode_png
from chamber.runtime.world import (
    HOLD_TOOL,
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

CAMERA = "top"
STEP, CHUNK = "step", "step_chunk"
MAX_REPEAT, MAX_CHUNK = 50, 500
BACKGROUND, GOAL, BOX, PUSHER = (235, 235, 235), (40, 170, 70), (40, 90, 220), (220, 40, 40)


def _clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise InvalidActionError(f"action values must be finite numbers, got {value!r}")
    return float(value)


class BoxPushWorld:
    """Push the blue box onto the green goal (`WorldAdapter`)."""

    world_id = "custom/box-push"
    control_dt = 0.1

    def __init__(
        self,
        *,
        seed: int = 0,
        max_steps: int = 200,
        blind: bool = True,
        artifacts_dir: str | os.PathLike[str] | None = None,
        keyframes: int = 4,
        image_px: int = 100,
        goal: tuple[float, float] = (0.75, 0.5),
        goal_tol: float = 0.05,
        max_step: float = 0.03,
        box_half: float = 0.06,
        pusher_half: float = 0.04,
    ) -> None:
        self.max_steps = max_steps
        self.blind = blind
        self.artifacts_dir = resolve_artifacts_dir(artifacts_dir)
        self.keyframes = keyframes
        self.image_px = image_px
        self.goal = goal
        self.goal_tol = goal_tol
        self.max_step = max_step
        self.box_half = box_half
        self.pusher_half = pusher_half
        self.reset(seed)

    @classmethod
    def from_config(cls, config: Any, **kwargs: Any) -> "BoxPushWorld":
        """Build from Chamber's world config (`world/scene.yaml` holds the parameters)."""
        scene = config.scene()
        known = {"image_px", "goal", "goal_tol", "max_step", "box_half", "pusher_half"}
        unknown = set(scene) - known
        if unknown:
            raise ValueError(f"unknown box-push scene key(s): {sorted(unknown)}")
        if "goal" in scene:
            scene["goal"] = (float(scene["goal"][0]), float(scene["goal"][1]))
        return cls(keyframes=int(config.keyframes), **scene, **kwargs)

    # ------------------------------------------------------------------ physics

    def _start_box(self, seed: int) -> tuple[float, float]:
        rng = random.Random(seed)
        return (round(rng.uniform(0.30, 0.45), 4), round(rng.uniform(0.25, 0.75), 4))

    def _move(self, dx: float, dy: float) -> None:
        """Move the pusher in small substeps, resolving pusher-box contact after each."""
        reach = self.box_half + self.pusher_half
        substeps = 6
        for _ in range(substeps):
            px = _clamp(self.pusher[0] + dx * self.max_step / substeps, 0.0, 1.0)
            py = _clamp(self.pusher[1] + dy * self.max_step / substeps, 0.0, 1.0)
            bx, by = self.box
            ox, oy = reach - abs(px - bx), reach - abs(py - by)
            if ox > 0 and oy > 0:
                if ox < oy:
                    bx += math.copysign(ox, bx - px)
                else:
                    by += math.copysign(oy, by - py)
                low, high = self.box_half, 1.0 - self.box_half
                cx, cy = _clamp(bx, low, high), _clamp(by, low, high)
                if (cx, cy) != (bx, by):
                    # The box is against the table edge: the pusher stops at the box instead.
                    px += cx - bx
                    py += cy - by
                self.box = (cx, cy)
            self.pusher = (px, py)

    @property
    def distance(self) -> float:
        return math.dist(self.box, self.goal)

    # ------------------------------------------------------------------ rendering

    def render_png(self) -> bytes:
        n = self.image_px
        scale = n  # Pixels per metre.
        rows = []
        for row in range(n):
            y = 1.0 - (row + 0.5) / scale
            line = bytearray()
            for col in range(n):
                x = (col + 0.5) / scale
                color = BACKGROUND
                if math.dist((x, y), self.goal) <= self.goal_tol:
                    color = GOAL
                if abs(x - self.box[0]) <= self.box_half and abs(y - self.box[1]) <= self.box_half:
                    color = BOX
                ph = self.pusher_half
                if abs(x - self.pusher[0]) <= ph and abs(y - self.pusher[1]) <= ph:
                    color = PUSHER
                line += bytes(color)
            rows.append(bytes(line))
        return encode_png(n, n, b"".join(rows), channels=3)

    # ------------------------------------------------------------------ protocol

    def spec(self) -> WorldSpec:
        vector = {
            "type": "array",
            "items": {"type": "number", "minimum": -1.0, "maximum": 1.0},
            "minItems": 2,
            "maxItems": 2,
        }
        return WorldSpec(
            world_id=self.world_id,
            task_text="Push the blue box onto the green goal with the red pusher, then finish.",
            clock="step",
            max_steps=self.max_steps,
            cameras=[CameraSpec(name=CAMERA, width=self.image_px, height=self.image_px)],
            action_schema={
                "type": "control_vector",
                "dim": 2,
                "names": ["dx", "dy"],
                "low": -1.0,
                "high": 1.0,
                "control_dt_s": self.control_dt,
                "max_step_m": self.max_step,
            },
            tools=[
                ToolSpec(
                    name=STEP,
                    description=f"Move the pusher by [dx, dy] * {self.max_step} m (+y up) for "
                    "`repeat` control steps.",
                    parameters_schema={
                        "type": "object",
                        "properties": {
                            "action": vector,
                            "repeat": {"type": "integer", "minimum": 1, "maximum": MAX_REPEAT},
                        },
                        "required": ["action"],
                        "additionalProperties": False,
                    },
                ),
                ToolSpec(
                    name=CHUNK,
                    description="Apply a list of [dx, dy] actions, one per control step.",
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
                ToolSpec(
                    name=HOLD_TOOL,
                    description="Keep the pusher still and let simulated time pass.",
                    parameters_schema={
                        "type": "object",
                        "properties": {"seconds": {"type": "number", "minimum": 0}},
                        "additionalProperties": False,
                    },
                ),
            ],
            blind=self.blind,
        )

    def reset(self, seed: int) -> Observation:
        self.seed = int(seed)
        self.box = self._start_box(self.seed)
        self.pusher = (0.1, 0.5)
        self.start_distance = self.distance
        self.step = 0
        self.sim_time_s = 0.0
        self.finished = False
        self.record: EpisodeRecord | None = None
        self.steps: list[EpisodeStepRecord] = []
        self.frames: list[tuple[int, bytes]] = [(0, self.render_png())]
        return self.observe()

    def observe(self, req: ObserveRequest | None = None) -> Observation:
        names = [CAMERA] if req is None or req.cameras is None else list(req.cameras)
        unknown = sorted(set(names) - {CAMERA})
        if unknown:
            raise InvalidActionError(f"unknown camera(s) {unknown}; available: [{CAMERA!r}]")
        images = {CAMERA: base64.b64encode(self.render_png()).decode()} if names else {}
        return Observation(
            step=self.step,
            sim_time_s=round(self.sim_time_s, 9),
            images_png_b64=images,
            proprio={"ee_pos": [round(v, 6) for v in self.pusher]},
            done=self.step >= self.max_steps,
        )

    def _vector(self, value: Any) -> tuple[float, float]:
        if not isinstance(value, list | tuple) or len(value) != 2:
            raise InvalidActionError(f"action must be [dx, dy], got {value!r}")
        dx, dy = (_number(v) for v in value)
        if abs(dx) > 1.0 + 1e-6 or abs(dy) > 1.0 + 1e-6:
            raise InvalidActionError(f"action values must be in [-1, 1], got {[dx, dy]}")
        return dx, dy

    def _controls(self, action: Action) -> list[tuple[float, float]]:
        args = action.args
        if action.is_hold:
            seconds = action.hold_seconds
            seconds = _number(args.get("seconds", 0.0)) if seconds is None else seconds
            return [(0.0, 0.0)] * max(1, round(seconds / self.control_dt))
        if action.tool == STEP:
            repeat = args.get("repeat", 1)
            if isinstance(repeat, bool) or not isinstance(repeat, int):
                raise InvalidActionError(f"repeat must be an integer, got {repeat!r}")
            if not 1 <= repeat <= MAX_REPEAT or set(args) - {"action", "repeat"}:
                raise InvalidActionError(f"step takes `action` and `repeat` in 1..{MAX_REPEAT}")
            return [self._vector(args.get("action"))] * repeat
        if action.tool == CHUNK:
            actions = args.get("actions")
            if not isinstance(actions, list) or not 1 <= len(actions) <= MAX_CHUNK:
                raise InvalidActionError(f"actions must be a list of 1..{MAX_CHUNK} [dx, dy]")
            return [self._vector(a) for a in actions]
        raise InvalidActionError(f"unknown tool {action.tool!r}; available: step, step_chunk, hold")

    def act(self, action: Action) -> Observation:
        if self.finished:
            raise WorldFinishedError("episode already finished")
        if self.step >= self.max_steps:
            raise StepBudgetExceededError(f"step budget of {self.max_steps} exhausted")
        controls = self._controls(action)
        applied = controls[: self.max_steps - self.step]
        for dx, dy in applied:
            self._move(dx, dy)
            self.step += 1
            self.sim_time_s = self.step * self.control_dt
        self.frames.append((self.step, self.render_png()))
        self.steps.append(
            EpisodeStepRecord(
                step=self.step,
                sim_time_s=round(self.sim_time_s, 9),
                action=action,
                info={"control_steps": len(applied), "box": [round(v, 6) for v in self.box]},
            )
        )
        return self.observe(
            None if action.cameras is None else ObserveRequest(cameras=action.cameras)
        )

    def finish(self) -> EpisodeRecord:
        if self.record is not None:
            return self.record
        self.finished = True
        out = Path(self.artifacts_dir)
        (out / "keyframes").mkdir(parents=True, exist_ok=True)
        picks: list[tuple[int, bytes]] = []
        if self.keyframes == 1 or (self.keyframes > 1 and len(self.frames) == 1):
            picks = self.frames[-1:]
        elif self.keyframes > 1:
            last = len(self.frames) - 1
            idx = sorted({round(i * last / (self.keyframes - 1)) for i in range(self.keyframes)})
            picks = [self.frames[i] for i in idx]
        saved = []
        for step, png in picks:
            rel = f"keyframes/{CAMERA}_step_{step:04d}.png"
            (out / rel).write_bytes(png)
            saved.append(rel)
        success = self.distance <= self.goal_tol
        record = EpisodeRecord(
            world_id=self.world_id,
            seed=self.seed,
            total_steps=self.step,
            sim_time_s=round(self.sim_time_s, 9),
            finished=True,
            metrics={
                "success": 1.0 if success else 0.0,
                "final_distance": round(self.distance, 6),
                "start_distance": round(self.start_distance, 6),
                "box_pos": [round(v, 6) for v in self.box],
                "goal": list(self.goal),
                "goal_tol": self.goal_tol,
                "steps": self.step,
            },
            frames_saved=saved,
            steps=self.steps,
        )
        write_episode_record(out, record)
        self.record = record
        return record
