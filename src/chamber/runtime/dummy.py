"""`DummyWorld`: a deterministic, CPU-only grid target-reach world.

The agent starts at `(0, 0)` (top-left) on an `N x N` grid; the goal cell is
drawn from `random.Random(seed)`. Tools: `move(direction=...)` or
`move(dx, dy)` with `dx, dy` in `{-1, 0, 1}`, and `hold(seconds)`. Each action
advances `step` by one and `sim_time_s` by `dt` (or by the hold duration).

Run as the world process: `python -m chamber.runtime.dummy --port 0 --seed 3`.

With a world config (`$CHAMBER_WORLD_CONFIG`, every chamber/0.3 world task) the process is
the generic `chamber.runtime.world_main` lifecycle instead: it loads the task's
`world.entry` (`kit:dummy/DummyWorld`, or a task-local `world/<path>.py:<Class>`) through
`DummyWorld.from_config` / the class's own `from_config`.
"""

import argparse
import base64
import os
import random
from pathlib import Path
from typing import Any

from chamber.sdk.png import encode_png
from chamber.sdk.track import effective_max_steps
from chamber.sdk.world import (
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
    resolve_world_port,
    write_episode_record,
)

CAMERA = "top"
DIRECTIONS: dict[str, tuple[int, int]] = {
    "up": (0, -1),
    "down": (0, 1),
    "left": (-1, 0),
    "right": (1, 0),
}
_BG = (235, 235, 235)
_LINE = (90, 90, 90)
_GOAL = (40, 170, 70)
_AGENT = (220, 40, 40)


class DummyWorld:
    """Pure-Python `WorldAdapter` implementation."""

    def __init__(
        self,
        *,
        seed: int = 0,
        grid_size: int = 5,
        max_steps: int = 50,
        blind: bool = True,
        dt: float = 0.1,
        cell_px: int = 16,
        keyframes: int = 4,
        artifacts_dir: str | os.PathLike[str] | None = None,
        world_id: str = "dummy/grid-reach",
    ) -> None:
        if grid_size < 2:
            raise ValueError("grid_size must be >= 2")
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.blind = blind
        self.dt = dt
        self.cell_px = cell_px
        self.keyframes = keyframes
        self.artifacts_dir = resolve_artifacts_dir(artifacts_dir)
        self.world_id = world_id
        self.reset(seed)

    @classmethod
    def from_config(
        cls,
        config: Any,
        *,
        seed: int = 0,
        max_steps: int = 50,
        blind: bool = True,
        artifacts_dir: str | os.PathLike[str] | None = None,
    ) -> "DummyWorld":
        """`kit:dummy/DummyWorld`: build from a `WorldConfig` (scene `grid_size`, `cell_px`)."""
        scene = config.scene()
        return cls(
            seed=seed,
            grid_size=int(scene.get("grid_size", 5)),
            cell_px=int(scene.get("cell_px", 16)),
            max_steps=max_steps,
            blind=blind,
            keyframes=int(config.keyframes),
            artifacts_dir=artifacts_dir,
        )

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def goal_for_seed(seed: int, grid_size: int = 5) -> tuple[int, int]:
        cells = [(x, y) for y in range(grid_size) for x in range(grid_size) if (x, y) != (0, 0)]
        return random.Random(seed).choice(cells)

    @property
    def distance(self) -> int:
        return abs(self.pos[0] - self.goal[0]) + abs(self.pos[1] - self.goal[1])

    @property
    def done(self) -> bool:
        return self.finished or self.step >= self.max_steps

    def _image_size(self) -> int:
        return self.grid_size * self.cell_px

    def render_png(self) -> bytes:
        size, cell = self._image_size(), self.cell_px
        row_cache: dict[int, bytes] = {}
        rows: list[bytes] = []
        for py in range(size):
            gy, iy = divmod(py, cell)
            key = gy if 0 < iy < cell - 1 else -1
            if key not in row_cache:
                row = bytearray()
                for px in range(size):
                    gx, ix = divmod(px, cell)
                    if key == -1 or ix in (0, cell - 1):
                        color = _LINE
                    elif (gx, gy) == self.pos:
                        color = _AGENT
                    elif (gx, gy) == self.goal:
                        color = _GOAL
                    else:
                        color = _BG
                    row += bytes(color)
                row_cache[key] = bytes(row)
            rows.append(row_cache[key])
        return encode_png(size, size, b"".join(rows), channels=3)

    def _info(self, message: str) -> dict[str, Any]:
        info: dict[str, Any] = {"message": message}
        if not self.blind:
            info |= {
                "goal": list(self.goal),
                "distance": self.distance,
                "reached_goal": self.pos == self.goal,
            }
        return info

    def _trusted_info(self, message: str) -> dict[str, Any]:
        return {
            "message": message,
            "position": list(self.pos),
            "distance": self.distance,
            "reached_goal": self.pos == self.goal,
        }

    def _observation(self, cameras: list[str] | None, message: str) -> Observation:
        names = [CAMERA] if cameras is None else cameras
        unknown = sorted(set(names) - {CAMERA})
        if unknown:
            raise InvalidActionError(f"Unknown camera(s) {unknown}; available: [{CAMERA!r}]")
        images = {}
        if names:
            images[CAMERA] = base64.b64encode(self.render_png()).decode("ascii")
        return Observation(
            step=self.step,
            sim_time_s=round(self.sim_time_s, 9),
            images_png_b64=images,
            proprio={"position": list(self.pos)},
            info=self._info(message),
            done=self.done,
        )

    # ------------------------------------------------------------------ adapter

    def spec(self) -> WorldSpec:
        move_schema = {
            "type": "object",
            "properties": {
                "direction": {"type": "string", "enum": sorted(DIRECTIONS)},
                "dx": {"type": "integer", "minimum": -1, "maximum": 1},
                "dy": {"type": "integer", "minimum": -1, "maximum": 1},
            },
            "additionalProperties": False,
        }
        hold_schema = {
            "type": "object",
            "properties": {"seconds": {"type": "number", "minimum": 0}},
            "additionalProperties": False,
        }
        return WorldSpec(
            world_id=self.world_id,
            task_text=(
                f"Move the red square onto the green square on a {self.grid_size}x"
                f"{self.grid_size} grid, then call finish. 'up' decreases the row."
            ),
            clock="step",
            max_steps=self.max_steps,
            cameras=[CameraSpec(name=CAMERA, width=self._image_size(), height=self._image_size())],
            action_schema=Action.model_json_schema(),
            tools=[
                ToolSpec(
                    name="move",
                    description="Move one cell by direction or by (dx, dy); clamps at walls.",
                    parameters_schema=move_schema,
                ),
                ToolSpec(
                    name=HOLD_TOOL,
                    description="Do nothing and let simulated time pass.",
                    parameters_schema=hold_schema,
                ),
            ],
            blind=self.blind,
        )

    def reset(self, seed: int) -> Observation:
        self.seed = seed
        self.goal = self.goal_for_seed(seed, self.grid_size)
        self.pos = (0, 0)
        self.start_distance = self.distance
        self.step = 0
        self.sim_time_s = 0.0
        self.finished = False
        self.record: EpisodeRecord | None = None
        self.steps: list[EpisodeStepRecord] = []
        self.frames: list[tuple[int, bytes]] = [(0, self.render_png())]
        return self._observation(None, "reset")

    def observe(self, req: ObserveRequest | None = None) -> Observation:
        req = req or ObserveRequest()
        return self._observation(req.cameras, "observe")

    def _apply_move(self, args: dict[str, Any]) -> str:
        extra = set(args) - {"direction", "dx", "dy"}
        if extra:
            raise InvalidActionError(f"Unknown move args: {sorted(extra)}")
        if "direction" in args:
            if "dx" in args or "dy" in args:
                raise InvalidActionError("Pass either direction or dx/dy, not both")
            direction = args["direction"]
            if direction not in DIRECTIONS:
                raise InvalidActionError(f"direction must be one of {sorted(DIRECTIONS)}")
            dx, dy = DIRECTIONS[direction]
        else:
            dx, dy = args.get("dx", 0), args.get("dy", 0)
            for value in (dx, dy):
                if isinstance(value, bool) or not isinstance(value, int) or abs(value) > 1:
                    raise InvalidActionError("dx and dy must be integers in {-1, 0, 1}")
        hi = self.grid_size - 1
        self.pos = (min(max(self.pos[0] + dx, 0), hi), min(max(self.pos[1] + dy, 0), hi))
        return f"moved to {list(self.pos)}"

    def act(self, action: Action) -> Observation:
        if self.finished:
            raise WorldFinishedError("Episode already finished; act() is rejected")
        if self.step >= self.max_steps:
            raise StepBudgetExceededError(f"Step budget exhausted (max_steps={self.max_steps})")
        if action.is_hold:
            extra = set(action.args) - {"seconds"}
            if extra:
                raise InvalidActionError(f"Unknown hold args: {sorted(extra)}")
            seconds = action.hold_seconds
            if seconds is None:
                seconds = action.args.get("seconds", self.dt)
            if isinstance(seconds, bool) or not isinstance(seconds, int | float) or seconds < 0:
                raise InvalidActionError("hold seconds must be a non-negative number")
            message = f"held for {float(seconds)}s"
            duration = float(seconds)
        elif action.tool == "move":
            message = self._apply_move(action.args)
            duration = self.dt if action.hold_seconds is None else self.dt + action.hold_seconds
        else:
            raise InvalidActionError(f"Unknown tool {action.tool!r}; available: move, hold")
        self.step += 1
        self.sim_time_s += duration
        self.steps.append(
            EpisodeStepRecord(
                step=self.step,
                sim_time_s=round(self.sim_time_s, 9),
                action=action,
                info=self._trusted_info(message),
            )
        )
        self.frames.append((self.step, self.render_png()))
        return self._observation(None, message)

    def _select_keyframes(self) -> list[tuple[int, bytes]]:
        n, k = len(self.frames), max(self.keyframes, 0)
        if k == 0 or n == 0:
            return []
        if n <= k:
            return list(self.frames)
        if k == 1:
            return [self.frames[-1]]
        idx = sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})
        return [self.frames[i] for i in idx]

    def finish(self) -> EpisodeRecord:
        if self.record is not None:
            return self.record
        self.finished = True
        out = Path(self.artifacts_dir)
        frame_dir = out / "keyframes"
        frame_dir.mkdir(parents=True, exist_ok=True)
        saved: list[str] = []
        for step, png in self._select_keyframes():
            rel = f"keyframes/step_{step:04d}.png"
            (out / rel).write_bytes(png)
            saved.append(rel)
        reached = self.pos == self.goal
        progress = 1.0 - self.distance / self.start_distance if self.start_distance else 1.0
        record = EpisodeRecord(
            world_id=self.world_id,
            seed=self.seed,
            total_steps=self.step,
            sim_time_s=round(self.sim_time_s, 9),
            finished=True,
            metrics={
                "reached_goal": reached,
                "success": 1.0 if reached else 0.0,
                "progress": round(progress, 6),
                "final_distance": self.distance,
                "start_distance": self.start_distance,
                "final_position": list(self.pos),
                "goal": list(self.goal),
                "steps": self.step,
                "grid_size": self.grid_size,
            },
            frames_saved=saved,
            steps=self.steps,
        )
        write_episode_record(out, record)
        self.record = record
        return record


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


WORLD_CONFIG_ENV = "CHAMBER_WORLD_CONFIG"


def main(argv: list[str] | None = None) -> None:
    if os.environ.get(WORLD_CONFIG_ENV):
        # chamber/0.3: the task names its world (`world.entry`); run the generic lifecycle.
        from chamber.runtime import world_main

        preset = world_main.WorldPreset(name="dummy", module="chamber.runtime.dummy")
        world_main.main(argv, preset)
        return

    from chamber.runtime.server import serve
    from chamber.sdk.record import claim_process_secret

    claim_process_secret()  # Before anything else: pop the record secret, go non-dumpable.

    parser = argparse.ArgumentParser(prog="python -m chamber.runtime.dummy")
    parser.add_argument("--port", type=int, default=None, help="0 = OS-assigned port")
    parser.add_argument("--seed", type=int, default=int(os.environ.get("CHAMBER_SEED", "0")))
    parser.add_argument("--artifacts-dir", default=None)
    parser.add_argument("--grid-size", type=int, default=5)
    parser.add_argument(
        "--max-steps",
        type=int,
        # The active track's `max_steps` override (`$CHAMBER_TRACKS`) wins over the task's.
        default=effective_max_steps(int(os.environ.get("CHAMBER_MAX_STEPS", "50"))),
    )
    parser.add_argument(
        "--blind",
        action=argparse.BooleanOptionalAction,
        default=_env_bool("CHAMBER_BLIND", True),
    )
    parser.add_argument(
        "--reset-budget", type=int, default=int(os.environ.get("CHAMBER_RESET_BUDGET", "0"))
    )
    parser.add_argument("--keyframes", type=int, default=4)
    args = parser.parse_args(argv)

    world = DummyWorld(
        seed=args.seed,
        grid_size=args.grid_size,
        max_steps=args.max_steps,
        blind=args.blind,
        keyframes=args.keyframes,
        artifacts_dir=args.artifacts_dir,
    )
    serve(
        world,
        port=resolve_world_port(args.port),
        reset_budget=args.reset_budget,
        default_seed=args.seed,
    )


if __name__ == "__main__":
    main()
