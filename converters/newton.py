"""Newton 1.0 cable-routing tasks -> the chamber/0.4 `newton` suite.

    python -m converters newton --out benchmarks

Tier 0: each task is a declarative `world/scene.yaml` on Chamber's native (GPU-vectorized)
Newton world (`newton@1.0`, `planar_pusher` + `planar_push`): a Tier-1 trigger latches the
clip, ordered `stages:` give partial credit and `success:` grades the final state (no pack,
no `verify/checks.py`), with a closed-loop oracle `solution/solve.sh`.
"""

from dataclasses import dataclass

from converters.base import Converter, SuiteSpec, TaskSpec, plain, str_list

SUITE = SuiteSpec(
    name="newton",
    description="Newton 1.0 (GPU Warp physics) cable routing on Chamber's native vectorized "
    "Newton world.",
    kind="world",
    engines=("newton@1.0",),
    default_agent="policy",
)
REWARD_KEYS = ("cable_grasped", "routed_clip", "success")  # the scene's stages, then success
FILES = {
    "task.toml": "newton/task.toml.tmpl",
    "instruction.md": "newton/instruction.md.tmpl",
    "world/scene.yaml": "newton/scene.yaml.tmpl",
    "solution/solve.sh": "newton/solve.sh.tmpl",
}


@dataclass(frozen=True)
class CableTask:
    name: str
    source_task: str
    headline: str
    max_speed: float = 0.2
    goal_radius: float = 0.025
    max_steps: int = 150


TASKS = (
    CableTask("newton/cable-route", "cable-routing/single-clip", "route a cable through a clip"),
)


def spec(t: CableTask) -> TaskSpec:
    params = {
        "name": plain(t.name),
        "description": plain(
            f"Newton 1.0 (GPU Warp physics): {t.headline}, a three-stage cable routing task "
            "with a planar pusher."
        ),
        "source_task": plain(t.source_task),
        "headline": plain(t.headline),
        "max_steps": int(t.max_steps),
        "reward_keys": str_list(REWARD_KEYS),
        "max_speed": f"{t.max_speed:g}",
        "goal_radius": f"{t.goal_radius:g}",
        "goal_size_cm": f"{2 * t.goal_radius * 100:g}",
    }
    return TaskSpec(t.name, FILES, params)


class NewtonConverter(Converter):
    name = "newton"

    def tasks(self) -> dict[str, TaskSpec]:
        return {t.name: spec(t) for t in TASKS}

    def suites(self) -> dict[str, SuiteSpec]:
        return {SUITE.name: SUITE}
