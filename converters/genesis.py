"""Genesis 0.2 pushing tasks -> the chamber/0.4 `genesis` suite.

    python -m converters genesis --out benchmarks

Tier 0: each task is a declarative `world/scene.yaml` on Chamber's native (GPU-vectorized)
Genesis world (`genesis@0.2`, `planar_pusher` + `planar_push`), graded by its ordered
`stages:` and final-state `success:` (no pack, no `verify/checks.py`), with a closed-loop
oracle `solution/solve.sh`.
"""

from dataclasses import dataclass

from converters.base import Converter, SuiteSpec, TaskSpec, plain, str_list

SUITE = SuiteSpec(
    name="genesis",
    description="Genesis 0.2 (GPU-batched physics) planar pushing on Chamber's native "
    "vectorized Genesis world.",
    kind="world",
    engines=("genesis@0.2",),
    default_agent="policy",
)
REWARD_KEYS = ("contact", "at_goal", "success")  # the scene's stages, then `success`
FILES = {
    "task.toml": "genesis/task.toml.tmpl",
    "instruction.md": "genesis/instruction.md.tmpl",
    "world/scene.yaml": "genesis/scene.yaml.tmpl",
    "solution/solve.sh": "genesis/solve.sh.tmpl",
}


@dataclass(frozen=True)
class PushTask:
    name: str
    source_task: str
    headline: str
    goal_radius: float = 0.02
    max_steps: int = 150


TASKS = (
    PushTask("genesis/deformable-push", "deformable-push/soft-block", "push a block onto a goal"),
)


def spec(t: PushTask) -> TaskSpec:
    params = {
        "name": plain(t.name),
        "description": plain(
            f"Genesis 0.2 (GPU-batched physics): {t.headline}, a two-stage planar "
            "pushing task with a disc pusher."
        ),
        "source_task": plain(t.source_task),
        "headline": plain(t.headline),
        "max_steps": int(t.max_steps),
        "reward_keys": str_list(REWARD_KEYS),
        "goal_radius": f"{t.goal_radius:g}",
    }
    return TaskSpec(t.name, FILES, params)


class GenesisConverter(Converter):
    name = "genesis"

    def tasks(self) -> dict[str, TaskSpec]:
        return {t.name: spec(t) for t in TASKS}

    def suites(self) -> dict[str, SuiteSpec]:
        return {SUITE.name: SUITE}
