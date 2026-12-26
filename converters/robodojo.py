"""RoboDojo (dual ARX X5 on Isaac Sim) -> the chamber/0.4 `robodojo` suite.

    python -m converters robodojo --out benchmarks

Tier 0: each task is a declarative `world/scene.yaml` on Chamber's native Isaac Sim world
(`isaacsim@5.1`, `arx_x5_dual` + `bimanual_ee`), graded by its `success:` / `stages:` (no
pack, no `verify/checks.py`), with a closed-loop oracle `solution/solve.sh`. Its
`scene_file` is the RoboDojo eval layout in the read-only `robodojo-repo` asset, which
`chamber.engines.isaacsim.usd_loader` loads as the original USD scene on Isaac Sim, with
RoboDojo EvalEnv's lights and RTX settings declared in `scene.yaml` (`lighting:` /
`rendering:`).
"""

import json
from dataclasses import dataclass

from converters.base import Converter, SuiteSpec, TaskSpec, plain, str_list

# RoboDojo-Benchmark git commit the task layouts come from.
ROBODOJO_REF = "2424484"
# The pinned RoboDojo checkout, a read-only scene asset (host: $CHAMBER_ASSET_ROBODOJO_REPO).
ROBODOJO_ASSET = "robodojo-repo"
SUITE = SuiteSpec(
    name="robodojo",
    description="RoboDojo dual-arm ARX X5 tabletop manipulation on Chamber's native "
    "Isaac Sim 5.1 world.",
    kind="world",
    engines=("isaacsim@5.1",),
    default_agent="policy",
)
FILES = {
    "task.toml": "robodojo/task.toml.tmpl",
    "instruction.md": "robodojo/instruction.md.tmpl",
    "world/scene.yaml": "robodojo/scene.yaml.tmpl",
    "solution/solve.sh": "robodojo/solve.sh.tmpl",
}


@dataclass(frozen=True)
class PickupTask:
    name: str
    source_task: str  # RoboDojo task / eval layout id
    pepper_pos: tuple[float, float, float]
    pepper_quat: tuple[float, float, float, float]
    layout: str  # RoboDojo eval layout in the `robodojo-repo` asset
    lift_m: float = 0.1
    max_steps: int = 200


TASKS = (
    PickupTask(
        "robodojo/general-pickup",
        "general_pickup/33",
        (-0.04278, -0.08311, 0.79379),
        (0.99132, -0.01557, -0.00786, -0.13033),
        "Assets/Eval_Layout/RoboDojo/arx_x5/0/general_pickup_33.json",
    ),
)


def spec(t: PickupTask) -> TaskSpec:
    params = {
        "name": plain(t.name),
        "description": plain(
            f"RoboDojo {t.source_task.split('/')[0]} (dual ARX X5, Isaac Sim 5.1): pick up the "
            f"red bell pepper from a cluttered table and lift it more than {t.lift_m * 100:g} cm."
        ),
        "upstream_ref": ROBODOJO_REF,
        "asset": ROBODOJO_ASSET,
        "source_task": plain(t.source_task),
        "max_steps": int(t.max_steps),
        "reward_keys": str_list(["success", "grasped_pepper"]),
        "pepper_pos": json.dumps(list(t.pepper_pos)),
        "pepper_quat": json.dumps(list(t.pepper_quat)),
        "scene_file": f"@{ROBODOJO_ASSET}/{t.layout}",
        "lift_m": f"{t.lift_m:g}",
        "lift_cm": f"{t.lift_m * 100:g}",
    }
    return TaskSpec(t.name, FILES, params)


class RoboDojoConverter(Converter):
    name = "robodojo"

    def tasks(self) -> dict[str, TaskSpec]:
        return {t.name: spec(t) for t in TASKS}

    def suites(self) -> dict[str, SuiteSpec]:
        return {SUITE.name: SUITE}
