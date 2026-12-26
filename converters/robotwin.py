"""RoboTwin 2.0 bimanual tasks -> the chamber/0.4 `robotwin` suite (on `maniskill3@3.0`).

    python -m converters.robotwin --out benchmarks [--task NAME]

Each task is a zero-pack, Tier-0 declarative world on the built-in ManiSkill3 / SAPIEN 3
engine: `task.toml` names the `aloha_dual` robot and the `bimanual_ee` controller (left arm
`robot0`, right arm `robot1`), a head camera plus one wrist camera per arm, each at its own
resolution (`observe.camera_hw`), and the ordered stage reward keys (`verify.stages`).
`world/scene.yaml` declares the block, the target region and the ordered `stages:` /
`success:` predicates that `chamber.runtime.verify_runner` grades (no `verify/checks.py`).
Which arm holds the block is read from the end-effector bodies of the world state: a
grasped block more than `far` metres from one arm's end effector is held by the other.
`solution/solve.sh` is a closed-loop oracle over the agent-visible end-effector poses.
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from converters.base import Converter, SuiteSpec, TaskSpec, plain, str_list

ENGINE = "maniskill3@3.0"
SUITE = SuiteSpec(
    name="robotwin",
    description="RoboTwin 2.0 (SAPIEN 3, ALOHA dual-arm) bimanual manipulation: native "
    "chamber/0.4 scenes with ordered declarative stages.",
    kind="world",
    engines=(ENGINE,),
    default_agent="policy",
)

Vec = tuple[float, ...]


def vec(v: Vec) -> str:
    """A YAML / Python flow list of numbers, e.g. `[0, 0.22, 0.025]`."""
    return "[" + ", ".join(f"{float(x):g}" for x in v) + "]"


@dataclass(frozen=True)
class HandoverTask:
    name: str  # <suite>/<task>
    source_task: str  # upstream RoboTwin task
    headline: str
    stages: tuple[tuple[str, str], ...]  # (reward key, story), in order
    block_half: float = 0.025
    block_start: Vec = (0.0, 0.22)
    handover: Vec = (0.0, 0.0)  # where the left arm sets the block down for the right arm
    target: Vec = (0.0, -0.22)
    target_half: float = 0.04
    far: float = 0.1  # a grasped block this far from one end effector is in the other
    max_steps: int = 200


TASKS = (
    HandoverTask(
        name="robotwin/bimanual-handover",
        source_task="handover_block",
        headline="bimanual block handover",
        stages=(
            ("left_grasp", "grasp the block with the left arm"),
            ("handover", "hand it over to the right arm"),
            ("right_place", "release it on the target with the right arm"),
        ),
    ),
)


def spec(t: HandoverTask) -> TaskSpec:
    keys = [key for key, _ in t.stages]
    if len(set(keys)) != len(keys) or "success" in keys:
        raise ValueError(f"{t.name}: stage keys must be unique and must not be `success`")
    files = {
        "task.toml": "robotwin/task.toml.tmpl",
        "instruction.md": "robotwin/instruction.md.tmpl",
        "world/scene.yaml": "robotwin/scene.yaml.tmpl",
        "solution/solve.sh": "robotwin/solve.sh.tmpl",
    }
    description = (
        f"RoboTwin 2.0 {t.source_task} (ALOHA dual-arm, SAPIEN 3): {t.headline}, a "
        f"{len(keys)}-stage task where the left arm hands a block to the right arm."
    )
    z = t.block_half
    params = {
        "name": plain(t.name),
        "description": plain(description),
        "source_task": plain(t.source_task),
        "headline": plain(t.headline),
        "reward_keys": str_list(["success", *keys]),
        "stages": str_list(keys),
        "stage_story": plain(", then ".join(story for _, story in t.stages)),
        "max_steps": int(t.max_steps),
        "block_size": f"{2 * t.block_half * 100:g}",
        "block_half": vec((z, z, z)),
        "block_pos": vec((*t.block_start, z)),
        "handover_pos": vec((*t.handover, z)),
        "target_pos": vec((*t.target, z)),
        "target_size": vec((t.target_half, t.target_half, z + 0.005)),
        "target_cm": f"{2 * t.target_half * 100:g}",
        "far": f"{t.far:g}",
    }
    return TaskSpec(t.name, files, params)


class RoboTwinConverter(Converter):
    name = "robotwin"

    def tasks(self) -> dict[str, TaskSpec]:
        return {t.name: spec(t) for t in TASKS}

    def suites(self) -> dict[str, SuiteSpec]:
        return {SUITE.name: SUITE}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m converters.robotwin",
        description="Render the RoboTwin benchmark suite (chamber/0.4 task dirs).",
    )
    parser.add_argument("--out", required=True, type=Path, help="parent dir of the suite")
    parser.add_argument("--task", help="only this task (default: all)")
    args = parser.parse_args(argv)
    conv = RoboTwinConverter()
    names = [n for n in conv.tasks() if args.task in (None, n)]
    if not names:
        parser.error(f"no task {args.task!r}; have {sorted(conv.tasks())}")
    args.out.mkdir(parents=True, exist_ok=True)
    conv.write_suite(SUITE.name, args.out)
    for name in names:
        result = conv.write(name, args.out)
        print(f"robotwin: {result.task_dir} {result.engine_lock}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
