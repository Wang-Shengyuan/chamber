"""ManiSkill3 tabletop tasks -> the chamber/0.4 `maniskill3` suite (`maniskill3@3.0`).

    python -m converters.maniskill3 --out benchmarks [--task NAME]

Each task is a zero-pack, Tier-0 declarative world: `task.toml` names the engine, the
`franka_panda` robot and the `osc_position` controller (ManiSkill3's `pd_ee_delta_pos`);
`world/scene.yaml` declares the cube, the goal region, ManiSkill3's walnut `table.glb`
(`mesh:`), `lighting:`, `rendering:` (the `minimal` shader, black sky, tiled floor, goal
sphere), the cameras and the declarative
`stages:` / `success:` that `chamber.runtime.verify_runner` grades (no `verify/checks.py`).
`ManiSkill3NativeWorld` runs the scene on SAPIEN 3 when it is installed, else on the
deterministic reference backend. `solution/solve.sh` is a closed-loop oracle that reads only
the agent-visible end-effector pose and the layout given in `instruction.md`.
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from converters.base import Converter, SuiteSpec, TaskSpec, plain, str_list

ENGINE = "maniskill3@3.0"
SUITE = SuiteSpec(
    name="maniskill3",
    description="ManiSkill3 (SAPIEN 3) tabletop manipulation with a Franka Panda: native "
    "chamber/0.4 scenes with declarative success.",
    kind="world",
    engines=(ENGINE,),
    default_agent="policy",
)

Vec = tuple[float, ...]


def vec(v: Vec) -> str:
    """A YAML / Python flow list of numbers, e.g. `[0.02, -0.03, 0.02]`."""
    return "[" + ", ".join(f"{float(x):.8g}" for x in v) + "]"


@dataclass(frozen=True)
class ManiSkill3Task:
    name: str  # <suite>/<task>
    env_id: str  # upstream gym id
    template: str  # per-task scene / oracle templates under templates/maniskill3/<template>/
    title: str  # instruction.md heading after "ManiSkill3: "
    instruction: str  # language instruction (no trailing period)
    layout: str  # instruction.md paragraph: where things are (may span lines)
    reward_keys: tuple[str, ...]
    positions: dict[str, Vec]  # scene / oracle coordinates, quaternions, joints (`{{<key>}}`)
    max_steps: int


TASKS = (
    ManiSkill3Task(
        name="maniskill3/pick-cube",
        env_id="PickCube-v1",
        template="pick-cube",
        title="pick the cube up into the goal",
        instruction="Pick up the red cube and hold it inside the green goal",
        # `gym.make("PickCube-v1").reset(seed=0)` on mani-skill 3.0.1.
        layout=(
            "A red 4 cm cube rests on the table with its centre at (-0.0007, 0.0536, 0.02),\n"
            "turned 110.7 degrees about z. The goal, a green 2 cm sphere marking a 5 cm box, is\n"
            "centred at (0.0268, -0.002, 0.2889) in the air above the table (as in ManiSkill3,\n"
            "only `render_camera` draws it). The tool point starts at (0.0123, 0.038, 0.1822)\n"
            "with the gripper open."
        ),
        reward_keys=("success", "grasped_cube", "lifted_cube"),
        positions={
            "cube_pos": (-0.0007487, 0.0536444, 0.02),
            "cube_quat": (0.5687612, 0.0, 0.0, 0.8225027),
            "goal_pos": (0.0268157, -0.0019813, 0.2889335),
            "ee_start": (0.0122535, 0.0380113, 0.1821522),
            "robot_joints": (
                *(0.035281, 0.4007022, 0.0195748, -1.9186776, 0.0373512, 2.3366489, 0.8043999),
                *(0.04, 0.04),
            ),
        },
        max_steps=100,
    ),
    ManiSkill3Task(
        name="maniskill3/push-cube",
        env_id="PushCube-v1",
        template="push-cube",
        title="push the cube onto the target",
        instruction="Push the blue cube along the table until it sits on the red target",
        layout=(
            "A blue 4 cm cube rests on the table with its centre at (-0.1, 0, 0.02). The red\n"
            "target is a 14 cm square on the table centred at (0.1, 0). The tool point starts\n"
            "behind the cube at (-0.2, 0, 0.02), at the cube's height, with the gripper open."
        ),
        reward_keys=("success",),
        positions={
            "cube_pos": (-0.1, 0.0, 0.02),
            "goal_pos": (0.1, 0.0, 0.02),
            "ee_start": (-0.2, 0.0, 0.02),
        },
        max_steps=80,
    ),
)


def spec(t: ManiSkill3Task) -> TaskSpec:
    files = {
        "task.toml": "maniskill3/task.toml.tmpl",
        "instruction.md": "maniskill3/instruction.md.tmpl",
        "world/scene.yaml": f"maniskill3/{t.template}/scene.yaml.tmpl",
        "solution/solve.sh": f"maniskill3/{t.template}/solve.sh.tmpl",
    }
    description = (
        f"ManiSkill3 {t.env_id} (Franka Panda, SAPIEN 3, osc_position): "
        f"{t.instruction[0].lower()}{t.instruction[1:]}."
    )
    params = {
        "name": plain(t.name),
        "description": plain(description),
        "env_id": plain(t.env_id),
        "title": plain(t.title),
        "instruction": plain(t.instruction),
        "layout": t.layout,
        "reward_keys": str_list(t.reward_keys),
        "max_steps": int(t.max_steps),
        **{key: vec(v) for key, v in t.positions.items()},
    }
    return TaskSpec(t.name, files, params)


class ManiSkill3Converter(Converter):
    name = "maniskill3"

    def tasks(self) -> dict[str, TaskSpec]:
        return {t.name: spec(t) for t in TASKS}

    def suites(self) -> dict[str, SuiteSpec]:
        return {SUITE.name: SUITE}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m converters.maniskill3",
        description="Render the ManiSkill3 benchmark suite (chamber/0.4 task dirs).",
    )
    parser.add_argument("--out", required=True, type=Path, help="parent dir of the suite")
    parser.add_argument("--task", help="only this task (default: all)")
    args = parser.parse_args(argv)
    conv = ManiSkill3Converter()
    names = [n for n in conv.tasks() if args.task in (None, n)]
    if not names:
        parser.error(f"no task {args.task!r}; have {sorted(conv.tasks())}")
    args.out.mkdir(parents=True, exist_ok=True)
    conv.write_suite(SUITE.name, args.out)
    for name in names:
        result = conv.write(name, args.out)
        print(f"maniskill3: {result.task_dir} {result.engine_lock}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
