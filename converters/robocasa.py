"""RoboCasa (MuJoCo, PandaOmron) composite kitchen tasks -> the chamber/0.4 `robocasa` suite.

    python -m converters robocasa --out benchmarks

Each task is a Tier-1 native scene (`world/scene.yaml`): the kitchen fixtures the task uses
(counter, microwave / cabinet / coffee machine) as fixed bodies and AABB regions, their
doors and buttons as scene `joints`, appliance logic as declarative `triggers:` (e.g. the
microwave turns on when its start button is pressed with the door closed), RoboCasa's
ordered subgoals as `stages:` and its success criterion as `success:`. `mujoco@3.2`'s
built-in `MujocoNativeWorld` runs it with the standard `panda_omron` robot and `mobile_ee`
controller (no pack, no `entry`); `chamber.runtime.verify_runner` grades `success` and
every stage from the signed record (no `verify/checks.py`). The oracle
(`solution/solve.sh`) drives the base along the counter and the arm through a scripted
plan that reaches every stage.

The native scene models only the fixtures the task touches, so it does not mount RoboCasa's
`robocasa-kitchen-assets` (tens of GB of textures and object meshes).
"""

from dataclasses import dataclass

from converters.base import Converter, SuiteSpec, TaskSpec, plain, str_list

# RoboCasa git commit (robocasa 1.0.1): the source `upstream_ref`.
ROBOCASA_REF = "8471065"
SUITE = SuiteSpec(
    name="robocasa",
    description="RoboCasa (MuJoCo, PandaOmron): long-horizon mobile manipulation in a "
    "kitchen, with declarative appliance triggers and ordered stages.",
    kind="world",
    engines=("mujoco@3.2",),
    default_agent="policy",
)
OPEN, CLOSE = "OPEN", "CLOSE"


def num(value: float) -> str:
    """A Python number: shortest round-trip, never `-0`."""
    return repr(round(float(value), 6) + 0.0)


@dataclass(frozen=True)
class Step:
    """One oracle plan step: `base` to x, `move` the end effector to a point, or `hold`."""

    op: str
    target: float | tuple[float, float, float] | None
    gripper: str

    def line(self) -> str:
        if self.op == "base":
            target = num(self.target)  # type: ignore[arg-type]
        elif self.op == "move":
            target = "(" + ", ".join(num(v) for v in self.target) + ")"  # type: ignore[union-attr]
        else:
            target = "None"
        return f'    ("{self.op}", {target}, {self.gripper}),\n'


def base(x: float, gripper: str) -> Step:
    return Step("base", x, gripper)


def move(x: float, y: float, z: float, gripper: str) -> Step:
    return Step("move", (x, y, z), gripper)


def hold(gripper: str) -> Step:
    return Step("hold", None, gripper)


@dataclass(frozen=True)
class RoboCasaTask:
    name: str  # `<suite>/<task>`
    env_name: str  # RoboCasa composite env class
    upstream_file: str  # under robocasa/environments/kitchen/composite/
    instruction: str  # RoboCasa's `ep_meta["lang"]` with the sampled object generalized
    headline: str
    stages: tuple[tuple[str, str], ...]  # (stage name = reward key, plain-language story)
    oracle_story: str
    plan: tuple[Step, ...]
    layout_id: int = 1
    style_id: int = 1
    max_steps: int = 1000

    @property
    def slug(self) -> str:
        return self.name.split("/", 1)[1]


TASKS = (
    RoboCasaTask(
        name="robocasa/microwave-thawing",
        env_name="MicrowaveThawing",
        upstream_file="defrosting_food/microwave_thawing.py",
        instruction="Pick the food from the counter and place it in the microwave. "
        "Then turn on the microwave.",
        headline="defrost food in the microwave",
        stages=(
            ("microwave_opened", "open the closed microwave door"),
            ("food_grasped", "grasp the food"),
            ("food_in_microwave", "put it inside the microwave"),
            ("microwave_closed", "close the door"),
            ("microwave_on", "press the start button"),
        ),
        oracle_story="drive to the microwave, pull its door open, put the food inside, "
        "push the door shut and press the start button.",
        plan=(
            base(0.7, OPEN),
            move(1.12, 0.62, 1.2, OPEN),  # above the door handle
            move(1.12, 0.62, 1.0, OPEN),
            move(1.12, 0.52, 1.0, OPEN),  # pull the handle 10 cm: door open
            move(1.12, 0.52, 1.2, OPEN),
            move(0.55, 0.62, 1.1, OPEN),  # above the food
            move(0.55, 0.62, 0.925, OPEN),
            hold(CLOSE),
            move(0.55, 0.62, 1.0, CLOSE),
            move(0.98, 0.5, 1.0, CLOSE),  # in front of the microwave
            move(0.98, 0.8, 1.0, CLOSE),
            move(0.98, 0.8, 0.925, CLOSE),
            hold(OPEN),
            move(0.98, 0.8, 1.05, OPEN),
            move(0.98, 0.5, 1.05, OPEN),
            move(1.12, 0.52, 1.2, OPEN),  # behind the open door's handle
            move(1.12, 0.52, 1.0, OPEN),
            move(1.12, 0.64, 1.0, OPEN),  # push it shut
            move(1.12, 0.64, 1.2, OPEN),
            move(1.24, 0.62, 1.2, OPEN),  # above the start button
            move(1.24, 0.62, 0.98, OPEN),
            move(1.24, 0.665, 0.98, OPEN),  # press it
            move(1.24, 0.665, 1.2, OPEN),
        ),
    ),
    RoboCasaTask(
        name="robocasa/prepare-coffee",
        env_name="PrepareCoffee",
        upstream_file="brewing/prepare_coffee.py",
        instruction="Pick the mug from the cabinet, place it under the coffee machine "
        "dispenser, and press the start button.",
        headline="brew coffee into a mug from the cabinet",
        stages=(
            ("mug_grasped", "grasp the mug in the open cabinet"),
            ("mug_under_dispenser", "place it under the dispenser"),
            ("machine_on", "press the start button with the mug in place"),
        ),
        oracle_story="take the mug off the cabinet shelf, drive to the coffee machine, set "
        "the mug in the drip area and press the start button.",
        plan=(
            move(0.0, 0.45, 1.45, OPEN),  # into the cabinet, above the mug
            move(0.0, 0.75, 1.45, OPEN),
            move(0.0, 0.75, 1.27, OPEN),
            hold(CLOSE),
            move(0.0, 0.75, 1.45, CLOSE),
            move(0.0, 0.4, 1.45, CLOSE),
            move(0.0, 0.4, 1.1, CLOSE),
            base(1.05, CLOSE),
            move(1.05, 0.73, 1.1, CLOSE),  # under the dispenser head
            move(1.05, 0.73, 0.96, CLOSE),
            hold(OPEN),
            move(1.05, 0.73, 1.08, OPEN),
            move(1.05, 0.5, 1.08, OPEN),
            move(1.15, 0.55, 1.28, OPEN),  # in front of the start button
            move(1.15, 0.625, 1.28, OPEN),  # press it
            move(1.15, 0.5, 1.28, OPEN),
        ),
        max_steps=800,
    ),
)


def spec(t: RoboCasaTask) -> TaskSpec:
    keys = [key for key, _ in t.stages]
    if len(set(keys)) != len(keys) or "success" in keys:
        raise ValueError(f"{t.name}: stage keys must be unique and not `success`")
    files = {
        "task.toml": "robocasa/task.toml.tmpl",
        "instruction.md": "robocasa/instruction.md.tmpl",
        "world/scene.yaml": f"robocasa/{t.slug}.scene.yaml.tmpl",
        "solution/solve.sh": "robocasa/solve.sh.tmpl",
    }
    description = (
        f"RoboCasa {t.env_name} (MuJoCo, PandaOmron, kitchen layout {t.layout_id} / style "
        f"{t.style_id}): {t.headline}, a {len(t.stages)}-stage long-horizon task."
    )
    params = {
        "name": plain(t.name),
        "description": plain(description),
        "upstream_ref": ROBOCASA_REF,
        "env_name": plain(t.env_name),
        "upstream_file": plain(t.upstream_file),
        "layout_id": t.layout_id,
        "style_id": t.style_id,
        "max_steps": t.max_steps,
        "reward_keys": str_list(["success", *keys]),
        "instruction": plain(t.instruction),
        "headline": plain(t.headline),
        "stage_story": plain(", then ".join(story for _, story in t.stages)),
        "oracle_story": plain(t.oracle_story),
        "plan": "".join(step.line() for step in t.plan),
    }
    return TaskSpec(t.name, files, params)


class RoboCasaConverter(Converter):
    name = "robocasa"

    def tasks(self) -> dict[str, TaskSpec]:
        return {t.name: spec(t) for t in TASKS}

    def suites(self) -> dict[str, SuiteSpec]:
        return {SUITE.name: SUITE}
