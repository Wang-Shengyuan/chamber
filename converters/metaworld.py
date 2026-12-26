"""Meta-World 3 MT1 (MuJoCo, Sawyer) -> the chamber/0.4 `metaworld` suite.

    python -m converters metaworld --out benchmarks

Each task is a Tier-0 native scene (`world/scene.yaml`) in Meta-World's frame (Sawyer base
at the origin, table top at z = 0) driven by the standard `osc_position` controller
(Meta-World's `dx dy dz gripper`, 1 cm per unit per step at 80 Hz). `mujoco@3.2`'s built-in
`MujocoNativeWorld` runs it (no pack, no `entry`) and `chamber.runtime.verify_runner`
grades the scene's declarative `success:` (`distance_lt` for reach, `joint_gt` on the
button travel for button-press) with no `verify/checks.py`. The oracle
(`solution/solve.sh`) drives the hand through the task's waypoints.
"""

from dataclasses import dataclass

from converters.base import Converter, SuiteSpec, TaskSpec, plain, str_list

UPSTREAM_REF = "metaworld==3.0.0"
HAND_INIT = (0.0, 0.6, 0.2)
SUITE = SuiteSpec(
    name="metaworld",
    description="Meta-World MT1 (MuJoCo, Sawyer): single-skill manipulation tasks as "
    "native chamber/0.4 scenes.",
    kind="world",
    engines=("mujoco@3.2",),
    default_agent="policy",
)


def num(value: float) -> str:
    """A YAML / Python number: shortest round-trip, never `-0`."""
    return repr(round(float(value), 6) + 0.0)


def vec(values: tuple[float, ...]) -> str:
    return "[" + ", ".join(num(v) for v in values) + "]"


def point(values: tuple[float, ...]) -> str:
    return "(" + ", ".join(num(v) for v in values) + ")"


@dataclass(frozen=True)
class MetaWorldTask:
    name: str  # `<suite>/<task>`
    env_name: str  # metaworld.MT1(env_name)
    title: str  # instruction.md heading after "Meta-World: "
    instruction: str  # language instruction (no trailing period)
    scene: str  # scene template under templates/metaworld/
    reward_keys: tuple[str, ...]
    waypoints: tuple[tuple[float, float, float], ...]  # the oracle's hand path
    oracle_story: str
    scene_params: tuple[tuple[str, str], ...] = ()
    gripper: float = -1.0
    max_steps: int = 500


GOAL = (-0.1, 0.8, 0.2)
# button-press-v3: like Meta-World's button, the red cap sticks out of the yellow box (front
# face y = 0.79, box face y = 0.86) and slides 4 cm along +y. The cap is centred on the
# joint's handle, so real MuJoCo composes it as the moving part (`joint_riders`) and the
# palm (which leads the composed gripper by PALM_REACH along y) presses it in before it
# can reach the box. The reference backend drives the joint while the hand is within
# `reach` of the handle: the cap's half depth plus PALM_REACH, i.e. from first contact.
CAP_HALF = (0.02, 0.035, 0.02)
CAP = (0.0, 0.79 + CAP_HALF[1], 0.115)
TRAVEL = 0.04
HANDLE = CAP
PALM_REACH = 0.04
REACH = CAP_HALF[1] + PALM_REACH

TASKS = (
    MetaWorldTask(
        name="metaworld/reach",
        env_name="reach-v3",
        title="reach the red sphere",
        instruction="move the gripper fingertips onto the small red sphere floating above "
        "the table",
        scene="metaworld/reach.scene.yaml.tmpl",
        reward_keys=("success",),
        waypoints=(GOAL,),
        oracle_story="move the hand straight onto the red goal sphere, then finish.",
        scene_params=(("goal", vec(GOAL)),),
    ),
    MetaWorldTask(
        name="metaworld/button-press",
        env_name="button-press-v3",
        title="press the button",
        instruction="press the red button on the yellow box all the way in with the gripper",
        scene="metaworld/button-press.scene.yaml.tmpl",
        reward_keys=("success", "button_touched"),
        waypoints=((0.0, 0.74, 0.115), (0.0, 0.789, 0.115)),
        oracle_story="line the closed gripper up in front of the red button, then push it "
        "all the way in (+y).",
        scene_params=(
            ("cap", vec(CAP)),
            ("cap_size", vec(CAP_HALF)),
            ("handle", vec(HANDLE)),
            ("reach", num(REACH)),
            ("travel", num(TRAVEL)),
            ("press_depth", num(TRAVEL - 0.005)),
        ),
        gripper=1.0,
    ),
)


def spec(t: MetaWorldTask) -> TaskSpec:
    files = {
        "task.toml": "metaworld/task.toml.tmpl",
        "instruction.md": "metaworld/instruction.md.tmpl",
        "world/scene.yaml": t.scene,
        "solution/solve.sh": "metaworld/solve.sh.tmpl",
    }
    params = {
        "name": plain(t.name),
        "description": plain(f"Meta-World {t.env_name} (Sawyer, MT1 task 0): {t.instruction}."),
        "upstream_ref": UPSTREAM_REF,
        "env_name": plain(t.env_name),
        "title": plain(t.title),
        "instruction_sentence": plain(t.instruction[0].upper() + t.instruction[1:] + "."),
        "max_steps": t.max_steps,
        "reward_keys": str_list(t.reward_keys),
        "hand_init": vec(HAND_INIT),
        "waypoints": "[" + ", ".join(point(w) for w in t.waypoints) + "]",
        "gripper": num(t.gripper),
        "oracle_story": plain(t.oracle_story),
        **dict(t.scene_params),
    }
    return TaskSpec(t.name, files, params)


class MetaWorldConverter(Converter):
    name = "metaworld"

    def tasks(self) -> dict[str, TaskSpec]:
        return {t.name: spec(t) for t in TASKS}

    def suites(self) -> dict[str, SuiteSpec]:
        return {SUITE.name: SUITE}
