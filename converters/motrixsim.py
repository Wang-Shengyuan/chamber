"""MotrixSim 1.0 quadruped tasks -> the chamber/0.4 `motrixsim` suite.

    python -m converters motrixsim --out benchmarks

Tier 0: each task is a declarative `world/scene.yaml` on Chamber's native (GPU-vectorized)
MotrixSim world (`motrixsim@1.0`, `unitree_go2` + `joint_pos`): Tier-1 triggers latch the
two diagonal strides of a trot, `stages:` give partial credit and `success:` requires a
square upright stance after them (no pack, no `verify/checks.py`), with a closed-loop
oracle `solution/solve.sh`.
"""

from dataclasses import dataclass

from converters.base import Converter, SuiteSpec, TaskSpec, plain, str_list

SUITE = SuiteSpec(
    name="motrixsim",
    description="MotrixSim 1.0 (Rust multibody, MJCF) Unitree Go2 quadruped locomotion on "
    "Chamber's native vectorized MotrixSim world.",
    kind="world",
    engines=("motrixsim@1.0",),
    default_agent="policy",
)
REWARD_KEYS = ("success", "first_stride", "second_stride")
FILES = {
    "task.toml": "motrixsim/task.toml.tmpl",
    "instruction.md": "motrixsim/instruction.md.tmpl",
    "world/scene.yaml": "motrixsim/scene.yaml.tmpl",
    "solution/solve.sh": "motrixsim/solve.sh.tmpl",
}
LEGS = ("FR", "FL", "RR", "RL")
STAND = {"hip": 0.0, "thigh": 0.8, "calf": -1.5}  # the `unitree_go2` home pose


@dataclass(frozen=True)
class TrotTask:
    name: str
    source_task: str
    headline: str
    swing_thigh: float = 0.55  # a swing leg's thigh is below this (swung forward) ...
    swing_calf: float = -1.8  # ... and its calf folded below this (foot lifted)
    stance_thigh: float = 0.95  # a stance leg's thigh is above this (swept back)
    tol: float = 0.1
    max_steps: int = 300


TASKS = (TrotTask("motrixsim/quadruped-walk", "unitree_go2/walk-forward", "Unitree Go2 trot"),)


def _lines(preds: list[str], indent: int) -> str:
    return "\n".join(f"{' ' * indent}- {p}" for p in preds)


def stride(t: TrotTask, swing: tuple[str, str]) -> list[str]:
    """One diagonal stride: the `swing` legs forward and folded, the other pair swept back."""
    preds = []
    for leg in LEGS:
        if leg in swing:
            preds += [
                f"joint_lt({leg}_thigh_joint, {t.swing_thigh:g})",
                f"joint_lt({leg}_calf_joint, {t.swing_calf:g})",
            ]
        else:
            preds.append(f"joint_gt({leg}_thigh_joint, {t.stance_thigh:g})")
    return preds


def stand(t: TrotTask) -> list[str]:
    return [
        f"{op}({leg}_{part}_joint, {q + sign * t.tol:g})"
        for leg in LEGS
        for part, q in STAND.items()
        for op, sign in (("joint_gt", -1), ("joint_lt", 1))
    ]


def spec(t: TrotTask) -> TaskSpec:
    params = {
        "name": plain(t.name),
        "description": plain(
            f"MotrixSim 1.0 (Rust multibody, MJCF): {t.headline}, step a 12-DoF Unitree Go2 "
            "through two diagonal trot strides and back to a square upright stance with joint "
            "position control."
        ),
        "source_task": plain(t.source_task),
        "headline": plain(t.headline),
        "max_steps": int(t.max_steps),
        "reward_keys": str_list(REWARD_KEYS),
        "swing_thigh": f"{t.swing_thigh:g}",
        "swing_calf": f"{t.swing_calf:g}",
        "stance_thigh": f"{t.stance_thigh:g}",
        "tol": f"{t.tol:g}",
        "stride_a": _lines(stride(t, ("FR", "RL")), 8),
        "stride_b": _lines(stride(t, ("FL", "RR")), 8),
        "stand": _lines(stand(t), 4),
    }
    return TaskSpec(t.name, FILES, params)


class MotrixSimConverter(Converter):
    name = "motrixsim"

    def tasks(self) -> dict[str, TaskSpec]:
        return {t.name: spec(t) for t in TASKS}

    def suites(self) -> dict[str, SuiteSpec]:
        return {SUITE.name: SUITE}
