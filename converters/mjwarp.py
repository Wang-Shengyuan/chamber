"""MuJoCo Warp humanoid tasks -> the chamber/0.4 `mjwarp` suite.

    python -m converters mjwarp --out benchmarks

Tier 0: each task is a declarative `world/scene.yaml` on Chamber's native (GPU-vectorized)
MuJoCo Warp world (`mjwarp@0.1`, `unitree_g1` + `joint_pos`): the episode starts in a
leaning posture and the stages / `success:` are joint-range predicates of a level stance
(no pack, no `verify/checks.py`), with a closed-loop oracle `solution/solve.sh`.
"""

from dataclasses import dataclass

from converters.base import Converter, SuiteSpec, TaskSpec, plain, str_list

SUITE = SuiteSpec(
    name="mjwarp",
    description="MuJoCo Warp (GPU-batched MuJoCo) Unitree G1 humanoid balance on Chamber's "
    "native vectorized MuJoCo Warp world.",
    kind="world",
    engines=("mjwarp@0.1",),
    default_agent="policy",
)
REWARD_KEYS = ("success", "ankles_level", "hips_level")
FILES = {
    "task.toml": "mjwarp/task.toml.tmpl",
    "instruction.md": "mjwarp/instruction.md.tmpl",
    "world/scene.yaml": "mjwarp/scene.yaml.tmpl",
    "solution/solve.sh": "mjwarp/solve.sh.tmpl",
}
ANKLES = ("left_ankle_pitch", "left_ankle_roll", "right_ankle_pitch", "right_ankle_roll")
HIPS = ("left_hip_pitch", "left_hip_roll", "right_hip_pitch", "right_hip_roll")
WAIST = ("waist_roll", "waist_pitch")


@dataclass(frozen=True)
class BalanceTask:
    name: str
    source_task: str
    headline: str
    # The leaning start posture: 29 joint angles in `unitree_g1` action order.
    lean: tuple[float, ...]
    tol: float = 0.05
    max_steps: int = 200


TASKS = (
    BalanceTask(
        "mjwarp/g1-balance",
        "unitree_g1/push-recovery",
        "Unitree G1 push recovery",
        lean=(
            *(-0.25, 0.12, 0.0, 0.3, 0.28, -0.1),  # left leg
            *(-0.2, -0.08, 0.0, 0.25, 0.22, 0.12),  # right leg
            *(0.0, 0.1, 0.15),  # waist yaw, roll, pitch
            *(0.0,) * 14,  # arms
        ),
    ),
)


def level(joints: tuple[str, ...], tol: float, indent: int) -> str:
    """Block-list YAML lines: each joint within `tol` of 0 rad."""
    pad = " " * indent
    return "\n".join(
        f"{pad}- {op}({j}_joint, {sign}{tol:g})"
        for j in joints
        for op, sign in (("joint_gt", "-"), ("joint_lt", ""))
    )


def spec(t: BalanceTask) -> TaskSpec:
    if len(t.lean) != 29:
        raise ValueError(f"{t.name}: the G1 start posture needs 29 joint angles")
    params = {
        "name": plain(t.name),
        "description": plain(
            f"MuJoCo Warp 0.1 (GPU-batched MuJoCo): {t.headline}, bring a 29-DoF Unitree G1 "
            "from a leaning posture back to a level upright stance with joint position control."
        ),
        "source_task": plain(t.source_task),
        "headline": plain(t.headline),
        "max_steps": int(t.max_steps),
        "reward_keys": str_list(REWARD_KEYS),
        "tol": f"{t.tol:g}",
        "lean": ",\n                 ".join(
            ", ".join(f"{q:g}" for q in part) for part in (t.lean[:12], t.lean[12:])
        ),
        "ankle_preds": level(ANKLES, t.tol, 8),
        "hip_preds": level(HIPS, t.tol, 8),
        "waist_preds": level(WAIST, t.tol, 4),
    }
    return TaskSpec(t.name, FILES, params)


class MJWarpConverter(Converter):
    name = "mjwarp"

    def tasks(self) -> dict[str, TaskSpec]:
        return {t.name: spec(t) for t in TASKS}

    def suites(self) -> dict[str, SuiteSpec]:
        return {SUITE.name: SUITE}
