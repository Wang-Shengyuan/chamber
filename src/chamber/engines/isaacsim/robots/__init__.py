"""USD robot preset registry for `isaacsim@5.1` native USD scenes.

Each robot preset (`chamber.engines.robots`) that can be driven inside an original USD stage
registers a `UsdRobot` describing its PD actuator gains, solver iterations, wrist camera mount,
and inverse kinematics. Adding a new robot preset to Isaac Sim USD scenes requires only a new
module in this package — zero changes to `usd_loader.py`.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


class UsdSceneError(ValueError):
    """The task's USD scene cannot be resolved or loaded."""


@dataclass(frozen=True)
class UsdRobot:
    """How `UsdSceneLoader` / `IsaacSimUsdBackend` drive one robot preset's USD articulations.

    `drives`: joint name -> (stiffness, damping, max force), IsaacLab implicit PD in SI units
    (angular gains per degree, as IsaacLab authors them). `disable_gravity`: the links ignore
    gravity. `kinematics(base)`: the arm's IK in the world frame of its `base_link` pose.
    """

    preset: str
    drives: Mapping[str, tuple[float, float, float]]
    solver_position_iterations: int
    disable_gravity: bool
    arm_joints: tuple[str, ...]
    gripper_joints: tuple[str, ...]
    finger_open: float
    finger_closed: float
    kinematics: Callable[[np.ndarray], Any]
    wrist_camera_local: tuple[tuple[float, float, float], tuple[float, float, float, float]]
    wrist_focal: float
    wrist_h_aperture: float
    ee_to_flange: Callable[[Sequence[float]], np.ndarray]
    flange_to_ee: Callable[[np.ndarray], np.ndarray]


USD_ROBOTS: dict[str, UsdRobot] = {}


def register_usd_robot(robot: UsdRobot) -> UsdRobot:
    """Register a `UsdRobot` preset by its `chamber.engines.robots` preset name."""
    USD_ROBOTS[robot.preset] = robot
    return robot


def usd_robot(preset: str) -> UsdRobot:
    """The `UsdRobot` of a robot preset; `UsdSceneError` (a `ValueError`) when USD scenes
    cannot drive it (its gains and IK would be another robot's)."""
    try:
        return USD_ROBOTS[preset]
    except KeyError:
        raise UsdSceneError(
            f"isaacsim USD scenes support the robot presets {sorted(USD_ROBOTS)}, not "
            f"{preset!r} (no actuator gains or IK for it)"
        ) from None


from chamber.engines.isaacsim.robots.arx_x5 import (  # noqa: E402
    ARX_X5_DUAL,
    X5_REST,
    X5Kinematics,
    ee_to_flange,
    flange_to_ee,
)

register_usd_robot(ARX_X5_DUAL)

__all__ = [
    "ARX_X5_DUAL",
    "USD_ROBOTS",
    "UsdRobot",
    "UsdSceneError",
    "X5Kinematics",
    "X5_REST",
    "ee_to_flange",
    "flange_to_ee",
    "register_usd_robot",
    "usd_robot",
]
