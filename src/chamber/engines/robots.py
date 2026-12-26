"""Standard robot presets of chamber/0.4 native worlds (`robot = "franka_panda"`, ...).

A `RobotPreset` names what every engine needs to drive a robot with the standard
controllers (`chamber.engines.controllers`): its arms (joint names, end-effector site,
gripper actuators), an optional holonomic base and torso lift, the joints of legged robots,
its default controller and the agent-visible proprioception layout.

Names follow the most common public model of each robot (MuJoCo Menagerie / robosuite /
SAPIEN); a task whose `world/scene.xml` names them differently overrides any field in
`world/scene.yaml`:

```yaml
robot:
  name: franka_panda
  arms: [{ee_site: gripper0_grip_site, joints: [robot0_joint1, ...]}]
```

Pure Python (no NumPy): presets are plain frozen data.
"""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

EE_SUFFIX = "_eef"


@dataclass(frozen=True)
class ArmSpec:
    """One arm: its joints, end-effector site and gripper (in the engine's scene model)."""

    prefix: str = "robot0"
    joints: tuple[str, ...] = ()
    ee_site: str = "ee_site"
    gripper_actuators: tuple[str, ...] = ()
    finger_bodies: tuple[str, ...] = ()
    # Arm joint configuration the nullspace term of OSC pulls toward (radians).
    home_qpos: tuple[float, ...] = ()
    # `ctrl` of the gripper actuators when fully open / closed (None: the ctrlrange ends).
    gripper_open: float | None = None
    gripper_closed: float | None = None

    @property
    def ee_body(self) -> str:
        """The end effector's name in the recorded `WorldState` (`robot0_eef`)."""
        return f"{self.prefix}{EE_SUFFIX}"


@dataclass(frozen=True)
class RobotPreset:
    """A standard robot: arms, base, legged joints, default controller, proprio layout."""

    name: str
    description: str
    default_controller: str
    controllers: tuple[str, ...]
    arms: tuple[ArmSpec, ...] = ()
    mobile_base: bool = False
    torso: bool = False
    # Actuated joints of joint-space robots (humanoids, quadrupeds), in action order.
    joints: tuple[str, ...] = ()
    joint_home: tuple[float, ...] = ()
    joint_range: tuple[float, float] = (-3.14, 3.14)
    base_body: str | None = None
    proprio: tuple[str, ...] = ()
    # Reference-backend geometry: EE contact radius and grasp margin (metres).
    ee_radius: float = 0.012
    grasp_margin: float = 0.015
    pusher: bool = False

    @property
    def num_arms(self) -> int:
        return len(self.arms)

    def override(self, data: Mapping[str, Any]) -> "RobotPreset":
        """This preset with the fields a scene file overrides (`robot: {name, ...}`)."""
        known = {f for f in self.__dataclass_fields__ if f not in {"name"}}
        unknown = sorted(set(data) - known - {"name"})
        if unknown:
            raise ValueError(f"robot {self.name!r}: unknown override key(s) {unknown}")
        update: dict[str, Any] = {}
        for key, value in data.items():
            if key == "name":
                continue
            if key == "arms":
                if not isinstance(value, list) or len(value) != self.num_arms:
                    raise ValueError(f"robot {self.name!r}: arms needs {self.num_arms} entries")
                update["arms"] = tuple(
                    replace(arm, **_tuples(dict(spec)))
                    for arm, spec in zip(self.arms, value, strict=True)
                )
            elif isinstance(value, list):
                update[key] = tuple(value)
            else:
                update[key] = value
        return replace(self, **update)


def _tuples(data: dict[str, Any]) -> dict[str, Any]:
    return {k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}


def _panda_arm(prefix: str = "robot0") -> ArmSpec:
    return ArmSpec(
        prefix=prefix,
        joints=tuple(f"joint{i}" for i in range(1, 8)),
        ee_site="grip_site",
        gripper_actuators=("actuator8",),
        finger_bodies=("left_finger", "right_finger"),
        home_qpos=(0.0, 0.0, 0.0, -1.5708, 0.0, 1.5708, -0.7853),
        gripper_open=255.0,
        gripper_closed=0.0,
    )


def _arx_arm(side: str, prefix: str) -> ArmSpec:
    return ArmSpec(
        prefix=prefix,
        joints=tuple(f"{side}_joint{i}" for i in range(1, 7)),
        ee_site=f"{side}_ee_site",
        gripper_actuators=(f"{side}_gripper",),
        finger_bodies=(f"{side}_link7", f"{side}_link8"),
        home_qpos=(0.0,) * 6,
    )


def _aloha_arm(side: str, prefix: str) -> ArmSpec:
    names = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")
    return ArmSpec(
        prefix=prefix,
        joints=tuple(f"{side}/{n}" for n in names),
        ee_site=f"{side}/gripper",
        gripper_actuators=(f"{side}/gripper",),
        finger_bodies=(f"{side}/left_finger_link", f"{side}/right_finger_link"),
        home_qpos=(0.0, -0.96, 1.16, 0.0, -0.3, 0.0),
    )


_G1_LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
_G1_ARM = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow",
    "wrist_roll",
    "wrist_pitch",
    "wrist_yaw",
)
G1_JOINTS = (
    *(f"left_{j}_joint" for j in _G1_LEG),
    *(f"right_{j}_joint" for j in _G1_LEG),
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    *(f"left_{j}_joint" for j in _G1_ARM),
    *(f"right_{j}_joint" for j in _G1_ARM),
)
GO2_JOINTS = tuple(
    f"{leg}_{part}_joint" for leg in ("FR", "FL", "RR", "RL") for part in ("hip", "thigh", "calf")
)
_ARM_PROPRIO = ("eef_pos", "eef_quat", "gripper_qpos")


def _arm_proprio(*prefixes: str) -> tuple[str, ...]:
    return tuple(f"{p}_{k}" for p in prefixes for k in _ARM_PROPRIO)


ROBOTS: dict[str, RobotPreset] = {
    preset.name: preset
    for preset in (
        RobotPreset(
            name="franka_panda",
            description="Franka Emika Panda 7-DoF arm + parallel gripper (robosuite).",
            default_controller="osc_pose",
            controllers=("osc_pose", "osc_position", "ik", "joint_pos"),
            arms=(_panda_arm(),),
            proprio=(*_arm_proprio("robot0"), "robot0_joint_pos"),
        ),
        RobotPreset(
            name="panda_omron",
            description="Panda arm on an Omron holonomic base with a torso lift.",
            default_controller="mobile_ee",
            controllers=("mobile_ee", "osc_pose"),
            arms=(_panda_arm(),),
            mobile_base=True,
            torso=True,
            base_body="mobilebase0_base",
            proprio=(*_arm_proprio("robot0"), "robot0_base_pose", "robot0_torso_height"),
        ),
        RobotPreset(
            name="sawyer",
            description="Rethink Sawyer 7-DoF arm + gripper, mocap EE control (Meta-World).",
            default_controller="osc_position",
            controllers=("osc_position", "osc_pose", "ik"),
            arms=(
                ArmSpec(
                    prefix="robot0",
                    joints=tuple(f"right_j{i}" for i in range(7)),
                    ee_site="rightEndEffector",
                    gripper_actuators=("r_close", "l_close"),
                    finger_bodies=("rightclaw_it", "leftclaw_it"),
                    home_qpos=(0.0, -1.18, 0.0, 2.18, 0.0, 0.57, 3.3161),
                ),
            ),
            proprio=_arm_proprio("robot0"),
        ),
        RobotPreset(
            name="arx_x5_dual",
            description="Dual ARX X5 6-DoF arms with grippers.",
            default_controller="bimanual_ee",
            controllers=("bimanual_ee", "joint_pos"),
            arms=(_arx_arm("fl", "robot0"), _arx_arm("fr", "robot1")),
            proprio=_arm_proprio("robot0", "robot1"),
        ),
        RobotPreset(
            name="aloha_dual",
            description="ALOHA bimanual ViperX 300s 6-DoF arms with grippers.",
            default_controller="bimanual_ee",
            controllers=("bimanual_ee", "joint_pos"),
            arms=(_aloha_arm("left", "robot0"), _aloha_arm("right", "robot1")),
            proprio=_arm_proprio("robot0", "robot1"),
        ),
        RobotPreset(
            name="unitree_g1",
            description="Unitree G1 humanoid, 29 actuated joints (joint position PD).",
            default_controller="joint_pos",
            controllers=("joint_pos",),
            joints=G1_JOINTS,
            joint_home=(0.0,) * len(G1_JOINTS),
            joint_range=(-2.8, 2.8),
            base_body="pelvis",
            proprio=("joint_pos", "joint_vel", "base_pos", "base_quat"),
        ),
        RobotPreset(
            name="unitree_go2",
            description="Unitree Go2 quadruped, 12 actuated joints (joint position PD).",
            default_controller="joint_pos",
            controllers=("joint_pos",),
            joints=GO2_JOINTS,
            joint_home=(0.0, 0.8, -1.5) * 4,
            joint_range=(-2.7, 2.7),
            base_body="base",
            proprio=("joint_pos", "joint_vel", "base_pos", "base_quat"),
        ),
        RobotPreset(
            name="planar_pusher",
            description="A kinematic disc pusher (planar push, cable routing, deformables).",
            default_controller="planar_push",
            controllers=("planar_push",),
            arms=(ArmSpec(prefix="pusher", ee_site="pusher"),),
            proprio=("pusher_pos", "pusher_vel"),
            ee_radius=0.02,
            pusher=True,
        ),
    )
}


class UnknownRobotError(KeyError):
    """No preset of that name."""


def get_robot(spec: str | Mapping[str, Any] | None, default: str = "franka_panda") -> RobotPreset:
    """The preset `spec` names (`"franka_panda"` or `{name: ..., <overrides>}`)."""
    data: Mapping[str, Any] = {}
    if isinstance(spec, Mapping):
        data = spec
        name = str(spec.get("name") or default)
    else:
        name = spec or default
    try:
        preset = ROBOTS[name]
    except KeyError:
        raise UnknownRobotError(f"unknown robot {name!r}; known: {sorted(ROBOTS)}") from None
    return preset.override(data) if data else preset


__all__ = [
    "EE_SUFFIX",
    "G1_JOINTS",
    "GO2_JOINTS",
    "ROBOTS",
    "ArmSpec",
    "RobotPreset",
    "UnknownRobotError",
    "get_robot",
]
