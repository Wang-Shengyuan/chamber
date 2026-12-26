"""Standard robot controllers of chamber/0.4 native worlds (pure NumPy, engine-neutral).

Every controller does two things:

1. `parse(action)`: map the agent's normalised action vector (each value in [-1, 1]) to a
   `ControlCommand` (end-effector deltas per arm, gripper targets, base / torso / joint /
   pusher commands). The kinematic layer (`KinematicTargets`) and every engine backend
   consume the same command, so a task behaves the same on every engine.
2. The control law an engine backend applies with its own model quantities (Jacobians,
   mass matrix, bias forces), as plain functions of NumPy arrays:

* `osc_torques`: Operational Space Control (Khatib 1987), as in robosuite's `OSC_POSE` /
  `OSC_POSITION`: task-space PD `F = Lambda (kp e - kd v)` with the task-space inertia
  `Lambda = (J M^-1 J^T)^-1` (damped inverse), `tau = J^T F + bias`, and a nullspace PD
  toward the home posture projected with the dynamically consistent nullspace
  `N = I - J^T Jbar^T`, `Jbar = M^-1 J^T Lambda`. `uncouple` (robosuite's default) applies
  separate position / orientation inertias `(Jp M^-1 Jp^T)^-1`, `(Jr M^-1 Jr^T)^-1`.
* `dls_ik`: damped-least-squares inverse kinematics `dq = J^T (J J^T + lambda^2 I)^-1 e`.
* `pd_torques`: joint-space PD `tau = kp (q* - q) - kd qd` (+ bias).
* `integrate_base`: holonomic base velocities in the base frame, integrated in the world.

Controllers (`CONTROLLERS`):

| name | action | compatible with |
|---|---|---|
| `osc_pose` | `dx dy dz drx dry drz gripper` (per arm) | robosuite `OSC_POSE` |
| `osc_position` | `dx dy dz gripper` | Meta-World (mocap EE, `action_scale = 1/100`) |
| `ik` | `dx dy dz drx dry drz gripper` | DLS Jacobian IK |
| `joint_pos` | one delta (or absolute) target per joint | humanoids, quadrupeds, arms |
| `mobile_ee` | arm 6 + gripper + base `vx vy vyaw` + torso + base mode | mobile `panda_omron` |
| `bimanual_ee` | two arms of `osc_pose` | paired arm |
| `planar_push` | `vx vy` (or `vx vy vz`) | planar push / cable routing |

Conventions: quaternions are `(w, x, y, z)`; rotation deltas are rotation vectors (axis
times angle, world frame); gripper `+1` closes and `-1` opens (robosuite), and gripper
state is the closed fraction in [0, 1].
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

from chamber.engines.robots import RobotPreset

# --------------------------------------------------------------------------- rotations


def quat_normalize(q: Sequence[float]) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    norm = float(np.linalg.norm(q))
    return np.array([1.0, 0.0, 0.0, 0.0]) if norm < 1e-12 else q / norm


def quat_mul(a: Sequence[float], b: Sequence[float]) -> np.ndarray:
    """Hamilton product `a * b` of `(w, x, y, z)` quaternions."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def quat_conj(q: Sequence[float]) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def quat_from_rotvec(v: Sequence[float]) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = v / angle
    return np.concatenate([[math.cos(angle / 2)], axis * math.sin(angle / 2)])


def rotvec_from_quat(q: Sequence[float]) -> np.ndarray:
    """The rotation vector of `q` (angle in [0, pi])."""
    q = quat_normalize(q)
    if q[0] < 0:
        q = -q
    s = float(np.linalg.norm(q[1:]))
    if s < 1e-12:
        return np.zeros(3)
    angle = 2.0 * math.atan2(s, q[0])
    return q[1:] / s * angle


def quat_to_mat(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = quat_normalize(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def mat_to_quat(m: np.ndarray) -> np.ndarray:
    """Rotation matrix to `(w, x, y, z)` (Shepperd's method)."""
    m = np.asarray(m, dtype=float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    return quat_normalize(q)


def orientation_error(target: Sequence[float], current: Sequence[float]) -> np.ndarray:
    """World-frame rotation vector taking `current` to `target` (`target = exp(e) * current`)."""
    return rotvec_from_quat(quat_mul(target, quat_conj(current)))


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


# --------------------------------------------------------------------------- control laws


def damped_inverse(a: np.ndarray, damping: float = 1e-4) -> np.ndarray:
    """`(A + damping I)^-1` of a symmetric PSD matrix (robust near singularities)."""
    a = np.asarray(a, dtype=float)
    return np.linalg.inv(a + damping * np.eye(a.shape[0]))


def dls_ik(jac: np.ndarray, error: np.ndarray, damping: float = 0.05) -> np.ndarray:
    """Damped least squares: `dq = J^T (J J^T + damping^2 I)^-1 e` (Wampler / Nakamura)."""
    jac = np.asarray(jac, dtype=float)
    error = np.asarray(error, dtype=float)
    jjt = jac @ jac.T
    return jac.T @ np.linalg.solve(jjt + damping**2 * np.eye(jjt.shape[0]), error)


def pd_torques(
    q: np.ndarray,
    qd: np.ndarray,
    target: np.ndarray,
    kp: float | np.ndarray,
    kd: float | np.ndarray,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    """Joint PD: `tau = kp (target - q) - kd qd (+ bias)`."""
    tau = np.asarray(kp) * (np.asarray(target) - np.asarray(q)) - np.asarray(kd) * np.asarray(qd)
    return tau + (0.0 if bias is None else np.asarray(bias))


def critical_kd(kp: float | np.ndarray, damping_ratio: float = 1.0) -> np.ndarray:
    """Derivative gain of a unit-mass second-order system with `damping_ratio`."""
    return 2.0 * np.sqrt(np.asarray(kp, dtype=float)) * damping_ratio


def osc_torques(
    jac: np.ndarray,
    mass: np.ndarray,
    error: np.ndarray,
    velocity: np.ndarray,
    kp: float | np.ndarray,
    kd: float | np.ndarray,
    *,
    qd: np.ndarray | None = None,
    q: np.ndarray | None = None,
    q_home: np.ndarray | None = None,
    null_kp: float = 10.0,
    bias: np.ndarray | None = None,
    damping: float = 1e-6,
    uncouple: bool = False,
) -> np.ndarray:
    """Operational Space Control joint torques for a task-space error.

    `jac` is the `(k, n)` task Jacobian (`k = 6` pose, `3` position), `mass` the `(n, n)`
    joint-space inertia, `error` / `velocity` the task-space error and velocity. With
    `bias = 0` the commanded task acceleration `J M^-1 tau` equals `kp e - kd v` exactly
    (dynamic decoupling) whenever `J` has full row rank.
    """
    jac = np.asarray(jac, dtype=float)
    mass = np.asarray(mass, dtype=float)
    m_inv = np.linalg.inv(mass)
    lam = damped_inverse(jac @ m_inv @ jac.T, damping)
    wrench = np.asarray(kp) * np.asarray(error) - np.asarray(kd) * np.asarray(velocity)
    if uncouple and jac.shape[0] == 6:
        jp, jr = jac[:3], jac[3:]
        force = damped_inverse(jp @ m_inv @ jp.T, damping) @ wrench[:3]
        torque = damped_inverse(jr @ m_inv @ jr.T, damping) @ wrench[3:]
        tau = jac.T @ np.concatenate([force, torque])
    else:
        tau = jac.T @ (lam @ wrench)
    if q is not None and q_home is not None and qd is not None:
        jbar = m_inv @ jac.T @ lam
        null = np.eye(mass.shape[0]) - jac.T @ jbar.T
        posture = mass @ (
            null_kp * (np.asarray(q_home) - np.asarray(q)) - critical_kd(null_kp) * np.asarray(qd)
        )
        tau = tau + null @ posture
    return tau + (0.0 if bias is None else np.asarray(bias))


def integrate_base(
    pose: Sequence[float], velocity: Sequence[float], dt: float
) -> tuple[float, float, float]:
    """Integrate a holonomic base: `velocity = (vx, vy, vyaw)` in the base frame."""
    x, y, yaw = (float(v) for v in pose)
    vx, vy, vyaw = (float(v) for v in velocity)
    c, s = math.cos(yaw), math.sin(yaw)
    return (x + (c * vx - s * vy) * dt, y + (s * vx + c * vy) * dt, yaw + vyaw * dt)


# --------------------------------------------------------------------------- commands


@dataclass(frozen=True)
class ArmCommand:
    """One arm's command: world-frame EE deltas (metres, rotation vector) and the gripper
    target closed fraction in [0, 1] (None keeps the gripper)."""

    delta_pos: np.ndarray
    delta_rot: np.ndarray | None = None
    gripper: float | None = None


@dataclass(frozen=True)
class ControlCommand:
    """What one control step asks of the robot (every engine backend consumes it)."""

    arms: tuple[ArmCommand, ...] = ()
    base: np.ndarray | None = None  # (vx, vy, vyaw) in the base frame, m/s and rad/s.
    torso: float | None = None  # torso lift velocity, m/s.
    joints: np.ndarray | None = None  # joint targets (radians) ...
    joints_delta: bool = True  # ... as deltas from the current targets, or absolute.
    pusher_vel: np.ndarray | None = None  # (vx, vy[, vz]) m/s.


def gripper_target(value: float) -> float:
    """Action value in [-1, 1] (`+1` closes) to the target closed fraction in [0, 1]."""
    return float(np.clip((value + 1.0) / 2.0, 0.0, 1.0))


class Controller:
    """A standard controller: `action_dim`, `action_names`, `parse(action)`."""

    name: ClassVar[str] = ""
    defaults: ClassVar[dict[str, float]] = {}

    def __init__(self, robot: RobotPreset, params: Mapping[str, Any] | None = None) -> None:
        unknown = sorted(set(params or {}) - set(self.defaults))
        if unknown:
            raise ValueError(f"controller {self.name}: unknown parameter(s) {unknown}")
        self.robot = robot
        self.params: dict[str, float] = {**self.defaults, **dict(params or {})}
        self.check_robot(robot)

    def check_robot(self, robot: RobotPreset) -> None:
        if not robot.arms:
            raise ValueError(f"controller {self.name} needs a robot with an arm, not {robot.name}")

    @property
    def action_names(self) -> tuple[str, ...]:
        raise NotImplementedError

    @property
    def action_dim(self) -> int:
        return len(self.action_names)

    def parse(self, action: Sequence[float]) -> ControlCommand:
        raise NotImplementedError

    def _vector(self, action: Sequence[float]) -> np.ndarray:
        vec = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        if vec.shape != (self.action_dim,):
            raise ValueError(f"{self.name} takes {self.action_dim} values, got {vec.shape}")
        return vec


class OSCPose(Controller):
    """6-DoF EE delta pose + gripper (robosuite `OSC_POSE`: 0.05 m and 0.5 rad per step).

    Engine-backend options (0 / 1 flags): `goal_from_ee` (deltas apply to the measured EE
    pose, as robosuite does, instead of accumulating on the target), `uncouple` (separate
    position / orientation task inertias), `null_home` (nullspace posture = the arm joints
    at reset); `gripper_rate` is the closed fraction the gripper moves per control step.
    """

    name = "osc_pose"
    defaults: ClassVar[dict[str, float]] = {
        "pos_scale": 0.05,
        "rot_scale": 0.5,
        "kp": 150.0,
        "damping_ratio": 1.0,
        "null_kp": 10.0,
        "goal_from_ee": 0.0,
        "uncouple": 0.0,
        "null_home": 0.0,
        "gripper_rate": 0.5,
    }
    arm_names = ("dx", "dy", "dz", "drx", "dry", "drz", "gripper")

    @property
    def action_names(self) -> tuple[str, ...]:
        return self.arm_names

    def arm(self, vec: np.ndarray) -> ArmCommand:
        return ArmCommand(
            delta_pos=vec[:3] * self.params["pos_scale"],
            delta_rot=vec[3:6] * self.params["rot_scale"],
            gripper=gripper_target(vec[6]),
        )

    def parse(self, action: Sequence[float]) -> ControlCommand:
        return ControlCommand(arms=(self.arm(self._vector(action)),))

    @property
    def kp(self) -> float:
        return self.params["kp"]

    @property
    def kd(self) -> float:
        return float(critical_kd(self.kp, self.params["damping_ratio"]))

    def torques(
        self,
        jac_pos: np.ndarray,
        jac_rot: np.ndarray | None,
        mass: np.ndarray,
        ee_pos: np.ndarray,
        ee_quat: np.ndarray,
        ee_vel: np.ndarray,
        goal_pos: np.ndarray,
        goal_quat: np.ndarray | None,
        **kw: Any,
    ) -> np.ndarray:
        """OSC torques toward `(goal_pos, goal_quat)`; `ee_vel` is `(v, w)` (6) or `v` (3)."""
        error = np.asarray(goal_pos) - np.asarray(ee_pos)
        jac = np.asarray(jac_pos)
        vel = np.asarray(ee_vel)[:3]
        if jac_rot is not None and goal_quat is not None:
            error = np.concatenate([error, orientation_error(goal_quat, ee_quat)])
            jac = np.vstack([jac, jac_rot])
            vel = np.asarray(ee_vel)[:6]
        return osc_torques(jac, mass, error, vel, self.kp, self.kd, **kw)


class OSCPosition(OSCPose):
    """3-DoF EE delta position + gripper (Meta-World: `action_scale = 1/100` m per step)."""

    name = "osc_position"
    defaults: ClassVar[dict[str, float]] = {
        "pos_scale": 0.01,
        "kp": 150.0,
        "damping_ratio": 1.0,
        "null_kp": 10.0,
    }
    arm_names = ("dx", "dy", "dz", "gripper")

    def arm(self, vec: np.ndarray) -> ArmCommand:
        return ArmCommand(
            delta_pos=vec[:3] * self.params["pos_scale"], gripper=gripper_target(vec[3])
        )


class IKController(OSCPose):
    """EE delta pose + gripper, realised by damped-least-squares IK on joint targets."""

    name = "ik"
    defaults: ClassVar[dict[str, float]] = {
        "pos_scale": 0.05,
        "rot_scale": 0.5,
        "damping": 0.05,
        "max_dq": 0.2,
    }

    def solve(
        self,
        jac_pos: np.ndarray,
        jac_rot: np.ndarray | None,
        ee_pos: np.ndarray,
        ee_quat: np.ndarray,
        goal_pos: np.ndarray,
        goal_quat: np.ndarray | None,
    ) -> np.ndarray:
        """Joint position delta toward the goal (clipped to `max_dq` per joint)."""
        error = np.asarray(goal_pos) - np.asarray(ee_pos)
        jac = np.asarray(jac_pos)
        if jac_rot is not None and goal_quat is not None:
            error = np.concatenate([error, orientation_error(goal_quat, ee_quat)])
            jac = np.vstack([jac, jac_rot])
        dq = dls_ik(jac, error, self.params["damping"])
        limit = self.params["max_dq"]
        return np.clip(dq, -limit, limit)


class JointPos(Controller):
    """PD joint-position control: one delta (`delta = 1`) or absolute target per joint."""

    name = "joint_pos"
    defaults: ClassVar[dict[str, float]] = {
        "scale": 0.1,
        "delta": 1.0,
        "kp": 40.0,
        "kd": 1.0,
    }

    def check_robot(self, robot: RobotPreset) -> None:
        if not self.joint_names(robot):
            raise ValueError(f"joint_pos needs joints; robot {robot.name} declares none")

    @staticmethod
    def joint_names(robot: RobotPreset) -> tuple[str, ...]:
        if robot.joints:
            return robot.joints
        return tuple(j for arm in robot.arms for j in arm.joints)

    @property
    def action_names(self) -> tuple[str, ...]:
        return self.joint_names(self.robot)

    @property
    def delta(self) -> bool:
        return bool(self.params["delta"])

    def parse(self, action: Sequence[float]) -> ControlCommand:
        vec = self._vector(action)
        if self.delta:
            return ControlCommand(joints=vec * self.params["scale"], joints_delta=True)
        lo, hi = self.robot.joint_range
        return ControlCommand(joints=lo + (vec + 1.0) / 2.0 * (hi - lo), joints_delta=False)

    def torques(self, q: np.ndarray, qd: np.ndarray, target: np.ndarray, bias=None) -> np.ndarray:
        return pd_torques(q, qd, target, self.params["kp"], self.params["kd"], bias)


class MobileEE(OSCPose):
    """mobile `panda_omron`: arm `osc_pose` (6) + gripper + base `vx vy vyaw` + torso +
    base mode. `base_mode > 0` drives the base (the arm holds); otherwise the arm moves."""

    name = "mobile_ee"
    defaults: ClassVar[dict[str, float]] = {
        **OSCPose.defaults,
        "base_lin_speed": 0.5,
        "base_rot_speed": 0.75,
        "torso_speed": 0.1,
    }

    def check_robot(self, robot: RobotPreset) -> None:
        super().check_robot(robot)
        if not robot.mobile_base:
            raise ValueError(f"mobile_ee needs a mobile-base robot, not {robot.name}")

    @property
    def action_names(self) -> tuple[str, ...]:
        return (*OSCPose.arm_names, "base_vx", "base_vy", "base_vyaw", "torso", "base_mode")

    def parse(self, action: Sequence[float]) -> ControlCommand:
        vec = self._vector(action)
        arm = self.arm(vec[:7])
        lin, rot = self.params["base_lin_speed"], self.params["base_rot_speed"]
        base = np.array([vec[7] * lin, vec[8] * lin, vec[9] * rot])
        if vec[11] > 0:  # Base mode: the arm holds its pose relative to the base.
            arm = ArmCommand(delta_pos=np.zeros(3), delta_rot=np.zeros(3), gripper=arm.gripper)
        else:
            base = np.zeros(3)
        return ControlCommand(arms=(arm,), base=base, torso=vec[10] * self.params["torso_speed"])


class BimanualEE(OSCPose):
    """Two arms of `osc_pose` (left then right), each `dx dy dz drx dry drz gripper`."""

    name = "bimanual_ee"

    def check_robot(self, robot: RobotPreset) -> None:
        if robot.num_arms != 2:
            raise ValueError(f"bimanual_ee needs a dual-arm robot, not {robot.name}")

    @property
    def action_names(self) -> tuple[str, ...]:
        return tuple(f"{side}_{n}" for side in ("left", "right") for n in OSCPose.arm_names)

    def parse(self, action: Sequence[float]) -> ControlCommand:
        vec = self._vector(action)
        return ControlCommand(arms=(self.arm(vec[:7]), self.arm(vec[7:])))


class PlanarPush(Controller):
    """Pusher velocity `vx vy` (`dims = 3`: `vx vy vz`), `speed` m/s at |action| = 1."""

    name = "planar_push"
    defaults: ClassVar[dict[str, float]] = {"speed": 0.15, "dims": 2.0}

    @property
    def action_names(self) -> tuple[str, ...]:
        return ("vx", "vy", "vz")[: int(self.params["dims"])]

    def parse(self, action: Sequence[float]) -> ControlCommand:
        vec = self._vector(action)
        return ControlCommand(pusher_vel=vec * self.params["speed"])


CONTROLLERS: dict[str, type[Controller]] = {
    cls.name: cls
    for cls in (OSCPose, OSCPosition, IKController, JointPos, MobileEE, BimanualEE, PlanarPush)
}


def make_controller(
    name: str | None, robot: RobotPreset, params: Mapping[str, Any] | None = None
) -> Controller:
    """The controller `name` (default: the robot's) for `robot`."""
    name = name or robot.default_controller
    try:
        cls = CONTROLLERS[name]
    except KeyError:
        raise ValueError(f"unknown controller {name!r}; known: {sorted(CONTROLLERS)}") from None
    return cls(robot, params)


# --------------------------------------------------------------------------- kinematics


@dataclass
class ArmTarget:
    """One arm's kinematic target: EE pose and gripper closed fraction."""

    pos: np.ndarray
    quat: np.ndarray
    gripper: float = 0.0


@dataclass
class KinematicTargets:
    """The robot targets a command integrates to (shared by the reference backend and by
    engine backends that drive mocap / kinematic bodies).

    EE positions are clamped to the `workspace` box; a mobile base carries the arms
    rigidly; the torso lifts them by `torso` (clamped to `torso_range`).
    """

    arms: list[ArmTarget]
    workspace: tuple[np.ndarray, np.ndarray]
    base: np.ndarray = field(default_factory=lambda: np.zeros(3))
    torso: float = 0.0
    torso_range: tuple[float, float] = (0.0, 0.4)
    joints: np.ndarray | None = None
    joint_range: tuple[float, float] = (-math.pi, math.pi)
    gripper_rate: float = 0.5

    def clamp(self, pos: np.ndarray) -> np.ndarray:
        return np.clip(pos, self.workspace[0], self.workspace[1])

    def apply(self, cmd: ControlCommand, dt: float) -> list[np.ndarray]:
        """Integrate one control step; return each arm's applied EE translation."""
        moved = [np.zeros(3) for _ in self.arms]
        if cmd.base is not None:
            old = self.base.copy()
            self.base = np.array(integrate_base(old, cmd.base, dt))
            dyaw = self.base[2] - old[2]
            rot = quat_from_rotvec([0.0, 0.0, dyaw])
            c, s = math.cos(dyaw), math.sin(dyaw)
            for i, arm in enumerate(self.arms):
                rel = arm.pos[:2] - old[:2]
                new_xy = self.base[:2] + np.array(
                    [c * rel[0] - s * rel[1], s * rel[0] + c * rel[1]]
                )
                new = np.array([new_xy[0], new_xy[1], arm.pos[2]])
                moved[i] += new - arm.pos
                arm.pos = new
                arm.quat = quat_normalize(quat_mul(rot, arm.quat))
        if cmd.torso is not None:
            old_t = self.torso
            self.torso = float(np.clip(old_t + cmd.torso * dt, *self.torso_range))
            for i, arm in enumerate(self.arms):
                arm.pos = arm.pos + np.array([0.0, 0.0, self.torso - old_t])
                moved[i][2] += self.torso - old_t
        for i, (arm, sub) in enumerate(zip(self.arms, cmd.arms, strict=False)):
            new = self.clamp(arm.pos + np.asarray(sub.delta_pos, dtype=float))
            moved[i] += new - arm.pos
            arm.pos = new
            if sub.delta_rot is not None:
                arm.quat = quat_normalize(quat_mul(quat_from_rotvec(sub.delta_rot), arm.quat))
            if sub.gripper is not None:
                step = np.clip(sub.gripper - arm.gripper, -self.gripper_rate, self.gripper_rate)
                arm.gripper = float(np.clip(arm.gripper + step, 0.0, 1.0))
        if cmd.pusher_vel is not None and self.arms:
            vel = np.zeros(3)
            vel[: len(cmd.pusher_vel)] = cmd.pusher_vel
            new = self.clamp(self.arms[0].pos + vel * dt)
            moved[0] += new - self.arms[0].pos
            self.arms[0].pos = new
        if cmd.joints is not None and self.joints is not None:
            target = self.joints + cmd.joints if cmd.joints_delta else np.asarray(cmd.joints)
            self.joints = np.clip(target, *self.joint_range)
        return moved


__all__ = [
    "CONTROLLERS",
    "ArmCommand",
    "ArmTarget",
    "BimanualEE",
    "ControlCommand",
    "Controller",
    "IKController",
    "JointPos",
    "KinematicTargets",
    "MobileEE",
    "OSCPose",
    "OSCPosition",
    "PlanarPush",
    "critical_kd",
    "damped_inverse",
    "dls_ik",
    "gripper_target",
    "integrate_base",
    "make_controller",
    "mat_to_quat",
    "orientation_error",
    "osc_torques",
    "pd_torques",
    "quat_conj",
    "quat_from_rotvec",
    "quat_mul",
    "quat_normalize",
    "quat_to_mat",
    "rotvec_from_quat",
    "yaw_quat",
]
