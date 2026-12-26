"""ARX X5 dual-arm USD robot preset (kinematics, PD actuator gains, wrist camera mount)."""

import math
from collections.abc import Sequence

import numpy as np

from chamber.engines.isaacsim.robots import UsdRobot

# simulation wrist camera (`Assets/Robots/x5/robot_config.yml`: link `camera`), as the
# camera prim's local pose in that link: translate (m) and quaternion (w, x, y, z).
X5_WRIST_CAMERA_LOCAL = ((0.0, 0.0, 0.001), (0.54167, 0.45453, -0.45453, -0.54167))
X5_WRIST_FOCAL = 13.0
X5_WRIST_H_APERTURE = 20.955

ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))
GRIPPER_JOINTS = ("joint7", "joint8")

# the simulator's ARX X5 actuators (`env/robot_manager/robot_config/x5.py`, IsaacLab implicit PD
# in SI units): joint -> (stiffness, damping, max force). Links ignore gravity, as there.
X5_DRIVES = {
    **{f"joint{i}": (4400.0, 40.0, 100.0) for i in range(1, 7)},
    "joint7": (2300.0, 100.0, 100.0),
    "joint8": (2300.0, 100.0, 100.0),
}
X5_SOLVER_POSITION_ITERATIONS = 8

# ARX X5 kinematics (`Assets/Robots/x5` URDF): per joint, the origin xyz, rpy and axis.
X5_CHAIN = (
    ((0.0, 0.0, 0.0605), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.02, 0.0, 0.04), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((-0.264, 0.0, 0.0), (3.1416, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((0.245, 0.0, -0.056), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((0.06775, 0.0005, -0.0865), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.02895, 0.0, 0.0865), (-3.1416, 0.0, 0.0), (1.0, 0.0, 0.0)),
)
# The grasp point between the fingertips, along the flange (link6) x axis (metres).
X5_GRASP_OFFSET = 0.13
# The elbow-up working range the IK keeps to (the rest pose lies inside it; the URDF
# itself only bounds joint6).
X5_Q_LO = (-1.6, 0.0, 0.0, -2.6, -1.7, -3.1)
X5_Q_HI = (1.6, 3.4, 3.14, 2.6, 1.7, 3.1)
X5_REST = (0.0, 1.1345, 1.7453, -1.1345, 0.0, 0.0)
# Gripper joint targets (joint7 / joint8, metres): open, and closed (past contact, so the
# fingers squeeze what they hold with the drive's force).
X5_FINGER_OPEN = 0.044
X5_FINGER_CLOSED = -0.01
# Chamber end-effector frame -> X5 flange frame: flange x (approach) = ee z, flange y (jaw
# axis) = ee x, flange z = ee y. The default `ee_quat` (pointing down) is a top-down grasp.
X5_EE_TO_FLANGE = ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))


def _axis_rot(axis: Sequence[float], angle: float) -> np.ndarray:
    x, y, z = axis
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


class X5Kinematics:
    """Forward kinematics and a damped least-squares IK of one ARX X5 arm (URDF chain
    `X5_CHAIN`), in the world frame of its `base_link` (a 4x4 pose). The tool point is
    `X5_GRASP_OFFSET` along the flange x axis. Pure numpy."""

    def __init__(self, base: np.ndarray, offset: float = X5_GRASP_OFFSET) -> None:
        self.base = np.asarray(base, float)
        self.offset = float(offset)
        self.links = []
        for xyz, (r, p, y), axis in X5_CHAIN:
            t = np.eye(4)
            t[:3, :3] = _axis_rot((0, 0, 1), y) @ _axis_rot((0, 1, 0), p) @ _axis_rot((1, 0, 0), r)
            t[:3, 3] = xyz
            self.links.append((t, axis))
        self.lo, self.hi = np.asarray(X5_Q_LO), np.asarray(X5_Q_HI)

    def flange(self, q: Sequence[float]) -> np.ndarray:
        t = self.base.copy()
        for a, (origin, axis) in zip(q, self.links, strict=True):
            m = np.eye(4)
            m[:3, :3] = _axis_rot(axis, float(a))
            t = t @ origin @ m
        return t

    def tool(self, q: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """World tool point and flange rotation."""
        t = self.flange(q)
        return t[:3, 3] + t[:3, 0] * self.offset, t[:3, :3]

    def ik(
        self,
        pos: Sequence[float],
        rot: np.ndarray,
        seed: Sequence[float],
        iters: int = 100,
        rot_weight: float = 0.3,
    ) -> tuple[np.ndarray, float]:
        """Joints putting the tool at `pos` with flange rotation `rot` (warm-started from
        `seed`, kept in the working range); returns them and the position error (m). The
        parallel gripper is symmetric, so `rot` turned half a turn about the approach axis
        is as good: the IK takes whichever is nearer the seed."""
        from chamber.engines.controllers import mat_to_quat, rotvec_from_quat

        q = np.clip(np.asarray(seed, float), self.lo, self.hi)
        goal = np.asarray(pos, float)
        rot = np.asarray(rot, float)
        flip = rot @ np.diag([1.0, -1.0, -1.0])
        r0 = self.tool(q)[1]

        def angle(r: np.ndarray) -> float:
            return float(np.linalg.norm(rotvec_from_quat(mat_to_quat(r @ r0.T))))

        target = flip if angle(flip) < angle(rot) else rot

        def err(qv: np.ndarray) -> np.ndarray:
            p, r = self.tool(qv)
            rv = rotvec_from_quat(mat_to_quat(target @ r.T))
            return np.concatenate([goal - p, rot_weight * rv])

        e = err(q)
        last = math.inf
        for _ in range(int(iters)):
            norm = float(np.linalg.norm(e))
            if norm < 1e-6 or abs(last - norm) < 1e-9:  # converged, or stalled at an edge
                break
            last = norm
            jac = np.empty((6, 6))
            for j in range(6):
                dq = q.copy()
                dq[j] += 1e-6
                jac[:, j] = (e - err(dq)) / 1e-6
            step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-3 * np.eye(6), e)
            q = np.clip(q + step, self.lo, self.hi)
            e = err(q)
        return q, float(np.linalg.norm(e[:3]))


def ee_to_flange(quat: Sequence[float]) -> np.ndarray:
    """The X5 flange rotation for a Chamber end-effector orientation (w, x, y, z)."""
    from chamber.engines.controllers import quat_to_mat

    return quat_to_mat(quat) @ np.asarray(X5_EE_TO_FLANGE, float)


def flange_to_ee(rot: np.ndarray) -> np.ndarray:
    """The Chamber end-effector orientation (w, x, y, z) of an X5 flange rotation."""
    from chamber.engines.controllers import mat_to_quat

    return mat_to_quat(np.asarray(rot, float) @ np.asarray(X5_EE_TO_FLANGE, float).T)


ARX_X5_DUAL = UsdRobot(
    preset="arx_x5_dual",
    drives=X5_DRIVES,
    solver_position_iterations=X5_SOLVER_POSITION_ITERATIONS,
    disable_gravity=True,
    arm_joints=ARM_JOINTS,
    gripper_joints=GRIPPER_JOINTS,
    finger_open=X5_FINGER_OPEN,
    finger_closed=X5_FINGER_CLOSED,
    kinematics=X5Kinematics,
    wrist_camera_local=X5_WRIST_CAMERA_LOCAL,
    wrist_focal=X5_WRIST_FOCAL,
    wrist_h_aperture=X5_WRIST_H_APERTURE,
    ee_to_flange=ee_to_flange,
    flange_to_ee=flange_to_ee,
)
