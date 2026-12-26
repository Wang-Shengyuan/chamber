"""`chamber.engines.controllers` / `chamber.engines.robots`: the standard controllers' math
(OSC decoupling and nullspace consistency, DLS IK, joint PD, holonomic base integration),
their action parsing, the kinematic target integration and the robot presets."""

import math

import numpy as np
import pytest

from chamber.engines import controllers as c
from chamber.engines.robots import ROBOTS, UnknownRobotError, get_robot

RNG = np.random.default_rng(7)
FRANKA = get_robot("franka_panda")


def _spd(n: int) -> np.ndarray:
    a = RNG.normal(size=(n, n))
    return a @ a.T + n * np.eye(n)


# --------------------------------------------------------------------------- rotations


def test_rotation_helpers_round_trip() -> None:
    for _ in range(20):
        v = RNG.normal(size=3)
        v *= RNG.uniform(0.01, 3.0) / np.linalg.norm(v)
        q = c.quat_from_rotvec(v)
        assert np.isclose(np.linalg.norm(q), 1.0)
        assert np.allclose(c.rotvec_from_quat(q), v, atol=1e-9)
        m = c.quat_to_mat(q)
        assert np.allclose(m @ m.T, np.eye(3), atol=1e-12) and np.isclose(np.linalg.det(m), 1.0)
        back = c.mat_to_quat(m)
        assert np.allclose(back, q, atol=1e-9) or np.allclose(back, -q, atol=1e-9)
        # Rotating a vector with the matrix equals q * v * q^-1.
        p = RNG.normal(size=3)
        rotated = c.quat_mul(c.quat_mul(q, [0.0, *p]), c.quat_conj(q))[1:]
        assert np.allclose(m @ p, rotated)


def test_orientation_error_is_the_world_frame_delta() -> None:
    current = c.quat_from_rotvec([0.3, -0.2, 0.5])
    delta = np.array([0.1, 0.05, -0.2])
    target = c.quat_mul(c.quat_from_rotvec(delta), current)
    assert np.allclose(c.orientation_error(target, current), delta, atol=1e-9)
    assert np.allclose(c.orientation_error(current, current), 0.0)
    assert np.allclose(c.yaw_quat(math.pi / 2), c.quat_from_rotvec([0, 0, math.pi / 2]))


# --------------------------------------------------------------------------- control laws


def test_osc_torques_decouple_the_task_space() -> None:
    """With zero bias, the commanded task acceleration J M^-1 tau is exactly kp e - kd v."""
    n = 7
    mass = _spd(n)
    jac = RNG.normal(size=(6, n))
    error, vel = RNG.normal(size=6), RNG.normal(size=6)
    kp, kd = 150.0, float(c.critical_kd(150.0))
    tau = c.osc_torques(jac, mass, error, vel, kp, kd, damping=0.0)
    accel = jac @ np.linalg.solve(mass, tau)
    assert np.allclose(accel, kp * error - kd * vel, atol=1e-8)
    # Bias compensation is additive.
    bias = RNG.normal(size=n)
    assert np.allclose(
        c.osc_torques(jac, mass, error, vel, kp, kd, bias=bias, damping=0.0), tau + bias
    )


def test_osc_nullspace_torque_is_dynamically_consistent() -> None:
    """The posture term never disturbs the task: J M^-1 (tau_null) = 0."""
    n = 7
    mass, jac = _spd(n), RNG.normal(size=(6, n))
    zeros = np.zeros(6)
    q, qd, home = RNG.normal(size=n), RNG.normal(size=n), np.zeros(n)
    null = c.osc_torques(jac, mass, zeros, zeros, 150.0, 24.0, q=q, qd=qd, q_home=home, damping=0.0)
    assert np.linalg.norm(null) > 1e-6
    assert np.allclose(jac @ np.linalg.solve(mass, null), 0.0, atol=1e-8)


def test_osc_pose_controller_torques_use_pose_or_position_errors() -> None:
    ctrl = c.OSCPose(FRANKA)
    mass = _spd(7)
    jp, jr = RNG.normal(size=(3, 7)), RNG.normal(size=(3, 7))
    pos, quat = np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
    goal_q = c.quat_from_rotvec([0.0, 0.0, 0.2])
    tau = ctrl.torques(jp, jr, mass, pos, quat, np.zeros(6), np.array([0.1, 0, 0]), goal_q)
    accel = np.vstack([jp, jr]) @ np.linalg.solve(mass, tau)
    assert np.allclose(accel, ctrl.kp * np.array([0.1, 0, 0, 0, 0, 0.2]), atol=1e-3)
    pos_only = c.OSCPosition(FRANKA).torques(
        jp, None, mass, pos, quat, np.zeros(3), np.array([0, 0.1, 0]), None
    )
    assert np.allclose(jp @ np.linalg.solve(mass, pos_only), [0, 150 * 0.1, 0], atol=1e-3)


def test_dls_ik_solves_and_converges_on_a_planar_arm() -> None:
    jac = RNG.normal(size=(3, 7))
    err = RNG.normal(size=3)
    assert np.allclose(jac @ c.dls_ik(jac, err, damping=1e-6), err, atol=1e-6)
    # A 2-link planar arm (unit links) reaches a reachable target by iterated DLS.
    q = np.array([0.3, 0.4])

    def fk(q):
        return np.array(
            [math.cos(q[0]) + math.cos(q[0] + q[1]), math.sin(q[0]) + math.sin(q[0] + q[1])]
        )

    def jacobian(q):
        s1, s12 = math.sin(q[0]), math.sin(q[0] + q[1])
        c1, c12 = math.cos(q[0]), math.cos(q[0] + q[1])
        return np.array([[-s1 - s12, -s12], [c1 + c12, c12]])

    target = np.array([0.5, 1.2])
    for _ in range(100):
        q = q + c.dls_ik(jacobian(q), target - fk(q), damping=0.05)
    assert np.allclose(fk(q), target, atol=1e-6)
    ik = c.IKController(FRANKA)
    dq = ik.solve(jac, None, np.zeros(3), np.array([1.0, 0, 0, 0]), np.array([5.0, 0, 0]), None)
    assert np.all(np.abs(dq) <= ik.params["max_dq"] + 1e-12)


def test_joint_pd_drives_a_double_integrator_to_its_target() -> None:
    ctrl = c.JointPos(get_robot("unitree_go2"), {"kp": 100.0, "kd": 20.0})
    q, qd, target, dt = np.zeros(12), np.zeros(12), np.linspace(-0.5, 0.5, 12), 0.002
    for _ in range(3000):
        qd = qd + ctrl.torques(q, qd, target) * dt  # unit inertia
        q = q + qd * dt
    assert np.allclose(q, target, atol=1e-4) and np.allclose(qd, 0.0, atol=1e-3)
    assert np.allclose(c.pd_torques([0.0], [1.0], [1.0], 2.0, 0.5, bias=[0.1]), [2.0 - 0.5 + 0.1])


def test_integrate_base_moves_in_the_base_frame() -> None:
    x, y, yaw = c.integrate_base((1.0, 2.0, math.pi / 2), (0.5, 0.0, 0.0), 2.0)
    assert np.allclose([x, y, yaw], [1.0, 3.0, math.pi / 2])  # forward = world +y
    x, y, yaw = c.integrate_base((0.0, 0.0, 0.0), (0.0, 1.0, 0.25), 1.0)
    assert np.allclose([x, y, yaw], [0.0, 1.0, 0.25])


# --------------------------------------------------------------------------- parsing


def test_osc_pose_parse_scales_clips_and_maps_the_gripper() -> None:
    ctrl = c.make_controller("osc_pose", FRANKA)
    assert ctrl.action_dim == 7 and ctrl.action_names[-1] == "gripper"
    cmd = ctrl.parse([1.0, -0.5, 0.0, 0.2, 0.0, -1.0, 1.0])
    (arm,) = cmd.arms
    assert np.allclose(arm.delta_pos, [0.05, -0.025, 0.0])
    assert np.allclose(arm.delta_rot, [0.1, 0.0, -0.5]) and arm.gripper == 1.0
    assert ctrl.parse([2.0] * 6 + [-3.0]).arms[0].gripper == 0.0  # clipped to [-1, 1]
    assert c.gripper_target(0.0) == 0.5
    with pytest.raises(ValueError, match="takes 7"):
        ctrl.parse([0.0] * 6)


def test_osc_position_is_meta_world_style() -> None:
    ctrl = c.make_controller(None, get_robot("sawyer"))
    assert ctrl.name == "osc_position" and ctrl.action_names == ("dx", "dy", "dz", "gripper")
    arm = ctrl.parse([1.0, 0.0, -1.0, -1.0]).arms[0]
    assert np.allclose(arm.delta_pos, [0.01, 0.0, -0.01]) and arm.delta_rot is None
    assert arm.gripper == 0.0


def test_joint_pos_delta_and_absolute_targets() -> None:
    g1 = get_robot("unitree_g1")
    ctrl = c.make_controller(None, g1)
    assert ctrl.action_dim == 29 == len(g1.joints)
    cmd = ctrl.parse([1.0] * 29)
    assert cmd.joints_delta and np.allclose(cmd.joints, 0.1)
    absolute = c.JointPos(g1, {"delta": 0.0}).parse([-1.0] + [1.0] * 28)
    assert not absolute.joints_delta
    assert np.isclose(absolute.joints[0], g1.joint_range[0]) and np.isclose(
        absolute.joints[1], g1.joint_range[1]
    )
    # On an arm, joint_pos drives the arm joints.
    assert c.make_controller("joint_pos", FRANKA).action_dim == 7


def test_mobile_ee_switches_between_arm_and_base_mode() -> None:
    ctrl = c.make_controller(None, get_robot("panda_omron"))
    assert ctrl.name == "mobile_ee" and ctrl.action_dim == 12
    arm_mode = ctrl.parse([1.0, 0, 0, 0, 0, 0, 1.0, 1.0, 0, 0, 0.5, -1.0])
    assert np.allclose(arm_mode.arms[0].delta_pos, [0.05, 0, 0]) and np.allclose(arm_mode.base, 0.0)
    assert np.isclose(arm_mode.torso, 0.05)
    base_mode = ctrl.parse([1.0, 0, 0, 0, 0, 0, 1.0, 1.0, -1.0, 0.5, 0, 1.0])
    assert np.allclose(base_mode.arms[0].delta_pos, 0.0)
    assert np.allclose(base_mode.base, [0.5, -0.5, 0.375])


def test_bimanual_ee_splits_left_and_right() -> None:
    for robot in ("arx_x5_dual", "aloha_dual"):
        ctrl = c.make_controller(None, get_robot(robot))
        assert ctrl.action_dim == 14 and ctrl.action_names[0] == "left_dx"
        assert ctrl.action_names[7] == "right_dx"
        cmd = ctrl.parse([1.0] + [0.0] * 5 + [1.0] + [0.0, -1.0] + [0.0] * 4 + [-1.0])
        left, right = cmd.arms
        assert np.allclose(left.delta_pos, [0.05, 0, 0]) and left.gripper == 1.0
        assert np.allclose(right.delta_pos, [0, -0.05, 0]) and right.gripper == 0.0


def test_planar_push_velocity() -> None:
    pusher = get_robot("planar_pusher")
    ctrl = c.make_controller(None, pusher)
    assert ctrl.action_names == ("vx", "vy")
    assert np.allclose(ctrl.parse([1.0, -0.5]).pusher_vel, [0.15, -0.075])
    assert c.PlanarPush(pusher, {"dims": 3, "speed": 0.2}).action_names == ("vx", "vy", "vz")


def test_controller_robot_mismatches_are_refused() -> None:
    with pytest.raises(ValueError, match="mobile-base"):
        c.make_controller("mobile_ee", FRANKA)
    with pytest.raises(ValueError, match="dual-arm"):
        c.make_controller("bimanual_ee", FRANKA)
    with pytest.raises(ValueError, match="needs a robot with an arm"):
        c.make_controller("osc_pose", get_robot("unitree_go2"))
    with pytest.raises(ValueError, match="unknown controller"):
        c.make_controller("teleport", FRANKA)
    with pytest.raises(ValueError, match="unknown parameter"):
        c.make_controller("osc_pose", FRANKA, {"kpp": 1.0})


# --------------------------------------------------------------------------- kinematics


def test_kinematic_targets_clamp_carry_and_rate_limit() -> None:
    arm = c.ArmTarget(np.array([0.0, 0.0, 0.5]), np.array([1.0, 0, 0, 0]))
    targets = c.KinematicTargets(
        arms=[arm], workspace=(np.array([-1, -1, 0.0]), np.array([1, 1, 0.52]))
    )
    ctrl = c.make_controller("osc_pose", FRANKA)
    moved = targets.apply(ctrl.parse([0, 0, 1, 0, 0, 0, 1]), 0.05)
    assert np.isclose(arm.pos[2], 0.52) and np.allclose(moved[0], [0, 0, 0.02])
    assert arm.gripper == 0.5  # rate-limited toward 1.0
    targets.apply(ctrl.parse([0] * 6 + [1]), 0.05)
    assert arm.gripper == 1.0
    # A mobile base carries the arm rigidly (rotation about the base).
    mobile = c.KinematicTargets(
        arms=[c.ArmTarget(np.array([1.0, 0.0, 0.5]), np.array([1.0, 0, 0, 0]))],
        workspace=(np.full(3, -5.0), np.full(3, 5.0)),
    )
    mobile.apply(c.ControlCommand(base=np.array([0.0, 0.0, math.pi / 2])), 1.0)
    assert np.allclose(mobile.arms[0].pos, [0.0, 1.0, 0.5], atol=1e-9)
    assert np.allclose(mobile.arms[0].quat, c.yaw_quat(math.pi / 2))


# --------------------------------------------------------------------------- robots


EXPECTED = {
    "franka_panda": ("osc_pose", 7),
    "panda_omron": ("mobile_ee", 12),
    "sawyer": ("osc_position", 4),
    "arx_x5_dual": ("bimanual_ee", 14),
    "aloha_dual": ("bimanual_ee", 14),
    "unitree_g1": ("joint_pos", 29),
    "unitree_go2": ("joint_pos", 12),
    "planar_pusher": ("planar_push", 2),
}


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_robot_presets_and_their_default_controllers(name: str) -> None:
    robot = ROBOTS[name]
    controller, dim = EXPECTED[name]
    assert robot.default_controller == controller and controller in robot.controllers
    ctrl = c.make_controller(None, robot)
    assert ctrl.action_dim == dim and len(set(ctrl.action_names)) == dim
    assert robot.proprio and all(isinstance(p, str) for p in robot.proprio)
    for other in robot.controllers:
        c.make_controller(other, robot)  # every listed controller fits the robot


def test_robot_overrides_and_unknown_robots() -> None:
    robot = get_robot({"name": "franka_panda", "arms": [{"ee_site": "gripper0_grip_site"}]})
    assert (
        robot.arms[0].ee_site == "gripper0_grip_site"
        and robot.arms[0].joints == FRANKA.arms[0].joints
    )
    with pytest.raises(UnknownRobotError):
        get_robot("r2d2")
    with pytest.raises(ValueError, match="unknown override"):
        get_robot({"name": "franka_panda", "wheels": 4})
