"""Worker-side conversions for the common EEF tool surface. No model dependencies."""

import numpy as np

from chamber.rollout.geometry import rotation

EE_POS_TOL = 0.003
EE_ANGLE_TOL = 0.02
BASE_POS_TOL = 0.005
BASE_YAW_TOL = 0.01


def hand_targets(gripper, args, joint_names=None):
    """Select fingers by name when available, otherwise use four joints per finger."""
    opened = np.asarray(gripper["open"], dtype=float)
    closed = np.asarray(gripper["close"], dtype=float)
    if "fingers" in args:
        values = np.asarray(args["fingers"], dtype=float)
        if values.shape != opened.shape or not np.isfinite(values).all():
            raise ValueError("invalid hand targets")
        return values
    if "gripper" in args:
        return opened + (closed - opened) * args["gripper"]
    if joint_names is None:
        thumb = np.arange(len(opened)) < 4
        index = np.arange(len(opened)) // 4 == 1
    else:
        thumb = np.array(["_thumb_" in name for name in joint_names])
        index = np.array(["_index_" in name for name in joint_names])
    if args["preset"] == "pinch":
        return np.where(thumb | index, closed, opened)
    if args["preset"] == "point":
        return np.where(index, opened, closed)
    return closed if args["preset"] == "power_grasp" else opened


def dual_poses(arms, targets):
    """Build synchronized XYZ-WXYZ poses and normalized openings for two arms."""
    for side in ("left", "right"):
        state = arms[side]
        goal = targets.get(side, {})
        pose = goal["position"] + goal["quaternion"] if goal else state["ee_pose"]
        if "gripper" in goal:
            gap = 1 - goal["gripper"]
        elif "gripper_command" in state:
            gap = state["gripper_command"]
        else:
            gap = state["gripper_position"]
        yield side, np.asarray(pose, dtype=float), float(gap)


def _ee_error(state, goal, local):
    from scipy.spatial.transform import Rotation

    pose = state["arms"]["arm"]["ee_pose"]
    delta = np.subtract(goal["position"], pose[:3])
    angle = Rotation.from_matrix(rotation(goal["quaternion"]) @ rotation(pose[3:]).T).as_rotvec()
    if local:
        transform = rotation(state["base_pose"][3:]).T
        delta, angle = transform @ delta, transform @ angle
    return np.r_[delta, angle]


def _base_error(state, destination, initial, dyaw):
    pose = state["base_pose"]
    current = rotation(pose[3:])
    xy = current[:2, :2].T @ (destination - pose[:2])
    relative = initial.T @ current
    yaw = dyaw - np.arctan2(relative[1, 0], relative[0, 0])
    return np.r_[xy, np.arctan2(np.sin(yaw), np.cos(yaw))]


def _grip_error(state, closure):
    fingers = state["arms"]["arm"]["gripper_position"]
    return abs(fingers[0] - fingers[1]) - 0.08 * (1 - closure)


def _hold_target(state):
    pose = state["arms"]["arm"]["ee_pose"]
    return {"position": list(pose[:3]), "quaternion": list(pose[3:])}


def _base_velocity(error):
    velocity = error * 4
    distance = np.linalg.norm(error[:2])
    if distance <= BASE_POS_TOL:
        velocity[:2] = 0
    else:
        # PandaOmron's slide joints have 250 N friction loss and 1000 N/(m/s)
        # velocity gain. Clear that low-speed region even on a diagonal.
        velocity[:2] = error[:2] * max(4, 0.36 / distance)
    if abs(error[2]) <= BASE_YAW_TOL:
        velocity[2] = 0
    return velocity


def osc_steps(world, name, args, limit):
    """Drive OSC from feedback. Only post-step measurements can finish a command."""
    spec = world.action_space_info()
    state = world._observe(False)["robot_state"]
    base = name == "move_base"
    waiting = name == "wait_steps"
    local = spec["frame"] == "base"
    # RoboCasa and LIBERO reset their respective tick counters on warm reuse.
    # A chassis move also invalidates the previous world-frame hold point.
    if base or getattr(world, "steps", None) == 0 or getattr(world, "_steps", None) == 0:
        world.tool_target = None
    goal = args.get("arms", {}).get("arm", {})
    if "gripper" in goal:
        world.tool_closure = goal["gripper"]
    closure = getattr(world, "tool_closure", None)
    if base:
        start = state["base_pose"]
        initial = rotation(start[3:])
        destination = start[:2] + initial[:2, :2] @ [args["dx"], args["dy"]]
        controller = world.sim_env.robots[0].composite_controller
        error = _base_error(state, destination, initial, args["dyaw"])
        pos_tol, rot_tol = BASE_POS_TOL, BASE_YAW_TOL
    else:
        if waiting:
            goal = getattr(world, "tool_target", None) or _hold_target(state)
        error = _ee_error(state, goal, local)
        pos_tol, rot_tol = EE_POS_TOL, EE_ANGLE_TOL

    best, idle = np.inf, 0
    for i in range(min(limit, args.get("steps", 80))):
        min_progress = 0.1
        if base:
            # HybridMobileBase owns the torso/base channel split.
            velocity = _base_velocity(error)
            # At full command, millimetres of contact creep are not useful progress.
            if np.max(np.abs(velocity)) >= 1:
                min_progress = 1.0
            action = controller.create_action_vector({"base": velocity, "base_mode": 1})
        else:
            action = np.zeros(spec["dim"])
            if local:
                action[-1] = -1
            action[:6] = error / spec["scale"][:6]
        if closure is not None:
            action[6] = np.clip(_grip_error(state, closure) / 0.01, -1, 1)
        result = world.step(np.clip(action, spec["low"], spec["high"]), render=False)
        state = result[0]["robot_state"]
        if base:
            error = _base_error(state, destination, initial, args["dyaw"])
            pos, angle = float(np.linalg.norm(error[:2])), abs(float(error[2]))
        else:
            error = _ee_error(state, goal, local)
            pos, angle = float(np.linalg.norm(error[:3])), float(np.linalg.norm(error[3:]))
        # Measure progress in tolerance units so rotation and translation both count.
        residual = max(pos / pos_tol, angle / rot_tol)
        reached = residual <= 1
        if reached or residual < best - min_progress:
            best, idle = residual, 0
        else:
            idle += 1
        stalled = idle >= 12
        if base:
            info = result[-1]
            info.setdefault("receipt", {})["base"] = {
                "pos_err": pos,
                "yaw_err": angle,
                "reached": reached,
                "stalled": stalled,
            }
        else:
            if stalled:
                # Stop pushing. Explicit waits still run for their full duration.
                goal = _hold_target(state)
                error = np.zeros(6)
                best, idle = np.inf, 0
            world.tool_target = goal
        grip_ready = closure is None or i >= 12 or abs(_grip_error(state, closure)) <= 0.004
        yield result
        if not waiting and (stalled or (reached and grip_ready)):
            break
