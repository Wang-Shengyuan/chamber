"""Worker-side conversions for the common EEF tool surface. No model dependencies."""

import numpy as np

from chamber.rollout.geometry import rotation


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
        gap = 1 - goal["gripper"] if "gripper" in goal else state["gripper_position"]
        yield side, np.asarray(pose, dtype=float), float(gap)


def osc_steps(world, name, args, limit):
    """Drive the native OSC using measured position and shortest-arc orientation error."""
    from scipy.spatial.transform import Rotation

    spec = world.action_space_info()
    state = world._observe(False)["robot_state"]
    goal = args.get("arms", {}).get("arm", {})
    if "gripper" in goal:
        world.tool_closure = goal["gripper"]
    if name == "move_base":
        start = state["base_pose"]
        initial = rotation(start[3:])
        destination = start[:2] + initial[:2, :2] @ [args["dx"], args["dy"]]
    for i in range(min(limit, args.get("steps", 80))):
        action = np.zeros(spec["dim"])
        if spec["frame"] == "base":
            action[-1] = -1
        arm = state["arms"]["arm"]
        settled = False
        if goal:
            pose = arm["ee_pose"]
            delta = np.subtract(goal["position"], pose[:3])
            angle = Rotation.from_matrix(
                rotation(goal["quaternion"]) @ rotation(pose[3:]).T
            ).as_rotvec()
            if spec["frame"] == "base":
                local = rotation(state["base_pose"][3:]).T
                delta, angle = local @ delta, local @ angle
            action[:6] = np.r_[delta, angle] / spec["scale"][:6]
            settled = np.linalg.norm(delta) < 0.003 and np.linalg.norm(angle) < 0.02
        elif name == "move_base":
            pose = state["base_pose"]
            current = rotation(pose[3:])
            xy = current[:2, :2].T @ (destination - pose[:2])
            relative = initial.T @ current
            yaw = args["dyaw"] - np.arctan2(relative[1, 0], relative[0, 0])
            yaw = np.arctan2(np.sin(yaw), np.cos(yaw))
            settled = np.linalg.norm(xy) < 0.005 and abs(yaw) < 0.01
            # HybridMobileBase owns the torso/base channel split.
            action = world.sim_env.robots[0].composite_controller.create_action_vector(
                {"base": np.zeros(3) if settled else np.r_[xy, yaw] * 4, "base_mode": 1}
            )
        closure = getattr(world, "tool_closure", None)
        if closure is not None:
            fingers = arm["gripper_position"]
            width = abs(fingers[0] - fingers[1])
            error = width - 0.08 * (1 - closure)
            action[6] = np.clip(error / 0.01, -1, 1)
            if abs(error) > 0.004 and i < 12:
                settled = False
        result = world.step(np.clip(action, spec["low"], spec["high"]), render=False)
        yield result
        if settled:
            break
        state = result[0]["robot_state"]
