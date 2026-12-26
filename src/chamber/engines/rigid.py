"""`RigidBatchBackend`: the shared driver of real rigid-body engines behind native worlds.

Genesis, MuJoCo Warp, Newton, MotrixSim, SAPIEN (ManiSkill3) and Isaac Sim each simulate
the contacts of a declarative scene for real, but they differ only in a handful of
primitives. This base class owns everything else, identically for every engine:

* the robot: per-env `KinematicTargets` (the standard controllers' command integration);
  the end effector is a kinematic body the engine moves to the interpolated target every
  substep (with the matching velocity, so contact couplers see the motion);
* grasping: a gripper closing on a free body whose box (grown by the robot's grasp margin)
  contains the end effector holds it rigidly ("attach" grasp, as in Meta-World / RLBench
  style scripted grasps); opening releases it to the engine's physics;
* articulated scene joints (`joints:`) move kinematically with the end effector, exactly as
  in the reference backend (the engine needs no articulated appliance model);
* the `WorldState` (poses read back from the engine, AABBs from the declared extents and
  the body rotation) and the fallback projection renderer.

An engine subclass implements `build`, `write_poses`, `drive`, `substep`, `read_poses` and
optionally `render_env` (a real camera; the default renders the read-back state).
"""

from collections.abc import Sequence
from typing import Any

import numpy as np

from chamber.engines.controllers import (
    ArmTarget,
    ControlCommand,
    KinematicTargets,
    quat_normalize,
    quat_to_mat,
)
from chamber.engines.native_world import EpisodeInit, NativeTask
from chamber.engines.reference import (
    GRASP_CLOSE,
    GRASP_OPEN,
    SPRING_RATE,
    render_boxes,
    scene_boxes,
)

Pose = tuple[np.ndarray, np.ndarray]  # (pos (3,), quat (4,) w x y z)


class RigidBatchBackend:
    """A `BatchedBackend` skeleton over an engine's rigid bodies (see the module docstring)."""

    name = "rigid"

    def __init__(self, task: NativeTask, num_envs: int) -> None:
        self.task = task
        self.scene = task.scene
        self.robot = task.robot
        self.num_envs = int(num_envs)
        self.substeps = max(1, int(task.scene.n_substeps))
        self.sub_dt = task.control_dt / self.substeps
        self.free = [o for o in self.scene.objects if not o.fixed]
        self.targets: list[KinematicTargets | None] = [None] * self.num_envs
        self.held: list[dict[int, tuple[str, np.ndarray]]] = [{} for _ in range(self.num_envs)]
        self.joint_q: list[dict[str, float]] = [{} for _ in range(self.num_envs)]
        self.poses: list[dict[str, Pose]] = [{} for _ in range(self.num_envs)]
        self._built = False

    # ------------------------------------------------------------------ engine primitives

    def build(self) -> None:
        """Create the engine scene with `num_envs` envs (called once)."""
        raise NotImplementedError

    def write_poses(self, env_ids: Sequence[int], poses: Sequence[dict[str, Pose]]) -> None:
        """Teleport free bodies (zero velocity) in `env_ids` at reset."""
        raise NotImplementedError

    def drive(
        self,
        ee: Sequence[Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, float]] | None],
        held: Sequence[dict[str, Pose]],
    ) -> None:
        """Before one substep: per env, each arm's `(pos, quat, velocity, gripper)` target
        (None: hold) and the poses of the bodies the grippers hold."""
        raise NotImplementedError

    def substep(self) -> None:
        raise NotImplementedError

    def read_poses(self) -> list[dict[str, Pose]]:
        """Every free body's pose per env."""
        raise NotImplementedError

    def render_env(self, env: int, camera: str, hw: tuple[int, int]) -> np.ndarray | None:
        """A real camera image, or None for the projection renderer."""
        return None

    def drive_joints(self, targets: Sequence[np.ndarray | None]) -> None:
        """Joint-space robots: per env joint targets (engines with legged models)."""
        return None

    def read_joints(self, env: int) -> dict[str, dict[str, Any]]:
        """Robot joint states of joint-space robots (engines with legged models)."""
        return {}

    # ------------------------------------------------------------------ lifecycle

    def prewarm(self) -> None:
        if not self._built:
            self.build()
            self._built = True

    def close(self) -> None:
        return None

    def reset(self, env_ids: Sequence[int], inits: Sequence[EpisodeInit]) -> None:
        self.prewarm()
        poses = []
        for env, init in zip(env_ids, inits, strict=True):
            arms = [
                ArmTarget(np.array(p, float), quat_normalize(q), float(g)) for p, q, g in init.ee
            ]
            joints = None
            if self.task.joint_names:
                joints = np.zeros(len(self.task.joint_names))
                if init.robot_joints is not None:
                    n = min(len(joints), len(init.robot_joints))
                    joints[:n] = init.robot_joints[:n]
            self.targets[env] = KinematicTargets(
                arms=arms if self.robot.arms else [],
                workspace=self.scene.workspace,
                base=np.array(init.base, float),
                torso=init.torso,
                joints=joints,
                joint_range=self.robot.joint_range,
            )
            self.held[env] = {}
            self.joint_q[env] = dict(init.joints)
            poses.append(
                {
                    o.name: (
                        np.array(init.objects[o.name][0], float),
                        quat_normalize(init.objects[o.name][1]),
                    )
                    for o in self.free
                }
            )
        self.write_poses(env_ids, poses)
        self._drive_hold(set(env_ids))
        self.poses = self.read_poses()

    def _drive_hold(self, envs: set[int]) -> None:
        ee: list[Any] = [None] * self.num_envs
        for env in envs:
            targets = self.targets[env]
            if targets is not None:
                ee[env] = [(a.pos, a.quat, np.zeros(3), a.gripper) for a in targets.arms]
        self.drive(ee, [{} for _ in range(self.num_envs)])

    # ------------------------------------------------------------------ stepping

    def apply(self, commands: Sequence[ControlCommand | None]) -> None:
        starts: list[list[np.ndarray] | None] = [None] * self.num_envs
        ends: list[list[np.ndarray] | None] = [None] * self.num_envs
        for env, command in enumerate(commands):
            targets = self.targets[env]
            if command is None or targets is None:
                continue
            starts[env] = [a.pos.copy() for a in targets.arms]
            targets.apply(command, self.task.control_dt)
            ends[env] = [a.pos.copy() for a in targets.arms]
        self.drive_joints(
            [
                t.joints if t is not None and c is not None else None
                for t, c in zip(self.targets, commands, strict=True)
            ]
        )
        for k in range(1, self.substeps + 1):
            ee: list[Any] = [None] * self.num_envs
            held: list[dict[str, Pose]] = [{} for _ in range(self.num_envs)]
            for env in range(self.num_envs):
                targets, s, e = self.targets[env], starts[env], ends[env]
                if targets is None:
                    continue
                if s is None or e is None:
                    s = e = [a.pos for a in targets.arms]
                arms = []
                for i, arm in enumerate(targets.arms):
                    pos = s[i] + (e[i] - s[i]) * k / self.substeps
                    vel = (e[i] - s[i]) / self.task.control_dt
                    arms.append((pos, arm.quat, vel, arm.gripper))
                    if i in self.held[env]:
                        name, offset = self.held[env][i]
                        held[env][name] = (pos + offset, self.poses[env][name][1])
                    if s is not e:
                        motion = (e[i] - s[i]) / self.substeps
                        self._articulate(env, pos, motion)
                ee[env] = arms
            self.drive(ee, held)
            self.substep()
        self.poses = self.read_poses()
        for env, command in enumerate(commands):
            targets = self.targets[env]
            if command is None or targets is None:
                continue
            for i, arm in enumerate(targets.arms):
                self._grasp(env, i, arm)
            self._relax(env, [a.pos for a in targets.arms])

    def _grasp(self, env: int, i: int, arm: ArmTarget) -> None:
        if self.robot.pusher:
            return
        held = self.held[env]
        if i in held:
            if arm.gripper < GRASP_OPEN:
                held.pop(i)
            return
        if arm.gripper < GRASP_CLOSE:
            return
        taken = {n for n, _ in held.values()}
        margin = self.robot.grasp_margin
        for obj in self.free:
            if obj.name in taken or obj.name not in self.poses[env]:
                continue
            lo, hi = self._aabb(obj.name, *self.poses[env][obj.name])
            if np.all(arm.pos >= lo - margin) and np.all(arm.pos <= hi + margin):
                held[i] = (obj.name, self.poses[env][obj.name][0] - arm.pos)
                return

    def _articulate(self, env: int, ee: np.ndarray, motion: np.ndarray) -> None:
        for joint in self.scene.joints:
            if joint.handle is None or np.linalg.norm(ee - np.asarray(joint.handle)) > joint.reach:
                continue
            q = self.joint_q[env][joint.name] + joint.effective_gain * float(
                motion @ np.asarray(joint.drive)
            )
            self.joint_q[env][joint.name] = float(np.clip(q, *joint.range))

    def _relax(self, env: int, ees: Sequence[np.ndarray]) -> None:
        for joint in self.scene.joints:
            if not joint.spring or joint.handle is None:
                continue
            if all(np.linalg.norm(e - np.asarray(joint.handle)) > joint.reach for e in ees):
                q = self.joint_q[env][joint.name]
                self.joint_q[env][joint.name] = q + SPRING_RATE * (joint.range[0] - q)

    # ------------------------------------------------------------------ state

    def _aabb(self, name: str, pos: np.ndarray, quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        obj = self.scene.object(name)
        half = np.asarray(obj.half if obj is not None else (0.02, 0.02, 0.02), float)
        extent = np.abs(quat_to_mat(quat)) @ half
        return pos - extent, pos + extent

    def state(self, env: int) -> dict[str, Any]:
        bodies: dict[str, dict[str, Any]] = {}
        for obj in self.scene.objects:
            if obj.fixed:
                pos, quat = np.asarray(obj.pos, float), np.asarray(obj.quat, float)
            elif obj.name in self.poses[env]:
                pos, quat = self.poses[env][obj.name]
            else:
                continue
            lo, hi = self._aabb(obj.name, pos, quat)
            bodies[obj.name] = {
                "pos": pos.tolist(),
                "quat": quat.tolist(),
                "aabb": [lo.tolist(), hi.tolist()],
            }
        for region in self.scene.regions:
            if region.lo is not None and region.hi is not None:
                bodies[region.name] = {"aabb": [list(region.lo), list(region.hi)]}
        targets = self.targets[env]
        r = self.robot.ee_radius
        if targets is not None:
            for spec, arm in zip(self.robot.arms, targets.arms, strict=True):
                bodies[spec.ee_body] = {
                    "pos": arm.pos.tolist(),
                    "quat": arm.quat.tolist(),
                    "aabb": [(arm.pos - r).tolist(), (arm.pos + r).tolist()],
                }
        joints: dict[str, Any] = {
            j.name: {"q": self.joint_q[env].get(j.name, j.q), "range": list(j.range)}
            for j in self.scene.joints
        }
        joints.update(self.read_joints(env))
        grasped = sorted(n for n, _ in self.held[env].values())
        return {"bodies": bodies, "joints": joints, "grasped": grasped}

    def proprio(self, env: int) -> dict[str, Any]:
        targets = self.targets[env]
        if targets is None:
            return {}
        out: dict[str, Any] = {}
        if self.robot.pusher and targets.arms:
            out["pusher_pos"] = targets.arms[0].pos.tolist()
            return out
        for spec, arm in zip(self.robot.arms, targets.arms, strict=True):
            out[f"{spec.prefix}_eef_pos"] = arm.pos.tolist()
            out[f"{spec.prefix}_eef_quat"] = arm.quat.tolist()
            out[f"{spec.prefix}_gripper_qpos"] = [arm.gripper]
        if targets.joints is not None:
            joints = self.read_joints(env)
            out["joint_pos"] = [joints[n]["q"] for n in self.task.joint_names if n in joints]
        return out

    def render(self, env: int, camera: str, hw: tuple[int, int]) -> np.ndarray:
        image = self.render_env(env, camera, hw)
        if image is not None:
            return np.asarray(image, dtype=np.uint8)[..., :3]
        targets = self.targets[env]
        arms = targets.arms if targets is not None else []
        return render_boxes(
            self.task, arms, scene_boxes(self.task, self.state(env)["bodies"]), camera, hw
        )


__all__ = ["Pose", "RigidBatchBackend"]
