"""`MJWarpNativeWorld`: any chamber/0.4 MuJoCo Warp task, with no pack (`mjwarp@0.1`).

`MJWarpBatchedWorld` is a `NativeBatchedWorld` over `nworld` batched MuJoCo worlds;
`MJWarpNativeWorld` is its single-env view, the world entry of eval trials.

The real backend (`MJWarpBackend`, when `mujoco_warp` is installed and `physics` is not
`reference`) loads `world/<scene_file>` or composes the MJCF of the declarative scene
(`chamber.engines.mujoco.native.compose_mjcf`: mocap-welded grippers / pushers), moves it
to the GPU with `mujoco_warp.put_model` / `put_data(nworld=N)`, writes mocap targets,
gripper controls and resets into the batched `Data` arrays, steps with `mujoco_warp.step`
(the first step compiles and graph-captures the kernels: `prewarm`), reads `xpos` /
`xquat` back, and renders world 0 with `mujoco.Renderer` after `get_data_into`. It is not
exercised by Chamber's CPU-only CI.

Joint-space legged robots (`unitree_g1`, `unitree_go2`: `joints` + `base_body`) of a scene
without a `scene_file` load their model from the task's read-only robot asset, named after
the robot (`unitree-g1` for `unitree_g1`; `robot_model_path`): `<root>/<version>.urdf` (or
`.xml`, or the root itself when it is a file), where the root is the asset's mount
(`WorldConfig.assets`, inside a sandbox) when it exists, else the host store's
`$CHAMBER_ASSET_<NAME>`. `$CHAMBER_ROBOT_MODEL_<ROBOT>` (a model file, e.g.
`CHAMBER_ROBOT_MODEL_UNITREE_G1=/.../g1_29dof_rev_1_0.urdf`) is the legacy fallback. The
backend gives the base body a free joint (a floating base), adds one position actuator per
driven joint (`ROBOT_KP` / `ROBOT_KV`, joint armature `ROBOT_ARMATURE`), grafts the robot
onto the composed scene (floor, lights, cameras), places it with its lowest collision
vertex on the floor in the episode's start posture, writes the joint targets of the
`joint_pos` controller into `ctrl` each control step and reports `joint_pos` /
`joint_vel` / `base_pos` / `base_quat` and the base body's pose (`WorldState`). Measured
on the 5090b with `mujoco 4.2.0` + `mujoco_warp 4.2.0` (`reports/waved/d3/summary.md`).
"""

import os
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from chamber.engines.mujoco.native import FINGER_TRAVEL, compose_mjcf
from chamber.engines.native_world import BatchedBackend, NativeBatchedView, NativeBatchedWorld
from chamber.engines.rigid import Pose, RigidBatchBackend

NCONMAX = 128
NJMAX = 512
# Floating-base joint-space robots: position-actuator gains and the joint armature.
ROBOT_KP = 500.0
ROBOT_KV = 25.0
ROBOT_ARMATURE = 0.02
ROBOT_NCONMAX = 96
ROBOT_NJMAX = 384


def robot_model_env(robot: str) -> str:
    """The env var naming a legged robot's model file (`CHAMBER_ROBOT_MODEL_UNITREE_G1`)."""
    return "CHAMBER_ROBOT_MODEL_" + "".join(c if c.isalnum() else "_" for c in robot).upper()


def robot_asset_name(robot: str) -> str:
    """The read-only asset holding a legged robot's model (`unitree-g1` for `unitree_g1`)."""
    return robot.replace("_", "-")


def robot_model_path(
    robot: str,
    assets: Mapping[str, str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path | None:
    """A legged robot's URDF / MJCF on this machine, or None.

    The task's robot asset first (its declared mount, else `$CHAMBER_ASSET_<NAME>`):
    `<root>/<version>.urdf` / `.xml` (`<version>` = the mount's last component), or the
    root itself when it is a file; then the legacy `$CHAMBER_ROBOT_MODEL_<ROBOT>` file.
    """
    env = os.environ if environ is None else environ
    name = robot_asset_name(robot)
    mount = (assets or {}).get(name)
    version = PurePosixPath(mount).name if mount else None
    host = env.get("CHAMBER_ASSET_" + "".join(c if c.isalnum() else "_" for c in name).upper())
    for root in (mount, host):
        if not root or not Path(root).exists():
            continue
        root_path = Path(root)
        if root_path.is_file():
            return root_path
        for suffix in (".urdf", ".xml") if version else ():
            if (root_path / f"{version}{suffix}").is_file():
                return root_path / f"{version}{suffix}"
    legacy = env.get(robot_model_env(robot))
    return Path(legacy) if legacy and os.path.isfile(legacy) else None


def _lowest_point(mujoco: Any, model: Any, data: Any) -> float:
    """The lowest collision point (mesh vertices, other geoms' bounding spheres) in `data`."""
    low = np.inf
    for g in range(model.ngeom):
        if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
            continue
        if model.geom_bodyid[g] == 0:
            continue  # The floor and other world geoms.
        pos, mat = data.geom_xpos[g], data.geom_xmat[g].reshape(3, 3)
        mesh = int(model.geom_dataid[g])
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and mesh >= 0:
            adr, n = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
            verts = model.mesh_vert[adr : adr + n] @ mat.T + pos
            low = min(low, float(verts[:, 2].min()))
        else:
            low = min(low, float(pos[2] - model.geom_rbound[g]))
    return float(low)


class MJWarpBackend(RigidBatchBackend):
    """MuJoCo Warp batched worlds behind `RigidBatchBackend`."""

    name = "mjwarp"

    def build(self) -> None:
        import mujoco
        import mujoco_warp as mjw

        self.mj, self.mjw = mujoco, mjw
        self.legged = bool(self.task.joint_names) and self.robot.base_body is not None
        if self.scene.scene_file is not None:
            model = mujoco.MjModel.from_xml_path(str(self.scene.scene_file))
        elif self.legged:
            model = self._legged_model()
        else:
            model = mujoco.MjModel.from_xml_string(compose_mjcf(self.scene, handles=False))
        model.opt.timestep = self.sub_dt
        self.model = model
        self.data = mujoco.MjData(model)
        mujoco.mj_forward(model, self.data)
        obj = mujoco.mjtObj

        def find(kind: Any, name: str) -> int:
            return int(mujoco.mj_name2id(model, kind, name))

        self.body_ids = {o.name: find(obj.mjOBJ_BODY, o.name) for o in self.free}
        self.free_adr = {}
        for name, bid in self.body_ids.items():
            jnt = int(model.body_jntadr[bid]) if bid >= 0 else -1
            if jnt >= 0:
                self.free_adr[name] = (int(model.jnt_qposadr[jnt]), int(model.jnt_dofadr[jnt]))
        self.mocap = [
            int(model.body_mocapid[find(obj.mjOBJ_BODY, f"{a.prefix}_mocap")])
            for a in self.robot.arms
        ]
        self.fingers = [
            [
                find(obj.mjOBJ_ACTUATOR, f"{a.prefix}_{side}_finger_joint_act")
                for side in ("left", "right")
            ]
            for a in self.robot.arms
        ]
        self._index_robot()
        self.m = mjw.put_model(model)
        nconmax, njmax = (ROBOT_NCONMAX, ROBOT_NJMAX) if self.legged else (NCONMAX, NJMAX)
        self.d = mjw.put_data(model, self.data, nworld=self.num_envs, nconmax=nconmax, njmax=njmax)
        self._renderers: dict[tuple[int, int], Any] = {}
        self._qpos = np.tile(self.data.qpos, (self.num_envs, 1))
        self._qvel = np.zeros((self.num_envs, model.nv))

    # ------------------------------------------------------------------ legged robots

    def _legged_model(self) -> Any:
        """The composed scene plus the robot's URDF / MJCF on a free (floating) base."""
        mujoco = self.mj
        assets = getattr(getattr(self.task, "config", None), "assets", None)
        path = robot_model_path(self.robot.name, assets)
        if path is None:
            name = robot_asset_name(self.robot.name)
            var = "CHAMBER_ASSET_" + name.replace("-", "_").upper()
            raise RuntimeError(
                f"{self.robot.name} on mjwarp needs its robot model (the scene has no "
                f"scene_file): declare the `{name}` asset and provide it on the host "
                f"(${var} or $CHAMBER_ASSETS_DIR/{name}/<version>), or set the legacy "
                f"${robot_model_env(self.robot.name)} to an URDF or MJCF file"
            )
        robot = mujoco.MjSpec.from_file(str(path))
        base = robot.body(self.robot.base_body)
        if base is None:
            raise RuntimeError(f"{path}: no base body {self.robot.base_body!r}")
        if not any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in base.joints):
            base.add_freejoint(name=f"{self.robot.base_body}_free")
        for joint in robot.joints:
            if joint.type != mujoco.mjtJoint.mjJNT_FREE:
                joint.armature = max(float(joint.armature), ROBOT_ARMATURE)
        for name in self.task.joint_names:
            if robot.joint(name) is None:
                raise RuntimeError(f"{path}: no joint {name!r} of {self.robot.name}")
            act = robot.add_actuator(
                name=f"{name}_pos", target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT
            )
            act.set_to_position(kp=ROBOT_KP, kv=ROBOT_KV)
        scene = mujoco.MjSpec.from_string(compose_mjcf(self.scene, handles=False))
        scene.worldbody.add_frame().attach_body(base, "", "")
        return scene.compile()

    def _index_robot(self) -> None:
        model, mujoco = self.model, self.mj
        self.base_id = -1
        self.base_adr: tuple[int, int] | None = None
        self.joint_adr: list[tuple[int, int]] = []
        self.joint_act: list[int] = []
        if not self.legged:
            return
        obj = mujoco.mjtObj
        self.base_id = int(mujoco.mj_name2id(model, obj.mjOBJ_BODY, self.robot.base_body))
        jnt = int(model.body_jntadr[self.base_id])
        self.base_adr = (int(model.jnt_qposadr[jnt]), int(model.jnt_dofadr[jnt]))
        for name in self.task.joint_names:
            jid = int(mujoco.mj_name2id(model, obj.mjOBJ_JOINT, name))
            self.joint_adr.append((int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])))
            self.joint_act.append(int(mujoco.mj_name2id(model, obj.mjOBJ_ACTUATOR, f"{name}_pos")))
        self._stand_height: dict[tuple[float, ...], float] = {}

    def _standing_qpos(self, joints: np.ndarray, base: Sequence[float]) -> np.ndarray:
        """Default qpos in `joints`, the base at `base` xy with its feet on the floor."""
        mujoco, model = self.mj, self.model
        assert self.base_adr is not None
        qpos = self.data.qpos.copy()
        for (adr, _), q in zip(self.joint_adr, joints, strict=True):
            qpos[adr] = q
        key = tuple(np.round(joints, 6))
        if key not in self._stand_height:
            data = mujoco.MjData(model)
            data.qpos[:] = qpos
            data.qpos[self.base_adr[0] : self.base_adr[0] + 7] = (0, 0, 0, 1, 0, 0, 0)
            mujoco.mj_kinematics(model, data)
            self._stand_height[key] = -_lowest_point(mujoco, model, data) + 1e-3
        a = self.base_adr[0]
        qpos[a : a + 3] = (float(base[0]), float(base[1]), self._stand_height[key])
        qpos[a + 3 : a + 7] = (1.0, 0.0, 0.0, 0.0)
        return qpos

    def reset(self, env_ids: Sequence[int], inits: Sequence[Any]) -> None:
        super().reset(env_ids, inits)
        if not self.legged:
            return
        qpos, qvel = self.d.qpos.numpy(), self.d.qvel.numpy()
        ctrl = self.d.ctrl.numpy()
        for env, init in zip(env_ids, inits, strict=True):
            targets = self.targets[env]
            joints = targets.joints if targets is not None else None
            if joints is None:
                continue
            qpos[env] = self._standing_qpos(joints, init.base)
            qvel[env] = 0.0
            for act, q in zip(self.joint_act, joints, strict=True):
                ctrl[env, act] = q
        self.d.qpos.assign(qpos)
        self.d.qvel.assign(qvel)
        self.d.ctrl.assign(ctrl)
        self.mjw.forward(self.m, self.d)
        self.poses = self.read_poses()

    def drive_joints(self, targets: Sequence[np.ndarray | None]) -> None:
        if not self.legged or all(t is None for t in targets):
            return
        ctrl = self.d.ctrl.numpy()
        for env, joints in enumerate(targets):
            if joints is not None:
                ctrl[env, self.joint_act] = joints
        self.d.ctrl.assign(ctrl)

    def read_joints(self, env: int) -> dict[str, dict[str, Any]]:
        if not self.legged:
            return {}
        lo, hi = self.robot.joint_range
        return {
            name: {"q": float(self._qpos[env, adr]), "range": [lo, hi]}
            for name, (adr, _) in zip(self.task.joint_names, self.joint_adr, strict=True)
        }

    def base_pose(self, env: int) -> tuple[np.ndarray, np.ndarray]:
        assert self.base_adr is not None
        a = self.base_adr[0]
        qpos = self._qpos[env]
        return qpos[a : a + 3].astype(float), qpos[a + 3 : a + 7].astype(float)

    def state(self, env: int) -> dict[str, Any]:
        out = super().state(env)
        if self.legged:
            pos, quat = self.base_pose(env)
            r = 0.1
            out["bodies"][str(self.robot.base_body)] = {
                "pos": pos.tolist(),
                "quat": quat.tolist(),
                "aabb": [(pos - r).tolist(), (pos + r).tolist()],
            }
        return out

    def proprio(self, env: int) -> dict[str, Any]:
        out = super().proprio(env)
        if self.legged and out:
            out["joint_vel"] = [float(self._qvel[env, dof]) for _, dof in self.joint_adr]
            pos, quat = self.base_pose(env)
            out["base_pos"], out["base_quat"] = pos.tolist(), quat.tolist()
        return out

    def prewarm(self) -> None:
        first = not self._built
        super().prewarm()
        if first:
            self.mjw.step(self.m, self.d)  # Compiles (and graph-captures) the kernels.

    def write_poses(self, env_ids: Sequence[int], poses: Sequence[dict[str, Pose]]) -> None:
        qpos, qvel = self.d.qpos.numpy(), self.d.qvel.numpy()
        for env, pose in zip(env_ids, poses, strict=True):
            qpos[env] = self.data.qpos
            qvel[env] = 0.0
            for name, (pos, quat) in pose.items():
                if name in self.free_adr:
                    adr = self.free_adr[name][0]
                    qpos[env, adr : adr + 3], qpos[env, adr + 3 : adr + 7] = pos, quat
        self.d.qpos.assign(qpos)
        self.d.qvel.assign(qvel)

    def drive(self, ee: Sequence[Any], held: Sequence[dict[str, Pose]]) -> None:
        if not self.robot.arms and not any(held):
            return  # Joint-space robots: `drive_joints` sets `ctrl` once per control step.
        mpos, mquat = self.d.mocap_pos.numpy(), self.d.mocap_quat.numpy()
        ctrl = self.d.ctrl.numpy()
        for env, arms in enumerate(ee):
            if arms is None:
                continue
            for i, (pos, quat, _vel, gripper) in enumerate(arms):
                if self.mocap[i] >= 0:
                    mpos[env, self.mocap[i]], mquat[env, self.mocap[i]] = pos, quat
                for a in self.fingers[i]:
                    if a >= 0:
                        ctrl[env, a] = gripper * FINGER_TRAVEL
        self.d.mocap_pos.assign(mpos)
        self.d.mocap_quat.assign(mquat)
        self.d.ctrl.assign(ctrl)
        if any(held):
            qpos, qvel = self.d.qpos.numpy(), self.d.qvel.numpy()
            for env, bodies in enumerate(held):
                for name, (pos, quat) in bodies.items():
                    if name in self.free_adr:
                        adr, dof = self.free_adr[name]
                        qpos[env, adr : adr + 3], qpos[env, adr + 3 : adr + 7] = pos, quat
                        qvel[env, dof : dof + 6] = 0.0
            self.d.qpos.assign(qpos)
            self.d.qvel.assign(qvel)

    def substep(self) -> None:
        self.mjw.step(self.m, self.d)

    def read_poses(self) -> list[dict[str, Pose]]:
        # One device -> host copy per control step (joint / base state of every env).
        self._qpos, self._qvel = self.d.qpos.numpy(), self.d.qvel.numpy()
        xpos, xquat = self.d.xpos.numpy(), self.d.xquat.numpy()
        return [
            {
                name: (xpos[env, bid].astype(float), xquat[env, bid].astype(float))
                for name, bid in self.body_ids.items()
                if bid >= 0
            }
            for env in range(self.num_envs)
        ]

    def render_env(self, env: int, camera: str, hw: tuple[int, int]) -> np.ndarray | None:
        if env != 0:  # `get_data_into` copies world 0.
            return None
        self.mjw.get_data_into(self.data, self.model, self.d)
        key = (int(hw[0]), int(hw[1]))
        renderer = self._renderers.get(key)
        if renderer is None:
            renderer = self._renderers[key] = self.mj.Renderer(self.model, *key)
        cam = int(self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_CAMERA, camera))
        if cam < 0:
            return None
        renderer.update_scene(self.data, camera=cam)
        return np.asarray(renderer.render(), dtype=np.uint8)

    def close(self) -> None:
        for renderer in getattr(self, "_renderers", {}).values():
            renderer.close()


class MJWarpBatchedWorld(NativeBatchedWorld):
    """`mjwarp@0.1` native worlds, `num_envs` at a time."""

    engine = "mjwarp"
    native_module = "mujoco_warp"

    def native_backend(self, num_envs: int) -> BatchedBackend:
        return MJWarpBackend(self.task, num_envs)


class MJWarpNativeWorld(NativeBatchedView):
    """The `mjwarp@0.1` single-env world (`default_adapter`)."""

    batched_world = MJWarpBatchedWorld


__all__ = [
    "MJWarpBackend",
    "MJWarpBatchedWorld",
    "MJWarpNativeWorld",
    "robot_asset_name",
    "robot_model_path",
]
