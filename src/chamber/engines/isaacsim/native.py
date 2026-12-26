"""`IsaacSimNativeWorld`: any chamber/0.4 Isaac Sim task, with no pack (`isaacsim@5.1`).

The `isaacsim@5.1` manifest's `default_adapter` (on Kit's main thread, see the manifest).
The real backend (`IsaacSimBackend`, when `isaacsim` is installed and `physics` is not
`reference`) starts a headless `SimulationApp`, builds an `isaacsim.core.api.World`
(`physics_dt` = the substep), adds a ground plane, references the task's `scene_file`
USD under `/World/Scene`, spawns every declarative object as a dynamic / fixed cuboid,
sphere or cylinder prim, one kinematic end-effector sphere per arm (single and dual arm)
and the declared cameras (`isaacsim.sensors.camera.Camera`, aimed with
`set_camera_view`). Robot, grasp and articulation logic is
`chamber.engines.rigid.RigidBatchBackend`'s; Tier-2 `world/hooks.py` work as on every
native world. Without Isaac Sim the world runs on the deterministic reference backend; the
real path is not exercised by Chamber's CI.

When the task's `scene_file` is an original USD scene (`@<asset>/...`, `.usd*` or a simulation
layout `.json`) that exists on this host, `IsaacSimNativeWorld` uses `IsaacSimUsdBackend`
instead: `chamber.engines.isaacsim.usd_loader.UsdSceneLoader` loads the original stage (room,
lights, MDL materials, robots, textured objects; `scene.yaml` `lighting:` / `rendering:` give
it the original's lights and RTX settings), the declarative objects bind to its prims and the
real ARX X5 arms are driven through IK with contact-only grasping. Asset names resolve through
`WorldConfig.assets`, else the host's `$CHAMBER_ASSET_<NAME>`. When the scene file or its
asset is absent the world falls back to `IsaacSimBackend` (primitives, no scene file).
"""

import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from chamber.engines.isaacsim import usd_loader
from chamber.engines.isaacsim.eval_layout import LAYOUT_SUFFIX
from chamber.engines.native_world import BatchEnvBackend, NativeBackend, NativeTask, NativeWorld
from chamber.engines.rigid import Pose, RigidBatchBackend

ASSET_ENV_PREFIX = "CHAMBER_ASSET_"  # `chamber.spec.runtime_spec.asset_env_var` (host store)


def asset_env_var(name: str) -> str:
    """`CHAMBER_ASSET_<NAME>` for an asset name (`scene-repo` -> `..._SCENE_REPO`)."""
    return ASSET_ENV_PREFIX + "".join(c if c.isalnum() else "_" for c in name).upper()


def scene_assets(task: NativeTask, environ: Any = None) -> dict[str, str]:
    """Asset name -> root: the task's declared mounts, else the host's `$CHAMBER_ASSET_<NAME>`
    for the asset its `scene_file` names."""
    env = os.environ if environ is None else environ
    assets = dict(getattr(task.config, "assets", None) or {})
    try:
        ref = usd_loader.scene_file_ref(task.scene.raw.get("scene_file"))
    except usd_loader.UsdSceneError:
        return assets
    if ref is not None and ref[0] is not None and ref[0] not in assets:
        root = env.get(asset_env_var(ref[0]))
        if root:
            assets[ref[0]] = root
    return assets


def usd_scene_path(task: NativeTask, environ: Any = None) -> Path | None:
    """The original USD scene (or simulation layout) `IsaacSimUsdBackend` loads, when the task
    declares one (`@<asset>/...`, `.usd*` or a layout `.json`) and it exists on this host."""
    raw = task.scene.raw.get("scene_file")
    try:
        ref = usd_loader.scene_file_ref(raw)
        if ref is None:
            return None
        suffix = Path(ref[1]).suffix.lower()
        if ref[0] is None and suffix not in (*usd_loader.USD_SUFFIXES, LAYOUT_SUFFIX):
            return None
        path = usd_loader.resolve_scene_file(raw, task.scene.world_dir, scene_assets(task, environ))
        if path is None or not path.is_file():
            return None
        usd_loader.scene_kind(path)
    except usd_loader.UsdSceneError:
        return None
    return path


class IsaacSimBackend(RigidBatchBackend):
    """One Isaac Sim `World` behind `RigidBatchBackend` (one env)."""

    name = "isaacsim"

    def build(self) -> None:
        from isaacsim import SimulationApp

        self.app = SimulationApp({"headless": True})
        from isaacsim.core.api import World
        from isaacsim.core.api import objects as prims
        from isaacsim.core.utils.stage import add_reference_to_stage

        world = World(
            physics_dt=self.sub_dt, rendering_dt=self.task.control_dt, stage_units_in_meters=1.0
        )
        world.scene.add_default_ground_plane()
        scene_file = self.scene.scene_file
        usd = scene_file is not None and scene_file.suffix.lower() in usd_loader.USD_SUFFIXES
        if usd and scene_file.is_file():
            add_reference_to_stage(str(scene_file), "/World/Scene")
        self.prims: dict[str, Any] = {}
        for obj in self.scene.objects:
            kind = "Fixed" if obj.fixed else "Dynamic"
            common = {
                "prim_path": f"/World/{obj.name}",
                "name": obj.name,
                "position": np.asarray(obj.pos),
                "orientation": np.asarray(obj.quat),
                "color": np.asarray(obj.rgba[:3]),
            }
            if not obj.fixed:
                common["mass"] = obj.mass
            if obj.shape == "sphere":
                prim = getattr(prims, f"{kind}Sphere")(radius=obj.size[0], **common)
            elif obj.shape == "cylinder":
                prim = getattr(prims, f"{kind}Cylinder")(
                    radius=obj.size[0], height=2 * obj.size[1], **common
                )
            else:
                prim = getattr(prims, f"{kind}Cuboid")(scale=2 * np.asarray(obj.half), **common)
            self.prims[obj.name] = world.scene.add(prim)
        self.ee: list[Any] = []
        for arm in self.robot.arms:
            sphere = prims.DynamicSphere(
                prim_path=f"/World/{arm.ee_body}",
                name=arm.ee_body,
                radius=self.robot.ee_radius,
                position=np.array([0.0, 0.0, 1.0]),
                color=np.array([0.2, 0.25, 0.65]),
                mass=1.0,
            )
            self.ee.append(world.scene.add(sphere))
        self.cameras: dict[str, Any] = {}
        self.world = world
        world.reset()
        self._cameras()

    def _cameras(self) -> None:
        from isaacsim.core.utils.viewports import set_camera_view
        from isaacsim.sensors.camera import Camera

        for name in self.task.config.cameras:
            decl = self.scene.cameras.get(name)
            if decl is None or decl.pos is None:
                continue
            h, w = self.task.config.hw(name)
            path = f"/World/cameras/{name}"
            cam = Camera(prim_path=path, resolution=(w, h))
            cam.initialize()
            set_camera_view(
                eye=np.asarray(decl.pos),
                target=np.asarray(decl.lookat or (0.0, 0.0, 0.0)),
                camera_prim_path=path,
            )
            self.cameras[name] = cam

    def write_poses(self, env_ids: Sequence[int], poses: Sequence[dict[str, Pose]]) -> None:
        for pose in poses:
            for name, (pos, quat) in pose.items():
                prim = self.prims[name]
                prim.set_world_pose(position=pos, orientation=quat)
                prim.set_linear_velocity(np.zeros(3))
                prim.set_angular_velocity(np.zeros(3))

    def drive(self, ee: Sequence[Any], held: Sequence[dict[str, Pose]]) -> None:
        arms = ee[0]
        if arms is not None:
            for prim, (pos, quat, vel, _g) in zip(self.ee, arms, strict=True):
                prim.set_world_pose(position=pos, orientation=quat)
                prim.set_linear_velocity(np.asarray(vel))
        for name, (pos, quat) in held[0].items():
            prim = self.prims[name]
            prim.set_world_pose(position=pos, orientation=quat)
            prim.set_linear_velocity(np.zeros(3))

    def substep(self) -> None:
        self.world.step(render=False)

    def read_poses(self) -> list[dict[str, Pose]]:
        out: dict[str, Pose] = {}
        for obj in self.free:
            pos, quat = self.prims[obj.name].get_world_pose()
            out[obj.name] = (np.asarray(pos, float), np.asarray(quat, float))
        return [out]

    def render_env(self, env: int, camera: str, hw: tuple[int, int]) -> np.ndarray | None:
        cam = self.cameras.get(camera)
        if cam is None:
            return None
        self.world.render()
        rgba = cam.get_rgba()
        if rgba is None or np.size(rgba) == 0:
            return None
        return np.asarray(rgba)[..., :3].astype(np.uint8)

    def close(self) -> None:
        app = getattr(self, "app", None)
        if app is not None:
            app.close()


class IsaacSimUsdBackend(RigidBatchBackend):
    """One `UsdSceneLoader` stage (the task's original USD scene) behind `RigidBatchBackend`.

    Declared objects bind to the stage's prims (PhysX rigid bodies); reset writes their
    `scene.yaml` poses, `read_poses` reads PhysX back, the cameras are the loader's RTX
    cameras. The robot preset's articulations (`usd_loader.usd_robot`: `arx_x5_dual` only; any
    other preset raises) are the end effectors: every substep each arm's Tier-0 target
    `(pos, quat, gripper)` becomes joint targets through its IK (`usd_loader.X5Kinematics`,
    tool point between the fingertips) and the gripper's joint7 / joint8 targets, tracked by
    the simulator's PD gains. Grasping is PhysX contact and friction
    only: nothing is attached or teleported while the episode runs. An object counts as
    grasped while the closed fingers are stopped on it (`grasped:` stages). Declared joints are
    PhysX prismatic carriages, read back from PhysX. `proprio` reports the commanded
    end-effector targets (the arm tracks them with PD lag); `state()` the measured tool
    points. Reset keeps the arms at their initial joints (`init_state.robot_joints`, else the
    USD pose) and starts their position targets at the measured tool points.
    """

    name = "isaacsim-usd"
    # A closed gripper whose fingers stay this open (m) is stopped on an object.
    STALLED_FINGER = 0.004
    # ... within this distance (m) of the tool point (the object's pose).
    GRASP_REACH = 0.06

    def __init__(self, task: NativeTask, num_envs: int, assets: dict[str, str]) -> None:
        super().__init__(task, num_envs)
        # Fail before Kit starts when USD scenes cannot drive the task's robot preset.
        self.usd_robot = usd_loader.usd_robot(self.robot.name)
        self.assets = assets
        self.ik_error: list[float] = []

    def build(self) -> None:
        self.app = usd_loader.start_app(["--enable", "isaacsim.sensors.camera"])
        from isaacsim.core.prims import SingleRigidPrim

        cams = tuple(self.task.config.cameras)
        self.loader = usd_loader.UsdSceneLoader(
            self.scene,
            self.assets,
            cameras=cams,
            hw={c: tuple(self.task.config.hw(c)) for c in cams},
            work_dir=tempfile.mkdtemp(prefix="chamber-usd-"),
            physics_dt=self.sub_dt,
        )
        self.loader.build()
        self.bodies: dict[str, Any] = {}
        for obj in self.free:
            path = self.loader.objects.get(obj.name)
            if path is not None:
                body = SingleRigidPrim(prim_path=path, name=f"chamber_{obj.name}")
                body.initialize()
                self.bodies[obj.name] = body
        n = min(len(self.loader.robots), len(self.robot.arms))
        robot = self.usd_robot
        self.kin = [robot.kinematics(self.loader.link_pose(i, "base_link")) for i in range(n)]
        self.dofs = []
        for i in range(n):
            names = list(self.loader.robots[i].dof_names)
            arm = [names.index(j) for j in robot.arm_joints]
            fingers = [names.index(j) for j in robot.gripper_joints if j in names]
            self.dofs.append((arm, fingers))
        self.seeds = [self._q_arm(i) for i in range(n)]
        self.ik_error = [0.0] * n
        self._goals: list[Any] = [None] * n
        self._hold = True

    # ------------------------------------------------------------------ X5 arms

    def _q_arm(self, i: int) -> np.ndarray:
        return self.loader.robot_q(i)[self.dofs[i][0]]

    def measured(self, i: int) -> Pose:
        """Arm `i`'s tool point and Chamber end-effector orientation, from its joints."""
        pos, rot = self.kin[i].tool(self._q_arm(i))
        return pos, self.usd_robot.flange_to_ee(rot)

    def fingers(self, i: int) -> np.ndarray:
        return self.loader.robot_q(i)[self.dofs[i][1]]

    def _arm_targets(self, i: int, pos: np.ndarray, quat: np.ndarray, gripper: float) -> None:
        goal = (tuple(np.round(pos, 6)), tuple(np.round(quat, 6)))
        if goal != self._goals[i]:
            q, err = self.kin[i].ik(pos, self.usd_robot.ee_to_flange(quat), self.seeds[i])
            self.seeds[i], self.ik_error[i], self._goals[i] = q, err, goal
        target = self.loader.robot_q(i)
        arm, fingers = self.dofs[i]
        target[arm] = self.seeds[i]
        g = float(np.clip(gripper, 0.0, 1.0))
        open_, closed = self.usd_robot.finger_open, self.usd_robot.finger_closed
        target[fingers] = (1.0 - g) * open_ + g * closed
        self.loader.set_robot_targets(i, target)

    def reset(self, env_ids: Sequence[int], inits: Sequence[Any]) -> None:
        self.prewarm()
        self._hold = True  # reset: the arms keep their initial joints
        try:
            super().reset(env_ids, inits)
        finally:
            self._hold = False
        init = inits[0] if inits else None
        for name in self.loader.joints:
            q = (init.joints if init is not None else {}).get(name)
            if q is not None:
                self.loader.set_joint_q(name, float(q))
        targets = self.targets[0]
        for i in range(len(self.kin)):
            self.seeds[i] = self._q_arm(i)
            self._goals[i] = None
            if targets is not None and i < len(targets.arms):
                # Tier-0 targets start at the arm's real tool point (KinematicTargets
                # integrates relative commands from there), oriented as `init_state` says
                # (`ee_quat`, by default a top-down grasp).
                targets.arms[i].pos = self.measured(i)[0]
        self.poses = self.read_poses()

    # ------------------------------------------------------------------ engine primitives

    def write_poses(self, env_ids: Sequence[int], poses: Sequence[dict[str, Pose]]) -> None:
        for pose in poses:
            for name, (pos, quat) in pose.items():
                body = self.bodies.get(name)
                if body is None:
                    continue
                body.set_world_pose(position=np.asarray(pos), orientation=np.asarray(quat))
                body.set_linear_velocity(np.zeros(3))
                body.set_angular_velocity(np.zeros(3))

    def drive(self, ee: Sequence[Any], held: Sequence[dict[str, Pose]]) -> None:
        # Held bodies move only through finger contacts: `held` is bookkeeping, not a pose.
        arms = ee[0]
        if arms is None or self._hold:
            return
        for i, (pos, quat, _vel, g) in enumerate(arms[: len(self.kin)]):
            self._arm_targets(i, np.asarray(pos, float), np.asarray(quat, float), float(g))

    def _grasp(self, env: int, i: int, arm: Any) -> None:
        if i >= len(self.kin):
            super()._grasp(env, i, arm)
            return
        from chamber.engines.reference import GRASP_CLOSE

        held = self.held[env]
        taken = {n for j, (n, _) in held.items() if j != i}
        held.pop(i, None)
        if arm.gripper < GRASP_CLOSE or np.min(self.fingers(i)) < self.STALLED_FINGER:
            return
        tool = self.measured(i)[0]
        near = sorted(
            (float(np.linalg.norm(self.poses[env][o.name][0] - tool)), o.name)
            for o in self.free
            if o.name in self.poses[env] and o.name not in taken
        )
        if near and near[0][0] <= self.GRASP_REACH:
            held[i] = (near[0][1], np.zeros(3))

    def read_joints(self, env: int) -> dict[str, dict[str, Any]]:
        return {
            name: {"q": self.loader.joint_q(name), "range": list(j["range"])}
            for name, j in self.loader.joints.items()
        }

    def substep(self) -> None:
        self.loader.world.step(render=False)

    def read_poses(self) -> list[dict[str, Pose]]:
        out: dict[str, Pose] = {}
        for name, body in self.bodies.items():
            pos, quat = body.get_world_pose()
            out[name] = (np.asarray(pos, float), np.asarray(quat, float))
        return [out]

    # ------------------------------------------------------------------ state

    def state(self, env: int) -> dict[str, Any]:
        out = super().state(env)
        r = self.robot.ee_radius
        for i, spec in enumerate(self.robot.arms[: len(self.kin)]):
            pos, quat = self.measured(i)
            out["bodies"][spec.ee_body] = {
                "pos": pos.tolist(),
                "quat": quat.tolist(),
                "aabb": [(pos - r).tolist(), (pos + r).tolist()],
            }
        return out

    def render_env(self, env: int, camera: str, hw: tuple[int, int]) -> np.ndarray | None:
        return self.loader.render(camera)

    def close(self) -> None:
        loader = getattr(self, "loader", None)
        if loader is not None:
            loader.close()
        app = getattr(self, "app", None)
        if app is not None:
            app.close()


class IsaacSimNativeWorld(NativeWorld):
    """The `isaacsim@5.1` native world (`default_adapter`)."""

    engine = "isaacsim"
    native_module = "isaacsim"

    def native_backend(self) -> NativeBackend:
        if usd_scene_path(self.task) is not None:
            return BatchEnvBackend(IsaacSimUsdBackend(self.task, 1, scene_assets(self.task)))
        return BatchEnvBackend(IsaacSimBackend(self.task, 1))


__all__ = [
    "IsaacSimBackend",
    "IsaacSimNativeWorld",
    "IsaacSimUsdBackend",
    "scene_assets",
    "usd_scene_path",
]
