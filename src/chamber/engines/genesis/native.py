"""`GenesisNativeWorld`: any chamber/0.4 Genesis task, with no pack (`genesis@0.2`'s default).

`GenesisBatchedWorld` is a `NativeBatchedWorld` (a `BatchedWorldAdapter`: `prewarm`,
`reset_batch`, `step_batch`, `observe_batch`, `is_success_batch`); `GenesisNativeWorld` is
its single-env view (`BatchedToSingleView`), the world entry of eval trials.

The real backend (`GenesisBackend`, when `genesis` is installed and `physics` is not
`reference`) builds one `gs.Scene` with `n_envs` copies: a ground plane, the declarative
objects (`gs.morphs.Box` / `Cylinder` / `Sphere`, `fixed` for static ones) or the task's
`scene_file` (`gs.morphs.MJCF` / `URDF`), one rigid end-effector body per arm and the
declared cameras. It incorporates the Genesis 1.7 API behaviour measured on the 5090b
(`reports/live_engines_5090b/summary.md`):

* `gs.init` is called once (`gs.gpu` when CUDA is visible, else `gs.cpu`), with the
  `GS_ENABLE_ZEROCOPY=0` default for torch < 2.8 hosts;
* only `SimOptions(dt=...)` is set (an explicit `RigidOptions(dt=...)` with substeps
  raises), and MPM domains (if a task adds any) keep their lower z bound below the floor;
* a kinematic pusher / end effector is driven with `set_pos` **and** the matching free-joint
  velocity `set_dofs_velocity` every substep: a teleport alone does not push (the
  rigid-MPM / contact coupler reads the rigid velocity);
* tensors are created with `torch` on `gs.device` (`gs.tensor` is gone), particles come
  from `get_particles_pos()`.

Without Genesis, the batch runs on the deterministic reference backend. The real path is
not exercised by Chamber's CPU-only CI.
"""

import os
from collections.abc import Sequence
from typing import Any

import numpy as np

from chamber.engines.native_world import BatchedBackend, NativeBatchedView, NativeBatchedWorld
from chamber.engines.rigid import Pose, RigidBatchBackend


def _init_genesis(gs: Any, torch: Any) -> None:
    """`gs.init` on the GPU when CUDA is visible (else the CPU).

    Genesis 1.7 refuses torch < 2.8 on CUDA only because of its zero-copy index writes;
    with `GS_ENABLE_ZEROCOPY=0` (set in `build`) older torch works, so the version gate
    sees 2.8.0 while `gs.init` runs and the real version is restored right after
    (measured on the 5090b with torch 2.7.1+cu128, `scripts/run_live_engines_5090b.py`).
    """
    cuda = torch.cuda.is_available()
    real = torch.__version__
    if cuda and os.environ.get("GS_ENABLE_ZEROCOPY") == "0":
        parts = str(real).split("+")[0].split(".")
        if tuple(int(p) for p in parts[:2] if p.isdigit()) < (2, 8):
            torch.__version__ = "2.8.0"
    try:
        gs.init(backend=gs.gpu if cuda else gs.cpu, logging_level="warning")
    finally:
        torch.__version__ = real


class GenesisBackend(RigidBatchBackend):
    """Genesis rigid bodies behind `RigidBatchBackend`."""

    name = "genesis"

    def build(self) -> None:
        os.environ.setdefault("GS_ENABLE_ZEROCOPY", "0")
        import genesis as gs
        import torch

        self.gs, self.torch = gs, torch
        if not getattr(gs, "_initialized", False):
            _init_genesis(gs, torch)
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.sub_dt),
            vis_options=gs.options.VisOptions(show_world_frame=False, rendered_envs_idx=[0]),
            show_viewer=False,
        )
        scene.add_entity(gs.morphs.Plane())
        self.entities: dict[str, Any] = {}
        for obj in self.scene.objects:
            self.entities[obj.name] = scene.add_entity(
                self._morph(obj), surface=gs.surfaces.Default(color=tuple(obj.rgba))
            )
        for region in self.scene.regions:
            # Visible goal regions: a thin visual-only plate on the region's floor (a full
            # translucent box would z-fight with the bodies inside it).
            if region.visible and region.lo is not None and region.hi is not None:
                lo, hi = region.lo, region.hi
                scene.add_entity(
                    gs.morphs.Box(
                        pos=((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2] + 0.001),
                        size=(hi[0] - lo[0], hi[1] - lo[1], 0.002),
                        fixed=True,
                        collision=False,
                    ),
                    surface=gs.surfaces.Default(color=tuple(region.rgba[:3]) + (1.0,)),
                )
        if self.scene.scene_file is not None:
            path = str(self.scene.scene_file)
            morph = (
                gs.morphs.MJCF(file=path)
                if path.endswith(".xml")
                else gs.morphs.URDF(file=path, fixed=True)
            )
            self.model_entity = scene.add_entity(morph)
        self.ee: list[Any] = []
        r = self.robot.ee_radius
        for _ in self.robot.arms:
            self.ee.append(
                scene.add_entity(
                    gs.morphs.Cylinder(pos=(0.0, 0.0, 1.0), radius=r, height=2 * r)
                    if self.robot.pusher
                    else gs.morphs.Box(pos=(0.0, 0.0, 1.0), size=(2 * r, 4 * r, 2 * r)),
                    surface=gs.surfaces.Default(color=(0.2, 0.25, 0.65, 1.0)),
                )
            )
        self.cameras: dict[str, Any] = {}
        for name in self.task.config.cameras:
            decl = self.scene.cameras.get(name)
            if decl is None or decl.pos is None:
                continue
            h, w = self.task.config.hw(name)
            self.cameras[name] = scene.add_camera(
                res=(w, h), pos=decl.pos, lookat=decl.lookat or (0, 0, 0), fov=decl.fovy, GUI=False
            )
        scene.build(n_envs=self.num_envs)
        self.gscene = scene

    def _morph(self, obj: Any) -> Any:
        morphs = self.gs.morphs
        common = {"pos": obj.pos, "quat": obj.quat, "fixed": obj.fixed}
        if obj.shape == "cylinder":
            return morphs.Cylinder(radius=obj.size[0], height=2 * obj.size[1], **common)
        if obj.shape == "sphere":
            return morphs.Sphere(radius=obj.size[0], **common)
        return morphs.Box(size=tuple(2 * h for h in obj.half), **common)

    def _tensor(self, array: np.ndarray) -> Any:
        return self.torch.as_tensor(np.asarray(array, np.float32), device=self.gs.device)

    def write_poses(self, env_ids: Sequence[int], poses: Sequence[dict[str, Pose]]) -> None:
        ids = list(env_ids)
        for obj in self.free:
            entity = self.entities[obj.name]
            pos = np.array([p[obj.name][0] for p in poses])
            quat = np.array([p[obj.name][1] for p in poses])
            entity.set_pos(self._tensor(pos), envs_idx=ids)
            entity.set_quat(self._tensor(quat), envs_idx=ids)
            entity.set_dofs_velocity(self._tensor(np.zeros((len(ids), 6))), envs_idx=ids)

    def drive(self, ee: Sequence[Any], held: Sequence[dict[str, Pose]]) -> None:
        for i, entity in enumerate(self.ee):
            pos = entity.get_pos().cpu().numpy().reshape(self.num_envs, 3)
            vel = np.zeros((self.num_envs, 6))
            quat = entity.get_quat().cpu().numpy().reshape(self.num_envs, 4)
            for env, arms in enumerate(ee):
                if arms is not None:
                    pos[env], quat[env] = arms[i][0], arms[i][1]
                    vel[env, :3] = arms[i][2]
            entity.set_pos(self._tensor(pos))
            entity.set_quat(self._tensor(quat))
            # A teleport alone does not push (Genesis 1.7): also set the free-joint velocity.
            entity.set_dofs_velocity(self._tensor(vel))
        for env, bodies in enumerate(held):
            for name, (pos, quat) in bodies.items():
                entity = self.entities[name]
                entity.set_pos(self._tensor(pos[None]), envs_idx=[env])
                entity.set_quat(self._tensor(quat[None]), envs_idx=[env])
                entity.set_dofs_velocity(self._tensor(np.zeros((1, 6))), envs_idx=[env])

    def substep(self) -> None:
        self.gscene.step()

    def read_poses(self) -> list[dict[str, Pose]]:
        out: list[dict[str, Pose]] = [{} for _ in range(self.num_envs)]
        for obj in self.free:
            entity = self.entities[obj.name]
            pos = entity.get_pos().cpu().numpy().reshape(self.num_envs, 3)
            quat = entity.get_quat().cpu().numpy().reshape(self.num_envs, 4)
            for env in range(self.num_envs):
                out[env][obj.name] = (pos[env].astype(float), quat[env].astype(float))
        return out

    def render_env(self, env: int, camera: str, hw: tuple[int, int]) -> np.ndarray | None:
        cam = self.cameras.get(camera)
        if cam is None or env != 0:  # Genesis renders `rendered_envs_idx` = [0].
            return None
        return np.asarray(cam.render(rgb=True)[0], dtype=np.uint8)


class GenesisBatchedWorld(NativeBatchedWorld):
    """`genesis@0.2` native worlds, `num_envs` at a time."""

    engine = "genesis"
    native_module = "genesis"

    def native_backend(self, num_envs: int) -> BatchedBackend:
        return GenesisBackend(self.task, num_envs)


class GenesisNativeWorld(NativeBatchedView):
    """The `genesis@0.2` single-env world (`default_adapter`)."""

    batched_world = GenesisBatchedWorld


__all__ = ["GenesisBackend", "GenesisBatchedWorld", "GenesisNativeWorld"]
