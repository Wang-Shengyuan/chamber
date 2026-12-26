"""`MotrixSimNativeWorld`: any chamber/0.4 MotrixSim task, with no pack (`motrixsim@1.0`).

`MotrixSimBatchedWorld` is a `NativeBatchedWorld` over one batched `SceneData`;
`MotrixSimNativeWorld` is its single-env view.

The real backend (`MotrixSimBackend`, when `motrixsim` is installed and `physics` is not
`reference`) loads an MJCF through `motrixsim.load_model`: the task's `scene_file`, or the
declarative scene composed by `chamber.engines.mujoco.native.compose_mjcf` (free-body end
effectors, no mocap) and written to a temp file. One `SceneData(model, batch=(N,))` holds
every env; the backend writes free-body poses / velocities into `dof_pos` / `dof_vel` (the
MJCF `qpos` / `qvel` layout), joint-space robots get PD torques in `actuator_ctrls`, and
`model.step(data)` advances `n_substeps` times per control step. Frames come from the
projection renderer over the read-back state. Not exercised by Chamber's CPU-only CI.
"""

import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from chamber.engines.mujoco.native import compose_mjcf
from chamber.engines.native_world import (
    BatchedBackend,
    NativeBatchedView,
    NativeBatchedWorld,
    NativeScene,
)
from chamber.engines.rigid import Pose, RigidBatchBackend


def composed_layout(
    scene: NativeScene,
) -> tuple[dict[str, tuple[int, int]], list[tuple[int, int]], int, int]:
    """`(free body -> (qpos adr, dof adr), EE (qpos adr, dof adr), nq, nv)` of
    `compose_mjcf(scene, handles=False, mocap=False)`: free objects, then per arm the free
    end effector (and its two finger slides)."""
    adr, dof = 0, 0
    free: dict[str, tuple[int, int]] = {}
    for obj in scene.objects:
        if not obj.fixed:
            free[obj.name] = (adr, dof)
            adr, dof = adr + 7, dof + 6
    ee = []
    for _ in scene.robot.arms:
        ee.append((adr, dof))
        adr, dof = adr + 7, dof + 6
        if not scene.robot.pusher:
            adr, dof = adr + 2, dof + 2
    return free, ee, adr, dof


class MotrixSimBackend(RigidBatchBackend):
    """A batched MotrixSim `SceneData` behind `RigidBatchBackend`."""

    name = "motrixsim"

    def build(self) -> None:
        import motrixsim as mx

        self.mx = mx
        if self.scene.scene_file is not None:
            path = str(self.scene.scene_file)
            self.free_adr: dict[str, tuple[int, int]] = {}
            self.ee_adr: list[tuple[int, int]] = []
        else:
            self._tmp = tempfile.TemporaryDirectory(prefix="chamber-motrix-")
            path = str(Path(self._tmp.name) / "scene.xml")
            Path(path).write_text(compose_mjcf(self.scene, handles=False, mocap=False))
            self.free_adr, self.ee_adr, _, _ = composed_layout(self.scene)
        self.model = mx.load_model(path)
        self.data = mx.SceneData(self.model, batch=(self.num_envs,))
        self.model.options.timestep = self.sub_dt
        self.home = np.array(self.data.dof_pos, dtype=float)
        self._joint_targets: list[np.ndarray | None] = [None] * self.num_envs

    def _dofs(self) -> tuple[np.ndarray, np.ndarray]:
        return np.array(self.data.dof_pos, dtype=float), np.array(self.data.dof_vel, dtype=float)

    def write_poses(self, env_ids: Sequence[int], poses: Sequence[dict[str, Pose]]) -> None:
        pos, vel = self._dofs()
        for env, pose in zip(env_ids, poses, strict=True):
            pos[env], vel[env] = self.home[env], 0.0
            for name, (p, q) in pose.items():
                if name in self.free_adr:
                    adr = self.free_adr[name][0]
                    pos[env, adr : adr + 3], pos[env, adr + 3 : adr + 7] = p, q
        self.data.dof_pos, self.data.dof_vel = pos, vel

    def drive(self, ee: Sequence[Any], held: Sequence[dict[str, Pose]]) -> None:
        pos, vel = self._dofs()
        vel_adr = {name: d for name, (_, d) in self.free_adr.items()}
        for env, arms in enumerate(ee):
            if arms is None:
                continue
            for (adr, dof), (p, q, v, _g) in zip(self.ee_adr, arms, strict=False):
                pos[env, adr : adr + 3], pos[env, adr + 3 : adr + 7] = p, q
                vel[env, dof : dof + 3], vel[env, dof + 3 : dof + 6] = v, 0.0
            for name, (p, q) in held[env].items():
                adr = self.free_adr[name][0]
                pos[env, adr : adr + 3], pos[env, adr + 3 : adr + 7] = p, q
                vel[env, vel_adr[name] : vel_adr[name] + 6] = 0.0
        self.data.dof_pos, self.data.dof_vel = pos, vel

    def drive_joints(self, targets: Sequence[np.ndarray | None]) -> None:
        self._joint_targets = list(targets)

    def substep(self) -> None:
        n = len(self.task.joint_names)
        if n and any(t is not None for t in self._joint_targets):
            pos, vel = self._dofs()
            q, qd = pos[:, 7 : 7 + n], vel[:, 6 : 6 + n]
            goal = np.array([q[i] if t is None else t for i, t in enumerate(self._joint_targets)])
            kp = float(self.task.controller.params.get("kp", 40.0))
            kd = float(self.task.controller.params.get("kd", 1.0))
            self.data.actuator_ctrls = kp * (goal - q) - kd * qd
        self.model.step(self.data)

    def read_poses(self) -> list[dict[str, Pose]]:
        pos, _ = self._dofs()
        return [
            {
                name: (pos[env, adr : adr + 3].copy(), pos[env, adr + 3 : adr + 7].copy())
                for name, (adr, _) in self.free_adr.items()
            }
            for env in range(self.num_envs)
        ]

    def read_joints(self, env: int) -> dict[str, dict[str, Any]]:
        n = len(self.task.joint_names)
        if not n or not self._built:
            return {}
        pos, _ = self._dofs()
        lo, hi = self.robot.joint_range
        return {
            name: {"q": float(pos[env, 7 + i]), "range": [lo, hi]}
            for i, name in enumerate(self.task.joint_names)
        }

    def close(self) -> None:
        tmp = getattr(self, "_tmp", None)
        if tmp is not None:
            tmp.cleanup()


class MotrixSimBatchedWorld(NativeBatchedWorld):
    """`motrixsim@1.0` native worlds, `num_envs` at a time."""

    engine = "motrixsim"
    native_module = "motrixsim"

    def native_backend(self, num_envs: int) -> BatchedBackend:
        return MotrixSimBackend(self.task, num_envs)


class MotrixSimNativeWorld(NativeBatchedView):
    """The `motrixsim@1.0` single-env world (`default_adapter`)."""

    batched_world = MotrixSimBatchedWorld


__all__ = [
    "MotrixSimBackend",
    "MotrixSimBatchedWorld",
    "MotrixSimNativeWorld",
    "composed_layout",
]
