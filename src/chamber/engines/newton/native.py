"""`NewtonNativeWorld`: any chamber/0.4 Newton task, with no pack (`newton@1.0`'s default).

`NewtonBatchedWorld` is a `NativeBatchedWorld`; `NewtonNativeWorld` is its single-env view.

The real backend (`NewtonBackend`, when `newton` and `warp` are installed and `physics`
is not `reference`) builds one `newton.ModelBuilder` holding every env side by side
(`ENV_SPACING` metres apart along x, so envs never touch): a ground plane, each declarative
object as a rigid body with a box / cylinder / sphere shape (static shapes for `fixed`
objects), an articulated `scene_file` (URDF / MJCF through `add_urdf` / `add_mjcf`) and one
kinematic end-effector body per arm. It steps the XPBD solver (`newton.solvers.SolverXPBD`,
contacts from `model.collide`) `n_substeps` times per control step, writing the end
effector (and held bodies) into `State.body_q` / `body_qd` before each substep; the first
`solver.step` compiles the Warp kernels (`prewarm`). Frames come from the projection
renderer over the read-back state. Not exercised by Chamber's CPU-only CI.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np

from chamber.engines.native_world import BatchedBackend, NativeBatchedView, NativeBatchedWorld
from chamber.engines.rigid import Pose, RigidBatchBackend

ENV_SPACING = 5.0
XPBD_ITERATIONS = 10


def _xyzw(quat: Sequence[float]) -> list[float]:
    w, x, y, z = quat
    return [float(x), float(y), float(z), float(w)]


def _wxyz(quat: Sequence[float]) -> np.ndarray:
    x, y, z, w = quat
    return np.array([w, x, y, z], dtype=float)


class NewtonBackend(RigidBatchBackend):
    """Newton XPBD rigid bodies behind `RigidBatchBackend`."""

    name = "newton"

    def _offset(self, env: int) -> np.ndarray:
        return np.array([env * ENV_SPACING, 0.0, 0.0])

    def build(self) -> None:
        import newton
        import warp as wp

        self.newton, self.wp = newton, wp
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        self.bodies: list[dict[str, int]] = []
        self.ee: list[list[int]] = []
        for env in range(self.num_envs):
            offset = self._offset(env)
            ids: dict[str, int] = {}
            for obj in self.scene.objects:
                xform = wp.transform(
                    wp.vec3(*(np.asarray(obj.pos) + offset)), wp.quat(*_xyzw(obj.quat))
                )
                body = -1 if obj.fixed else builder.add_body(xform=xform, mass=obj.mass)
                local = wp.transform_identity() if body >= 0 else xform
                if obj.shape == "cylinder":
                    builder.add_shape_cylinder(
                        body, xform=local, radius=obj.size[0], half_height=obj.size[1]
                    )
                elif obj.shape == "sphere":
                    builder.add_shape_sphere(body, xform=local, radius=obj.size[0])
                else:
                    builder.add_shape_box(
                        body, xform=local, hx=obj.half[0], hy=obj.half[1], hz=obj.half[2]
                    )
                if body >= 0:
                    ids[obj.name] = body
            if self.scene.scene_file is not None:
                path = str(self.scene.scene_file)
                xform = wp.transform(wp.vec3(*offset), wp.quat_identity())
                if path.endswith(".urdf"):
                    builder.add_urdf(path, xform=xform)
                else:
                    builder.add_mjcf(path, xform=xform)
            arms = []
            for _ in self.robot.arms:
                body = builder.add_body(
                    xform=wp.transform(wp.vec3(*(offset + [0, 0, 1])), wp.quat_identity()), mass=1.0
                )
                builder.add_shape_sphere(body, radius=self.robot.ee_radius)
                arms.append(body)
            self.bodies.append(ids)
            self.ee.append(arms)
        self.model = builder.finalize()
        self.solver = newton.solvers.SolverXPBD(self.model, iterations=XPBD_ITERATIONS)
        self.state_0, self.state_1 = self.model.state(), self.model.state()
        self.control = self.model.control()

    def prewarm(self) -> None:
        first = not self._built
        super().prewarm()
        if first:
            self.substep()  # Compiles the Warp kernels.

    def _write(self, updates: Sequence[tuple[int, np.ndarray, np.ndarray, np.ndarray]]) -> None:
        q = self.state_0.body_q.numpy()
        qd = self.state_0.body_qd.numpy()
        for body, pos, quat, vel in updates:
            q[body, :3], q[body, 3:7] = pos, _xyzw(quat)
            qd[body] = 0.0
            qd[body, 3:6] = vel  # Newton spatial velocity: (angular, linear).
        self.state_0.body_q.assign(q.astype(np.float32))
        self.state_0.body_qd.assign(qd.astype(np.float32))

    def write_poses(self, env_ids: Sequence[int], poses: Sequence[dict[str, Pose]]) -> None:
        updates = []
        for env, pose in zip(env_ids, poses, strict=True):
            for name, (pos, quat) in pose.items():
                updates.append((self.bodies[env][name], pos + self._offset(env), quat, np.zeros(3)))
        self._write(updates)

    def drive(self, ee: Sequence[Any], held: Sequence[dict[str, Pose]]) -> None:
        updates = []
        for env, arms in enumerate(ee):
            if arms is not None:
                for body, (pos, quat, vel, _g) in zip(self.ee[env], arms, strict=True):
                    updates.append((body, pos + self._offset(env), quat, vel))
            for name, (pos, quat) in held[env].items():
                updates.append((self.bodies[env][name], pos + self._offset(env), quat, np.zeros(3)))
        if updates:
            self._write(updates)

    def substep(self) -> None:
        contacts = self.model.collide(self.state_0)
        self.solver.step(self.state_0, self.state_1, self.control, contacts, self.sub_dt)
        self.state_0, self.state_1 = self.state_1, self.state_0

    def read_poses(self) -> list[dict[str, Pose]]:
        q = self.state_0.body_q.numpy()
        return [
            {
                name: (q[body, :3].astype(float) - self._offset(env), _wxyz(q[body, 3:7]))
                for name, body in self.bodies[env].items()
            }
            for env in range(self.num_envs)
        ]


class NewtonBatchedWorld(NativeBatchedWorld):
    """`newton@1.0` native worlds, `num_envs` at a time."""

    engine = "newton"
    native_module = "newton"

    def native_backend(self, num_envs: int) -> BatchedBackend:
        return NewtonBackend(self.task, num_envs)


class NewtonNativeWorld(NativeBatchedView):
    """The `newton@1.0` single-env world (`default_adapter`)."""

    batched_world = NewtonBatchedWorld


__all__ = ["ENV_SPACING", "NewtonBackend", "NewtonBatchedWorld", "NewtonNativeWorld"]
