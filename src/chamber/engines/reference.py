"""The deterministic NumPy reference backend of native worlds (no simulator needed).

`ReferenceBackend` simulates a declarative `world/scene.yaml` (`NativeScene`) with simple,
deterministic rules, so every engine's native world runs (and is unit-tested) on machines
without that engine, producing the same `WorldState` schema, triggers, stages and signed
record as the real simulators:

* The robot is kinematic (`chamber.engines.controllers.KinematicTargets`): end effectors
  follow the controller's deltas inside the workspace; a mobile base carries the arms;
  joint-space robots track their joint targets with a first-order lag.
* Grasp: a gripper closing (closed fraction >= 0.6) on a movable body whose box (grown by
  the robot's grasp margin) contains the end effector holds it rigidly; opening (< 0.4)
  releases it.
* Push: an end effector (a sphere of `ee_radius`) overlapping a free body pushes it out
  horizontally (several substeps per control step).
* Gravity: a released or unsupported body drops onto the highest top under its centre
  (another body or the floor at z = 0).
* Articulations: a scene joint moves by `gain * (EE motion . drive)` while the end effector
  is within `reach` of its handle; `spring` joints relax when released (buttons).
* Rendering: a pinhole camera projects each body's box, painter-sorted, into a clean RGB
  frame of exactly `config.hw(camera)`.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from chamber.engines.controllers import (
    ArmTarget,
    ControlCommand,
    KinematicTargets,
    quat_normalize,
)
from chamber.engines.native_world import EpisodeInit, NativeTask
from chamber.engines.robots import RobotPreset

GRASP_CLOSE = 0.6
GRASP_OPEN = 0.4
PUSH_SUBSTEPS = 5
JOINT_LAG = 0.5
SPRING_RATE = 0.5
_SKY = np.array([206, 214, 224], dtype=float)
_FLOOR = np.array([150, 140, 128], dtype=np.uint8)
_EE = np.array([60, 60, 70], dtype=np.uint8)


@dataclass
class _Body:
    name: str
    pos: np.ndarray
    quat: np.ndarray
    half: np.ndarray
    fixed: bool
    rgba: tuple[float, ...]
    visible: bool = True

    @property
    def lo(self) -> np.ndarray:
        return self.pos - self.half

    @property
    def hi(self) -> np.ndarray:
        return self.pos + self.half


class ReferenceBackend:
    """A `NativeBackend` over `NativeScene` declarations (see the module docstring)."""

    name = "reference"

    def __init__(self, task: NativeTask) -> None:
        self.task = task
        self.scene = task.scene
        self.robot = task.robot
        self.dt = task.control_dt
        self.bodies: dict[str, _Body] = {}
        self.joints: dict[str, float] = {}
        self.held: dict[int, tuple[str, np.ndarray]] = {}
        self.targets: KinematicTargets | None = None
        self.joint_q: np.ndarray | None = None
        self.joint_vel: np.ndarray | None = None
        self.pusher_vel = np.zeros(3)

    # ------------------------------------------------------------------ lifecycle

    def prewarm(self) -> None:
        return None

    def close(self) -> None:
        return None

    def reset(self, init: EpisodeInit) -> None:
        self.bodies = {}
        for obj in self.scene.objects:
            pos, quat = init.objects[obj.name]
            self.bodies[obj.name] = _Body(
                obj.name,
                np.array(pos, float),
                quat_normalize(quat),
                np.array(obj.half, float),
                obj.fixed,
                obj.rgba,
                obj.visible,
            )
        self.joints = dict(init.joints)
        self.held = {}
        arms = [ArmTarget(np.array(p, float), quat_normalize(q), float(g)) for p, q, g in init.ee]
        n_joints = len(self.task.joint_names)
        joints = None
        if n_joints:
            joints = np.zeros(n_joints)
            if init.robot_joints is not None:
                joints[: len(init.robot_joints)] = init.robot_joints[:n_joints]
        self.targets = KinematicTargets(
            arms=arms if self.robot.arms else [],
            workspace=self.scene.workspace,
            base=np.array(init.base, float),
            torso=init.torso,
            joints=joints,
            joint_range=self.robot.joint_range,
        )
        self.joint_q = None if joints is None else joints.copy()
        self.joint_vel = None if joints is None else np.zeros_like(joints)
        self.pusher_vel = np.zeros(3)
        for name in self.bodies:
            if not self.bodies[name].fixed:
                self._settle(name)

    # ------------------------------------------------------------------ physics

    def apply(self, command: ControlCommand) -> None:
        assert self.targets is not None
        before = [arm.pos.copy() for arm in self.targets.arms]
        self.targets.apply(command, self.dt)
        if command.pusher_vel is not None:
            self.pusher_vel = np.zeros(3)
            self.pusher_vel[: len(command.pusher_vel)] = command.pusher_vel
        # Interactions along the EE path, in substeps.
        after = [arm.pos.copy() for arm in self.targets.arms]
        for k in range(1, PUSH_SUBSTEPS + 1):
            for i in range(len(self.targets.arms)):
                arm_pos = before[i] + (after[i] - before[i]) * k / PUSH_SUBSTEPS
                motion = (after[i] - before[i]) / PUSH_SUBSTEPS
                self._carry(i, arm_pos)
                self._push(i, arm_pos, motion)
                self._articulate(arm_pos, motion)
        for i, arm in enumerate(self.targets.arms):
            arm.pos = after[i]
            self._grasp(i, arm)
            self._carry(i, arm.pos)
        self._relax_springs(after)
        for name, body in self.bodies.items():
            if not body.fixed and name not in self._held_names():
                self._settle(name)
        if self.targets.joints is not None and self.joint_q is not None:
            old = self.joint_q.copy()
            self.joint_q = self.joint_q + JOINT_LAG * (self.targets.joints - self.joint_q)
            self.joint_vel = (self.joint_q - old) / self.dt

    def _held_names(self) -> set[str]:
        return {name for name, _ in self.held.values()}

    def _grasp(self, arm_index: int, arm: ArmTarget) -> None:
        if self.robot.pusher:
            return
        if arm_index in self.held:
            if arm.gripper < GRASP_OPEN:
                name, _ = self.held.pop(arm_index)
                self._settle(name)
            return
        if arm.gripper < GRASP_CLOSE:
            return
        margin = self.robot.grasp_margin
        taken = self._held_names()
        for name, body in self.bodies.items():
            if body.fixed or name in taken:
                continue
            if np.all(arm.pos >= body.lo - margin) and np.all(arm.pos <= body.hi + margin):
                self.held[arm_index] = (name, body.pos - arm.pos)
                return

    def _carry(self, arm_index: int, arm_pos: np.ndarray) -> None:
        if arm_index in self.held:
            name, offset = self.held[arm_index]
            self.bodies[name].pos = arm_pos + offset

    def _push(self, arm_index: int, ee: np.ndarray, motion: np.ndarray) -> None:
        radius = self.robot.ee_radius
        held = self._held_names()
        for name, body in self.bodies.items():
            if body.fixed or name in held:
                continue
            closest = np.clip(ee, body.lo, body.hi)
            offset = closest - ee
            if ee[2] < body.lo[2] - radius or ee[2] > body.hi[2] + radius:
                continue
            dist_xy = float(np.linalg.norm(offset[:2]))
            inside = bool(np.all(ee[:2] >= body.lo[:2]) and np.all(ee[:2] <= body.hi[:2]))
            if not inside and dist_xy >= radius:
                continue
            if inside or dist_xy < 1e-9:
                direction = motion[:2]
                norm = float(np.linalg.norm(direction))
                if norm < 1e-12:
                    continue
                direction = direction / norm
                # Move the body so the EE sits on its trailing face plus the radius.
                extent = float(np.abs(direction) @ body.half[:2])
                along = float((ee[:2] - body.pos[:2]) @ direction)
                shift = along + extent + radius
                body.pos[:2] = body.pos[:2] + direction * shift
            else:
                direction = offset[:2] / dist_xy
                body.pos[:2] = body.pos[:2] + direction * (radius - dist_xy)

    def _articulate(self, ee: np.ndarray, motion: np.ndarray) -> None:
        for joint in self.scene.joints:
            if joint.handle is None:
                continue
            if float(np.linalg.norm(ee - np.asarray(joint.handle))) > joint.reach:
                continue
            dq = joint.effective_gain * float(motion @ np.asarray(joint.drive))
            q = self.joints[joint.name] + dq
            self.joints[joint.name] = float(np.clip(q, *joint.range))

    def _relax_springs(self, ees: Sequence[np.ndarray]) -> None:
        for joint in self.scene.joints:
            if not joint.spring or joint.handle is None:
                continue
            near = any(
                float(np.linalg.norm(ee - np.asarray(joint.handle))) <= joint.reach for ee in ees
            )
            if not near:
                q = self.joints[joint.name]
                self.joints[joint.name] = q + SPRING_RATE * (joint.range[0] - q)

    def _settle(self, name: str) -> None:
        """Drop `name` onto the highest top under its centre (or the floor)."""
        body = self.bodies[name]
        bottom = body.lo[2]
        top = 0.0
        for other_name, other in self.bodies.items():
            if other_name == name:
                continue
            if np.all(body.pos[:2] >= other.lo[:2]) and np.all(body.pos[:2] <= other.hi[:2]):
                t = float(other.hi[2])
                if t <= bottom + 1e-3:
                    top = max(top, t)
        body.pos[2] = top + body.half[2]

    # ------------------------------------------------------------------ state

    def _ee_bodies(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        if self.targets is None:
            return out
        r = self.robot.ee_radius
        for spec, arm in zip(self.robot.arms, self.targets.arms, strict=True):
            out[spec.ee_body] = {
                "pos": arm.pos.tolist(),
                "quat": arm.quat.tolist(),
                "aabb": [(arm.pos - r).tolist(), (arm.pos + r).tolist()],
            }
        if self.robot.base_body is not None:
            base = self.targets.base
            out[self.robot.base_body] = {"pos": [float(base[0]), float(base[1]), 0.0]}
        return out

    def state(self) -> dict[str, Any]:
        bodies: dict[str, dict[str, Any]] = {}
        for name, body in self.bodies.items():
            bodies[name] = {
                "pos": body.pos.tolist(),
                "quat": body.quat.tolist(),
                "aabb": [body.lo.tolist(), body.hi.tolist()],
            }
        for region in self.scene.regions:
            if region.lo is not None and region.hi is not None:
                bodies[region.name] = {"aabb": [list(region.lo), list(region.hi)]}
        bodies.update(self._ee_bodies())
        joints: dict[str, Any] = {
            j.name: {"q": self.joints[j.name], "range": list(j.range)} for j in self.scene.joints
        }
        if self.joint_q is not None:
            lo, hi = self.robot.joint_range
            for name, q in zip(self.task.joint_names, self.joint_q, strict=True):
                joints[name] = {"q": float(q), "range": [lo, hi]}
        return {
            "bodies": bodies,
            "joints": joints,
            "grasped": sorted(self._held_names()),
        }

    def proprio(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        assert self.targets is not None
        if self.robot.pusher:
            out["pusher_pos"] = self.targets.arms[0].pos.tolist()
            out["pusher_vel"] = self.pusher_vel.tolist()
            return out
        for spec, arm in zip(self.robot.arms, self.targets.arms, strict=True):
            out[f"{spec.prefix}_eef_pos"] = arm.pos.tolist()
            out[f"{spec.prefix}_eef_quat"] = arm.quat.tolist()
            out[f"{spec.prefix}_gripper_qpos"] = [arm.gripper]
        if self.robot.mobile_base:
            out["robot0_base_pose"] = self.targets.base.tolist()
            out["robot0_torso_height"] = [self.targets.torso]
        if self.joint_q is not None and self.joint_vel is not None:
            out["joint_pos"] = self.joint_q.tolist()
            out["joint_vel"] = self.joint_vel.tolist()
            base = self.targets.base
            out["base_pos"] = [float(base[0]), float(base[1]), 0.0]
            out["base_quat"] = [math.cos(base[2] / 2), 0.0, 0.0, math.sin(base[2] / 2)]
        return out

    # ------------------------------------------------------------------ rendering

    def render(self, camera: str, hw: tuple[int, int]) -> np.ndarray:
        arms = self.targets.arms if self.targets is not None else []
        boxes = scene_boxes(self.task, self.state()["bodies"])
        return render_boxes(self.task, arms, boxes, camera, hw)


def robot_boxes(
    robot: RobotPreset, arms: Sequence[ArmTarget]
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Boxes drawing the end effectors (two fingers per gripper, or the pusher)."""
    boxes = []
    r = max(robot.ee_radius, 0.01)
    for arm in arms:
        if robot.pusher:
            boxes.append((arm.pos - r, arm.pos + r, np.array([50, 60, 160.0])))
            continue
        gap = r * (1.6 - arm.gripper)
        for side in (-1.0, 1.0):
            c = arm.pos + np.array([0.0, side * gap, 0.0])
            half = np.array([r * 0.4, r * 0.4, r * 1.5])
            boxes.append((c - half, c + half, _EE.astype(float)))
    return boxes


def scene_boxes(
    task: NativeTask, bodies: dict[str, Any]
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Boxes of a `WorldState` dict's visible objects and regions."""
    boxes = []
    for obj in task.scene.objects:
        body = bodies.get(obj.name) or {}
        if obj.visible and "aabb" in body:
            lo, hi = body["aabb"]
            boxes.append((np.array(lo, float), np.array(hi, float), np.array(obj.rgba[:3]) * 255))
    for region in task.scene.regions:
        if region.visible and region.lo is not None and region.hi is not None:
            color = np.array(region.rgba[:3]) * 255
            boxes.append((np.array(region.lo), np.array(region.hi), color))
    return boxes


def camera_pose(
    task: NativeTask, arms: Sequence[ArmTarget], name: str
) -> tuple[np.ndarray, np.ndarray, float]:
    """`(eye, lookat, fovy_deg)` of a camera: declared, else a default framing."""
    decl = task.scene.cameras.get(name)
    lo, hi = task.scene.workspace
    center = (lo + hi) / 2
    center[2] = max(0.0, float(lo[2]) + 0.25 * float(hi[2] - lo[2]))
    extent = float(np.max(hi[:2] - lo[:2]))
    follow = decl.follow if decl is not None else None
    if follow is None and "eye_in_hand" in name and arms:
        follow = task.robot.arms[0].ee_body
    if follow is not None:
        for spec, arm in zip(task.robot.arms, arms, strict=True):
            if spec.ee_body == follow:
                eye = arm.pos + np.array([0.0, 0.0, 0.08])
                return eye, arm.pos - np.array([0.0, 0.0, 0.3]), decl.fovy if decl else 75.0
    if decl is not None and decl.pos is not None:
        look = np.array(decl.lookat) if decl.lookat is not None else center
        return np.array(decl.pos), look, decl.fovy
    if name in ("top", "birdview", "overhead") or task.robot.pusher:
        return (
            center + np.array([0.0, -1e-3, 1.1 * extent]),
            center,
            decl.fovy if decl else 45.0,
        )
    if name in ("sideview", "side"):
        return center + np.array([0.0, -0.9 * extent, 0.5 * extent]), center, 45.0
    return (
        center + np.array([0.9 * extent, 0.0, 0.6 * extent]),
        center,
        decl.fovy if decl else 45.0,
    )


def render_boxes(
    task: NativeTask,
    arms: Sequence[ArmTarget],
    boxes: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    camera: str,
    hw: tuple[int, int],
) -> np.ndarray:
    """A pinhole render of axis-aligned boxes (painter-sorted) plus the robot."""
    height, width = int(hw[0]), int(hw[1])
    eye, look, fovy = camera_pose(task, arms, camera)
    forward = look - eye
    forward = forward / (np.linalg.norm(forward) or 1.0)
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(forward @ up)) > 0.999:
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    true_up = np.cross(right, forward)
    focal = 0.5 * height / math.tan(math.radians(fovy) / 2)
    rows = np.linspace(0.0, 1.0, height)[:, None, None]
    image = (_SKY * (1 - 0.25 * rows)).repeat(width, axis=1)
    image = image.astype(np.uint8)
    ys, xs = np.mgrid[0:height, 0:width]
    px = np.stack([xs + 0.5, ys + 0.5], axis=-1)

    def project(points: np.ndarray) -> np.ndarray | None:
        rel = points - eye
        depth = rel @ forward
        if np.any(depth <= 1e-3):
            return None
        u = width / 2 + focal * (rel @ right) / depth
        v = height / 2 - focal * (rel @ true_up) / depth
        return np.stack([u, v], axis=1)

    def fill(poly: np.ndarray, color: np.ndarray) -> None:
        hull = _convex_hull(poly)
        if len(hull) < 3:
            return
        x0, y0 = np.floor(hull.min(axis=0)).astype(int)
        x1, y1 = np.ceil(hull.max(axis=0)).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, width), min(y1, height)
        if x0 >= x1 or y0 >= y1:
            return
        sub = px[y0:y1, x0:x1]
        inside = np.ones(sub.shape[:2], dtype=bool)
        for a, b in zip(hull, np.roll(hull, -1, axis=0), strict=True):
            edge = b - a
            rel = sub - a
            inside &= (edge[0] * rel[..., 1] - edge[1] * rel[..., 0]) >= 0
        image[y0:y1, x0:x1][inside] = np.clip(color, 0, 255).astype(np.uint8)

    lo, hi = task.scene.workspace
    floor = np.array(
        [
            [lo[0] - 1, lo[1] - 1, 0],
            [hi[0] + 1, lo[1] - 1, 0],
            [hi[0] + 1, hi[1] + 1, 0],
            [lo[0] - 1, hi[1] + 1, 0],
        ],
        dtype=float,
    )
    projected = project(floor)
    if projected is not None:
        fill(projected, _FLOOR.astype(float))
    boxes = [*boxes, *robot_boxes(task.robot, arms)]
    boxes.sort(key=lambda b: -float(np.linalg.norm((b[0] + b[1]) / 2 - eye)))
    for box_lo, box_hi, color in boxes:
        corners = np.array(
            [
                [x, y, z]
                for x in (box_lo[0], box_hi[0])
                for y in (box_lo[1], box_hi[1])
                for z in (box_lo[2], box_hi[2])
            ],
            dtype=float,
        )
        projected = project(corners)
        if projected is None:
            continue
        # Darker with distance: a cheap depth cue.
        dist = float(np.linalg.norm((box_lo + box_hi) / 2 - eye))
        fill(projected, color * (1.0 - min(0.35, 0.12 * dist)))
    return image


def _convex_hull(points: np.ndarray) -> np.ndarray:
    """Counter-clockwise (in image coordinates: y down) convex hull (monotone chain)."""
    pts = sorted({(round(float(x), 4), round(float(y), 4)) for x, y in points})
    if len(pts) < 3:
        return np.array(pts, dtype=float)

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1], dtype=float)


__all__ = [
    "ReferenceBackend",
    "camera_pose",
    "render_boxes",
    "robot_boxes",
    "scene_boxes",
]
