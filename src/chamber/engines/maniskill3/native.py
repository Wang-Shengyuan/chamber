"""`ManiSkill3NativeWorld`: any chamber/0.4 ManiSkill3 / SAPIEN 3 task, with no pack.

The `maniskill3@3.0` manifest's `default_adapter`. The real backend (`SapienBackend`, when
`sapien` is installed and `physics` is not `reference`) builds a native SAPIEN 3 scene:
a ground plane, every declarative object as a static or dynamic actor (box / sphere /
cylinder collision and visual shapes with the object's colour), the visible regions as
visual-only markers, an articulated `scene_file` URDF (`scene.create_urdf_loader()`, fixed
root) and the declared cameras (`scene.add_camera`, posed by look-at; `follow:` cameras
are mounted on the hand).

The robot. With ManiSkill3's Franka Panda URDF installed (`mani_skill/assets/robots/panda/
panda_v2.urdf`), every gripper arm is a real articulated Panda (one per arm: `aloha_dual`
and other bimanual presets get two Pandas, ManiSkill3 ships no ViperX). Each control step
the controller target of the tool point is solved to arm joint targets with SAPIEN's
Pinocchio IK and tracked by the PhysX joint PD drives (gravity-compensated links, as in
ManiSkill3); the gripper drives the two prismatic finger joints. Objects are only ever
moved by PhysX contacts and friction: there is no attach grasp. An object counts as
`grasped` when the gripper is closing and both finger links squeeze it (>= 0.5 N each along
the closing axis, as ManiSkill3's `is_grasping`). The recorded end effector and the agent's
`<arm>_eef_pos` are the measured TCP pose. Without the URDF (or for pusher robots) the end
effector is a kinematic sphere with the shared attach grasp of `RigidBatchBackend`.

ManiSkill3 scenery, all through the shared `NativeScene` fields (the reference backend
ignores them; the table stays a plain fixed box there):

* `objects.<name>.mesh`: a textured visual mesh over the object's box collision (`.glb` /
  `.obj`, relative to `world/` or `@mani_skill/<path>` inside the installed package), posed
  and scaled by `rendering.meshes.<name>` (`{scale, pos, quat}` in the object frame).
* `lighting`: `ambient` and `lights` (`{type: directional | point, direction | pos, color,
  shadow}`), as ManiSkill3's `BaseEnv._load_lighting`.
* `rendering.shader_pack` (`minimal` | `default` | `rt`, as ManiSkill3's `set_shader_pack`),
  `rendering.background` (RGB in [0, 1] for pixels that hit nothing), `rendering.floor`
  (ManiSkill3's tiled `build_ground`: `altitude`, `texture`, `square_len`, `width`, `rgba`)
  and `rendering.markers.<region>` (`{shape: sphere, radius, hidden_from: [<camera>]}`, e.g.
  PickCube's `goal_site`, hidden from the sensor camera as ManiSkill3's `_hidden_objects`).
* `init_state.robot_joints`: the Panda's exact 9-joint start `qpos` (7 arm + 2 fingers);
  the declared `ee` should be its tool point.

The pick-cube / push-cube scenes declare ManiSkill3's `TableSceneBuilder` this way (the
walnut `table.glb`, scale 1.75, top at z = 0; the grid floor 0.92 m below). A missing mesh or
texture (no `mani_skill` installed) falls back to the object's box colour and a plain ground.

Renders with SAPIEN's camera (`take_picture` / `get_picture("Color")`). Without SAPIEN the
world runs on the deterministic reference backend. The real path is not exercised by
Chamber's CI (verified live on SAPIEN 3.0.3 / mani-skill 3.0.1, `reports/waved/d2/`).
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from chamber.engines.controllers import ArmTarget, mat_to_quat, quat_mul, quat_to_mat
from chamber.engines.native_world import BatchEnvBackend, NativeBackend, NativeWorld
from chamber.engines.rigid import Pose, RigidBatchBackend

# SAPIEN cylinders run along x; a scene.yaml cylinder stands along z.
_X_TO_Z = (math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0)
# The Panda TCP frame vs. a chamber arm target: a -90 degree turn about the tool axis, so a
# top-down target (`ee_quat` (0, 1, 0, 0)) opens the fingers along the world x axis with
# joint 7 near -pi/4, mid-range (limits +-2.9 rad) for turns either way.
_TCP_YAW = (math.cos(math.pi / 4), 0.0, 0.0, -math.sin(math.pi / 4))
_TCP_YAW_INV = (_TCP_YAW[0], 0.0, 0.0, -_TCP_YAW[3])

PANDA_URDF = "assets/robots/panda/panda_v2.urdf"  # relative to the `mani_skill` package
PANDA_REST = (0.0, math.pi / 8, 0.0, -5 * math.pi / 8, 0.0, 3 * math.pi / 4, math.pi / 4)
PANDA_BASE_X = -0.615  # ManiSkill3 PickCube-v1 / PushCube-v1 robot base, table top z = 0
FINGER_OPEN = 0.04  # metres per finger
# Arm joint drives (force mode): stiff and well damped so the measured TCP settles within
# one 50 ms control step (stiffness N m / rad, damping N m s / rad, torque limit N m).
ARM_PD = (1e5, 600.0, 300.0)
FINGER_PD = (1e3, 1e2, 50.0)  # force-mode stiffness, damping, force limit (N) per finger
GRASP_FORCE = 0.5  # N on each finger (ManiSkill3 `is_grasping`)
GRASP_CLOSING = 0.5  # commanded gripper (0 open .. 1 closed) above which contact grasps
FRICTION = 1.0


# ManiSkill3 `BaseEnv._load_lighting` (no shadow) and camera clip planes.
DEFAULT_LIGHTING = {
    "ambient": [0.3, 0.3, 0.3],
    "lights": [
        {"type": "directional", "direction": [1, 1, -1], "color": [1, 1, 1]},
        {"type": "directional", "direction": [0, 0, -1], "color": [1, 1, 1]},
    ],
}
CAMERA_CLIP = (0.01, 100.0)
GROUND_RGBA = [0.78, 0.74, 0.68, 1.0]
MESH_ALIASES = {"@maniskill3-table/": "@mani_skill/utils/scene_builder/table/assets/"}
SHADER_PACKS = ("minimal", "default", "rt")
LIGHT_TYPES = ("directional", "distant", "point")


class SceneryError(ValueError):
    """A malformed ManiSkill3 `lighting` / `rendering` declaration."""


@dataclass(frozen=True)
class MeshPose:
    """`rendering.meshes.<object>`: uniform-or-xyz scale and pose in the object frame."""

    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)

    @classmethod
    def parse(cls, where: str, data: Any) -> "MeshPose":
        if not isinstance(data, Mapping):
            raise SceneryError(f"{where} must be a mapping")
        unknown = sorted(set(data) - {"scale", "pos", "quat"})
        if unknown:
            raise SceneryError(f"{where}: unknown key(s) {unknown}")
        scale = data.get("scale", 1.0)
        scale = [scale] * 3 if isinstance(scale, int | float) else scale
        return cls(
            scale=_vec(scale, 3, f"{where}.scale"),  # type: ignore[arg-type]
            pos=_vec(data.get("pos", [0, 0, 0]), 3, f"{where}.pos"),  # type: ignore[arg-type]
            quat=_vec(data.get("quat", [1, 0, 0, 0]), 4, f"{where}.quat"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class Marker:
    """`rendering.markers.<region>`: how a visible region is drawn (default: its box)."""

    shape: str = "box"
    radius: float | None = None
    hidden_from: tuple[str, ...] = ()

    @classmethod
    def parse(cls, where: str, data: Any) -> "Marker":
        if not isinstance(data, Mapping):
            raise SceneryError(f"{where} must be a mapping")
        unknown = sorted(set(data) - {"shape", "radius", "hidden_from"})
        if unknown:
            raise SceneryError(f"{where}: unknown key(s) {unknown}")
        shape = str(data.get("shape", "box"))
        if shape not in ("box", "sphere"):
            raise SceneryError(f"{where}.shape must be box or sphere, got {shape!r}")
        radius = data.get("radius")
        hidden = data.get("hidden_from") or ()
        if isinstance(hidden, str) or not isinstance(hidden, Sequence):
            raise SceneryError(f"{where}.hidden_from must be a list of camera names")
        return cls(
            shape=shape,
            radius=float(radius) if radius is not None else None,
            hidden_from=tuple(str(c) for c in hidden),
        )


@dataclass(frozen=True)
class Render:
    """The ManiSkill3 view of `NativeScene.lighting` / `.rendering`."""

    ambient: tuple[float, float, float]
    lights: tuple[Mapping[str, Any], ...]
    shader_pack: str | None = None
    background: tuple[float, float, float] | None = None
    floor: Mapping[str, Any] | None = None
    meshes: Mapping[str, MeshPose] | None = None
    markers: Mapping[str, Marker] | None = None

    @classmethod
    def parse(cls, lighting: Mapping[str, Any], rendering: Mapping[str, Any]) -> "Render":
        lighting = lighting or DEFAULT_LIGHTING
        ambient = _vec(lighting.get("ambient", DEFAULT_LIGHTING["ambient"]), 3, "lighting.ambient")
        lights = lighting.get("lights") or ()
        for i, light in enumerate(lights):
            kind = light.get("type", "directional")
            if kind not in LIGHT_TYPES:
                raise SceneryError(f"lighting.lights[{i}].type must be one of {LIGHT_TYPES}")
            key = "pos" if kind == "point" else "direction"
            _vec(light.get(key), 3, f"lighting.lights[{i}].{key}")
        pack = rendering.get("shader_pack")
        if pack is not None and pack not in SHADER_PACKS:
            raise SceneryError(f"rendering.shader_pack must be one of {SHADER_PACKS}")
        background = rendering.get("background")
        floor = rendering.get("floor")
        if floor is not None:
            if not isinstance(floor, Mapping):
                raise SceneryError("rendering.floor must be a mapping")
            unknown = sorted(set(floor) - {"altitude", "texture", "square_len", "width", "rgba"})
            if unknown:
                raise SceneryError(f"rendering.floor: unknown key(s) {unknown}")
        meshes = rendering.get("meshes") or {}
        markers = rendering.get("markers") or {}
        if not isinstance(meshes, Mapping) or not isinstance(markers, Mapping):
            raise SceneryError("rendering.meshes / rendering.markers must be mappings")
        return cls(
            ambient=ambient,  # type: ignore[arg-type]
            lights=tuple(dict(light) for light in lights),
            shader_pack=pack,
            background=_vec(background, 3, "rendering.background")  # type: ignore[arg-type]
            if background is not None
            else None,
            floor=floor,
            meshes={str(k): MeshPose.parse(f"rendering.meshes.{k}", v) for k, v in meshes.items()},
            markers={str(k): Marker.parse(f"rendering.markers.{k}", v) for k, v in markers.items()},
        )


def _vec(value: Any, n: int, where: str) -> tuple[float, ...]:
    if not isinstance(value, Sequence) or isinstance(value, str) or len(value) != n:
        raise SceneryError(f"{where} must be {n} numbers, got {value!r}")
    return tuple(float(v) for v in value)


def resolve_asset(path: str, world_dir: Path | None) -> Path | None:
    """A scenery file: `@mani_skill/...` in the installed package, else under `world/`."""
    for alias, target in MESH_ALIASES.items():
        if path.startswith(alias):
            path = target + path[len(alias) :]
    if path.startswith("@mani_skill/"):
        try:
            import mani_skill
        except ImportError:
            return None
        found = Path(mani_skill.__file__).resolve().parent / path[len("@mani_skill/") :]
    else:
        if path.startswith("/") or ".." in Path(path).parts:
            raise SceneryError(f"scenery file {path!r} must be relative to world/ or @mani_skill/")
        found = (world_dir or Path(".")) / path
    return found if found.is_file() else None


def set_shader_pack(sapien: Any, pack: str) -> None:
    """ManiSkill3's `mani_skill.render.set_shader_pack` (SAPIEN 3, process-wide)."""
    render = sapien.render
    render.set_camera_shader_dir(pack)
    if pack == "minimal":
        render.set_picture_format("Color", "r8g8b8a8unorm")
        render.set_picture_format("ColorRaw", "r8g8b8a8unorm")
        render.set_picture_format("PositionSegmentation", "r16g16b16a16sint")
    elif pack == "default":
        render.set_picture_format("Color", "r32g32b32a32sfloat")
        render.set_picture_format("ColorRaw", "r32g32b32a32sfloat")
        render.set_picture_format("PositionSegmentation", "r32g32b32a32sfloat")


def look_at_quat(eye: Sequence[float], target: Sequence[float]) -> np.ndarray:
    """SAPIEN camera orientation (x forward, y left, z up) looking from `eye` at `target`."""
    forward = np.asarray(target, float) - np.asarray(eye, float)
    forward /= np.linalg.norm(forward) or 1.0
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(forward @ up)) > 0.999:
        up = np.array([0.0, 1.0, 0.0])
    left = np.cross(up, forward)
    left /= np.linalg.norm(left)
    true_up = np.cross(forward, left)
    return mat_to_quat(np.stack([forward, left, true_up], axis=1))


def panda_urdf() -> Path | None:
    """ManiSkill3's Franka Panda URDF, when `mani_skill` is installed."""
    try:
        import mani_skill
    except ImportError:
        return None
    path = Path(mani_skill.__file__).resolve().parent / PANDA_URDF
    return path if path.is_file() else None


class PandaArm:
    """One articulated SAPIEN 3 Panda: Pinocchio IK to PhysX PD joint drives."""

    def __init__(self, sapien: Any, scene: Any, urdf: Path, base: Sequence[float]) -> None:
        self.sapien = sapien
        loader = scene.create_urdf_loader()
        loader.fix_root_link = True
        srdf = urdf.with_suffix(".srdf")
        self.robot = loader.load(str(urdf), srdf_file=str(srdf) if srdf.is_file() else None)
        self.robot.set_root_pose(sapien.Pose([float(v) for v in base]))
        self.links = {link.name: link for link in self.robot.get_links()}
        for link in self.links.values():
            link.disable_gravity = True
        self.joints = self.robot.get_active_joints()
        for joint in self.joints[:7]:
            joint.set_drive_property(*ARM_PD)
        for joint in self.joints[7:]:
            joint.set_drive_property(*FINGER_PD)
        self.tcp = self.links["panda_hand_tcp"]
        self.hand = self.links["panda_hand"]
        self.fingers = (self.links["panda_leftfinger"], self.links["panda_rightfinger"])
        self.finger_ids = tuple(f.entity.global_id for f in self.fingers)
        self.limits = np.asarray(self.robot.get_qlimits(), float)[:7]
        self.model = self.robot.create_pinocchio_model()
        self.tcp_index = list(self.links).index("panda_hand_tcp")
        self.q = np.array(PANDA_REST, float)
        self._goal: tuple[tuple[float, ...], tuple[float, ...]] | None = None
        self.ik_error = 0.0

    def ik(self, pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
        """Arm joints putting the TCP at the world pose `(pos, quat)` (warm-started)."""
        goal = (tuple(np.round(pos, 7)), tuple(np.round(quat, 7)))
        if goal == self._goal:
            return self.q
        target = self.robot.pose.inv() * self.sapien.Pose(
            [float(v) for v in pos], [float(v) for v in quat]
        )
        init = np.concatenate([self.q, [FINGER_OPEN, FINGER_OPEN]])
        q, ok, err = self.model.compute_inverse_kinematics(
            self.tcp_index,
            target,
            initial_qpos=init,
            active_qmask=[1] * 7 + [0, 0],
            eps=1e-6,
            max_iterations=200,
        )
        self.ik_error = float(np.linalg.norm(err[:3]))
        if ok or self.ik_error < 5e-3:
            self.q = np.clip(np.asarray(q[:7], float), self.limits[:, 0], self.limits[:, 1])
        self._goal = goal
        return self.q

    def drive(self, pos: np.ndarray, quat: np.ndarray, gripper: float, teleport: bool) -> None:
        q = self.ik(pos, quat)
        width = FINGER_OPEN * (1.0 - float(np.clip(gripper, 0.0, 1.0)))
        full = np.concatenate([q, [width, width]])
        if teleport:
            self.robot.set_qpos(full)
            self.robot.set_qvel(np.zeros(len(full)))
        for joint, target in zip(self.joints, full, strict=True):
            joint.set_drive_target(float(target))

    def set_joints(self, qpos: Sequence[float]) -> None:
        """Teleport to an exact joint configuration (7 arm joints, optional 2 fingers)."""
        full = np.array([*qpos[:9], *[FINGER_OPEN] * (9 - len(qpos[:9]))], float)
        self.q = np.clip(full[:7], self.limits[:, 0], self.limits[:, 1])
        full[:7] = self.q
        self.robot.set_qpos(full)
        self.robot.set_qvel(np.zeros(len(full)))
        for joint, target in zip(self.joints, full, strict=True):
            joint.set_drive_target(float(target))

    def tcp_pose(self) -> Pose:
        pose = self.tcp.entity_pose
        return np.asarray(pose.p, float), np.asarray(pose.q, float)

    def closing_axis(self) -> np.ndarray:
        """World direction the fingers open and close along (the TCP frame's y axis)."""
        return quat_to_mat(self.tcp_pose()[1])[:, 1]

    def finger_width(self) -> float:
        return float(np.sum(self.robot.get_qpos()[7:9]))


class SapienBackend(RigidBatchBackend):
    """One SAPIEN 3 scene behind `RigidBatchBackend` (one env)."""

    name = "maniskill3"

    def build(self) -> None:
        import sapien

        self.sapien = sapien
        sapien.physx.set_default_material(FRICTION, FRICTION, 0.0)
        scene = sapien.Scene()
        scene.set_timestep(self.sub_dt)
        render = Render.parse(self.scene.lighting, self.scene.rendering)
        self.look = render
        if render.shader_pack is not None:
            set_shader_pack(sapien, render.shader_pack)
        self.scenery_loaded: dict[str, str] = {}
        self._lights(scene, render)
        self._floor(scene, render.floor)
        material = sapien.physx.PhysxMaterial(FRICTION, FRICTION, 0.0)
        self.actors: dict[str, Any] = {}
        for obj in self.scene.objects:
            builder = scene.create_actor_builder()
            look = sapien.render.RenderMaterial(base_color=list(obj.rgba))
            mesh_file = resolve_asset(obj.mesh, self.scene.world_dir) if obj.mesh else None
            if mesh_file is not None:
                mesh = (render.meshes or {}).get(obj.name) or MeshPose()
                builder.add_box_collision(half_size=list(obj.half), material=material)
                builder.add_visual_from_file(
                    str(mesh_file),
                    pose=sapien.Pose(list(mesh.pos), list(mesh.quat)),
                    scale=list(mesh.scale),
                )
                self.scenery_loaded[obj.name] = str(mesh_file)
            elif obj.shape == "sphere":
                builder.add_sphere_collision(radius=obj.size[0], material=material)
                builder.add_sphere_visual(radius=obj.size[0], material=look)
            elif obj.shape == "cylinder":
                pose = sapien.Pose(q=list(_X_TO_Z))
                builder.add_cylinder_collision(
                    pose, radius=obj.size[0], half_length=obj.size[1], material=material
                )
                builder.add_cylinder_visual(
                    pose, radius=obj.size[0], half_length=obj.size[1], material=look
                )
            else:
                builder.add_box_collision(half_size=list(obj.half), material=material)
                builder.add_box_visual(half_size=list(obj.half), material=look)
            actor = (
                builder.build_static(name=obj.name) if obj.fixed else builder.build(name=obj.name)
            )
            actor.set_pose(sapien.Pose(list(obj.pos), list(obj.quat)))
            self.actors[obj.name] = actor
        self.object_ids = {a.global_id: name for name, a in self.actors.items()}
        # Per camera: the render bodies hidden from it (`rendering.markers.*.hidden_from`).
        self.hidden: dict[str, list[Any]] = {}
        for region in self.scene.regions:
            if not getattr(region, "visible", False) or region.lo is None or region.hi is None:
                continue
            lo, hi = np.asarray(region.lo, float), np.asarray(region.hi, float)
            builder = scene.create_actor_builder()
            rgba = list(getattr(region, "rgba", None) or (0.2, 0.8, 0.3, 0.5))
            look = sapien.render.RenderMaterial(base_color=rgba)
            style = (render.markers or {}).get(region.name) or Marker()
            if style.shape == "sphere":
                radius = style.radius or float(np.min(hi - lo) / 2)
                builder.add_sphere_visual(radius=radius, material=look)
            else:
                builder.add_box_visual(half_size=((hi - lo) / 2).tolist(), material=look)
            marker = builder.build_kinematic(name=f"region_{region.name}")
            marker.set_pose(sapien.Pose(((hi + lo) / 2).tolist()))
            body = marker.find_component_by_type(sapien.render.RenderBodyComponent)
            for cam in style.hidden_from:
                self.hidden.setdefault(cam, []).append(body)
        if self.scene.scene_file is not None:
            loader = scene.create_urdf_loader()
            loader.fix_root_link = True
            self.articulation = loader.load(str(self.scene.scene_file))
        self.arms: list[PandaArm] = []
        self.ee: list[Any] = []
        urdf = None if self.robot.pusher else panda_urdf()
        mounts: dict[str, Any] = {}
        inits = self.scene.episode_init(0).ee
        bimanual = len(self.robot.arms) > 1
        for spec, (pos, _q, _g) in zip(self.robot.arms, inits, strict=False):
            if urdf is not None:
                # One arm stands at ManiSkill3's base (y = 0); two arms line up behind
                # their own start points.
                base_y = pos[1] if bimanual else 0.0
                arm = PandaArm(sapien, scene, urdf, (PANDA_BASE_X, base_y, 0.0))
                self.arms.append(arm)
                mounts[spec.ee_body] = (arm.hand.entity, True)
            else:
                builder = scene.create_actor_builder()
                builder.add_sphere_collision(radius=self.robot.ee_radius)
                builder.add_sphere_visual(radius=self.robot.ee_radius)
                actor = builder.build_kinematic(name=spec.ee_body)
                self.ee.append(actor)
                mounts[spec.ee_body] = (actor, False)
        self.cameras: dict[str, Any] = {}
        for name in self.task.config.cameras:
            decl = self.scene.cameras.get(name)
            if decl is None:
                continue
            h, w = self.task.config.hw(name)
            fovy = math.radians(decl.fovy)
            if decl.follow is not None and decl.follow in mounts:
                entity, hand = mounts[decl.follow]
                self.cameras[name] = scene.add_mounted_camera(
                    name, entity, self._wrist_pose(hand), w, h, fovy, *CAMERA_CLIP
                )
                continue
            if decl.pos is None:
                continue
            cam = scene.add_camera(name, w, h, fovy, *CAMERA_CLIP)
            quat = look_at_quat(decl.pos, decl.lookat or (0.0, 0.0, 0.0))
            cam.set_pose(sapien.Pose(list(decl.pos), quat.tolist()))
            self.cameras[name] = cam
        self.contacts: list[dict[str, float]] = [{} for _ in self.arms]
        self.teleport = False
        self.sapien_scene = scene

    def _lights(self, scene: Any, render: Render) -> None:
        scene.set_ambient_light(list(render.ambient))
        for light in render.lights:
            color = [float(c) for c in light.get("color", [1, 1, 1])]
            shadow = bool(light.get("shadow", False))
            if light.get("type", "directional") == "point":
                scene.add_point_light([float(v) for v in light["pos"]], color, shadow)
                continue
            extra = {"shadow_scale": 5.0, "shadow_map_size": 2048} if shadow else {}
            scene.add_directional_light(
                [float(v) for v in light["direction"]], color, shadow, **extra
            )

    def _floor(self, scene: Any, floor: Mapping[str, Any] | None) -> None:
        """A ground plane; with a `texture`, ManiSkill3's tiled `build_ground` mesh."""
        sapien = self.sapien
        floor = floor or {}
        altitude = float(floor.get("altitude", 0.0))
        texture = floor.get("texture")
        path = resolve_asset(str(texture), self.scene.world_dir) if texture else None
        rgba = list(floor.get("rgba", GROUND_RGBA))
        if path is None:
            mat = sapien.render.RenderMaterial(base_color=rgba)
            scene.add_ground(altitude, render_material=mat)
            return
        builder = scene.create_actor_builder()
        builder.add_plane_collision(
            sapien.Pose(p=[0, 0, altitude], q=[0.7071068, 0, -0.7071068, 0])
        )
        ground = builder.build_static(name="ground")
        width = int(floor.get("width", 100))
        square = float(floor.get("square_len", 4))
        half = width / 2
        ticks = np.arange(-half, half + 1)
        xx, yy = np.meshgrid(ticks, ticks)
        xys = np.stack((yy, xx), axis=2).reshape(-1, 2)
        vertices = np.zeros((len(xys), 3), np.float32)
        vertices[:, :2] = xys
        vertices[:, 2] = altitude
        normals = np.zeros_like(vertices)
        normals[:, 2] = 1.0
        uvs = ((xys * (width / square) + half) / width).astype(np.float32)
        row = np.arange(width)
        tris = []
        for i in range(width):
            base = i * (width + 1)
            tris.append(np.stack([row + base, row + 1 + width + base, row + 1 + base], axis=1))
            tris.append(
                np.stack([row + 1 + width + base, row + width + 2 + base, row + 1 + base], axis=1)
            )
        mat = sapien.render.RenderMaterial(base_color=rgba)
        mat.base_color_texture = sapien.render.RenderTexture2D(filename=str(path), mipmap_levels=4)
        shape = sapien.render.RenderShapeTriangleMesh(
            vertices=vertices,
            triangles=np.concatenate(tris).astype(np.uint32),
            normals=normals,
            uvs=uvs,
            material=mat,
        )
        body = sapien.render.RenderBodyComponent()
        body.attach(shape)
        ground.add_component(body)
        self.scenery_loaded["floor"] = str(path)

    def _wrist_pose(self, hand: bool) -> Any:
        """Eye-in-hand camera: looking down the tool axis (hand +z; sphere: world -z)."""
        if hand:
            # camera x (forward) = hand z, camera z (up) = hand -x.
            rot = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
            return self.sapien.Pose([0.07, 0.0, 0.02], mat_to_quat(rot).tolist())
        rot = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
        return self.sapien.Pose([0.0, 0.0, 0.08], mat_to_quat(rot).tolist())

    def _pose(self, pos: np.ndarray, quat: np.ndarray) -> Any:
        return self.sapien.Pose([float(v) for v in pos], [float(v) for v in quat])

    def reset(self, env_ids: Sequence[int], inits: Sequence[Any]) -> None:
        self.prewarm()
        self.teleport = True
        try:
            super().reset(env_ids, inits)
        finally:
            self.teleport = False
        joints = inits[0].robot_joints if inits and self._declares_joints() else None
        if self.arms and joints:
            for i, arm in enumerate(self.arms):
                arm.set_joints(joints[9 * i : 9 * i + 9])
            self.poses = self.read_poses()
        self.contacts = [{} for _ in self.arms]

    def _declares_joints(self) -> bool:
        """`init_state` / `init_states` give the exact Panda `robot_joints` (not the preset)."""
        states = (self.scene.init_state, *self.scene.init_states)
        return any("robot_joints" in state for state in states)

    def _still(self, name: str) -> None:
        """Zero a dynamic body's velocity (SAPIEN 3: on its `PhysxRigidDynamicComponent`)."""
        body = self.actors[name].find_component_by_type(
            self.sapien.physx.PhysxRigidDynamicComponent
        )
        if body is not None and not body.kinematic:
            body.set_linear_velocity([0.0, 0.0, 0.0])
            body.set_angular_velocity([0.0, 0.0, 0.0])

    def write_poses(self, env_ids: Sequence[int], poses: Sequence[dict[str, Pose]]) -> None:
        for pose in poses:
            for name, (pos, quat) in pose.items():
                self.actors[name].set_pose(self._pose(pos, quat))
                self._still(name)

    def drive(self, ee: Sequence[Any], held: Sequence[dict[str, Pose]]) -> None:
        arms = ee[0]
        if self.arms:
            # Real Panda: IK + joint PD. Held bodies move only through finger contacts.
            if arms is not None:
                for robot, (pos, quat, _vel, g) in zip(self.arms, arms, strict=True):
                    tcp_q = quat_mul(np.asarray(quat, float), _TCP_YAW)
                    robot.drive(np.asarray(pos, float), tcp_q, g, self.teleport)
            return
        if arms is not None:
            for actor, (pos, quat, _vel, _g) in zip(self.ee, arms, strict=True):
                actor.set_pose(self._pose(pos, quat))
        for name, (pos, quat) in held[0].items():
            self.actors[name].set_pose(self._pose(pos, quat))
            self._still(name)

    def substep(self) -> None:
        self.sapien_scene.step()

    def read_poses(self) -> list[dict[str, Pose]]:
        out: dict[str, Pose] = {}
        for obj in self.free:
            pose = self.actors[obj.name].get_pose()
            out[obj.name] = (np.asarray(pose.p, float), np.asarray(pose.q, float))
        if self.arms:
            self.contacts = self._finger_contacts()
        return [out]

    def _finger_contacts(self) -> list[dict[str, float]]:
        """Per arm, per object: the smaller of the two fingers' squeezing forces (N).

        Only the force component along the fingers' closing axis counts, so pushing an
        object with the finger tips is not a grasp (ManiSkill3 `is_grasping` checks the
        contact force angle for the same reason)."""
        fingers = {
            fid: (i, k) for i, a in enumerate(self.arms) for k, fid in enumerate(a.finger_ids)
        }
        axes = [a.closing_axis() for a in self.arms]
        impulses: dict[tuple[int, int, str], np.ndarray] = {}
        for contact in self.sapien_scene.get_contacts():
            if not contact.points:
                continue
            ids = [b.entity.global_id for b in contact.bodies]
            impulse = np.sum([p.impulse for p in contact.points], axis=0)
            for a, b in ((ids[0], ids[1]), (ids[1], ids[0])):
                if a in fingers and b in self.object_ids:
                    i, k = fingers[a]
                    key = (i, k, self.object_ids[b])
                    impulses[key] = impulses.get(key, np.zeros(3)) + impulse
        squeeze = {
            key: abs(float(imp @ axes[key[0]])) / self.sub_dt for key, imp in impulses.items()
        }
        out: list[dict[str, float]] = [{} for _ in self.arms]
        for i, _k, name in squeeze:
            out[i][name] = min(squeeze.get((i, 0, name), 0.0), squeeze.get((i, 1, name), 0.0))
        return out

    def _grasp(self, env: int, i: int, arm: ArmTarget) -> None:
        if not self.arms:
            super()._grasp(env, i, arm)
            return
        held = self.held[env]
        taken = {n for j, (n, _) in held.items() if j != i}
        held.pop(i, None)
        if arm.gripper < GRASP_CLOSING:
            return
        pressing = {n: f for n, f in self.contacts[i].items() if f >= GRASP_FORCE}
        for name in sorted(pressing, key=lambda n: -pressing[n]):
            if name not in taken:
                held[i] = (name, np.zeros(3))
                return

    def _measured(self, i: int) -> Pose:
        pos, quat = self.arms[i].tcp_pose()
        return pos, quat_mul(quat, _TCP_YAW_INV)

    def state(self, env: int) -> dict[str, Any]:
        out = super().state(env)
        r = self.robot.ee_radius
        for i, spec in enumerate(self.robot.arms[: len(self.arms)]):
            pos, quat = self._measured(i)
            out["bodies"][spec.ee_body] = {
                "pos": pos.tolist(),
                "quat": quat.tolist(),
                "aabb": [(pos - r).tolist(), (pos + r).tolist()],
            }
        return out

    def proprio(self, env: int) -> dict[str, Any]:
        out = super().proprio(env)
        for i, spec in enumerate(self.robot.arms[: len(self.arms)]):
            pos, quat = self._measured(i)
            out[f"{spec.prefix}_eef_pos"] = pos.tolist()
            out[f"{spec.prefix}_eef_quat"] = quat.tolist()
        return out

    def render_env(self, env: int, camera: str, hw: tuple[int, int]) -> np.ndarray | None:
        cam = self.cameras.get(camera)
        if cam is None:
            return None
        hidden = self.hidden.get(camera, ())
        for body in hidden:
            body.visibility = 0.0
        try:
            self.sapien_scene.update_render()
            cam.take_picture()
            rgba = np.asarray(cam.get_picture("Color"))
        finally:
            for body in hidden:
                body.visibility = 1.0
        # `minimal` renders 8-bit colour; `default` / `rt` float colour in [0, 1].
        if rgba.dtype == np.uint8:
            rgb = rgba[..., :3].copy()
        else:
            rgb = (np.clip(rgba[..., :3], 0.0, 1.0) * 255).astype(np.uint8)
        background = self.look.background
        if background is not None:
            empty = self._empty(cam)
            if empty is not None:
                rgb[empty] = np.round(np.clip(background, 0.0, 1.0) * 255).astype(np.uint8)
        return rgb

    def _empty(self, cam: Any) -> np.ndarray | None:
        """Pixels that hit no geometry (the sky), from the camera's segmentation."""
        for texture in ("PositionSegmentation", "Segmentation"):
            try:
                seg = np.asarray(cam.get_picture(texture))
            except Exception:  # noqa: BLE001 - texture not in this shader pack
                continue
            return seg[..., 3] == 0 if texture == "PositionSegmentation" else seg[..., 1] == 0
        return None


class ManiSkill3NativeWorld(NativeWorld):
    """The `maniskill3@3.0` native world (`default_adapter`)."""

    engine = "maniskill3"
    native_module = "sapien"

    def native_backend(self) -> NativeBackend:
        return BatchEnvBackend(SapienBackend(self.task, 1))


__all__ = [
    "ManiSkill3NativeWorld",
    "Marker",
    "MeshPose",
    "PandaArm",
    "Render",
    "SapienBackend",
    "SceneryError",
    "set_shader_pack",
    "look_at_quat",
    "panda_urdf",
    "resolve_asset",
]
