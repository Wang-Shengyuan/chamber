"""High-fidelity USD scenes for `isaacsim@5.1` native worlds (real PhysX, real RTX cameras).

A chamber/0.4 task's `world/scene.yaml` names its engine scene with `scene_file`. Besides a
file next to `scene.yaml`, `scene_file` may point into one of the task's read-only
`scene.assets` mounts with an `@<asset>/` prefix (resolved through `WorldConfig.assets`, so
no host path appears in the task)::

    scene_file: "@scenes/layers/station.usda"
    scene_file: "@assets/Assets/Eval_Layout/suite/arx_x5/0/pickup.json"

Two kinds of scene file load:

* `.usd` / `.usda` / `.usdc` / `.usdz`: referenced as-is under `/World` (e.g. a workcell
  station: table, dual ARX X5, lights, head camera).
* A JSON eval layout (`Assets/Eval_Layout/**.json`):
  `chamber.engines.isaacsim.eval_layout.layout_usda` composes it into a session
  `.usda` of the same repo's original USD assets (room, MDL table and floor, HDR dome, both
  ARX X5 robots from `env_cfg/robot/dual_x5.yml`, every rigid / clutter / geometry object at
  its layout pose, with the layout's mass and friction).

`UsdSceneLoader` then binds the declarative scene to the stage. Each `scene.yaml` object is
bound to the `/World` prim of the same name (case-insensitive; else the one prim whose name
ends with it, e.g. `table` -> `Worktable`), and the objects the USD lacks are spawned as
primitives. Dynamic bound objects get PhysX rigid bodies, convex-decomposition colliders and
their friction. Each `joints:` entry the USD lacks becomes a dynamic carriage on a PhysX
prismatic joint along its `drive` axis. The robots are driven per their `scene.yaml` robot
preset (`USD_ROBOTS`; only `arx_x5_dual` so far: the simulator's ARX X5 PD gains, gravity-free
links, the X5 IK). Every robot articulation is fixed to the world and driven by joint
targets; any other preset fails fast (`UsdSceneError`, a `ValueError`) instead of getting
another robot's physics. Grasping is PhysX contact and friction only: nothing is attached,
welded or teleported while the episode runs. Cameras with a `pos` are authored from `pos` /
`lookat` / `fovy`. `follow: robotN_eef` cameras reuse a camera prim the robot already has
or mount one on the robot's `camera` link (the simulator's wrist pose).

The layout uses the rendering options from `scene.yaml` on Isaac Sim 5.1.
For example, `lighting:` updates the stage's light prims by name (else defines
them under `/World/Lights`, placed by `pos` / `quat`) and `rendering:` sets the carb RTX
settings IsaacLab's `RenderCfg` gives it (DLAA, DLSS quality, AO denoiser, subpixel mode).
`UsdSceneLoader(look=...)` overrides it.

The pure helpers (`scene_file_ref`, `resolve_scene_file`, `scene_kind`, `bind_name`,
`camera_apertures`, `light_specs`, `rendering_settings`, `usd_robot`, `X5Kinematics`) need
neither Isaac Sim nor `pxr`.
`UsdSceneLoader.build()` needs a running Kit (`start_app`) and is exercised on GPU hosts, not
by Chamber's CI.
"""

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from chamber.engines.isaacsim.eval_layout import (
    EvalLayout,
    env_spacing,
    is_layout,
    layout_robots,
    layout_usda,
    repo_root,
)
from chamber.engines.isaacsim.robots import (
    ARX_X5_DUAL,
    USD_ROBOTS,
    X5_REST,
    UsdRobot,
    UsdSceneError,
    X5Kinematics,
    ee_to_flange,
    flange_to_ee,
    register_usd_robot,
    usd_robot,
)

ASSET_PREFIX = "@"
USD_SUFFIXES = (".usd", ".usda", ".usdc", ".usdz")
WORLD = "/World"
DEFAULT_FOCAL = 10.0
# `lighting:` light kinds (engine-neutral names) -> UsdLux prim types (UsdLux names also accepted).
LIGHT_KINDS = {
    "dome": "DomeLight",
    "rect": "RectLight",
    "distant": "DistantLight",
    "sphere": "SphereLight",
    "disk": "DiskLight",
    "cylinder": "CylinderLight",
}
LIGHT_TYPES = tuple(LIGHT_KINDS.values())
_LIGHT_META = ("name", "type", "pos", "quat", "direction", "hdr")


# --------------------------------------------------------------------------- pure helpers


def scene_file_ref(raw: str | None) -> tuple[str | None, str] | None:
    """`scene_file` -> `(asset name or None, path)`; None when there is no scene file."""
    if not raw:
        return None
    text = str(raw)
    if text.startswith(ASSET_PREFIX):
        name, _, rel = text[len(ASSET_PREFIX) :].partition("/")
        parts = Path(rel).parts
        if not name or not rel or ".." in parts or rel.startswith("/"):
            raise UsdSceneError(f"scene_file {text!r} must be @<asset>/<relative path>")
        return name, rel
    return None, text


def resolve_scene_file(
    raw: str | None, world_dir: Path | None, assets: Mapping[str, str]
) -> Path | None:
    """The scene file's path: in a declared asset mount (`@asset/...`) or next to scene.yaml."""
    ref = scene_file_ref(raw)
    if ref is None:
        return None
    asset, rel = ref
    if asset is None:
        return (world_dir / rel) if world_dir is not None else Path(rel)
    if asset not in assets:
        known = ", ".join(sorted(assets)) or "none"
        raise UsdSceneError(f"scene_file names asset {asset!r}; the task declares: {known}")
    return Path(assets[asset]) / rel


def scene_kind(path: Path) -> str:
    """`usd` or the registered evaluation layout identifier."""
    suffix = path.suffix.lower()
    if suffix in USD_SUFFIXES:
        return "usd"
    if is_layout(path):
        from chamber.engines.isaacsim import eval_layout
        from chamber.spec.compat.aliases import aliases

        return next(iter(aliases("layout", eval_layout.__name__)), "eval_layout")
    raise UsdSceneError(f"scene_file {path} is neither USD {USD_SUFFIXES} nor a simulation layout")


def bind_name(name: str, prim_names: Sequence[str]) -> str | None:
    """The prim a scene object binds to: same name (case-insensitive), else a unique suffix."""
    low = name.lower()
    exact = [p for p in prim_names if p.lower() == low]
    if exact:
        return exact[0]
    suffix = [p for p in prim_names if p.lower().endswith(low)]
    return suffix[0] if len(suffix) == 1 else None


def camera_apertures(
    fovy_deg: float, hw: tuple[int, int], focal: float = DEFAULT_FOCAL
) -> tuple[float, float]:
    """Horizontal / vertical aperture giving vertical FOV `fovy_deg` at image size `hw`."""
    h, w = hw
    v = 2.0 * focal * math.tan(math.radians(fovy_deg) / 2.0)
    return v * w / h, v


def light_specs(lighting: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """`scene.yaml` `lighting:` as a list of light specs (`type` = a UsdLux prim type): the
    `dome` first, then each of `lights`. Pure."""
    lighting = lighting or {}
    out = []
    raw = [({"type": "dome"} | dict(lighting["dome"]))] if lighting.get("dome") else []
    raw += [dict(light) for light in lighting.get("lights") or ()]
    for spec in raw:
        kind = str(spec.get("type", "distant"))
        kind = LIGHT_KINDS.get(kind.lower(), kind)
        if kind not in LIGHT_TYPES:
            raise UsdSceneError(f"lighting: light {spec.get('name')!r} has unknown type {kind!r}")
        out.append(spec | {"type": kind})
    return out


def rendering_settings(rendering: Mapping[str, Any] | None) -> dict[str, Any]:
    """`scene.yaml` `rendering.isaacsim`: the carb settings Isaac Sim applies. Pure."""
    table = (rendering or {}).get("isaacsim") or {}
    if not isinstance(table, Mapping):
        raise UsdSceneError("rendering.isaacsim must map carb setting paths to values")
    out = {}
    for key, value in table.items():
        if not str(key).startswith("/"):
            raise UsdSceneError(f"rendering.isaacsim key {key!r} must be a carb path (/rtx/...)")
        out[str(key)] = value
    return out


def direction_quat(direction: Sequence[float] | None) -> tuple[float, float, float, float]:
    """The orientation (w, x, y, z) turning a light's -z axis to `direction` (none: down)."""
    if direction is None:
        return (1.0, 0.0, 0.0, 0.0)
    d = np.asarray(direction, float)
    d = d / (np.linalg.norm(d) or 1.0)
    a = np.array([0.0, 0.0, -1.0])
    axis, c = np.cross(a, d), float(a @ d)
    if np.linalg.norm(axis) < 1e-9:
        return (1.0, 0.0, 0.0, 0.0) if c > 0 else (0.0, 1.0, 0.0, 0.0)
    w = math.sqrt((1.0 + c) / 2.0)
    v = axis / np.linalg.norm(axis) * math.sqrt((1.0 - c) / 2.0)
    return (w, float(v[0]), float(v[1]), float(v[2]))


# --------------------------------------------------------------------------- live loader


def start_app(kit_args: Sequence[str] = (), *, headless: bool = True) -> Any:
    """Use the leased Vulkan adapter for rendering and logical CUDA 0 for physics."""
    from chamber.engines.isaacsim.kit import configure_kit_env
    from chamber.engines.isaacsim.kit import kit_args as generic
    from chamber.runtime.gl import vulkan_gpu_index

    configure_kit_env()
    gpu = vulkan_gpu_index()
    extra = list(generic(kit_args))
    config: dict[str, Any] = {"headless": headless, "extra_args": extra}
    if gpu is not None:
        config |= {"active_gpu": gpu, "physics_gpu": 0, "multi_gpu": False}
    from isaacsim import SimulationApp

    return SimulationApp(config)


class UsdSceneLoader:
    """One Isaac Sim `World` holding a task's original USD scene (see the module docstring)."""

    def __init__(
        self,
        scene: Any,  # chamber.engines.native_world.NativeScene
        assets: Mapping[str, str],
        *,
        cameras: Sequence[str],
        hw: Mapping[str, tuple[int, int]] | tuple[int, int] = (480, 640),
        work_dir: Path | str,
        physics_dt: float | None = None,
        look: Mapping[str, Any] | None = None,
    ) -> None:
        self.scene = scene
        self.robot = usd_robot(scene.robot.name)
        self.assets = dict(assets)
        self.camera_names = tuple(cameras)
        self._hw = hw
        self.work_dir = Path(work_dir)
        self.physics_dt = physics_dt or scene.control_dt / scene.n_substeps
        raw = scene.raw.get("scene_file")
        self.scene_path = resolve_scene_file(raw, scene.world_dir, self.assets)
        self.layout: EvalLayout | None = None
        # `scene.yaml` `lighting:` / `rendering:` (NativeScene), unless `look` overrides them.
        self.look: Mapping[str, Any] = (
            dict(look)
            if look is not None
            else {
                "lighting": dict(getattr(scene, "lighting", None) or {}),
                "rendering": dict(getattr(scene, "rendering", None) or {}),
            }
        )
        self.objects: dict[str, str] = {}
        self.spawned: list[str] = []
        self.asset_objects: dict[str, str] = {}  # objects whose USD `mesh:` was referenced
        self.joints: dict[str, dict[str, Any]] = {}
        self.robots: list[Any] = []
        self.robot_paths: list[str] = []
        self.articulation_paths: list[str] = []
        self.cameras: dict[str, Any] = {}
        self.camera_paths: dict[str, str] = {}
        self.log: list[str] = []

    def hw(self, camera: str) -> tuple[int, int]:
        if isinstance(self._hw, Mapping):
            return tuple(self._hw.get(camera, (480, 640)))  # type: ignore[return-value]
        return tuple(self._hw)  # type: ignore[return-value]

    # ---------------------------------------------------------------- build

    def _scene_usd(self) -> Path | None:
        if self.scene_path is None:
            return None
        if not self.scene_path.exists():
            raise UsdSceneError(f"scene_file {self.scene_path} is not visible in the world")
        if scene_kind(self.scene_path) == "usd":
            return self.scene_path
        repo = repo_root(self.scene_path)
        self.layout = layout_usda(
            json.loads(self.scene_path.read_text()),
            repo,
            layout_robots(repo),
            benchmark=self.scene_path.parts[self.scene_path.parts.index("Eval_Layout") + 1],
            ground_size=env_spacing(repo),
        )
        self.work_dir.mkdir(parents=True, exist_ok=True)
        out = self.work_dir / (self.scene_path.stem + ".usda")
        out.write_text(self.layout.usda)
        return out

    def build(self) -> None:
        from isaacsim.core.api import World
        from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage

        usd = self._scene_usd()
        self.world = World(
            physics_dt=self.physics_dt,
            rendering_dt=self.scene.control_dt,
            stage_units_in_meters=1.0,
        )
        stage = get_current_stage()
        self.stage = stage
        if usd is not None:
            if self.layout is None:
                # A station USD: its /World becomes the stage's /World (sublayer keeps paths).
                stage.GetRootLayer().subLayerPaths.append(str(usd))
            else:
                add_reference_to_stage(str(usd), WORLD)
        self._rendering()
        self._lighting()
        self._physics_scene()
        self._bind_objects()
        self._joints()
        self._robots()
        self._cameras_author()
        self.world.reset()
        self._robots_init()
        self._cameras_init()

    def _rendering(self) -> None:
        """`rendering.isaacsim`: carb settings (e.g. `/rtx/post/aa/op`), set as given."""
        import carb.settings

        settings = carb.settings.get_settings()
        for key, value in rendering_settings(self.look.get("rendering")).items():
            settings.set(key, value)
            self.log.append(f"setting {key} = {value!r}")

    def _lighting(self) -> None:
        """`lighting.dome` / `lighting.lights`: update the stage's light of the same `name`
        (the dome: else its first DomeLight), else define it under `/World/Lights`."""
        from pxr import Gf, Sdf, UsdGeom, UsdLux

        lights = [p for p in self.stage.Traverse() if p.HasAPI(UsdLux.LightAPI)]
        by_name = {p.GetName(): p for p in lights}
        for k, spec in enumerate(light_specs(self.look.get("lighting"))):
            kind, name = spec["type"], spec.get("name")
            prim = by_name.get(str(name)) if name else None
            if prim is None and not name and kind == "DomeLight":
                prim = next((p for p in lights if p.IsA(UsdLux.DomeLight)), None)
            if prim is None:
                path = f"{WORLD}/Lights/{name or kind + str(k)}"
                prim = getattr(UsdLux, kind).Define(self.stage, path).GetPrim()
                xf = UsdGeom.Xformable(prim)
                xf.AddTranslateOp().Set(Gf.Vec3d(*(spec.get("pos") or (0.0, 0.0, 0.0))))
                q = spec.get("quat") or direction_quat(spec.get("direction"))
                xf.AddOrientOp().Set(Gf.Quatf(float(q[0]), Gf.Vec3f(*map(float, q[1:]))))
            inputs = {k2: v for k2, v in spec.items() if k2 not in _LIGHT_META}
            if spec.get("hdr"):
                hdr = resolve_scene_file(str(spec["hdr"]), self.scene.world_dir, self.assets)
                inputs["texture:file"] = Sdf.AssetPath(str(hdr))
            for key, value in inputs.items():
                attr_name = f"inputs:{key}"
                attr = prim.GetAttribute(attr_name)
                if isinstance(value, (list, tuple)):
                    value = Gf.Vec3f(*map(float, value))
                if attr:
                    attr.Set(value)
                elif isinstance(value, bool):
                    prim.CreateAttribute(attr_name, Sdf.ValueTypeNames.Bool).Set(value)
                elif isinstance(value, (int, float)):
                    prim.CreateAttribute(attr_name, Sdf.ValueTypeNames.Float).Set(float(value))
                elif isinstance(value, str):
                    prim.CreateAttribute(attr_name, Sdf.ValueTypeNames.Token).Set(value)
                elif isinstance(value, Gf.Vec3f):
                    prim.CreateAttribute(attr_name, Sdf.ValueTypeNames.Color3f).Set(value)
                elif isinstance(value, Sdf.AssetPath):
                    prim.CreateAttribute(attr_name, Sdf.ValueTypeNames.Asset).Set(value)
            self.log.append(f"light {prim.GetPath()}: {kind}")

    def _physics_scene(self) -> None:
        from pxr import Gf, UsdPhysics

        if not any(p.IsA(UsdPhysics.Scene) for p in self.stage.Traverse()):
            scene = UsdPhysics.Scene.Define(self.stage, "/physicsScene")
            scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
            scene.CreateGravityMagnitudeAttr(9.81)

    def _world_children(self) -> dict[str, str]:
        out: dict[str, str] = {}
        roots = [WORLD, f"{WORLD}/Objects"]
        for root in roots:
            prim = self.stage.GetPrimAtPath(root)
            if prim and prim.IsValid():
                for child in prim.GetChildren():
                    out.setdefault(child.GetName(), str(child.GetPath()))
        return out

    def _material(self, path: str, friction: float) -> Any:
        from pxr import UsdPhysics, UsdShade

        mat = UsdShade.Material.Define(self.stage, path)
        api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(float(friction))
        api.CreateDynamicFrictionAttr(float(friction))
        api.CreateRestitutionAttr(0.0)
        return mat

    def _colliders(
        self, root: Any, approximation: str, material: Any | None, skip: Sequence[str] = ()
    ) -> int:
        from pxr import UsdGeom, UsdPhysics, UsdShade

        n = 0
        for prim in [root, *list(_descendants(root))]:
            path = str(prim.GetPath())
            if not prim.IsA(UsdGeom.Gprim) or any(path.startswith(s) for s in skip):
                continue
            UsdPhysics.CollisionAPI.Apply(prim)
            if prim.IsA(UsdGeom.Mesh):
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approximation)
            if material is not None:
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    material, UsdShade.Tokens.weakerThanDescendants, "physics"
                )
            n += 1
        return n

    def _object_assets(self) -> None:
        """Reference each object's USD `mesh:` (`@<asset>/...usd` or next to scene.yaml) at its
        pose under `/World/Chamber` (the asset is authored in the object's frame). An absent
        asset leaves the object to its primitive twin."""
        from pxr import Gf, UsdGeom

        for obj in self.scene.objects:
            mesh = getattr(obj, "mesh", None)
            if not mesh or Path(str(mesh)).suffix.lower() not in USD_SUFFIXES:
                continue
            try:
                path = resolve_scene_file(str(mesh), self.scene.world_dir, self.assets)
            except UsdSceneError:
                path = None
            if path is None or not path.is_file():
                self.log.append(f"object {obj.name}: mesh {mesh} not on this host, primitive")
                continue
            prim_path = f"{WORLD}/Chamber/{obj.name}"
            xf = UsdGeom.Xform.Define(self.stage, prim_path)
            xf.GetPrim().GetReferences().AddReference(str(path))
            xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, obj.pos)))
            q = obj.quat
            xf.AddOrientOp().Set(Gf.Quatf(float(q[0]), Gf.Vec3f(*map(float, q[1:]))))
            self.asset_objects[obj.name] = prim_path
            self.log.append(f"object {obj.name}: mesh {path}")

    def _asset_part(self, name: str) -> str | None:
        """A prim inside an object's USD asset named like `name` (case and `_` ignored)."""
        key = name.replace("_", "").lower()
        for root in self.asset_objects.values():
            for p in _descendants(self.stage.GetPrimAtPath(root)):
                if p.GetName().replace("_", "").lower() == key:
                    return str(p.GetPath())
        return None

    def _bind_objects(self) -> None:
        from pxr import UsdPhysics

        self._object_assets()
        children = self._world_children()
        layout = {o.name: o for o in (self.layout.objects if self.layout else ())}
        joint_parts = [p for p in (self._asset_part(j.name) for j in self.scene.joints) if p]
        for obj in self.scene.objects:
            if obj.name in self.asset_objects:
                path = self.asset_objects[obj.name]
            else:
                name = bind_name(obj.name, list(children))
                part = self._asset_part(obj.name) if name is None else None
                if part is not None and obj.fixed:
                    # A fixed part of another object's asset (e.g. the rheostat's GuideBar).
                    self.objects[obj.name] = part
                    continue
                if name is None:
                    self._spawn(obj)
                    continue
                path = children[name]
            prim = self.stage.GetPrimAtPath(path)
            self.objects[obj.name] = path
            src = layout.get(prim.GetName())
            friction = src.friction if src and src.friction else 0.6
            mat = self._material(f"{WORLD}/PhysicsMaterials/{obj.name}", friction)
            if obj.fixed:
                tree = [prim, *_descendants(prim)]
                if not any(p.HasAPI(UsdPhysics.CollisionAPI) for p in tree):
                    self._colliders(prim, "none", mat, skip=joint_parts)
                continue
            UsdPhysics.RigidBodyAPI.Apply(prim)
            mass = UsdPhysics.MassAPI.Apply(prim)
            mass.CreateMassAttr(float(src.mass if src and src.mass else obj.mass))
            self._colliders(prim, "convexDecomposition", mat)
        # Layout objects the scene does not declare are still physical (clutter).
        for name, src in layout.items():
            path = children.get(name)
            if path is None or path in self.objects.values():
                continue
            prim = self.stage.GetPrimAtPath(path)
            mat = self._material(f"{WORLD}/PhysicsMaterials/{name}", src.friction or 0.6)
            if src.dynamic:
                UsdPhysics.RigidBodyAPI.Apply(prim)
                if src.mass:
                    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(src.mass))
                self._colliders(prim, "convexDecomposition", mat)
            else:
                self._colliders(prim, "convexHull", mat)

    def _spawn(self, obj: Any) -> None:
        from isaacsim.core.api import objects as prims

        kind = "Fixed" if obj.fixed else "Dynamic"
        common = {
            "prim_path": f"{WORLD}/Chamber/{obj.name}",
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
        self.world.scene.add(prim)
        self.objects[obj.name] = common["prim_path"]
        self.spawned.append(obj.name)

    def _joints(self) -> None:
        """Each declared joint: a dynamic carriage on a PhysX prismatic joint (its `drive`).

        The carriage is the prim of the joint's name inside an object's USD asset (e.g. the
        rheostat's `Carriage`, made a rigid body that does not collide with its fixture),
        else a spawned cuboid."""
        from isaacsim.core.api import objects as prims
        from pxr import Gf, UsdGeom, UsdPhysics

        for joint in self.scene.joints:
            if joint.handle is None:
                continue
            drive = np.asarray(joint.drive, float)
            handle = np.asarray(joint.handle, float)
            # `handle` is the reach centre at mid-range: the world point of q = 0 lies half a
            # range back along `drive`; the carriage starts at q.
            zero = handle - drive * (joint.range[0] + joint.range[1]) / 2.0
            part = self._asset_part(joint.name)
            if part is not None:
                path = part
                prim = self.stage.GetPrimAtPath(path)
                origin = np.asarray(
                    _xform_cache().GetLocalToWorldTransform(prim).ExtractTranslation()
                )
                translate = UsdGeom.Xformable(prim).GetOrderedXformOps()[0]
                if translate.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    # Start the carriage at the declared q (parents carry no rotation).
                    shift = drive * (joint.q - float((origin - zero) @ drive))
                    translate.Set(translate.Get() + Gf.Vec3d(*shift.tolist()))
                    origin = origin + shift
                UsdPhysics.RigidBodyAPI.Apply(prim)
                UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(0.22)
                mat = self._material(f"{WORLD}/PhysicsMaterials/{joint.name}", 0.9)
                self._colliders(prim, "convexHull", mat)
                owner = next(
                    (r for r in self.asset_objects.values() if path.startswith(r + "/")), None
                )
                if owner is not None:
                    UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel().SetTargets(
                        [owner]
                    )
                off = origin - zero
                anchor = zero + (off - drive * float(off @ drive))
            else:
                path = f"{WORLD}/Chamber/{joint.name}"
                body = prims.DynamicCuboid(
                    prim_path=path,
                    name=joint.name,
                    position=zero + drive * joint.q,
                    scale=np.array([0.03, 0.05, 0.04]),
                    color=np.array([0.07, 0.04, 0.03]),
                    mass=0.22,
                )
                self.world.scene.add(body)
                anchor = zero
            pj = UsdPhysics.PrismaticJoint.Define(self.stage, f"{WORLD}/Chamber/{joint.name}_joint")
            axis = "XYZ"[int(np.argmax(np.abs(drive)))]
            pj.CreateAxisAttr(axis)
            pj.CreateBody1Rel().SetTargets([path])
            pj.CreateLocalPos0Attr(Gf.Vec3f(*anchor.tolist()))
            pj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
            pj.CreateLowerLimitAttr(float(joint.range[0]))
            pj.CreateUpperLimitAttr(float(joint.range[1]))
            lin = UsdPhysics.DriveAPI.Apply(pj.GetPrim(), "linear")
            lin.CreateTypeAttr("force")
            lin.CreateStiffnessAttr(0.0)
            lin.CreateDampingAttr(1.0)
            lin.CreateMaxForceAttr(5.0)
            self.joints[joint.name] = {
                "path": path,
                "joint": str(pj.GetPath()),
                "zero": zero,
                "drive": drive,
                "axis": axis,
                "range": joint.range,
                "drive_api": lin,
                "asset": part is not None,
            }

    def _robots(self) -> None:
        from pxr import Usd, UsdPhysics

        roots = []
        for prim in Usd.PrimRange(self.stage.GetPrimAtPath(WORLD)):
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                roots.append(prim)
        cache = _xform_cache()
        roots.sort(key=lambda p: float(cache.GetLocalToWorldTransform(p).ExtractTranslation()[0]))
        for root in roots[: max(1, self.scene.robot.num_arms)]:
            top = root.GetParent() if root.HasAPI(UsdPhysics.RigidBodyAPI) else root
            for prim in [top, *_descendants(top)]:  # a station may freeze its robot snapshot
                for attr in ("physics:rigidBodyEnabled", "physics:jointEnabled"):
                    enabled = prim.GetAttribute(attr)
                    if enabled and enabled.HasAuthoredValue() and not enabled.Get():
                        enabled.Set(True)
            base = _find(top, "base_link")
            if base is not None and not _fixed_to_world(self.stage, base):
                fj = UsdPhysics.FixedJoint.Define(self.stage, f"{base.GetPath()}/chamber_world_fix")
                fj.CreateBody1Rel().SetTargets([base.GetPath()])
                m = cache.GetLocalToWorldTransform(base)
                from pxr import Gf

                fj.CreateLocalPos0Attr(Gf.Vec3f(*m.ExtractTranslation()))
                fj.CreateLocalRot0Attr(Gf.Quatf(m.ExtractRotationQuat()))
            # The articulation root may be the base link itself: the robot is then its parent.
            self.robot_paths.append(str(top.GetPath()))
            self.articulation_paths.append(str(root.GetPath()))
            self._actuators(root, top)

    def _actuators(self, root: Any, top: Any) -> None:
        """The robot preset's PD gains on its joint drives (angular gains per degree), its
        solver iterations and (`disable_gravity`) gravity-free links."""
        from pxr import PhysxSchema, UsdPhysics

        robot = self.robot
        art = PhysxSchema.PhysxArticulationAPI.Apply(root)
        art.CreateSolverPositionIterationCountAttr(robot.solver_position_iterations)
        art.CreateEnabledSelfCollisionsAttr(True)
        for prim in [top, *_descendants(top)]:
            if robot.disable_gravity and prim.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)
            gains = robot.drives.get(prim.GetName())
            if gains is None or not prim.IsA(UsdPhysics.Joint):
                continue
            angular = prim.IsA(UsdPhysics.RevoluteJoint)
            scale = math.pi / 180.0 if angular else 1.0
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular" if angular else "linear")
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(gains[0] * scale)
            drive.CreateDampingAttr(gains[1] * scale)
            drive.CreateMaxForceAttr(gains[2])

    def _robots_init(self) -> None:
        from isaacsim.core.prims import SingleArticulation

        init = self.scene.episode_init(0)
        joints = list(init.robot_joints or ())
        for i, path in enumerate(self.articulation_paths):
            art = SingleArticulation(prim_path=path, name=f"robot{i}")
            art.initialize()
            self.robots.append(art)
            q = np.asarray(art.get_joint_positions(), float)
            names = list(art.dof_names)
            n = len(self.robot.arm_joints)
            arm = joints[n * i : n * i + n]
            for k, jn in enumerate(self.robot.arm_joints):
                if jn in names and k < len(arm):
                    q[names.index(jn)] = arm[k]
            for jn in self.robot.gripper_joints:
                if jn in names:
                    q[names.index(jn)] = self.robot.finger_open
            art.set_joint_positions(q)
            self.set_robot_targets(i, q)

    def _cameras_author(self) -> None:
        from pxr import Gf, UsdGeom

        for name in self.camera_names:
            decl = self.scene.cameras.get(name)
            if decl is None:
                continue
            hw = self.hw(name)
            if decl.pos is not None:
                path = f"{WORLD}/ChamberCameras/{name}"
                cam = UsdGeom.Camera.Define(self.stage, path)
                h_ap, v_ap = camera_apertures(decl.fovy, hw)
                cam.CreateFocalLengthAttr(DEFAULT_FOCAL)
                cam.CreateHorizontalApertureAttr(h_ap)
                cam.CreateVerticalApertureAttr(v_ap)
                cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 20.0))
                self.camera_paths[name] = path
            elif decl.follow and decl.follow.startswith("robot"):
                idx = int(decl.follow[len("robot") :].split("_")[0] or 0)
                if idx >= len(self.robot_paths):
                    continue
                root = self.stage.GetPrimAtPath(self.robot_paths[idx])
                existing = [p for p in _descendants(root) if p.IsA(UsdGeom.Camera)]
                if existing:
                    self.camera_paths[name] = str(existing[0].GetPath())
                    continue
                link = _find(root, "camera") or _find(root, "link6")
                if link is None:
                    continue
                path = f"{link.GetPath()}/chamber_{name}"
                cam = UsdGeom.Camera.Define(self.stage, path)
                (t, q) = self.robot.wrist_camera_local
                xf = UsdGeom.Xformable(cam.GetPrim())
                xf.AddTranslateOp().Set(Gf.Vec3d(*t))
                xf.AddOrientOp().Set(Gf.Quatf(q[0], Gf.Vec3f(*q[1:])))
                cam.CreateFocalLengthAttr(self.robot.wrist_focal)
                cam.CreateHorizontalApertureAttr(self.robot.wrist_h_aperture)
                cam.CreateVerticalApertureAttr(self.robot.wrist_h_aperture * hw[0] / hw[1])
                cam.CreateClippingRangeAttr(Gf.Vec2f(0.0001, 10.0))
                self.camera_paths[name] = path

    def _cameras_init(self) -> None:
        from isaacsim.core.utils.viewports import set_camera_view
        from isaacsim.sensors.camera import Camera

        for name, path in self.camera_paths.items():
            h, w = self.hw(name)
            cam = Camera(prim_path=path, resolution=(w, h))
            cam.initialize()
            decl = self.scene.cameras.get(name)
            if decl is not None and decl.pos is not None:
                set_camera_view(
                    eye=np.asarray(decl.pos),
                    target=np.asarray(decl.lookat or (0.0, 0.0, 0.0)),
                    camera_prim_path=path,
                )
            self.cameras[name] = cam

    # ---------------------------------------------------------------- runtime

    def step(self, n: int = 1) -> None:
        for _ in range(int(n)):
            self.world.step(render=False)

    def render(self, camera: str, warmup: int = 0) -> np.ndarray | None:
        cam = self.cameras.get(camera)
        if cam is None:
            return None
        for _ in range(max(1, warmup + 1)):
            self.world.render()
        rgba = cam.get_rgba()
        if rgba is None or np.size(rgba) == 0:
            return None
        return np.asarray(rgba)[..., :3].astype(np.uint8)

    def object_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """World position and (w, x, y, z) orientation of a bound or spawned object."""
        m = _xform_cache().GetLocalToWorldTransform(self.stage.GetPrimAtPath(self.objects[name]))
        q = m.ExtractRotationQuat()
        return (
            np.asarray(m.ExtractTranslation(), float),
            np.asarray([q.GetReal(), *q.GetImaginary()], float),
        )

    def joint_q(self, name: str) -> float:
        """A declared joint's coordinate (metres along `drive` from its q = 0 point)."""
        j = self.joints[name]
        if j.get("body") is not None:
            pos = np.asarray(j["body"].get_world_pose()[0], float)
        else:
            m = _xform_cache().GetLocalToWorldTransform(self.stage.GetPrimAtPath(j["path"]))
            pos = np.asarray(m.ExtractTranslation(), float)
        return float(np.dot(pos - j["zero"], j["drive"]))

    def set_joint_q(self, name: str, q: float) -> None:
        """Teleport a declared joint's carriage to coordinate `q` (at rest)."""
        from isaacsim.core.prims import SingleRigidPrim

        j = self.joints[name]
        body = j.get("body")
        if body is None:
            body = SingleRigidPrim(prim_path=j["path"], name=f"chamber_joint_{name}")
            body.initialize()
            j["body"] = body
        pos, quat = body.get_world_pose()
        pos = np.asarray(pos, float) + j["drive"] * (float(q) - self.joint_q(name))
        body.set_world_pose(position=pos, orientation=np.asarray(quat, float))
        body.set_linear_velocity(np.zeros(3))

    def set_robot_targets(self, i: int, q: Sequence[float]) -> None:
        from isaacsim.core.utils.types import ArticulationAction

        self.robots[i].apply_action(ArticulationAction(joint_positions=np.asarray(q, float)))

    def robot_q(self, i: int) -> np.ndarray:
        return np.asarray(self.robots[i].get_joint_positions(), float)

    def link_pose(self, i: int, link: str) -> np.ndarray:
        prim = _find(self.stage.GetPrimAtPath(self.robot_paths[i]), link)
        m = _xform_cache().GetLocalToWorldTransform(prim)
        return np.asarray([list(m.GetRow(r)) for r in range(4)], float).T  # column-vector form

    def attachments(self) -> list[str]:
        """Every PhysX joint that ties a scene object to a robot (must stay empty)."""
        from pxr import UsdPhysics

        robots = tuple(self.robot_paths)
        out = []
        for prim in self.stage.Traverse():
            if not prim.IsA(UsdPhysics.Joint):
                continue
            j = UsdPhysics.Joint(prim)
            ends = [str(t) for r in (j.GetBody0Rel(), j.GetBody1Rel()) for t in r.GetTargets()]
            touches_robot = any(e.startswith(robots) for e in ends)
            touches_object = any(e.startswith(p) for e in ends for p in self.objects.values())
            if touches_robot and touches_object:
                out.append(str(prim.GetPath()))
        return out

    def close(self) -> None:
        world = getattr(self, "world", None)
        if world is not None:
            world.stop()


def _descendants(prim: Any) -> list[Any]:
    from pxr import Usd

    return [p for p in Usd.PrimRange(prim) if p != prim]


def _find(root: Any, name: str) -> Any | None:
    for p in [root, *_descendants(root)]:
        if p.GetName() == name:
            return p
    return None


def _fixed_to_world(stage: Any, body: Any) -> bool:
    """`body` is already fixed to the world by a joint."""
    from pxr import UsdPhysics

    target = str(body.GetPath())
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.FixedJoint):
            j = UsdPhysics.FixedJoint(prim)
            b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
            ends = [str(t) for t in (*b0, *b1)]
            if target in ends and len(ends) == 1:
                return True
    return False


def _xform_cache() -> Any:
    from pxr import UsdGeom

    return UsdGeom.XformCache()


__all__ = [
    "ARX_X5_DUAL",
    "ASSET_PREFIX",
    "USD_ROBOTS",
    "USD_SUFFIXES",
    "UsdRobot",
    "UsdSceneError",
    "UsdSceneLoader",
    "X5Kinematics",
    "X5_REST",
    "bind_name",
    "camera_apertures",
    "direction_quat",
    "ee_to_flange",
    "flange_to_ee",
    "light_specs",
    "register_usd_robot",
    "rendering_settings",
    "resolve_scene_file",
    "scene_file_ref",
    "scene_kind",
    "start_app",
    "usd_robot",
]
