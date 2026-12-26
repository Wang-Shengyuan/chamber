"""`isaacsim@5.1` scaffolder: a normalized 3D scene -> `world/scene.usda` + `world/world.py`.

The same `chamber.generate.scene3d` scene the MuJoCo scaffolder compiles is baked into one
self-contained OpenUSD layer (`build_usda`, text `.usda`, no `pxr` needed to write it):

* `/World/Objects/<name>`: an `Xform` with `PhysicsRigidBodyAPI` + `PhysicsMassAPI`
  (`static` objects have no rigid body, so PhysX treats them as static colliders), a
  visual `Mesh` (UsdPreviewSurface material) and `collision/hull_NNN` meshes with
  `PhysicsCollisionAPI` + `PhysicsMeshCollisionAPI` (`physics:approximation =
  "convexHull"`), invisible, bound to a `PhysicsMaterialAPI` friction material. Box
  objects (the table) are `Cube` colliders.
* `/World/Robot`: the Cartesian gantry gripper as a PhysX articulation
  (`PhysicsArticulationRootAPI`, fixed root joint, prismatic `joint_x/y/z` and
  `finger_l/r` with `PhysicsDriveAPI:linear` position drives, gravity disabled on links).
* `/World/Cameras/*` and `/World/Robot/ee/<wrist>`: `Camera` prims (vertical FOV matched),
  a key + fill `DistantLight` and a `DomeLight`, and a floor collider.

`world/world.py` (`ISAAC_WORLD_PY`): `IsaacSceneWorld`, the same
`MujocoWorldAdapter` episode contract (step / step_chunk / hold, keyframes, signed record)
on Isaac Sim 5.1: starts a headless `SimulationApp` (Kit args from
`chamber.engines.isaacsim.kit`), opens `scene.usda`, re-applies `scene.yaml`'s per-object
pose / yaw / mass / friction, steps PhysX, renders every camera through Replicator RGB
annotators (RTX), and grades the same 3D goal predicate as the MuJoCo world.
"""

import math
from pathlib import Path
from typing import Any

from chamber.generate import scene3d

SCENE_USDA = "world/scene.usda"
FINGER_FRICTION = 1.5


def _v(values: Any, digits: int = 6) -> str:
    return "(" + ", ".join(f"{round(float(v), digits):g}" for v in values) + ")"


def _array(rows: Any, digits: int = 7) -> str:
    return "[" + ", ".join(_v(r, digits) for r in rows) + "]"


def camera_matrix(position: list[float], look_at: list[float]) -> list[list[float]]:
    """USD row-major camera transform (camera looks along local -Z, +Y up)."""
    fwd = scene3d.unit(scene3d.sub(look_at, position))
    up_hint = [0.0, 1.0, 0.0] if abs(fwd[2]) > 0.95 else [0.0, 0.0, 1.0]
    right = scene3d.unit(scene3d.cross(fwd, up_hint))
    up = scene3d.cross(right, fwd)
    back = [-v for v in fwd]
    return [right + [0.0], up + [0.0], back + [0.0], list(position) + [1.0]]


def _camera(cam: dict[str, Any], indent: str) -> list[str]:
    w, h = int(cam["width"]), int(cam["height"])
    hap = 20.955
    vap = hap * h / w
    focal = (vap / 2) / math.tan(math.radians(float(cam["fov_deg"])) / 2)
    m = camera_matrix(cam["position"], cam["look_at"])
    rows = ", ".join(_v(r) for r in m)
    return [
        f'{indent}def Camera "{cam["name"]}"',
        f"{indent}{{",
        f"{indent}    float focalLength = {focal:.6g}",
        f"{indent}    float horizontalAperture = {hap:g}",
        f"{indent}    float verticalAperture = {vap:.6g}",
        f"{indent}    float2 clippingRange = (0.01, 100)",
        f"{indent}    matrix4d xformOp:transform = ( {rows} )",
        f'{indent}    uniform token[] xformOpOrder = ["xformOp:transform"]',
        f"{indent}}}",
    ]


def _material(name: str, rgba: list[float], roughness: float = 0.45) -> list[str]:
    return [
        f'        def Material "{name}"',
        "        {",
        f"            token outputs:surface.connect = </World/Looks/{name}/Shader.outputs:surface>",
        '            def Shader "Shader"',
        "            {",
        '                uniform token info:id = "UsdPreviewSurface"',
        f"                color3f inputs:diffuseColor = {_v(rgba[:3], 4)}",
        f"                float inputs:roughness = {roughness:g}",
        "                float inputs:metallic = 0",
        "                token outputs:surface",
        "            }",
        "        }",
    ]


def _physics_material(name: str, friction: float) -> list[str]:
    return [
        f'        def Material "{name}" (prepend apiSchemas = ["PhysicsMaterialAPI"])',
        "        {",
        f"            float physics:staticFriction = {friction:g}",
        f"            float physics:dynamicFriction = {friction:g}",
        "            float physics:restitution = 0",
        "        }",
    ]


def _mesh_prim(
    name: str,
    mesh: Any,
    indent: str,
    *,
    schemas: list[str],
    extra: list[str],
) -> list[str]:
    counts = ", ".join(["3"] * len(mesh.faces))
    idx = ", ".join(str(int(i)) for i in mesh.faces.reshape(-1))
    api = ", ".join(f'"{s}"' for s in schemas)
    return [
        f'{indent}def Mesh "{name}" (prepend apiSchemas = [{api}])',
        f"{indent}{{",
        f"{indent}    point3f[] points = {_array(mesh.vertices)}",
        f"{indent}    int[] faceVertexCounts = [{counts}]",
        f"{indent}    int[] faceVertexIndices = [{idx}]",
        f'{indent}    uniform token subdivisionScheme = "none"',
        f"{indent}    uniform bool doubleSided = 0",
        *[f"{indent}    {line}" for line in extra],
        f"{indent}}}",
    ]


def _xform_ops(pos: list[float], quat_xyzw: list[float]) -> list[str]:
    x, y, z, w = quat_xyzw
    return [
        f"double3 xformOp:translate = {_v(pos)}",
        f"quatf xformOp:orient = {_v([w, x, y, z])}",
        'uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
    ]


def _object(obj: dict[str, Any], world_dir: Path, index: int) -> list[str]:
    from chamber.generate.mesh_collision import load_mesh

    name = obj["name"]
    pos, quat = scene3d.object_pos_quat(obj)
    static = bool(obj.get("static"))
    phys = f"</World/Looks/{name}_physics>"
    look = f"</World/Looks/{name}_look>"
    body_schemas = (
        "" if static else ' (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"])'
    )
    out = [f'        def Xform "{name}"{body_schemas}', "        {"]
    out += [f"            {line}" for line in _xform_ops(pos, quat)]
    if not static:
        out.append(f"            float physics:mass = {float(obj.get('mass_kg') or 0.2):g}")
    mesh = obj.get("mesh")
    if mesh:
        mdir = world_dir / mesh["dir"]
        out += _mesh_prim(
            "visual",
            load_mesh(mdir / mesh["visual"]),
            "            ",
            schemas=["MaterialBindingAPI"],
            extra=[f"rel material:binding = {look}"],
        )
        out += ['            def Xform "collision"', "            {"]
        for i, hull in enumerate(mesh["hulls"]):
            out += _mesh_prim(
                f"hull_{i:03d}",
                load_mesh(mdir / hull["file"]),
                "                ",
                schemas=["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "MaterialBindingAPI"],
                extra=[
                    'uniform token physics:approximation = "convexHull"',
                    'token visibility = "invisible"',
                    'uniform token purpose = "guide"',
                    f"rel material:binding:physics = {phys}",
                ],
            )
        out.append("            }")
    else:
        size = obj["bounds_xyz"]
        out += [
            '            def Cube "box" (prepend apiSchemas = ["PhysicsCollisionAPI", '
            '"MaterialBindingAPI"])',
            "            {",
            "                double size = 1",
            f"                float3 xformOp:scale = {_v(size)}",
            '                uniform token[] xformOpOrder = ["xformOp:scale"]',
            f"                rel material:binding = {look}",
            f"                rel material:binding:physics = {phys}",
            "            }",
        ]
    out.append("        }")
    return out


def _link(
    name: str,
    pos: list[float],
    mass: float,
    geoms: list[str],
) -> list[str]:
    return [
        f'        def Xform "{name}" (prepend apiSchemas = ["PhysicsRigidBodyAPI", '
        '"PhysicsMassAPI", "PhysxRigidBodyAPI"])',
        "        {",
        f"            double3 xformOp:translate = {_v(pos)}",
        "            quatf xformOp:orient = (1, 0, 0, 0)",
        '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
        f"            float physics:mass = {mass:g}",
        "            bool physxRigidBody:disableGravity = 1",
        *geoms,
        "        }",
    ]


def _box(
    name: str,
    center: list[float],
    half: list[float],
    look: str,
    *,
    collide: bool,
    phys: str | None = None,
) -> list[str]:
    schemas = ['"MaterialBindingAPI"'] + (['"PhysicsCollisionAPI"'] if collide else [])
    lines = [
        f'            def Cube "{name}" (prepend apiSchemas = [{", ".join(schemas)}])',
        "            {",
        "                double size = 1",
        f"                double3 xformOp:translate = {_v(center)}",
        f"                float3 xformOp:scale = {_v([2 * h for h in half])}",
        '                uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
        f"                rel material:binding = {look}",
    ]
    if phys:
        lines.append(f"                rel material:binding:physics = {phys}")
    return lines + ["            }"]


def _joint(
    name: str,
    body0: str,
    body1: str,
    axis: str,
    limits: list[float],
    kp: float,
    kv: float,
    force: float,
) -> list[str]:
    return [
        f'        def PhysicsPrismaticJoint "{name}" '
        '(prepend apiSchemas = ["PhysicsDriveAPI:linear"])',
        "        {",
        f"            rel physics:body0 = </World/Robot/{body0}>",
        f"            rel physics:body1 = </World/Robot/{body1}>",
        f'            uniform token physics:axis = "{axis}"',
        "            point3f physics:localPos0 = (0, 0, 0)",
        "            point3f physics:localPos1 = (0, 0, 0)",
        "            quatf physics:localRot0 = (1, 0, 0, 0)",
        "            quatf physics:localRot1 = (1, 0, 0, 0)",
        f"            float physics:lowerLimit = {limits[0]:g}",
        f"            float physics:upperLimit = {limits[1]:g}",
        '            uniform token drive:linear:physics:type = "force"',
        f"            float drive:linear:physics:stiffness = {kp:g}",
        f"            float drive:linear:physics:damping = {kv:g}",
        f"            float drive:linear:physics:maxForce = {force:g}",
        "            float drive:linear:physics:targetPosition = 0",
        "        }",
    ]


def _robot(scene: dict[str, Any]) -> list[str]:
    r = scene["robot"]
    ws = scene["workspace"]
    home = r["home"]
    fw, ft, fl, fmax = (
        r["finger_half_width"],
        r["finger_half_thickness"],
        r["finger_length"],
        r["finger_max"],
    )
    dark, steel, blue = (
        "</World/Looks/robot_dark>",
        "</World/Looks/robot_steel>",
        "</World/Looks/robot_finger>",
    )
    fphys = "</World/Looks/finger_physics>"
    rng = {
        "x": [ws["x"][0] - home[0], ws["x"][1] - home[0]],
        "y": [ws["y"][0] - home[1], ws["y"][1] - home[1]],
        "z": [ws["z"][0] - home[2], ws["z"][1] - home[2]],
    }
    ee_geoms = _box("palm", [0, 0, fl + 0.008], [0.022, fmax + 0.02, 0.008], dark, collide=True)
    ee_geoms += [
        '            def Cylinder "column" (prepend apiSchemas = ["MaterialBindingAPI"])',
        "            {",
        "                double radius = 0.014",
        "                double height = 0.584",
        '                uniform token axis = "Z"',
        f"                double3 xformOp:translate = (0, 0, {fl + 0.016 + 0.292:g})",
        '                uniform token[] xformOpOrder = ["xformOp:translate"]',
        f"                rel material:binding = {steel}",
        "            }",
    ]
    for cam in scene.get("cameras") or []:
        if cam.get("mount") == "ee":
            ee_geoms += _camera(cam, "            ")
    out = [
        '    def Xform "Robot" (prepend apiSchemas = ["PhysicsArticulationRootAPI", '
        '"PhysxArticulationAPI"])',
        "    {",
        "        bool physxArticulation:enabledSelfCollisions = 0",
        "        int physxArticulation:solverPositionIterationCount = 32",
        "        int physxArticulation:solverVelocityIterationCount = 4",
        '        def PhysicsFixedJoint "root_joint"',
        "        {",
        "            rel physics:body1 = </World/Robot/base>",
        f"            point3f physics:localPos0 = {_v(home)}",
        "            point3f physics:localPos1 = (0, 0, 0)",
        "        }",
    ]
    out += _link("base", home, 2.0, [])
    out += _link("carriage_x", home, 0.5, [])
    out += _link("carriage_y", home, 0.5, [])
    out += _link("ee", home, 1.2, ee_geoms)
    for side, sign in (("l", 1), ("r", -1)):
        geom = _box("pad", [0, sign * ft, fl / 2], [fw, ft, fl / 2], blue, collide=True, phys=fphys)
        out += _link(f"finger_{side}", home, 0.05, geom)
    kp, kv, f = r["servo_kp"], r["servo_kv"], r["servo_force"]
    out += _joint("joint_x", "base", "carriage_x", "X", rng["x"], kp, kv, f)
    out += _joint("joint_y", "carriage_x", "carriage_y", "Y", rng["y"], kp, kv, f)
    out += _joint("joint_z", "carriage_y", "ee", "Z", rng["z"], kp, kv, f)
    gkp, gkv, gf = r["finger_kp"], r["finger_kv"], r["finger_force"]
    out += _joint("joint_finger_l", "ee", "finger_l", "Y", [0.0, fmax], gkp, gkv, gf)
    out += _joint("joint_finger_r", "ee", "finger_r", "Y", [-fmax, 0.0], gkp, gkv, gf)
    out.append("    }")
    return out


def _light(name: str, kind: str, intensity: float, direction: list[float] | None) -> list[str]:
    lines = [
        f'        def {kind} "{name}"',
        "        {",
        f"            float inputs:intensity = {intensity:g}",
    ]
    if direction is not None:
        # A DistantLight shines along its local -Z: orient -Z onto `direction`.
        m = camera_matrix([0.0, 0.0, 0.0], direction)
        rows = ", ".join(_v(r) for r in m)
        lines += [
            "            float inputs:angle = 1",
            f"            matrix4d xformOp:transform = ( {rows} )",
            '            uniform token[] xformOpOrder = ["xformOp:transform"]',
        ]
    return lines + ["        }"]


def build_usda(scene: dict[str, Any], world_dir: Path) -> str:
    """The `scene.usda` layer of a normalized 3D scene (meshes read from `world_dir`)."""
    world_dir = Path(world_dir)
    out = [
        "#usda 1.0",
        "(",
        f'    doc = "Generated by chamber.generate.isaac_scaffold ({scene["generator"]})"',
        '    defaultPrim = "World"',
        "    metersPerUnit = 1",
        "    kilogramsPerUnit = 1",
        '    upAxis = "Z"',
        ")",
        "",
        'def Xform "World"',
        "{",
        '    def Scope "Looks"',
        "    {",
    ]
    out += _material("floor", [0.3, 0.32, 0.36], 0.8)
    out += _material("robot_dark", [0.22, 0.23, 0.26])
    out += _material("robot_steel", [0.55, 0.56, 0.6], 0.3)
    out += _material("robot_finger", [0.15, 0.45, 0.85])
    out += _physics_material("finger_physics", FINGER_FRICTION)
    out += _physics_material("floor_physics", 1.0)
    for i, obj in enumerate(scene["objects"]):
        rgba = obj.get("rgba") or scene3d.PALETTE[i % len(scene3d.PALETTE)]
        out += _material(f"{obj['name']}_look", rgba)
        out += _physics_material(f"{obj['name']}_physics", float(obj.get("friction", 0.8)))
    out += ["    }", "", '    def Xform "Lights"', "    {"]
    out += _light("key", "DistantLight", 1100, [-0.3, 0.4, -1.0])
    out += _light("fill", "DistantLight", 300, [0.4, -0.3, -1.0])
    out += _light("dome", "DomeLight", 180, None)
    out += [
        "    }",
        "",
        '    def Cube "floor" (prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"])',
        "    {",
        "        double size = 1",
        "        double3 xformOp:translate = (0, 0, -0.05)",
        "        float3 xformOp:scale = (6, 6, 0.1)",
        '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]',
        "        rel material:binding = </World/Looks/floor>",
        "        rel material:binding:physics = </World/Looks/floor_physics>",
        "    }",
        "",
        '    def Xform "Objects"',
        "    {",
    ]
    for i, obj in enumerate(scene["objects"]):
        out += _object(obj, world_dir, i)
    out += ["    }", "", '    def Xform "Cameras"', "    {"]
    for cam in scene.get("cameras") or []:
        if cam.get("mount", "world") == "world":
            out += _camera(cam, "        ")
    out += ["    }", ""]
    out += _robot(scene)
    out += ["}", ""]
    return "\n".join(out)


def camera_prim_paths(scene: dict[str, Any]) -> dict[str, str]:
    return {
        c["name"]: (
            f"/World/Robot/ee/{c['name']}"
            if c.get("mount") == "ee"
            else f"/World/Cameras/{c['name']}"
        )
        for c in scene.get("cameras") or []
    }


ISAAC_WORLD_PY = '''"""`IsaacSceneWorld`: a real 3D Isaac Sim 5.1 world from a scene bundle.

Generated by `chamber generate from-assets` (chamber.generate.real2sim/0.1, engine
`isaacsim@5.1`) from the same scene as the MuJoCo world. `world/scene.usda` holds the
OpenUSD stage (rigid bodies with convex-hull colliders, the gantry articulation, cameras,
lights); `world/scene.yaml` is re-applied at load (pose / yaw / mass / friction), so
`chamber generate mutate` variants need no re-bake.

The action is [dx, dy, dz, dgrip] (chamber.joint_pos.delta/1): gantry joint-target deltas
and a finger-opening delta in m, each in [-max_step, max_step]; one control step is
`control_dt` of PhysX time (`physics.timestep` substeps), rendered once at its end with
RTX through Replicator RGB annotators (one render product per camera).

Python 3.11 (Isaac Sim's interpreter); imports Isaac only inside `_setup`.
"""

import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np

from chamber.engines.mujoco.base import MujocoWorldAdapter, WorldConfig

CAMERA_PRIMS = __CAMERA_PRIMS__
DOF_NAMES = ("joint_x", "joint_y", "joint_z", "joint_finger_l", "joint_finger_r")
SETTLE_DRIFT_TOL_M = 0.01
SETTLE_SPEED_TOL = 0.05


def _yawed_wxyz(quat_xyzw, yaw_deg):
    x, y, z, w = quat_xyzw
    h = math.radians(float(yaw_deg)) / 2
    cw, sz = math.cos(h), math.sin(h)
    return [cw * w - sz * z, cw * x - sz * y, cw * y + sz * x, cw * z + sz * w]


def _rotate_wxyz(q, v):
    w, x, y, z = q
    cx, cy, cz = y * v[2] - z * v[1], z * v[0] - x * v[2], x * v[1] - y * v[0]
    ccx, ccy, ccz = y * cz - z * cy, z * cx - x * cz, x * cy - y * cx
    return np.array(
        [v[0] + 2 * (w * cx + ccx), v[1] + 2 * (w * cy + ccy), v[2] + 2 * (w * cz + ccz)]
    )


class IsaacSceneWorld(MujocoWorldAdapter):
    """A bundle-compiled Isaac Sim pick-and-place world (`WorldAdapter`)."""

    action_dim = 4
    action_names = ("dx", "dy", "dz", "dgrip")
    _app = None  # one SimulationApp per process

    @classmethod
    def from_config(cls, config: WorldConfig, **kwargs: Any) -> "IsaacSceneWorld":
        return cls(config, **kwargs)

    @property
    def world_id(self) -> str:
        return str(self.scene.get("world_id", "real3d/scene"))

    @property
    def task_text(self) -> str:
        return str(self.scene.get("task_text", "Complete the task, then finish."))

    @property
    def control_dt(self) -> float:
        return float(self.scene["physics"]["control_dt"])

    # ------------------------------------------------------------------ setup

    def _start_app(self) -> Any:
        if IsaacSceneWorld._app is None:
            from chamber.engines.isaacsim.kit import configure_kit_env, kit_args

            configure_kit_env()
            from isaacsim import SimulationApp

            h, w = self.config.image_hw
            extra = kit_args(os.environ.get("CHAMBER_KIT_EXTRA_ARGS", "").split())
            IsaacSceneWorld._app = SimulationApp(
                {"headless": True, "width": w, "height": h, "extra_args": extra}
            )
        return IsaacSceneWorld._app

    def _setup(self) -> None:
        self.scene = self.config.scene()
        world_dir = Path(self.config.scene_config).parent
        robot = self.scene["robot"]
        self.max_step = float(robot["max_step"])
        self.action_low, self.action_high = -self.max_step, self.max_step
        self.finger_max = float(robot["finger_max"])
        self.finger_open = float(robot["finger_open"])
        self.home = np.asarray(robot["home"], dtype=float)
        ws = self.scene["workspace"]
        self.ranges = [
            (ws[a][0] - self.home[i], ws[a][1] - self.home[i]) for i, a in enumerate("xyz")
        ]
        self.app = self._start_app()
        import omni.replicator.core as rep
        import omni.usd
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
        from pxr import Gf, UsdPhysics

        self.rep = rep
        ctx = omni.usd.get_context()
        ctx.open_stage(str(world_dir / "scene.usda"))
        for _ in range(5):
            self.app.update()
        stage = ctx.get_stage()
        if stage is None or not stage.GetPrimAtPath("/World/Robot"):
            raise RuntimeError(f"Isaac Sim could not open {world_dir / 'scene.usda'}")
        self.stage = stage
        for obj in self.scene["objects"]:
            prim = stage.GetPrimAtPath("/World/Objects/" + obj["name"])
            pos, quat = self._pose(obj)
            prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*pos))
            prim.GetAttribute("xformOp:orient").Set(Gf.Quatf(*[float(v) for v in quat]))
            if not obj.get("static") and obj.get("mass_kg"):
                UsdPhysics.MassAPI(prim).GetMassAttr().Set(float(obj["mass_kg"]))
            mat = stage.GetPrimAtPath("/World/Looks/" + obj["name"] + "_physics")
            if mat and obj.get("friction") is not None:
                api = UsdPhysics.MaterialAPI(mat)
                api.GetStaticFrictionAttr().Set(float(obj["friction"]))
                api.GetDynamicFrictionAttr().Set(float(obj["friction"]))
        dt = float(self.scene["physics"]["timestep"])
        self.n_sub = max(1, round(self.control_dt / dt))
        self.world = World(stage_units_in_meters=1.0, physics_dt=dt, rendering_dt=self.control_dt)
        self.robot = self.world.scene.add(
            SingleArticulation(prim_path="/World/Robot", name="gantry")
        )
        self.bodies = {}
        for obj in self.scene["objects"]:
            if not obj.get("static"):
                self.bodies[obj["name"]] = self.world.scene.add(
                    SingleRigidPrim(prim_path="/World/Objects/" + obj["name"], name=obj["name"])
                )
        h, w = self.config.image_hw
        self.annotators = {}
        for name in self.config.cameras:
            rp = rep.create.render_product(CAMERA_PRIMS[name], (w, h))
            annot = rep.AnnotatorRegistry.get_annotator("rgb")
            annot.attach([rp])
            self.annotators[name] = annot
        self.world.reset()
        names = list(self.robot.dof_names)
        self.dof_index = [names.index(n) for n in DOF_NAMES]
        self.ee_prim = stage.GetPrimAtPath("/World/Robot/ee")
        goal = self.scene.get("goal") or {}
        self.goal_name = goal.get("object")
        self.goal_spec = next(
            (o for o in self.scene["objects"] if o["name"] == self.goal_name), None
        )
        self.target = [float(v) for v in goal.get("target_pos") or []] or None
        self.goal_tol = float(goal.get("tolerance_m", 0.03))
        self.rest_z = goal.get("rest_center_z")
        self.cached: dict[str, Any] = {}
        self._warm = False

    @staticmethod
    def _pose(spec):
        pose = [float(v) for v in spec["pose"]]
        quat = pose[3:7] if len(pose) == 7 else [0.0, 0.0, 0.0, 1.0]
        return pose[:3], _yawed_wxyz(quat, spec.get("yaw_deg", 0.0))

    # ------------------------------------------------------------------ episode hooks

    def _joint_vector(self, t):
        q = np.zeros(len(self.robot.dof_names))
        vals = [t[0], t[1], t[2], t[3], -t[3]]
        for i, v in zip(self.dof_index, vals):
            q[i] = v
        return q

    def _set_targets(self, t) -> None:
        from isaacsim.core.utils.types import ArticulationAction

        self.robot.apply_action(ArticulationAction(joint_positions=self._joint_vector(t)))

    def _place_objects(self, seed: int) -> None:
        rng = random.Random(seed)
        jitter = float(self.scene.get("seed_jitter_m", 0.0))
        for obj in self.scene["objects"]:
            if obj.get("static"):
                continue
            pos, quat = self._pose(obj)
            if jitter and obj["name"] == self.goal_name and seed:
                pos = [pos[0] + rng.uniform(-jitter, jitter), pos[1] + rng.uniform(-jitter, jitter),
                       pos[2]]
            body = self.bodies[obj["name"]]
            body.set_world_pose(np.asarray(pos), np.asarray(quat))
            body.set_linear_velocity(np.zeros(3))
            body.set_angular_velocity(np.zeros(3))

    def _load(self, seed: int) -> None:
        self.world.reset()
        self._place_objects(seed)
        self.target_q = np.array([0.0, 0.0, 0.0, self.finger_open])
        q = self._joint_vector(self.target_q)
        self.robot.set_joint_positions(q)
        self.robot.set_joint_velocities(np.zeros_like(q))
        self._set_targets(self.target_q)
        self.world.step(render=True)
        g = self.goal_spec
        self.start_z = float(self._obj_pose(g["name"])[0][2]) if g else 0.0
        self.max_lift = 0.0
        self.start_distance = self.distance
        self._render(warm=not self._warm)
        self._warm = True

    def _advance(self, steps: int) -> None:
        for _ in range(max(0, steps - 1)):
            self.world.step(render=False)
        self.world.step(render=True)

    def _control(self, action) -> None:
        t = self.target_q + np.asarray(action, dtype=float)
        for i in range(3):
            lo, hi = self.ranges[i]
            t[i] = min(max(t[i], lo), hi)
        t[3] = min(max(t[3], 0.0), self.finger_max)
        self.target_q = t
        self._set_targets(t)
        self._advance(self.n_sub)
        g = self.goal_spec
        if g is not None:
            z = float(self._obj_pose(g["name"])[0][2])
            self.max_lift = max(self.max_lift, z - self.start_z)
        self._render()

    def _render(self, warm: bool = False) -> None:
        # A fresh render product needs Replicator steps before its first frame; afterwards
        # every `world.step(render=True)` refreshes the annotators.
        if warm:
            for _ in range(3):
                self.rep.orchestrator.step(rt_subframes=4, pause_timeline=False)
        frames = {}
        for name, annot in self.annotators.items():
            rgb = np.asarray(annot.get_data())
            h, w = self.config.image_hw
            if rgb.ndim != 3 or rgb.size == 0:
                rgb = np.zeros((h, w, 3), dtype=np.uint8)
            frames[name] = np.ascontiguousarray(rgb[..., :3]).astype(np.uint8)
        self.cached = frames

    def _frames(self) -> dict[str, Any]:
        return self.cached

    # ------------------------------------------------------------------ state

    def _obj_pose(self, name):
        pos, quat = self.bodies[name].get_world_pose()
        return np.asarray(pos, dtype=float), np.asarray(quat, dtype=float)

    def _ee_pos(self):
        q = np.asarray(self.robot.get_joint_positions(), dtype=float)
        return self.home + np.array([q[i] for i in self.dof_index[:3]])

    def _opening(self) -> float:
        q = np.asarray(self.robot.get_joint_positions(), dtype=float)
        return float(q[self.dof_index[3]] - q[self.dof_index[4]])

    def grasp_point(self, name):
        spec = next(o for o in self.scene["objects"] if o["name"] == name)
        pos, quat = self._obj_pose(name)
        return pos + _rotate_wxyz(quat, spec.get("grasp_local") or [0.0, 0.0, 0.0])

    def _proprio(self) -> dict[str, Any]:
        out = {
            "ee_pos": [round(float(v), 6) for v in self._ee_pos()],
            "gripper_opening": [round(self._opening(), 6)],
        }
        for name in self.bodies:
            pos, quat = self._obj_pose(name)
            out[name + "_pos"] = [round(float(v), 6) for v in pos]
            out[name + "_quat_wxyz"] = [round(float(v), 6) for v in quat]
        return out

    def state(self) -> dict[str, Any]:
        return {
            "ee_pos": [float(v) for v in self._ee_pos()],
            "objects": {n: [float(v) for v in self._obj_pose(n)[0]] for n in self.bodies},
        }

    @property
    def distance(self):
        if self.goal_spec is None or self.target is None:
            return None
        p = self.grasp_point(self.goal_name)
        return float(math.dist(p[: len(self.target)], self.target))

    def _upright_cos(self) -> float:
        _, quat = self._obj_pose(self.goal_name)
        return float(_rotate_wxyz(quat, [0.0, 0.0, 1.0])[2])

    def _released(self) -> bool:
        """Fingers apart from the goal object (opening wider than it, or TCP away)."""
        g = self.goal_spec
        width = min(g["bounds_xyz"][0], g["bounds_xyz"][1])
        near = float(np.linalg.norm(self._ee_pos() - self.grasp_point(self.goal_name))) < 0.05
        return (not near) or self._opening() > width + 0.006

    def is_success(self) -> bool:
        d = self.distance
        if d is None or d > self.goal_tol:
            return False
        if self._upright_cos() < math.cos(math.radians(20)):
            return False
        z = float(self._obj_pose(self.goal_name)[0][2])
        if self.rest_z is not None and abs(z - float(self.rest_z)) > 0.015:
            return False
        return self._released()

    def _metrics(self) -> dict[str, Any]:
        d = self.distance
        out = {
            "success": 1.0 if self.is_success() else 0.0,
            "final_distance": None if d is None else round(d, 6),
            "start_distance": None
            if self.start_distance is None
            else round(self.start_distance, 6),
            "goal_object": self.goal_name,
            "target_pos": self.target,
            "tolerance_m": self.goal_tol,
            "max_lift_m": round(self.max_lift, 6),
            "objects": {n: [round(float(v), 6) for v in self._obj_pose(n)[0]] for n in self.bodies},
            "engine": "isaacsim 5.1 (PhysX + RTX)",
        }
        if self.goal_spec is not None:
            out["goal_upright_cos"] = round(self._upright_cos(), 6)
            out["goal_center_z"] = round(float(self._obj_pose(self.goal_name)[0][2]), 6)
            out["goal_rest_center_z"] = self.rest_z
            out["goal_released"] = self._released()
        return out

    def physics_report(self, settle_s: float = 1.0) -> dict[str, Any]:
        """Settle drift / speed of free objects over `settle_s` at rest from seed 0.

        PhysX resolves an initial interpenetration by pushing the bodies apart, so a sunk
        or floating spawn shows up as drift. The episode is reset afterwards.
        """
        self._load(0)
        start = {n: self._obj_pose(n)[0] for n in self.bodies}
        for _ in range(max(1, round(settle_s / float(self.scene["physics"]["timestep"])))):
            self.world.step(render=False)
        drift = {n: float(np.linalg.norm(self._obj_pose(n)[0] - start[n])) for n in self.bodies}
        speed = {
            n: float(np.linalg.norm(np.asarray(b.get_linear_velocity())))
            for n, b in self.bodies.items()
        }
        problems = []
        moved = {k: v for k, v in drift.items() if v > SETTLE_DRIFT_TOL_M}
        if moved:
            problems.append("unstable spawn: " + ", ".join(
                k + " moved " + format(v * 1000, ".1f") + " mm" for k, v in sorted(moved.items())))
        fast = {k: v for k, v in speed.items() if v > SETTLE_SPEED_TOL}
        if fast:
            problems.append("objects still moving after settle: " + str(fast))
        report = {
            "engine": "isaacsim 5.1 (PhysX)",
            "settle_s": settle_s,
            "settle_drift_m": {k: round(v, 6) for k, v in drift.items()},
            "settle_speed_mps": {k: round(v, 6) for k, v in speed.items()},
            "ok": not problems,
            "problems": problems,
        }
        self.reset(self.seed)
        return report

    def close(self) -> None:
        world = getattr(self, "world", None)
        if world is not None:
            try:
                world.stop()
            except Exception:  # noqa: BLE001 - teardown is best effort; the process exits hard
                pass
'''


def isaac_world_py(scene: dict[str, Any]) -> str:
    import json

    return ISAAC_WORLD_PY.replace("__CAMERA_PRIMS__", json.dumps(camera_prim_paths(scene)))


__all__ = ["ISAAC_WORLD_PY", "SCENE_USDA", "build_usda", "camera_matrix", "isaac_world_py"]
