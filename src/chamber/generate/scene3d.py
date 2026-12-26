"""The engine-neutral normalized 3D scene shared by the MuJoCo and Isaac Sim scaffolders.

`build_scene3d` turns a `SceneBundleManifest` whose objects carry real meshes into the
`world/scene.yaml` mapping both `mujoco@3.2` and `isaacsim@5.1` worlds read:

* every mesh-backed object goes through `chamber.generate.mesh_collision.process_mesh_asset`
  (recentred visual mesh + convex hulls under `world/meshes/<object>/`); its
  `bounds_xyz` is the mesh's bounding box and `grasp_local` its `grasp_point` in the
  recentred frame;
* `rest_on: <static object>` grounds an object: its z is set so the bottom of its box sits
  on the support's top face (no interpenetration, no drop);
* `pose` is always 7 numbers [x, y, z, qx, qy, qz, qw] plus `yaw_deg` about world z;
* `workspace` (x, y, z) is the goal support's top face, inset, up to 45 cm above it;
* `robot` is the Cartesian gantry gripper (home pose, servo gains, finger geometry);
* `goal.rest_center_z` is where the goal object's box centre sits when it rests upright on
  the static object under `target_pos` (e.g. the coaster).

`solve_sh` writes the scripted oracle (a `WorldClient` pick-and-place) shared by both
engines, since they expose the same action space.
"""

import json
import math
from pathlib import Path
from typing import Any

PALETTE = [
    [0.9, 0.9, 0.88, 1.0],
    [0.2, 0.6, 0.3, 1.0],
    [0.85, 0.35, 0.2, 1.0],
    [0.25, 0.45, 0.85, 1.0],
    [0.8, 0.7, 0.2, 1.0],
]
MESH_ASSET_FORMATS = ("obj", "stl", "glb", "usda")
GANTRY = "cartesian_gantry"
DEFAULT_ROBOT: dict[str, Any] = {
    "type": GANTRY,
    "max_step": 0.02,
    "finger_open": 0.05,
    "finger_max": 0.06,
    "finger_half_width": 0.012,
    "finger_half_thickness": 0.006,
    "finger_length": 0.07,
    "servo_kp": 3000.0,
    "servo_kv": 150.0,
    "servo_force": 200.0,
    "finger_kp": 400.0,
    "finger_kv": 8.0,
    "finger_force": 15.0,
}


def sub(a: list[float], b: list[float]) -> list[float]:
    return [a[i] - b[i] for i in range(3)]


def cross(a: list[float], b: list[float]) -> list[float]:
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def unit(a: list[float]) -> list[float]:
    n = math.sqrt(sum(v * v for v in a)) or 1.0
    return [v / n for v in a]


def quat_mul(a: list[float], b: list[float]) -> list[float]:
    """Hamilton product of xyzw quaternions."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]


def yaw_quat(yaw_deg: float) -> list[float]:
    h = math.radians(float(yaw_deg)) / 2
    return [0.0, 0.0, math.sin(h), math.cos(h)]


def object_pos_quat(obj: dict[str, Any]) -> tuple[list[float], list[float]]:
    """World position and xyzw orientation (pose quaternion, then `yaw_deg` about z)."""
    pose = [float(v) for v in obj["pose"]]
    quat = pose[3:7] if len(pose) == 7 else [0.0, 0.0, 0.0, 1.0]
    return pose[:3], quat_mul(yaw_quat(obj.get("yaw_deg", 0.0)), quat)


def rotate(q: list[float], v: list[float]) -> list[float]:
    x, y, z, w = q
    cx, cy, cz = cross([x, y, z], v)
    ccx, ccy, ccz = cross([x, y, z], [cx, cy, cz])
    return [v[0] + 2 * (w * cx + ccx), v[1] + 2 * (w * cy + ccy), v[2] + 2 * (w * cz + ccz)]


def aabb(obj: dict[str, Any]) -> tuple[list[float], list[float]]:
    pos, quat = object_pos_quat(obj)
    half = [b / 2 for b in obj["bounds_xyz"]]
    corners = [
        rotate(quat, [sx * half[0], sy * half[1], sz * half[2]])
        for sx in (-1, 1)
        for sy in (-1, 1)
        for sz in (-1, 1)
    ]
    ext = [max(abs(c[i]) for c in corners) for i in range(3)]
    return [pos[i] - ext[i] for i in range(3)], [pos[i] + ext[i] for i in range(3)]


def _r(v: float) -> float:
    return round(float(v), 6)


def is_mesh_asset(fmt: str) -> bool:
    return fmt in MESH_ASSET_FORMATS


def build_scene3d(
    manifest: Any,
    asset_files: dict[str, Path],
    world_dir: Path,
    *,
    generator: str,
) -> dict[str, Any]:
    """The normalized 3D `world/scene.yaml` mapping; writes `world/meshes/` as a side effect.

    `asset_files` maps asset name -> the copied mesh file inside the task. Raises
    `chamber.generate.mesh_collision.MeshError` for a mesh with no valid collision hull.
    """
    from chamber.generate.mesh_collision import process_mesh_asset

    objects: list[dict[str, Any]] = []
    by_name: dict[str, dict[str, Any]] = {}
    for obj in manifest.objects:
        item: dict[str, Any] = {"name": obj.name, "asset": obj.asset}
        pose = list(obj.pose) + ([0.0, 0.0, 0.0, 1.0] if len(obj.pose) == 3 else [])
        item["pose"] = [_r(v) for v in pose]
        item["yaw_deg"] = float(obj.yaw_deg)
        item["static"] = obj.static
        if obj.mass_kg is not None:
            item["mass_kg"] = obj.mass_kg
        elif not obj.static:
            item["mass_kg"] = 0.2
        item["friction"] = obj.friction if obj.friction is not None else 0.8
        if obj.rgba is not None:
            item["rgba"] = list(obj.rgba)
        if obj.asset is not None and obj.asset in asset_files:
            src = asset_files[obj.asset]
            rel = f"meshes/{obj.name}"
            record = process_mesh_asset(
                src,
                world_dir / rel,
                strategy=obj.collision or "convex_hull",
                max_hulls=obj.max_hulls,
                scale=obj.scale,
            )
            item["bounds_xyz"] = [_r(e) for e in record["mesh"]["extents"]]
            item["mesh"] = {
                "dir": rel,
                "visual": record["visual"],
                "hulls": [
                    {"file": h["file"], "volume_m3": h["volume_m3"]} for h in record["hulls"]
                ],
                "strategy": record["strategy"],
                "watertight": record["mesh"]["watertight"],
                "volume_m3": record["mesh"]["volume_m3"],
                "hull_to_mesh_volume_ratio": record["hull_to_mesh_volume_ratio"],
            }
            offset = record["recentre_offset"]
            grasp = obj.grasp_point
            item["grasp_local"] = (
                [_r(grasp[i] + offset[i]) for i in range(3)] if grasp else [0.0, 0.0, 0.0]
            )
        else:
            if obj.bounds_xyz is None:
                raise ValueError(f"object {obj.name!r} has neither a mesh asset nor bounds_xyz")
            item["bounds_xyz"] = list(obj.bounds_xyz)
            item["grasp_local"] = list(obj.grasp_point or [0.0, 0.0, 0.0])
        item["rest_on"] = obj.rest_on
        objects.append(item)
        by_name[obj.name] = item
    for item in objects:  # Ground in declaration order (supports first).
        support = item.pop("rest_on")
        if support is None:
            continue
        top = aabb(by_name[support])[1][2]
        lo, _ = aabb(item)
        item["pose"][2] = _r(item["pose"][2] + (top - lo[2]))
        item["rest_on"] = support
    goal_name = manifest.verify.goal_object
    goal = by_name.get(goal_name) if goal_name else None
    target = list(manifest.verify.target_pos) if manifest.verify.target_pos else None
    support = None
    if goal is not None and target is not None:
        tops = []
        for o in objects:
            if not o["static"] or o is goal:
                continue
            lo, hi = aabb(o)
            if lo[0] <= target[0] <= hi[0] and lo[1] <= target[1] <= hi[1]:
                tops.append((hi[2], o))
        support = max(tops, key=lambda t: t[0])[1] if tops else None
    # The workspace is the top of the largest static object under the goal (the table).
    base = None
    if goal is not None:
        base_name = goal.get("rest_on")
        base = by_name.get(base_name) if base_name else None
    if base is None:
        statics = [o for o in objects if o["static"]]
        base = max(statics, key=lambda o: o["bounds_xyz"][0] * o["bounds_xyz"][1], default=None)
    if base is None:
        raise ValueError("a 3D scene needs a static support (e.g. a table) for the workspace")
    blo, bhi = aabb(base)
    top = bhi[2]
    inset = 0.05
    workspace = {
        "x": [_r(blo[0] + inset), _r(bhi[0] - inset)],
        "y": [_r(blo[1] + inset), _r(bhi[1] - inset)],
        "z": [_r(top + 0.01), _r(top + 0.45)],
    }
    robot = dict(DEFAULT_ROBOT)
    home = [
        _r((workspace["x"][0] + workspace["x"][1]) / 2),
        _r((workspace["y"][0] + workspace["y"][1]) / 2),
        _r(top + 0.22),
    ]
    robot["home"] = home
    scene: dict[str, Any] = {
        "generator": generator,
        "world_id": manifest.task_name,
        "task_text": manifest.instruction.strip().splitlines()[0][:200],
        "workspace": workspace,
        "physics": {"gravity": [0.0, 0.0, -9.81], "timestep": 0.002, "control_dt": 0.04},
        "seed_jitter_m": 0.01,
        "robot": robot,
        "objects": objects,
        "cameras": [c.model_dump(mode="json") for c in manifest.cameras],
    }
    if goal is not None and target is not None:
        rest = None
        if support is not None:
            rest = _r(aabb(support)[1][2] + goal["bounds_xyz"][2] / 2)
        scene["goal"] = {
            "object": goal_name,
            "target_pos": target,
            "tolerance_m": manifest.verify.tolerance_m,
            "support": support["name"] if support else None,
            "rest_center_z": rest,
        }
    return scene


SOLVE_TEMPLATE = r"""#!/usr/bin/env bash
# Scripted oracle generated by `chamber generate from-assets` (real 3D pick-and-place):
# reads the goal object's pose from proprio, grasps it at its grasp point with the gantry
# gripper, carries it over the target, places it upright, releases and finishes.
set -euo pipefail
exec python3 - <<'PY'
import json, math
from chamber.runtime.client import WorldClient

PLAN = json.loads('__PLAN__')
client = WorldClient()
client.wait_ready(timeout_s=float(PLAN.get("ready_timeout_s", 60)))
spec = client.spec()
step = float(spec.action_schema["high"])
obs = client.observe(cameras=[])
p = obs.proprio
goal = PLAN["goal_object"]
pos, q = p[goal + "_pos"], p[goal + "_quat_wxyz"]


def rot(q, v):
    w, x, y, z = q
    cx, cy, cz = y * v[2] - z * v[1], z * v[0] - x * v[2], x * v[1] - y * v[0]
    ccx, ccy, ccz = y * cz - z * cy, z * cx - x * cz, x * cy - y * cx
    return [v[0] + 2 * (w * cx + ccx), v[1] + 2 * (w * cy + ccy), v[2] + 2 * (w * cz + ccz)]


g = [pos[i] + rot(q, PLAN["grasp_local"])[i] for i in range(3)]
cmd = list(p["ee_pos"])  # the commanded TCP target (starts at the measured home)


def go(target, speed=1.0, settle=6):
    d = [target[i] - cmd[i] for i in range(3)]
    n = max(1, math.ceil(max(abs(v) for v in d) / (step * speed)))
    acts = [[d[0] / n, d[1] / n, d[2] / n, 0.0] for _ in range(n)]
    acts += [[0.0, 0.0, 0.0, 0.0]] * settle
    for i in range(3):
        cmd[i] = target[i]
    return run(acts)


def run(acts):
    # One `step` call per control step: every step is recorded with all camera frames.
    obs = None
    for a in acts:
        obs = client.act("step", {"action": a})
    return obs.proprio


def grip(delta, settle=10):
    n = max(1, math.ceil(abs(delta) / step))
    acts = [[0.0, 0.0, 0.0, delta / n] for _ in range(n)] + [[0.0, 0.0, 0.0, 0.0]] * settle
    return run(acts)


clear = PLAN["approach_height"]
tx, ty = PLAN["target_xy"]
place_z = PLAN["place_grasp_z"] + 0.004
go([g[0], g[1], g[2] + clear])
go([g[0], g[1], g[2]], speed=0.5, settle=10)
grip(-PLAN["finger_open"] - 0.01)
lifted = go([g[0], g[1], g[2] + clear], speed=0.4, settle=8)
go([tx, ty, g[2] + clear], speed=0.6, settle=12)
go([tx, ty, place_z], speed=0.3, settle=12)
grip(PLAN["finger_open"] + 0.01)
go([tx, ty, place_z + clear], speed=0.5, settle=10)
print("lifted goal at", lifted.get(goal + "_pos"))
print("finish:", client.finish().model_dump())
PY
"""


def oracle_plan(scene: dict[str, Any]) -> dict[str, Any]:
    goal = scene.get("goal") or {}
    obj = next((o for o in scene["objects"] if o["name"] == goal.get("object")), None)
    if obj is None or goal.get("rest_center_z") is None:
        raise ValueError("the oracle needs a goal object resting on a target support")
    grasp = obj.get("grasp_local") or [0.0, 0.0, 0.0]
    return {
        "goal_object": obj["name"],
        "grasp_local": grasp,
        "target_xy": list(goal["target_pos"][:2]),
        "place_grasp_z": _r(goal["rest_center_z"] + grasp[2]),
        "approach_height": 0.12,
        "finger_open": scene["robot"]["finger_open"],
    }


def solve_sh(scene: dict[str, Any], *, ready_timeout_s: float = 60.0) -> str:
    plan = oracle_plan(scene) | {"ready_timeout_s": ready_timeout_s}
    return SOLVE_TEMPLATE.replace("__PLAN__", json.dumps(plan, sort_keys=True))


__all__ = [
    "DEFAULT_ROBOT",
    "GANTRY",
    "MESH_ASSET_FORMATS",
    "PALETTE",
    "aabb",
    "build_scene3d",
    "is_mesh_asset",
    "object_pos_quat",
    "oracle_plan",
    "quat_mul",
    "rotate",
    "solve_sh",
    "yaw_quat",
]
