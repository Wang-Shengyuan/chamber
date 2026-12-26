"""Procedural real 3D table-top assets (numpy only), written as `.obj` / `.stl` / `.glb`.

These are the Stage-A inputs of the real 3D pipeline (`scripts/run_real3d_e2e.py`): closed,
outward-wound triangle meshes in metres, z up, resting on z = 0.

* `mug_mesh`: a hollow mug (lathe-revolved wall + floor, open rim) with a swept-tube
  C handle on +x; two watertight components (body, handle).
* `coaster_mesh`: a flat disc (the place target).
* `l_block_mesh`: a stepped L-shaped block (an extruded concave polygon).

`write_mug_scene_bundle` writes the three meshes plus a `chamber.scene_bundle/0.1`
manifest (`scene_bundle.yaml`) for a pick-and-place task into a directory.
"""

import math
from pathlib import Path
from typing import Any

import numpy as np

from chamber.generate.mesh_collision import Mesh, merge_meshes, write_glb, write_obj, write_stl


def lathe(profile: list[tuple[float, float]], segments: int = 48) -> Mesh:
    """Revolve a closed (r, z) profile whose first and last points lie on the axis (r = 0).

    The profile runs from the bottom pole to the top pole; it is traced so that the solid
    lies to its right when walking it with +r outward (outer wall upward, inner wall
    downward), which gives outward-facing triangles.
    """
    if profile[0][0] != 0 or profile[-1][0] != 0:
        raise ValueError("lathe profile must start and end on the axis (r = 0)")
    ring = profile[1:-1]
    angles = np.linspace(0, 2 * math.pi, segments, endpoint=False)
    verts = [[0.0, 0.0, profile[0][1]]]
    for r, z in ring:
        verts += [[r * math.cos(a), r * math.sin(a), z] for a in angles]
    verts.append([0.0, 0.0, profile[-1][1]])
    top = len(verts) - 1
    faces = []

    def vid(i: int, j: int) -> int:
        return 1 + i * segments + (j % segments)

    for j in range(segments):
        faces.append([0, vid(0, j + 1), vid(0, j)])
    for i in range(len(ring) - 1):
        for j in range(segments):
            a, b = vid(i, j), vid(i, j + 1)
            c, d = vid(i + 1, j + 1), vid(i + 1, j)
            faces += [[a, b, c], [a, c, d]]
    last = len(ring) - 1
    for j in range(segments):
        faces.append([top, vid(last, j), vid(last, j + 1)])
    mesh = Mesh(np.asarray(verts), np.asarray(faces))
    return _outward(mesh)


def _outward(mesh: Mesh) -> Mesh:
    from chamber.generate.mesh_collision import signed_volume

    return mesh.flipped() if signed_volume(mesh) < 0 else mesh


def tube(path: np.ndarray, radius: float, sides: int = 16) -> Mesh:
    """A closed tube of `radius` swept along the polyline `path` (capped ends)."""
    n = len(path)
    tangents = np.gradient(path, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    ref = np.array([0.0, 1.0, 0.0])
    verts = []
    for p, t in zip(path, tangents, strict=True):
        u = np.cross(t, ref)
        if np.linalg.norm(u) < 1e-6:
            u = np.cross(t, [1.0, 0.0, 0.0])
        u /= np.linalg.norm(u)
        v = np.cross(t, u)
        for k in range(sides):
            a = 2 * math.pi * k / sides
            verts.append(p + radius * (math.cos(a) * u + math.sin(a) * v))
    verts.append(path[0])
    verts.append(path[-1])
    c0, c1 = len(verts) - 2, len(verts) - 1
    faces = []
    for i in range(n - 1):
        for k in range(sides):
            a, b = i * sides + k, i * sides + (k + 1) % sides
            c, d = (i + 1) * sides + (k + 1) % sides, (i + 1) * sides + k
            faces += [[a, b, c], [a, c, d]]
    for k in range(sides):
        faces.append([c0, (k + 1) % sides, k])
        base = (n - 1) * sides
        faces.append([c1, base + k, base + (k + 1) % sides])
    return _outward(Mesh(np.asarray(verts), np.asarray(faces)))


def mug_mesh(
    radius: float = 0.04,
    height: float = 0.09,
    wall: float = 0.006,
    floor: float = 0.008,
    segments: int = 48,
) -> Mesh:
    """A hollow mug with a C handle on +x (body axis at x = y = 0, base on z = 0)."""
    inner = radius - wall
    body = lathe(
        [
            (0.0, 0.0),
            (radius, 0.0),
            (radius, height),
            (inner, height),
            (inner, floor),
            (0.0, floor),
        ],
        segments,
    )
    # Handle: an arc in the x-z plane whose ends sink into the wall.
    rho, cx, cz = 0.028, radius + 0.005, height / 2
    span = math.radians(110)
    angles = np.linspace(-span, span, 28)
    path = np.stack(
        [cx + rho * np.cos(angles), np.zeros_like(angles), cz + rho * np.sin(angles)], 1
    )
    handle = tube(path, 0.0065)
    return merge_meshes([body, handle])


def coaster_mesh(radius: float = 0.055, height: float = 0.006, segments: int = 48) -> Mesh:
    return lathe([(0.0, 0.0), (radius, 0.0), (radius, height), (0.0, height)], segments)


def extrude(polygon: list[tuple[float, float]], height: float) -> Mesh:
    """Extrude a simple CCW polygon (ear-clipped caps) from z = 0 to `height`."""
    n = len(polygon)
    pts = np.asarray(polygon, dtype=np.float64)
    tris = _ear_clip(pts)
    verts = np.concatenate([np.c_[pts, np.zeros(n)], np.c_[pts, np.full(n, height)]])
    faces = [[a, c, b] for a, b, c in tris] + [[a + n, b + n, c + n] for a, b, c in tris]
    for i in range(n):
        j = (i + 1) % n
        faces += [[i, j, j + n], [i, j + n, i + n]]
    return _outward(Mesh(verts, np.asarray(faces)))


def _ear_clip(pts: np.ndarray) -> list[tuple[int, int, int]]:
    idx = list(range(len(pts)))
    tris = []

    def cross(o: int, a: int, b: int) -> float:
        return float(
            (pts[a, 0] - pts[o, 0]) * (pts[b, 1] - pts[o, 1])
            - (pts[a, 1] - pts[o, 1]) * (pts[b, 0] - pts[o, 0])
        )

    def inside(p: int, a: int, b: int, c: int) -> bool:
        return cross(a, b, p) >= 0 and cross(b, c, p) >= 0 and cross(c, a, p) >= 0

    guard = 0
    while len(idx) > 3 and guard < 10000:
        guard += 1
        for k in range(len(idx)):
            a, b, c = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            if cross(a, b, c) <= 0:
                continue
            if any(inside(p, a, b, c) for p in idx if p not in (a, b, c)):
                continue
            tris.append((a, b, c))
            idx.pop(k)
            break
    tris.append((idx[0], idx[1], idx[2]))
    return tris


def l_block_mesh(
    size: float = 0.09, arm: float = 0.035, height: float = 0.05, step: float = 0.025
) -> Mesh:
    """A stepped L block: an L footprint `size` x `size` with `arm`-wide legs, `height` tall,
    plus a lower `step`-high tread filling the inner corner (two stacked extrusions)."""
    s, a = size, arm
    legs = extrude([(0, 0), (s, 0), (s, a), (a, a), (a, s), (0, s)], height)
    # The tread overlaps the legs by 5 mm (no coincident vertices: every edge stays manifold).
    o = a - 0.005
    tread = extrude([(o, o), (s - 0.002, o), (s - 0.002, s - 0.002), (o, s - 0.002)], step)
    return merge_meshes([legs, tread]).translated([-s / 2, -s / 2, 0])


# --------------------------------------------------------------------------- bundle


def mug_scene_manifest(
    *, engine: str = "mujoco@3.2", task_name: str = "chamber/real3d-mug-pick"
) -> dict[str, Any]:
    """The `chamber.scene_bundle/0.1` manifest of the mug pick-and-place scene."""
    return {
        "format": "chamber.scene_bundle/0.1",
        "task_name": task_name,
        "description": (
            "Real 3D table-top pick-and-place: grasp the hollow mug with the parallel-jaw "
            "gantry gripper and place it upright on the coaster, then finish."
        ),
        "instruction": (
            "Pick up the white mug and place it upright on the round green coaster, then "
            "release it, move the gripper up and finish the episode.\n\n"
            "The robot is a 3-axis Cartesian gantry with a parallel-jaw gripper. Each control "
            "step's action is [dx, dy, dz, dgrip]: gantry joint-target deltas in metres "
            "(world frame, z up) and a finger-opening delta in metres (negative closes)."
        ),
        "engine": engine,
        "provenance": {
            "input_type": "procedural",
            "pipeline": "chamber.generate.procedural_assets (numpy lathe / sweep / extrude)",
            "notes": "mug .obj, coaster .glb, stepped L-block .stl; collision hulls are "
            "computed by chamber.generate.mesh_collision at compile time.",
        },
        "embodiment": {"robot": "cartesian_gantry", "gripper": "parallel_jaw", "arms": 1},
        "resources": {"gpus": 0, "cpus": 2, "memory_mb": 4096},
        "assets": [
            {"name": "mug", "version": "1.0.0", "source_path": "meshes/mug.obj", "format": "obj"},
            {
                "name": "coaster",
                "version": "1.0.0",
                "source_path": "meshes/coaster.glb",
                "format": "glb",
            },
            {
                "name": "l-block",
                "version": "1.0.0",
                "source_path": "meshes/l_block.stl",
                "format": "stl",
            },
        ],
        "cameras": [
            {
                "name": "front",
                "width": 320,
                "height": 240,
                "position": [0.0, -0.75, 0.85],
                "look_at": [0.0, 0.0, 0.42],
                "fov_deg": 50.0,
            },
            {
                "name": "top",
                "width": 320,
                "height": 240,
                "position": [0.0, -0.05, 1.25],
                "look_at": [0.0, 0.0, 0.4],
                "fov_deg": 45.0,
            },
            {
                "name": "wrist",
                "width": 320,
                "height": 240,
                "mount": "ee",
                "position": [0.0, -0.2, 0.16],
                "look_at": [0.0, 0.0, 0.0],
                "fov_deg": 65.0,
            },
        ],
        "objects": [
            {
                "name": "table",
                "pose": [0.0, 0.0, 0.2],
                "bounds_xyz": [0.9, 0.7, 0.4],
                "static": True,
                "friction": 0.9,
                "rgba": [0.62, 0.48, 0.34, 1.0],
            },
            {
                "name": "mug",
                "asset": "mug",
                "pose": [-0.15, -0.08, 0.0],
                "rest_on": "table",
                "mass_kg": 0.25,
                "friction": 1.0,
                "collision": "decompose",
                "max_hulls": 20,
                "grasp_point": [0.0, 0.0, 0.03],
                "rgba": [0.93, 0.93, 0.9, 1.0],
            },
            {
                "name": "coaster",
                "asset": "coaster",
                "pose": [0.15, 0.1, 0.0],
                "rest_on": "table",
                "static": True,
                "friction": 0.9,
                "collision": "convex_hull",
                "rgba": [0.2, 0.62, 0.32, 1.0],
            },
            {
                "name": "l_block",
                "asset": "l-block",
                "pose": [0.12, -0.18, 0.0],
                "yaw_deg": 30.0,
                "rest_on": "table",
                "mass_kg": 0.4,
                "friction": 0.8,
                "collision": "decompose",
                "max_hulls": 4,
                "rgba": [0.85, 0.35, 0.2, 1.0],
            },
        ],
        "verify": {
            "goal_object": "mug",
            "target_pos": [0.15, 0.1],
            "tolerance_m": 0.03,
            "reward_keys": ["success"],
        },
        "capture": {"record_steps": True, "rollout_mp4": False, "keyframes": 6},
        "max_steps": 400,
        "seeds": [0, 1, 2],
    }


def write_mug_scene_bundle(out_dir: Path, *, engine: str = "mujoco@3.2") -> Path:
    """Write the meshes and `scene_bundle.yaml` into `out_dir`; return the manifest path."""
    import yaml

    out = Path(out_dir)
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    write_obj(mug_mesh(), out / "meshes" / "mug.obj", header="procedural hollow mug (m, z up)")
    write_glb(coaster_mesh(), out / "meshes" / "coaster.glb")
    write_stl(l_block_mesh(), out / "meshes" / "l_block.stl")
    path = out / "scene_bundle.yaml"
    header = "# chamber.scene_bundle/0.1: procedural real 3D mug pick-and-place scene.\n"
    path.write_text(header + yaml.safe_dump(mug_scene_manifest(engine=engine), sort_keys=False))
    return path


__all__ = [
    "coaster_mesh",
    "extrude",
    "l_block_mesh",
    "lathe",
    "mug_mesh",
    "mug_scene_manifest",
    "tube",
    "write_mug_scene_bundle",
]
