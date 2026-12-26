"""Physical and geometric checks for 3D deliverables (numpy only; trimesh optional).

Meshes are triangle soups merged on a fine grid, so STL files (which repeat every
vertex per triangle) and Blender dumps are checked the same way:

* `inspect_mesh`: closed / manifold / consistently wound ("watertight"), bounding
  box `(dx, dy, dz)`, volume, surface area, volume centroid, triangle count.
* `points_inside`: ray-parity point-in-mesh (majority over 3 skewed directions).
* `check_mating_clearance`: bolt-hole clearance cylinders are empty, the material
  around each hole is present, and keep-out boxes are empty.
* `check_stack_stability`: zero interpenetration, every object rests on a support
  (z-contact within tolerance and overlapping footprints), and the centre of mass of
  everything an object carries projects inside its contact polygon (with a margin).

All functions accept plain sequences and return JSON-serialisable dicts.
"""

from __future__ import annotations

import struct
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Skewed, mutually non-parallel ray directions: never parallel to an axis-aligned face
# or edge, so grid-aligned sample points do not graze triangle edges.
_RAY_DIRS = np.array(
    [
        [0.8660254, 0.3535534, 0.3535534],
        [-0.2672612, 0.8017837, 0.5345225],
        [0.3015113, -0.3015113, 0.9045340],
    ]
)
_RAY_DIRS /= np.linalg.norm(_RAY_DIRS, axis=1, keepdims=True)
MAX_TRIANGLES = 2_000_000


@dataclass
class Mesh:
    """An indexed triangle mesh (float64 vertices, int64 faces)."""

    vertices: np.ndarray
    faces: np.ndarray
    name: str = "mesh"

    @property
    def triangles(self) -> np.ndarray:
        return self.vertices[self.faces]

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if len(self.vertices) == 0:
            zero = np.zeros(3)
            return zero, zero
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    @property
    def extents(self) -> np.ndarray:
        lo, hi = self.bounds
        return hi - lo


# --------------------------------------------------------------------------- construction


def merge_vertices(
    vertices: np.ndarray, faces: np.ndarray, tol: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """Weld vertices closer than ~`tol` and drop faces that collapse."""
    vertices = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(vertices) == 0:
        return vertices, faces
    keys = np.round(vertices / tol).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    merged = vertices[first]
    faces = inverse.reshape(-1)[faces]
    ok = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return merged, faces[ok]


def mesh_from_triangles(triangles: Any, name: str = "mesh", tol: float = 1e-6) -> Mesh:
    tris = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3)
    if len(tris) > MAX_TRIANGLES:
        raise ValueError(f"{name}: {len(tris)} triangles exceeds the {MAX_TRIANGLES} limit")
    verts = tris.reshape(-1, 3)
    faces = np.arange(len(verts), dtype=np.int64).reshape(-1, 3)
    verts, faces = merge_vertices(verts, faces, tol)
    return Mesh(verts, faces, name)


def mesh_from_arrays(vertices: Any, faces: Any, name: str = "mesh", tol: float = 1e-6) -> Mesh:
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(faces) > MAX_TRIANGLES:
        raise ValueError(f"{name}: {len(faces)} triangles exceeds the {MAX_TRIANGLES} limit")
    verts, faces = merge_vertices(np.asarray(vertices, dtype=np.float64), faces, tol)
    return Mesh(verts, faces, name)


def box_mesh(size: Sequence[float], center: Sequence[float] = (0, 0, 0), name="box") -> Mesh:
    """Axis-aligned box with outward-facing triangles."""
    sx, sy, sz = (float(v) / 2 for v in size)
    c = np.asarray(center, dtype=np.float64)
    corners = np.array(
        [[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)], dtype=np.float64
    )
    # Corner index = 4*ix + 2*iy + iz.
    quads = [
        (0, 1, 3, 2),  # -x
        (4, 6, 7, 5),  # +x
        (0, 4, 5, 1),  # -y
        (2, 3, 7, 6),  # +y
        (0, 2, 6, 4),  # -z
        (1, 5, 7, 3),  # +z
    ]
    faces = []
    for a, b, cc, d in quads:
        faces += [(a, b, cc), (a, cc, d)]
    return Mesh(corners + c, np.array(faces, dtype=np.int64), name)


def combine(meshes: Iterable[Mesh], name: str = "combined") -> Mesh:
    verts, faces, offset = [], [], 0
    for mesh in meshes:
        verts.append(mesh.vertices)
        faces.append(mesh.faces + offset)
        offset += len(mesh.vertices)
    if not verts:
        return Mesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), name)
    return Mesh(np.vstack(verts), np.vstack(faces), name)


def translate(mesh: Mesh, offset: Sequence[float]) -> Mesh:
    return Mesh(mesh.vertices + np.asarray(offset, dtype=np.float64), mesh.faces.copy(), mesh.name)


# --------------------------------------------------------------------------- files


def load_stl(path: str | Path, name: str | None = None) -> Mesh:
    path = Path(path)
    data = path.read_bytes()
    label = name or path.stem
    if len(data) >= 84:
        (count,) = struct.unpack_from("<I", data, 80)
        if count <= MAX_TRIANGLES and len(data) == 84 + 50 * count:
            dtype = np.dtype([("normal", "<f4", (3,)), ("tri", "<f4", (3, 3)), ("attr", "<u2")])
            records = np.frombuffer(data, dtype=dtype, count=count, offset=84)
            return mesh_from_triangles(records["tri"].astype(np.float64), label)
    text = data.decode("utf-8", errors="replace")
    if not text.lstrip().lower().startswith("solid"):
        raise ValueError(f"{path}: not a binary or ASCII STL file")
    coords = [
        [float(v) for v in line.split()[1:4]]
        for line in text.splitlines()
        if line.strip().lower().startswith("vertex")
    ]
    if len(coords) % 3:
        raise ValueError(f"{path}: ASCII STL vertex count {len(coords)} is not a multiple of 3")
    return mesh_from_triangles(np.array(coords, dtype=np.float64).reshape(-1, 3, 3), label)


def load_obj(path: str | Path, name: str | None = None) -> Mesh:
    path = Path(path)
    verts: list[list[float]] = []
    faces: list[tuple[int, int, int]] = []
    for line in path.read_text(errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            verts.append([float(v) for v in parts[1:4]])
        elif parts[0] == "f":
            idx = [int(p.split("/")[0]) for p in parts[1:]]
            idx = [i - 1 if i > 0 else len(verts) + i for i in idx]
            faces += [(idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1)]
    return mesh_from_arrays(verts, faces, name or path.stem)


def load_mesh(path: str | Path, name: str | None = None) -> Mesh:
    suffix = Path(path).suffix.lower()
    if suffix == ".stl":
        return load_stl(path, name)
    if suffix == ".obj":
        return load_obj(path, name)
    raise ValueError(f"Unsupported mesh format {suffix!r} (use .stl or .obj)")


def write_stl(mesh: Mesh, path: str | Path) -> None:
    tris = mesh.triangles.astype(np.float32)
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, norm, out=np.zeros_like(normals), where=norm > 0)
    dtype = np.dtype([("normal", "<f4", (3,)), ("tri", "<f4", (3, 3)), ("attr", "<u2")])
    records = np.zeros(len(tris), dtype=dtype)
    records["normal"], records["tri"] = normals, tris
    header = mesh.name.encode()[:80].ljust(80, b" ")
    Path(path).write_bytes(header + struct.pack("<I", len(tris)) + records.tobytes())


# --------------------------------------------------------------------------- properties


def edge_report(faces: np.ndarray) -> dict[str, int | bool]:
    """Boundary / non-manifold / mis-oriented edge counts of a welded mesh."""
    if len(faces) == 0:
        return {"edges": 0, "boundary_edges": 0, "nonmanifold_edges": 0, "misoriented_edges": 0}
    directed = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    undirected = np.sort(directed, axis=1)
    _, counts = np.unique(undirected, axis=0, return_counts=True)
    _, dcounts = np.unique(directed, axis=0, return_counts=True)
    return {
        "edges": int(len(counts)),
        "boundary_edges": int((counts == 1).sum()),
        "nonmanifold_edges": int((counts > 2).sum()),
        # A consistently wound closed surface uses every directed edge exactly once.
        "misoriented_edges": int((dcounts > 1).sum()),
    }


def _tet_terms(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    tris = mesh.triangles
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    vol = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0
    return vol, (v0 + v1 + v2) / 4.0


def signed_volume(mesh: Mesh) -> float:
    if len(mesh.faces) == 0:
        return 0.0
    vol, _ = _tet_terms(mesh)
    return float(vol.sum())


def surface_area(mesh: Mesh) -> float:
    if len(mesh.faces) == 0:
        return 0.0
    tris = mesh.triangles
    return float(
        np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1).sum() / 2
    )


def volume_centroid(mesh: Mesh) -> np.ndarray:
    """Centre of mass of the enclosed solid (uniform density); vertex mean if degenerate."""
    if len(mesh.faces) == 0:
        return np.zeros(3)
    vol, cent = _tet_terms(mesh)
    total = vol.sum()
    if abs(total) < 1e-12:
        return mesh.vertices.mean(axis=0)
    return (vol[:, None] * cent).sum(axis=0) / total


def _as_mesh(mesh_or_path: Mesh | str | Path) -> Mesh:
    return mesh_or_path if isinstance(mesh_or_path, Mesh) else load_mesh(mesh_or_path)


def inspect_mesh(mesh_or_path: Mesh | str | Path) -> dict[str, Any]:
    """Watertight/manifold check, bbox `(dx, dy, dz)`, volume, area, centroid, triangle count."""
    mesh = _as_mesh(mesh_or_path)
    edges = edge_report(mesh.faces)
    vol = signed_volume(mesh)
    lo, hi = mesh.bounds
    closed = edges["boundary_edges"] == 0 and len(mesh.faces) > 0
    manifold = edges["nonmanifold_edges"] == 0
    oriented = edges["misoriented_edges"] == 0
    report: dict[str, Any] = {
        "name": mesh.name,
        "triangles": int(len(mesh.faces)),
        "vertices": int(len(mesh.vertices)),
        **edges,
        "closed": bool(closed),
        "manifold": bool(manifold),
        "oriented": bool(oriented),
        "watertight": bool(closed and manifold and oriented and vol > 0),
        "volume": abs(vol),
        "signed_volume": vol,
        "area": surface_area(mesh),
        "centroid": volume_centroid(mesh).tolist(),
        "bbox_min": lo.tolist(),
        "bbox_max": hi.tolist(),
        "extents": (hi - lo).tolist(),
    }
    try:  # Optional cross-check with trimesh when the engine env has it.
        import trimesh

        tm = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
        report["trimesh_watertight"] = bool(tm.is_watertight and tm.is_winding_consistent)
    except ImportError:
        pass
    return report


# --------------------------------------------------------------------------- point queries


def _ray_hits(tris: np.ndarray, points: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Number of triangles each ray `points + t*direction` (t > 0) crosses."""
    v0 = tris[:, 0]
    e1 = tris[:, 1] - v0
    e2 = tris[:, 2] - v0
    h = np.cross(direction, e2)
    a = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(a) > 1e-14
    f = np.where(valid, 1.0 / np.where(valid, a, 1.0), 0.0)
    counts = np.zeros(len(points), dtype=np.int64)
    chunk = max(1, 2_000_000 // max(1, len(tris)))
    for start in range(0, len(points), chunk):
        p = points[start : start + chunk]
        s = p[:, None, :] - v0[None, :, :]
        u = f * np.einsum("kmj,mj->km", s, h)
        q = np.cross(s, e1[None, :, :])
        v = f * np.einsum("kmj,j->km", q, direction)
        t = f * np.einsum("kmj,mj->km", q, e2)
        hit = valid & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-12)
        counts[start : start + chunk] = hit.sum(axis=1)
    return counts


def points_inside(mesh: Mesh, points: Any) -> np.ndarray:
    """Boolean mask of `points` inside the closed `mesh` (majority vote over 3 rays)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(mesh.faces) == 0 or len(pts) == 0:
        return np.zeros(len(pts), dtype=bool)
    lo, hi = mesh.bounds
    inside = np.zeros(len(pts), dtype=bool)
    candidates = np.all((pts >= lo) & (pts <= hi), axis=1)
    if not candidates.any():
        return inside
    sub = pts[candidates]
    tris = mesh.triangles
    votes = sum((_ray_hits(tris, sub, d) % 2 == 1).astype(int) for d in _RAY_DIRS)
    inside[candidates] = votes >= 2
    return inside


def material_length(
    mesh: Mesh, start: Sequence[float], end: Sequence[float], n: int = 600
) -> float:
    """Length of the segment `start -> end` that lies inside the mesh (sampled)."""
    a, b = np.asarray(start, dtype=np.float64), np.asarray(end, dtype=np.float64)
    ts = (np.arange(n) + 0.5) / n
    pts = a[None] + ts[:, None] * (b - a)[None]
    return float(points_inside(mesh, pts).mean() * np.linalg.norm(b - a))


# --------------------------------------------------------------------------- clearance


def _basis(axis: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = np.asarray(axis, dtype=np.float64)
    w = w / np.linalg.norm(w)
    helper = np.array([1.0, 0, 0]) if abs(w[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(w, helper)
    u /= np.linalg.norm(u)
    return u, np.cross(w, u), w


def _cylinder_points(center, axis, radius, length, rings, angles, heights) -> np.ndarray:
    u, v, w = _basis(axis)
    c = np.asarray(center, dtype=np.float64)
    pts = []
    for r in rings:
        for theta in np.linspace(0, 2 * np.pi, angles if r > 0 else 1, endpoint=False):
            for h in np.linspace(-length / 2, length / 2, heights):
                pts.append(c + r * radius * (np.cos(theta) * u + np.sin(theta) * v) + h * w)
    return np.array(pts)


def check_mating_clearance(
    mesh: Mesh,
    holes: Sequence[Mapping[str, Any]] = (),
    keepouts: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Bolt-hole clearance and keep-out checks.

    Each hole: `center` (mid-depth point on the axis), `axis`, `diameter`, `length`
    (depth of material it passes through), optional `tolerance` (radial, default 2% of
    the diameter) and `wall` (radial probe distance, default 0.5). It passes when the
    clearance cylinder of radius `d/2 - tolerance` is empty and the ring at
    `d/2 + tolerance + wall` is solid (the hole is really cut through material and is
    not oversized). Each keep-out `{min, max}` box must be empty.
    """
    results = []
    for i, hole in enumerate(holes):
        d = float(hole["diameter"])
        tol = float(hole.get("tolerance", 0.02 * d))
        wall = float(hole.get("wall", 0.5))
        length = float(hole["length"])
        axis = hole.get("axis", (0, 0, 1))
        clear_pts = _cylinder_points(
            hole["center"], axis, d / 2 - tol, length * 0.9, (0.0, 0.5, 1.0), 16, 9
        )
        ring_pts = _cylinder_points(
            hole["center"], axis, d / 2 + tol + wall, length * 0.8, (1.0,), 24, 5
        )
        empty = float((~points_inside(mesh, clear_pts)).mean())
        solid = float(points_inside(mesh, ring_pts).mean())
        results.append(
            {
                "name": hole.get("name", f"hole{i}"),
                "clear_fraction": empty,
                "wall_fraction": solid,
                "score": empty * solid,
                "passed": empty == 1.0 and solid == 1.0,
            }
        )
    for i, box in enumerate(keepouts):
        lo, hi = np.asarray(box["min"], float), np.asarray(box["max"], float)
        axes = [np.linspace(lo[k], hi[k], 6) for k in range(3)]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        empty = float((~points_inside(mesh, grid)).mean())
        results.append(
            {
                "name": box.get("name", f"keepout{i}"),
                "clear_fraction": empty,
                "wall_fraction": 1.0,
                "score": empty,
                "passed": empty == 1.0,
            }
        )
    score = float(np.mean([r["score"] for r in results])) if results else 1.0
    return {"checks": results, "score": score, "passed": all(r["passed"] for r in results)}


# --------------------------------------------------------------------------- 2D polygons


def convex_hull_2d(points: Any) -> np.ndarray:
    """Counter-clockwise convex hull (Andrew's monotone chain)."""
    pts = sorted({(round(float(x), 9), round(float(y), 9)) for x, y in np.asarray(points)[:, :2]})
    if len(pts) <= 2:
        return np.array(pts, dtype=np.float64).reshape(-1, 2)

    def cross(o, a, b):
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
    return np.array(lower[:-1] + upper[:-1], dtype=np.float64)


def polygon_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return float(0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def clip_convex(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Intersection of two CCW convex polygons (Sutherland-Hodgman)."""
    out = [tuple(p) for p in subject]
    n = len(clip)
    for i in range(n):
        a, b = clip[i], clip[(i + 1) % n]
        inp, out = out, []
        if not inp:
            break

        def side(p, a=a, b=b):
            return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

        for j in range(len(inp)):
            cur, prev = inp[j], inp[j - 1]
            sc, sp = side(cur), side(prev)
            if sc >= 0:
                if sp < 0:
                    t = sp / (sp - sc)
                    out.append((prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1])))
                out.append(cur)
            elif sp >= 0:
                t = sp / (sp - sc)
                out.append((prev[0] + t * (cur[0] - prev[0]), prev[1] + t * (cur[1] - prev[1])))
    return np.array(out, dtype=np.float64).reshape(-1, 2)


def inside_margin(point: Sequence[float], poly: np.ndarray) -> float:
    """Distance from `point` to the boundary of CCW convex `poly` (negative outside)."""
    if len(poly) < 3:
        return -float("inf")
    p = np.asarray(point, dtype=np.float64)[:2]
    a, b = poly, np.roll(poly, -1, axis=0)
    edge = b - a
    length = np.linalg.norm(edge, axis=1)
    cross = edge[:, 0] * (p[1] - a[:, 1]) - edge[:, 1] * (p[0] - a[:, 0])
    return float((cross / np.where(length > 0, length, 1)).min())


# --------------------------------------------------------------------------- stacking


@dataclass
class StackObject:
    name: str
    mesh: Mesh
    density: float = 1.0


def _face_hull(mesh: Mesh, z: float, tol: float) -> np.ndarray:
    verts = mesh.vertices[np.abs(mesh.vertices[:, 2] - z) <= tol]
    return convex_hull_2d(verts) if len(verts) >= 3 else np.zeros((0, 2))


def _penetration(a: Mesh, b: Mesh, tol: float) -> float:
    """Depth of overlap of a and b (0 when they only touch or are apart)."""
    alo, ahi = a.bounds
    blo, bhi = b.bounds
    lo, hi = np.maximum(alo, blo), np.minimum(ahi, bhi)
    ext = hi - lo
    if np.any(ext <= tol):
        return 0.0
    inset = np.minimum(ext * 0.05, tol / 2)
    axes = [np.linspace(lo[k] + inset[k], hi[k] - inset[k], 7) for k in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    both = points_inside(a, grid) & points_inside(b, grid)
    return float(ext.min()) if both.any() else 0.0


def check_stack_stability(
    objects: Sequence[StackObject | Mapping[str, Any]],
    *,
    base: str | None = None,
    contact_tol: float = 1e-3,
    penetration_tol: float = 1e-3,
    com_margin: float = 0.0,
) -> dict[str, Any]:
    """Interpenetration, z-contact stacking order and centre-of-mass stability.

    `base` names the grounded support (e.g. a table); without it the lowest object is
    grounded. Every other object must rest on at least one support whose top is within
    `contact_tol` of its bottom with an overlapping footprint, and the centre of mass
    of the object plus everything it (transitively) carries must project inside the
    contact polygon at least `com_margin` from its edge.
    """
    objs = [
        o
        if isinstance(o, StackObject)
        else StackObject(o["name"], o["mesh"], o.get("density", 1.0))
        for o in objects
    ]
    if not objs:
        return {"objects": {}, "order": [], "penetrations": [], "contact_score": 0.0,
                "penetration_score": 0.0, "stability_score": 0.0, "stable": False}  # fmt: skip
    info: dict[str, dict[str, Any]] = {}
    for o in objs:
        lo, hi = o.mesh.bounds
        vol = abs(signed_volume(o.mesh))
        if vol < 1e-12:
            vol = float(np.prod(np.maximum(hi - lo, 1e-9)))
        info[o.name] = {
            "zmin": float(lo[2]),
            "zmax": float(hi[2]),
            "mass": vol * o.density,
            "com": volume_centroid(o.mesh),
            "bottom": _face_hull(o.mesh, lo[2], contact_tol),
            "top": _face_hull(o.mesh, hi[2], contact_tol),
        }
    base_name = base if base is not None else min(objs, key=lambda o: info[o.name]["zmin"]).name

    penetrations = []
    pairs = 0
    for i in range(len(objs)):
        for j in range(i + 1, len(objs)):
            pairs += 1
            depth = _penetration(objs[i].mesh, objs[j].mesh, penetration_tol)
            if depth > 0:
                penetrations.append({"a": objs[i].name, "b": objs[j].name, "depth": depth})

    supports: dict[str, list[str]] = {}
    contacts: dict[str, np.ndarray] = {}
    for o in objs:
        if o.name == base_name:
            continue
        me = info[o.name]
        polys = []
        for s in objs:
            if s is o or abs(me["zmin"] - info[s.name]["zmax"]) > contact_tol:
                continue
            if len(me["bottom"]) < 3 or len(info[s.name]["top"]) < 3:
                continue
            poly = clip_convex(me["bottom"], info[s.name]["top"])
            if len(poly) >= 3 and polygon_area(poly) > 1e-12:
                supports.setdefault(o.name, []).append(s.name)
                polys.append(poly)
        if polys:
            contacts[o.name] = convex_hull_2d(np.vstack(polys))

    def carried(name: str, seen: set[str]) -> set[str]:
        for other, sup in supports.items():
            if name in sup and other not in seen:
                seen.add(other)
                carried(other, seen)
        return seen

    report: dict[str, Any] = {}
    stab_scores, contact_flags = [], []
    for o in sorted(objs, key=lambda o: info[o.name]["zmin"]):
        me = info[o.name]
        entry: dict[str, Any] = {"zmin": me["zmin"], "zmax": me["zmax"], "com": me["com"].tolist()}
        if o.name == base_name:
            entry |= {"grounded": True, "supports": [], "stable": True}
            report[o.name] = entry
            continue
        load = {o.name} | carried(o.name, set())
        mass = sum(info[n]["mass"] for n in load)
        com = sum(info[n]["mass"] * info[n]["com"] for n in load) / mass
        poly = contacts.get(o.name)
        margin = inside_margin(com, poly) if poly is not None else -float("inf")
        supported = poly is not None
        if com_margin > 0:
            score = float(np.clip(margin / com_margin, 0.0, 1.0)) if supported else 0.0
        else:
            score = 1.0 if supported and margin >= 0 else 0.0
        entry |= {
            "grounded": False,
            "supports": supports.get(o.name, []),
            "carries": sorted(load - {o.name}),
            "load_com": com.tolist(),
            "contact_area": polygon_area(poly) if supported else 0.0,
            "com_margin": margin if np.isfinite(margin) else None,
            "stability": score,
            "stable": supported and margin >= com_margin,
        }
        stab_scores.append(score)
        contact_flags.append(supported)
        report[o.name] = entry

    contact_score = float(np.mean(contact_flags)) if contact_flags else 1.0
    stability_score = float(np.mean(stab_scores)) if stab_scores else 1.0
    penetration_score = 1.0 - len(penetrations) / pairs if pairs else 1.0
    return {
        "base": base_name,
        "objects": report,
        "order": [n for n in report if n != base_name],
        "penetrations": penetrations,
        "contact_score": contact_score,
        "penetration_score": float(penetration_score),
        "stability_score": stability_score,
        "stable": bool(
            not penetrations and all(contact_flags) and all(e["stable"] for e in report.values())
        ),
    }


__all__ = [
    "MAX_TRIANGLES",
    "Mesh",
    "StackObject",
    "box_mesh",
    "check_mating_clearance",
    "check_stack_stability",
    "clip_convex",
    "combine",
    "convex_hull_2d",
    "edge_report",
    "inside_margin",
    "inspect_mesh",
    "load_mesh",
    "load_obj",
    "load_stl",
    "material_length",
    "merge_vertices",
    "mesh_from_arrays",
    "mesh_from_triangles",
    "points_inside",
    "polygon_area",
    "signed_volume",
    "surface_area",
    "translate",
    "volume_centroid",
    "write_stl",
]
