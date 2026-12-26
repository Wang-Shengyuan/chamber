"""Real 3D mesh assets -> simulator-ready visual + convex collision meshes (numpy only).

`chamber generate from-assets` calls `process_mesh_asset` for every scene object whose
asset is a triangle mesh (`.obj`, `.stl`, `.glb`, `.usda`). It

1. loads the mesh (`load_mesh`), applies the object's `scale`, and moves it so its
   axis-aligned bounding box is centred on the local origin (an object's scene `pose` is
   then the centre of its box, which the validator's interpenetration check and
   `rest_on` grounding rely on);
2. measures it (`mesh_metrics`: watertight = every undirected edge has exactly two faces
   and every directed edge one, so the orientation is consistent; signed volume > 0;
   bounding box; area; connected components);
3. computes the collision geometry: one convex hull (`strategy = "convex_hull"`) or an
   approximate convex decomposition (`strategy = "decompose"`: area-weighted k-means over
   face centroids, one hull per cluster), each hull a closed, outward-wound triangle mesh
   (`convex_hull`, an incremental 3D hull);
4. writes `visual.obj`, `hull_NNN.obj` and `collision.json` (the metrics, per-hull volume,
   the hull-to-mesh volume ratio, the recentring offset) into the output dir.

MuJoCo references the files as `<asset><mesh>`; the Isaac Sim scaffolder bakes them
into `scene.usda` as `UsdGeom.Mesh` prims with `PhysicsMeshCollisionAPI`
`physics:approximation = "convexHull"`.
"""

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

MESH_FORMATS = ("obj", "stl", "glb", "usda")
CollisionStrategy = Literal["convex_hull", "decompose"]
COLLISION_RECORD = "collision.json"


class MeshError(ValueError):
    """A mesh file cannot be read, or its geometry is degenerate."""


@dataclass
class Mesh:
    """A triangle mesh: `vertices` (N, 3) float64, `faces` (M, 3) int64 (CCW = outward)."""

    vertices: np.ndarray
    faces: np.ndarray

    def __post_init__(self) -> None:
        self.vertices = np.asarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.asarray(self.faces, dtype=np.int64).reshape(-1, 3)
        if len(self.faces) and (self.faces.min() < 0 or self.faces.max() >= len(self.vertices)):
            raise MeshError("face index out of range")

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if not len(self.vertices):
            raise MeshError("mesh has no vertices")
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    @property
    def extents(self) -> np.ndarray:
        lo, hi = self.bounds
        return hi - lo

    def translated(self, offset: Any) -> "Mesh":
        return Mesh(self.vertices + np.asarray(offset, dtype=np.float64), self.faces.copy())

    def scaled(self, scale: float | list[float]) -> "Mesh":
        return Mesh(self.vertices * np.asarray(scale, dtype=np.float64), self.faces.copy())

    def flipped(self) -> "Mesh":
        return Mesh(self.vertices.copy(), self.faces[:, ::-1].copy())


def merge_meshes(meshes: list[Mesh]) -> Mesh:
    """One mesh holding every part (separate connected components)."""
    verts, faces, base = [], [], 0
    for m in meshes:
        verts.append(m.vertices)
        faces.append(m.faces + base)
        base += len(m.vertices)
    return Mesh(np.concatenate(verts), np.concatenate(faces))


# --------------------------------------------------------------------------- metrics


def signed_volume(mesh: Mesh) -> float:
    v = mesh.vertices[mesh.faces]
    return float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum() / 6.0)


def surface_area(mesh: Mesh) -> float:
    v = mesh.vertices[mesh.faces]
    return float(np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1).sum() / 2)


def _components(mesh: Mesh) -> int:
    parent = list(range(len(mesh.vertices)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in mesh.faces.tolist():
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[find(rc)] = ra
    used = np.unique(mesh.faces)
    return len({find(int(i)) for i in used})


def mesh_metrics(mesh: Mesh) -> dict[str, Any]:
    """Watertightness, orientation, volume, area, bounding box and component count."""
    f = mesh.faces
    directed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    undirected = np.sort(directed, axis=1)
    _, und_counts = np.unique(undirected, axis=0, return_counts=True)
    _, dir_counts = np.unique(directed, axis=0, return_counts=True)
    watertight = bool(len(f)) and bool(np.all(und_counts == 2))
    consistent = watertight and bool(np.all(dir_counts == 1))
    lo, hi = mesh.bounds
    v = mesh.vertices[f]
    degenerate = int(
        (np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1) < 1e-14).sum()
    )
    vol = signed_volume(mesh)
    return {
        "vertices": len(mesh.vertices),
        "faces": len(f),
        "watertight": watertight,
        "winding_consistent": consistent,
        "open_edges": int((und_counts == 1).sum()),
        "nonmanifold_edges": int((und_counts > 2).sum()),
        "degenerate_faces": degenerate,
        "components": _components(mesh),
        "volume_m3": round(vol, 12),
        "area_m2": round(surface_area(mesh), 10),
        "bounds_min": [round(float(x), 6) for x in lo],
        "bounds_max": [round(float(x), 6) for x in hi],
        "extents": [round(float(x), 6) for x in hi - lo],
    }


# --------------------------------------------------------------------------- convex hull


def convex_hull(points: Any) -> Mesh:
    """The convex hull of `points` as a closed, outward-wound triangle mesh.

    Incremental algorithm: an initial tetrahedron from extreme points, then every point
    outside the current hull (farthest first per round) replaces the faces it sees with
    a fan to their horizon. Raises `MeshError` for fewer than 4 non-coplanar points.
    """
    pts = np.unique(np.round(np.asarray(points, dtype=np.float64).reshape(-1, 3), 12), axis=0)
    if len(pts) < 4:
        raise MeshError(f"convex hull needs >= 4 distinct points, got {len(pts)}")
    scale = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))) or 1.0
    eps = 1e-9 * scale
    i0 = int(np.argmin(pts[:, 0]))
    i1 = int(np.argmax(np.linalg.norm(pts - pts[i0], axis=1)))
    line = pts[i1] - pts[i0]
    if np.linalg.norm(line) < eps:
        raise MeshError("convex hull: points are coincident")
    d_line = np.linalg.norm(np.cross(pts - pts[i0], line), axis=1) / np.linalg.norm(line)
    i2 = int(np.argmax(d_line))
    if d_line[i2] < 1e3 * eps:
        raise MeshError("convex hull: points are collinear")
    normal = np.cross(pts[i1] - pts[i0], pts[i2] - pts[i0])
    normal /= np.linalg.norm(normal)
    d_plane = (pts - pts[i0]) @ normal
    i3 = int(np.argmax(np.abs(d_plane)))
    if abs(d_plane[i3]) < 1e3 * eps:
        raise MeshError("convex hull: points are coplanar (zero volume)")
    simplex = [i0, i1, i2, i3]
    centroid = pts[simplex].mean(axis=0)
    faces: dict[int, tuple[int, int, int]] = {}
    edge_face: dict[tuple[int, int], int] = {}
    counter = iter(range(1 << 62))

    def add(tri: tuple[int, int, int]) -> None:
        fid = next(counter)
        faces[fid] = tri
        a, b, c = tri
        for e in ((a, b), (b, c), (c, a)):
            edge_face[e] = fid

    def drop(fid: int) -> None:
        a, b, c = faces.pop(fid)
        for e in ((a, b), (b, c), (c, a)):
            if edge_face.get(e) == fid:
                del edge_face[e]

    for tri in ((i0, i1, i2), (i0, i1, i3), (i0, i2, i3), (i1, i2, i3)):
        a, b, c = pts[list(tri)]
        if np.dot(np.cross(b - a, c - a), a - centroid) < 0:
            tri = (tri[0], tri[2], tri[1])
        add(tri)

    def plane(tri: tuple[int, int, int]) -> tuple[np.ndarray, float]:
        a, b, c = pts[list(tri)]
        n = np.cross(b - a, c - a)
        n = n / max(float(np.linalg.norm(n)), 1e-300)
        return n, float(n @ a)

    remaining = np.setdiff1d(np.arange(len(pts)), simplex)
    out_eps = 1e-8 * scale
    while len(remaining):
        fids = list(faces)
        planes = [plane(faces[f]) for f in fids]
        n = np.asarray([p[0] for p in planes])
        off = np.asarray([p[1] for p in planes])
        dist = pts[remaining] @ n.T - off  # (P, F)
        best = dist.max(axis=1)
        keep = best > out_eps
        remaining, dist, best = remaining[keep], dist[keep], best[keep]
        if not len(remaining):
            break
        row = int(np.argmax(best))
        p = int(remaining[row])
        start = fids[int(np.argmax(dist[row]))]
        visible = {start}
        stack = [start]
        while stack:
            a, b, c = faces[stack.pop()]
            for e in ((b, a), (c, b), (a, c)):
                nb = edge_face.get(e)
                if nb is None or nb in visible:
                    continue
                nn, no = plane(faces[nb])
                if float(nn @ pts[p]) - no > eps:
                    visible.add(nb)
                    stack.append(nb)
        horizon = []
        for fid in visible:
            a, b, c = faces[fid]
            for e in ((a, b), (b, c), (c, a)):
                if edge_face.get((e[1], e[0])) not in visible:
                    horizon.append(e)
        for fid in visible:
            drop(fid)
        for a, b in horizon:
            add((a, b, p))
        remaining = remaining[remaining != p]
    faces_list = list(faces.values())
    arr = np.asarray(faces_list)
    used = np.unique(arr)
    remap = np.full(len(pts), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return Mesh(pts[used], remap[arr])


def _fps(points: np.ndarray, k: int) -> np.ndarray:
    """Deterministic farthest-point sampling seeds (start: the lowest-x/y/z point)."""
    start = int(np.lexsort((points[:, 2], points[:, 1], points[:, 0]))[0])
    chosen = [start]
    d = np.linalg.norm(points - points[start], axis=1)
    for _ in range(1, k):
        nxt = int(np.argmax(d))
        chosen.append(nxt)
        d = np.minimum(d, np.linalg.norm(points - points[nxt], axis=1))
    return points[chosen].copy()


def surface_samples(mesh: Mesh, count: int, seed: int = 0) -> np.ndarray:
    """`count` area-uniform points on the mesh surface (seeded), plus every vertex."""
    tri = mesh.vertices[mesh.faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(tri), size=count, p=area / area.sum())
    u, v = rng.random(count), rng.random(count)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    t = tri[pick]
    pts = t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])
    return np.concatenate([mesh.vertices, pts])


def decompose(mesh: Mesh, max_parts: int = 16, iterations: int = 30) -> list[Mesh]:
    """Approximate convex decomposition: k-means over surface samples, one hull per cluster.

    The mesh surface is sampled uniformly by area (plus its vertices), the samples are
    clustered (farthest-point seeds, Lloyd iterations), and each cluster's points are
    hulled. Clusters stay local to one patch of surface, so a concave shell (a mug wall,
    an L block) becomes several thin hulls instead of one hull that fills its cavity.
    Clusters too flat to hull merge into their nearest neighbour. Deterministic.
    """
    k = max(1, int(max_parts))
    pts = surface_samples(mesh, max(4000, 300 * k))
    centers = _fps(pts, min(k, len(pts)))
    labels = np.zeros(len(pts), dtype=np.int64)
    for _ in range(iterations):
        labels = np.argmin(((pts[:, None, :] - centers[None]) ** 2).sum(-1), axis=1)
        for j in range(len(centers)):
            sel = labels == j
            if sel.any():
                centers[j] = pts[sel].mean(0)
    pending = [pts[labels == j] for j in range(len(centers)) if (labels == j).any()]
    hulls: list[Mesh] = []
    while pending:
        group = pending.pop(0)
        try:
            hulls.append(convex_hull(group))
        except MeshError:
            if not pending and not hulls:
                raise
            c = group.mean(0)
            if pending:
                j = int(np.argmin([np.linalg.norm(g.mean(0) - c) for g in pending]))
                pending[j] = np.concatenate([pending[j], group])
            else:
                hulls.append(convex_hull(np.concatenate([hulls.pop().vertices, group])))
    return hulls


# --------------------------------------------------------------------------- file IO


def _read_obj(path: Path) -> Mesh:
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    for raw in path.read_text(errors="replace").splitlines():
        parts = raw.split()
        if not parts:
            continue
        if parts[0] == "v":
            verts.append([float(x) for x in parts[1:4]])
        elif parts[0] == "f":
            idx = []
            for tok in parts[1:]:
                i = int(tok.split("/")[0])
                idx.append(i - 1 if i > 0 else len(verts) + i)
            faces.extend([idx[0], idx[j], idx[j + 1]] for j in range(1, len(idx) - 1))
    if not verts or not faces:
        raise MeshError(f"{path}: no vertices / faces")
    return Mesh(np.asarray(verts), np.asarray(faces))


def _weld(tris: np.ndarray, decimals: int = 9) -> Mesh:
    flat = np.round(tris.reshape(-1, 3), decimals)
    verts, inverse = np.unique(flat, axis=0, return_inverse=True)
    return Mesh(verts, inverse.reshape(-1, 3))


def _read_stl(path: Path) -> Mesh:
    data = path.read_bytes()
    if len(data) >= 84:
        (count,) = struct.unpack_from("<I", data, 80)
        if 84 + count * 50 == len(data):
            dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            rec = np.frombuffer(data, dtype=dt, count=count, offset=84)
            return _weld(rec["v"].astype(np.float64))
    text = data.decode(errors="replace")
    pts = [
        [float(x) for x in line.split()[1:4]]
        for line in text.splitlines()
        if line.strip().startswith("vertex")
    ]
    if not pts or len(pts) % 3:
        raise MeshError(f"{path}: not a binary or ASCII STL")
    return _weld(np.asarray(pts).reshape(-1, 3, 3))


_GLTF_COMPONENT = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_GLTF_COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _read_glb(path: Path) -> Mesh:
    data = path.read_bytes()
    magic, version, _length = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2:
        raise MeshError(f"{path}: not a glTF 2.0 binary (.glb)")
    offset, doc, binary = 12, None, b""
    while offset < len(data):
        size, kind = struct.unpack_from("<II", data, offset)
        chunk = data[offset + 8 : offset + 8 + size]
        if kind == 0x4E4F534A:
            doc = json.loads(chunk)
        elif kind == 0x004E4942:
            binary = chunk
        offset += 8 + size
    if doc is None:
        raise MeshError(f"{path}: GLB has no JSON chunk")

    def accessor(i: int) -> np.ndarray:
        acc = doc["accessors"][i]
        view = doc["bufferViews"][acc["bufferView"]]
        dtype = np.dtype(_GLTF_COMPONENT[acc["componentType"]])
        n = _GLTF_COUNT[acc["type"]]
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        arr = np.frombuffer(binary, dtype=dtype, count=acc["count"] * n, offset=start)
        return arr.reshape(acc["count"], n) if n > 1 else arr

    parts = []
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if prim.get("mode", 4) != 4:
                continue
            verts = accessor(prim["attributes"]["POSITION"]).astype(np.float64)
            if "indices" in prim:
                faces = accessor(prim["indices"]).astype(np.int64).reshape(-1, 3)
            else:
                faces = np.arange(len(verts)).reshape(-1, 3)
            parts.append(Mesh(verts, faces))
    if not parts:
        raise MeshError(f"{path}: GLB holds no triangle primitives")
    return merge_meshes(parts)


def _read_usda(path: Path) -> Mesh:
    import re

    text = path.read_text(errors="replace")

    def array(name: str) -> str:
        m = re.search(rf"{name}\s*=\s*\[(.*?)\]\s*(?:\n|$)", text, re.S)
        if not m:
            raise MeshError(f"{path}: no `{name}` array (binary .usd needs usd-core)")
        return m.group(1)

    nums = [float(x) for x in re.findall(r"[-+0-9.eE]+", array(r"point3f\[\]\s+points"))]
    counts = [int(x) for x in re.findall(r"\d+", array(r"int\[\]\s+faceVertexCounts"))]
    idx = [int(x) for x in re.findall(r"\d+", array(r"int\[\]\s+faceVertexIndices"))]
    faces, k = [], 0
    for c in counts:
        poly = idx[k : k + c]
        faces.extend([poly[0], poly[j], poly[j + 1]] for j in range(1, c - 1))
        k += c
    return Mesh(np.asarray(nums).reshape(-1, 3), np.asarray(faces))


def load_mesh(path: Path) -> Mesh:
    """Read `.obj` / `.stl` / `.glb` / `.usda` (text) into a triangle mesh."""
    path = Path(path)
    suffix = path.suffix.lower().lstrip(".")
    readers = {"obj": _read_obj, "stl": _read_stl, "glb": _read_glb, "usda": _read_usda}
    if suffix not in readers:
        raise MeshError(f"{path}: unsupported mesh format {suffix!r} (one of {MESH_FORMATS})")
    try:
        return readers[suffix](path)
    except MeshError:
        raise
    except (ValueError, KeyError, IndexError, struct.error) as exc:
        raise MeshError(f"{path}: cannot parse {suffix}: {exc}") from exc


def write_obj(mesh: Mesh, path: Path, *, header: str | None = None) -> None:
    lines = [f"# {header}"] if header else []
    lines += [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in mesh.vertices.tolist()]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in mesh.faces.tolist()]
    Path(path).write_text("\n".join(lines) + "\n")


def write_stl(mesh: Mesh, path: Path) -> None:
    tri = mesh.vertices[mesh.faces].astype(np.float32)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec = np.zeros(len(tri), dtype=dt)
    rec["n"], rec["v"] = n, tri
    header = b"chamber.generate binary STL".ljust(80, b" ")
    Path(path).write_bytes(header + struct.pack("<I", len(tri)) + rec.tobytes())


def write_glb(mesh: Mesh, path: Path) -> None:
    verts = mesh.vertices.astype("<f4")
    idx = mesh.faces.astype("<u4").reshape(-1)
    vb, ib = verts.tobytes(), idx.tobytes()
    doc = {
        "asset": {"version": "2.0", "generator": "chamber.generate.mesh_collision"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
        "buffers": [{"byteLength": len(vb) + len(ib)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(vb), "target": 34962},
            {"buffer": 0, "byteOffset": len(vb), "byteLength": len(ib), "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(verts),
                "type": "VEC3",
                "min": verts.min(0).tolist(),
                "max": verts.max(0).tolist(),
            },
            {"bufferView": 1, "componentType": 5125, "count": len(idx), "type": "SCALAR"},
        ],
    }
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    bin_ = vb + ib
    bin_ += b"\0" * (-len(bin_) % 4)
    body = struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(bin_), 0x004E4942)
    body += bin_
    Path(path).write_bytes(struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body)


# --------------------------------------------------------------------------- pipeline


def process_mesh_asset(
    src: Path,
    out_dir: Path,
    *,
    strategy: CollisionStrategy = "convex_hull",
    max_hulls: int = 16,
    scale: float | list[float] = 1.0,
) -> dict[str, Any]:
    """Recentre, measure and hull one mesh; write the files; return the collision record.

    Raises `MeshError` when the mesh has no volume or no valid hull can be built.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mesh = load_mesh(src).scaled(scale)
    lo, hi = mesh.bounds
    center = (lo + hi) / 2
    mesh = mesh.translated(-center)
    metrics = mesh_metrics(mesh)
    if metrics["watertight"] and metrics["volume_m3"] < 0:
        mesh = mesh.flipped()
        metrics = mesh_metrics(mesh)
    if min(metrics["extents"]) <= 0:
        raise MeshError(f"{src}: zero-thickness mesh (extents {metrics['extents']})")
    hulls = decompose(mesh, max_hulls) if strategy == "decompose" else [convex_hull(mesh.vertices)]
    hull_files, hull_info = [], []
    for i, hull in enumerate(hulls):
        hm = mesh_metrics(hull)
        if not (hm["watertight"] and hm["winding_consistent"] and hm["volume_m3"] > 0):
            raise MeshError(f"{src}: hull {i} is not a closed positive-volume mesh: {hm}")
        name = f"hull_{i:03d}.obj"
        write_obj(hull, out_dir / name, header=f"convex hull {i} of {Path(src).name}")
        hull_files.append(name)
        hull_info.append(
            {
                "file": name,
                "vertices": hm["vertices"],
                "faces": hm["faces"],
                "volume_m3": hm["volume_m3"],
            }
        )
    write_obj(mesh, out_dir / "visual.obj", header=f"recentred visual mesh of {Path(src).name}")
    hull_volume = sum(h["volume_m3"] for h in hull_info)
    single = signed_volume(convex_hull(mesh.vertices))
    vol = metrics["volume_m3"]
    record = {
        "source": Path(src).name,
        "strategy": strategy,
        "scale": scale,
        "recentre_offset": [round(float(-c), 9) for c in center],
        "visual": "visual.obj",
        "mesh": metrics,
        "hulls": hull_info,
        "hull_files": hull_files,
        "hull_count": len(hull_files),
        "hull_volume_m3": round(hull_volume, 12),
        "single_hull_volume_m3": round(single, 12),
        # How much empty space the collision geometry adds over the real mesh (1 = exact).
        "hull_to_mesh_volume_ratio": round(hull_volume / vol, 4) if vol > 0 else None,
        "single_hull_to_mesh_volume_ratio": round(single / vol, 4) if vol > 0 else None,
        "half_extents": [round(e / 2, 9) for e in metrics["extents"]],
    }
    (out_dir / COLLISION_RECORD).write_text(json.dumps(record, indent=2) + "\n")
    return record


__all__ = [
    "COLLISION_RECORD",
    "MESH_FORMATS",
    "CollisionStrategy",
    "Mesh",
    "MeshError",
    "convex_hull",
    "decompose",
    "load_mesh",
    "merge_meshes",
    "mesh_metrics",
    "process_mesh_asset",
    "signed_volume",
    "surface_area",
    "write_glb",
    "write_obj",
    "write_stl",
]
