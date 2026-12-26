"""Engine-neutral triangle-mesh checks: STL I/O, watertightness, genus, volume (stdlib only).

Every build engine (Blender, a CAD kernel, a B-rep CLI, a path tracer) reports its own
mesh checks in its own format; graders and `BuildEngineTool`s re-check the exported file
here instead, so one verifier works for every engine. The module imports nothing but the
stdlib, so a task can vendor it verbatim into `verify/` for a minimal verifier image.

A mesh is `vertices` (xyz tuples) plus `faces` (vertex-index triples). STL files are
welded by exact coordinates (rounded to `WELD_DIGITS` decimals) on load.
"""

import math
import struct
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

Vec = tuple[float, float, float]
Face = tuple[int, int, int]
WELD_DIGITS = 6


@dataclass(frozen=True)
class MeshReport:
    """Topology and geometry of one triangle mesh.

    `watertight`: no boundary or non-manifold edges and a consistent winding (every edge
    is used exactly twice, once in each direction). `genus` is summed over the closed
    components (`V - E + F = 2 * components - 2 * genus`); `volume` is the signed
    divergence-theorem volume (positive for outward-facing triangles).
    """

    vertices: int
    faces: int
    edges: int
    boundary_edges: int
    non_manifold_edges: int
    inconsistent_edges: int
    components: int
    genus: int
    volume: float
    area: float
    bbox_min: Vec
    bbox_max: Vec

    @property
    def watertight(self) -> bool:
        return (
            self.faces > 0
            and self.boundary_edges == 0
            and self.non_manifold_edges == 0
            and self.inconsistent_edges == 0
        )

    @property
    def size(self) -> Vec:
        lo, hi = self.bbox_min, self.bbox_max
        return (hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])

    def as_dict(self) -> dict[str, object]:
        return {
            "vertices": self.vertices,
            "faces": self.faces,
            "edges": self.edges,
            "boundary_edges": self.boundary_edges,
            "non_manifold_edges": self.non_manifold_edges,
            "inconsistent_edges": self.inconsistent_edges,
            "components": self.components,
            "genus": self.genus,
            "volume": round(self.volume, 9),
            "area": round(self.area, 9),
            "bbox_min": [round(v, 9) for v in self.bbox_min],
            "bbox_max": [round(v, 9) for v in self.bbox_max],
            "watertight": self.watertight,
        }


def _sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a: Vec, b: Vec) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _components(n: int, faces: Sequence[Face]) -> int:
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    used: set[int] = set()
    for a, b, c in faces:
        used |= {a, b, c}
        for x, y in ((a, b), (b, c)):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[rx] = ry
    return len({find(i) for i in used})


def check_mesh(vertices: Sequence[Vec], faces: Sequence[Face]) -> MeshReport:
    """Topology and geometry of `(vertices, faces)`; degenerate faces are dropped."""
    faces = [f for f in faces if len({f[0], f[1], f[2]}) == 3]
    directed: dict[tuple[int, int], int] = defaultdict(int)
    for a, b, c in faces:
        for e in ((a, b), (b, c), (c, a)):
            directed[e] += 1
    undirected: dict[tuple[int, int], int] = defaultdict(int)
    for (a, b), n in directed.items():
        undirected[(min(a, b), max(a, b))] += n
    boundary = sum(1 for n in undirected.values() if n == 1)
    non_manifold = sum(1 for n in undirected.values() if n > 2)
    inconsistent = sum(
        1
        for (a, b), n in undirected.items()
        if n == 2 and (directed.get((a, b), 0) != 1 or directed.get((b, a), 0) != 1)
    )
    used = sorted({i for f in faces for i in f})
    components = _components(len(vertices), faces) if faces else 0
    euler = len(used) - len(undirected) + len(faces)
    genus = max(0, (2 * components - euler) // 2) if boundary == 0 else 0
    volume = area = 0.0
    for a, b, c in faces:
        pa, pb, pc = vertices[a], vertices[b], vertices[c]
        volume += (
            pa[0] * (pb[1] * pc[2] - pb[2] * pc[1])
            - pa[1] * (pb[0] * pc[2] - pb[2] * pc[0])
            + pa[2] * (pb[0] * pc[1] - pb[1] * pc[0])
        ) / 6.0
        n = _cross(_sub(pb, pa), _sub(pc, pa))
        area += math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2) / 2.0
    pts = [vertices[i] for i in used] or [(0.0, 0.0, 0.0)]
    lo = (min(p[0] for p in pts), min(p[1] for p in pts), min(p[2] for p in pts))
    hi = (max(p[0] for p in pts), max(p[1] for p in pts), max(p[2] for p in pts))
    return MeshReport(
        vertices=len(used),
        faces=len(faces),
        edges=len(undirected),
        boundary_edges=boundary,
        non_manifold_edges=non_manifold,
        inconsistent_edges=inconsistent,
        components=components,
        genus=genus,
        volume=volume,
        area=area,
        bbox_min=lo,
        bbox_max=hi,
    )


def stl_bytes(vertices: Sequence[Vec], faces: Iterable[Face], name: str = "chamber") -> bytes:
    """A binary STL of the mesh (normals from the winding)."""
    faces = list(faces)
    header = name.encode("ascii", "replace")[:80].ljust(80, b" ")
    out = bytearray(header + struct.pack("<I", len(faces)))
    for a, b, c in faces:
        pa, pb, pc = vertices[a], vertices[b], vertices[c]
        n = _cross(_sub(pb, pa), _sub(pc, pa))
        length = math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2) or 1.0
        out += struct.pack("<3f", n[0] / length, n[1] / length, n[2] / length)
        out += struct.pack("<9f", *pa, *pb, *pc)
        out += b"\x00\x00"
    return bytes(out)


def _triangles(data: bytes) -> list[tuple[Vec, Vec, Vec]]:
    if len(data) >= 84:
        (count,) = struct.unpack_from("<I", data, 80)
        if 84 + 50 * count == len(data):
            tris = []
            for i in range(count):
                v = struct.unpack_from("<9f", data, 84 + 50 * i + 12)
                tris.append(((v[0], v[1], v[2]), (v[3], v[4], v[5]), (v[6], v[7], v[8])))
            return tris
    text = data.decode("ascii", "replace")
    if not text.lstrip().startswith("solid"):
        raise ValueError("not an STL file (neither binary nor ASCII)")
    verts = [
        tuple(float(x) for x in line.split()[1:4])
        for line in text.splitlines()
        if line.strip().startswith("vertex")
    ]
    if len(verts) % 3:
        raise ValueError("ASCII STL has a partial facet")
    return [(verts[i], verts[i + 1], verts[i + 2]) for i in range(0, len(verts), 3)]  # type: ignore[misc]


def read_stl(data: bytes) -> tuple[list[Vec], list[Face]]:
    """Parse a binary or ASCII STL and weld its vertices."""
    index: dict[Vec, int] = {}
    vertices: list[Vec] = []
    faces: list[Face] = []
    for tri in _triangles(data):
        ids = []
        for p in tri:
            key = (round(p[0], WELD_DIGITS), round(p[1], WELD_DIGITS), round(p[2], WELD_DIGITS))
            if key not in index:
                index[key] = len(vertices)
                vertices.append(key)
            ids.append(index[key])
        faces.append((ids[0], ids[1], ids[2]))
    return vertices, faces


def check_stl(path: str | Path) -> MeshReport:
    """`check_mesh` of an STL file."""
    return check_mesh(*read_stl(Path(path).read_bytes()))


__all__ = [
    "WELD_DIGITS",
    "MeshReport",
    "check_mesh",
    "check_stl",
    "read_stl",
    "stl_bytes",
]
