"""The bolted-flange part family (stdlib only; vendored verbatim into task solutions).

A flange is a disc of `outer_diameter_mm` and `thickness_mm` with a centred `bore_mm`
through hole and `bolt_count` bolt holes of `bolt_hole_mm` on a `bolt_circle_mm` pitch
circle, the first one on +x: what this CadQuery program builds::

    cq.Workplane("XY").circle(R).extrude(t)
      .faces(">Z").workplane().hole(bore)
      .faces(">Z").workplane().polarArray(pitch / 2, 0, 360, n).hole(bolt)

`flange_mesh` is the pure-Python reference: one closed, consistently wound triangle mesh of
genus `bolt_count + 1`, on the z axis with its bottom face at z = 0. Each face is split
into `bolt_count` annular wedges, one bolt hole per wedge; a wedge is star-shaped from its
hole centre, so the face between the wedge outline and the hole is one triangle strip.
Vertices are keyed by topology (not coordinates), so neighbouring wedges share edges
exactly.
"""

import json
import math
from dataclasses import asdict, dataclass

try:  # Chamber installed: the shared mesh helpers.
    from chamber.sdk.mesh import stl_bytes
except ImportError:  # Vendored next to a copy of `chamber.sdk.mesh`.
    from chamber_mesh import stl_bytes  # type: ignore[no-redef]

Vec = tuple[float, float, float]
Face = tuple[int, int, int]


@dataclass(frozen=True)
class FlangeSpec:
    outer_diameter_mm: float
    thickness_mm: float
    bore_mm: float
    bolt_count: int
    bolt_circle_mm: float
    bolt_hole_mm: float

    def __post_init__(self) -> None:
        big, bore, pitch, hole = (
            self.outer_diameter_mm / 2,
            self.bore_mm / 2,
            self.bolt_circle_mm / 2,
            self.bolt_hole_mm / 2,
        )
        if self.bolt_count < 3 or self.thickness_mm <= 0 or hole <= 0:
            raise ValueError("a flange needs >= 3 bolt holes and a positive thickness")
        if not (0 < bore < pitch - hole and pitch + hole < big):
            raise ValueError("the bolt holes must sit between the bore and the rim")
        if pitch * math.sin(math.pi / self.bolt_count) <= hole:
            raise ValueError("neighbouring bolt holes overlap")
        if math.acos(bore / pitch) <= math.pi / self.bolt_count:
            raise ValueError("the bore is too large for this many bolt holes")

    def to_json(self) -> str:
        return json.dumps({"units": "mm", **asdict(self)}, indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "FlangeSpec":
        data = json.loads(text)
        return cls(
            outer_diameter_mm=float(data["outer_diameter_mm"]),
            thickness_mm=float(data["thickness_mm"]),
            bore_mm=float(data["bore_mm"]),
            bolt_count=int(data["bolt_count"]),
            bolt_circle_mm=float(data["bolt_circle_mm"]),
            bolt_hole_mm=float(data["bolt_hole_mm"]),
        )


def flange_mesh(
    spec: FlangeSpec, *, arc: int = 8, radial: int = 6, outer: int = 16
) -> tuple[list[Vec], list[Face]]:
    """The watertight flange: `(vertices, faces)` in millimetres, outward-facing triangles.

    `arc`, `radial` and `outer` are the points per wedge on the bore arc, each radial edge
    and the rim arc (they also set the bolt-hole polygon: one point per outline point).
    """
    n, t = spec.bolt_count, spec.thickness_mm
    big, bore = spec.outer_diameter_mm / 2, spec.bore_mm / 2
    pitch, hole = spec.bolt_circle_mm / 2, spec.bolt_hole_mm / 2
    half = math.pi / n

    def point(key: tuple) -> tuple[float, float]:
        kind = key[0]
        if kind == "bore":
            a = 2 * math.pi * key[1] / (n * arc) - half
            return bore * math.cos(a), bore * math.sin(a)
        if kind == "rim":
            a = 2 * math.pi * key[1] / (n * outer) - half
            return big * math.cos(a), big * math.sin(a)
        if kind == "edge":
            a, r = 2 * math.pi * key[1] / n - half, bore + (big - bore) * key[2] / radial
            return r * math.cos(a), r * math.sin(a)
        raise KeyError(key)

    def wedge(k: int) -> list[tuple]:
        """Wedge `k`'s outline keys, counter-clockwise, starting on its bore corner."""
        nb, nr = n * arc, n * outer
        keys: list[tuple] = [("bore", k * arc % nb)]
        keys += [("edge", k, i) for i in range(1, radial)]
        keys += [("rim", (k * outer + i) % nr) for i in range(outer)]
        keys += [("rim", (k + 1) * outer % nr)]
        keys += [("edge", (k + 1) % n, i) for i in range(radial - 1, 0, -1)]
        keys += [("bore", ((k + 1) * arc - i) % nb) for i in range(arc)]
        return keys

    index: dict[tuple, int] = {}
    vertices: list[Vec] = []

    def vid(key: tuple, xy: tuple[float, float], z: float) -> int:
        full = (*key, z)
        if full not in index:
            index[full] = len(vertices)
            vertices.append((xy[0], xy[1], z))
        return index[full]

    faces: list[Face] = []
    for k in range(n):
        cx, cy = pitch * math.cos(2 * math.pi * k / n), pitch * math.sin(2 * math.pi * k / n)
        outline = wedge(k)
        coords = [point(key) for key in outline]
        ring = []
        for x, y in coords:
            phi = math.atan2(y - cy, x - cx)
            ring.append((cx + hole * math.cos(phi), cy + hole * math.sin(phi)))
        m = len(outline)
        ob = [vid(key, xy, 0.0) for key, xy in zip(outline, coords, strict=True)]
        ot = [vid(key, xy, t) for key, xy in zip(outline, coords, strict=True)]
        hb = [vid(("hole", k, j), xy, 0.0) for j, xy in enumerate(ring)]
        ht = [vid(("hole", k, j), xy, t) for j, xy in enumerate(ring)]
        for i in range(m):
            j = (i + 1) % m
            faces += [(ht[i], ot[i], ot[j]), (ht[i], ot[j], ht[j])]  # top, +z
            faces += [(hb[i], ob[j], ob[i]), (hb[i], hb[j], ob[j])]  # bottom, -z
            faces += [(hb[i], ht[j], hb[j]), (hb[i], ht[i], ht[j])]  # bolt-hole wall
    for kind, count in (("rim", n * outer), ("bore", n * arc)):
        for i in range(count):
            a, b = (kind, i), (kind, (i + 1) % count)
            a0, b0 = vid(a, point(a), 0.0), vid(b, point(b), 0.0)
            a1, b1 = vid(a, point(a), t), vid(b, point(b), t)
            if kind == "rim":
                faces += [(a0, b0, b1), (a0, b1, a1)]  # outward
            else:
                faces += [(a0, b1, b0), (a0, a1, b1)]  # into the bore
    return vertices, faces


def flange_stl(spec: FlangeSpec) -> bytes:
    return stl_bytes(*flange_mesh(spec), name=f"chamber flange {spec.bolt_count}-bolt")


__all__ = ["FlangeSpec", "flange_mesh", "flange_stl"]
