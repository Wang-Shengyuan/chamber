"""The spur-gear part family (stdlib only; vendored verbatim into task solutions).

A gear is `teeth` trapezoidal teeth on a disc of `thickness_mm`, with a centred `bore_mm`
through hole: tip radius `module * (teeth / 2 + 1)`, root radius `module * (teeth / 2 -
1.25)` (the ISO 53 addendum / dedendum). `gear_mesh` extrudes the tooth outline and the
bore into one closed, consistently wound, genus-1 triangle mesh, centred on the z axis
with its bottom face at z = 0.
"""

import json
import math
from dataclasses import asdict, dataclass

try:  # Chamber installed: the shared mesh helpers.
    from chamber.sdk.mesh import stl_bytes
except ImportError:  # Vendored next to a copy of `chamber.sdk.mesh`.
    from chamber_mesh import stl_bytes  # type: ignore[no-redef]

# Fractions of one tooth period: root land, rising flank, tip land, falling flank, root.
PROFILE = ((0.0, "root"), (0.2, "root"), (0.35, "tip"), (0.65, "tip"), (0.8, "root"))


@dataclass(frozen=True)
class GearSpec:
    teeth: int
    module_mm: float
    thickness_mm: float
    bore_mm: float

    def __post_init__(self) -> None:
        if self.teeth < 6:
            raise ValueError("a spur gear needs at least 6 teeth")
        if not 0 < self.bore_mm < 2 * self.root_radius:
            raise ValueError("the bore must fit inside the root circle")

    @property
    def tip_radius(self) -> float:
        return self.module_mm * (self.teeth / 2 + 1)

    @property
    def root_radius(self) -> float:
        return self.module_mm * (self.teeth / 2 - 1.25)

    @property
    def outer_diameter(self) -> float:
        return 2 * self.tip_radius

    def to_json(self) -> str:
        return json.dumps({"units": "mm", **asdict(self)}, indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "GearSpec":
        data = json.loads(text)
        return cls(
            teeth=int(data["teeth"]),
            module_mm=float(data["module_mm"]),
            thickness_mm=float(data["thickness_mm"]),
            bore_mm=float(data["bore_mm"]),
        )


def outline(spec: GearSpec) -> list[tuple[float, float]]:
    """`(angle, radius)` of the tooth outline, counter-clockwise from angle 0."""
    period = 2 * math.pi / spec.teeth
    radius = {"root": spec.root_radius, "tip": spec.tip_radius}
    return [
        (k * period + frac * period, radius[kind])
        for k in range(spec.teeth)
        for frac, kind in PROFILE
    ]


def gear_mesh(
    spec: GearSpec,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    """The watertight gear: `(vertices, faces)` in millimetres, outward-facing triangles."""
    ring = outline(spec)
    n, h, rb = len(ring), spec.thickness_mm, spec.bore_mm / 2
    vertices: list[tuple[float, float, float]] = []
    for z in (0.0, h):
        vertices += [(r * math.cos(a), r * math.sin(a), z) for a, r in ring]
        vertices += [(rb * math.cos(a), rb * math.sin(a), z) for a, _ in ring]

    def ob(i: int) -> int:
        return i % n

    def ib(i: int) -> int:
        return n + i % n

    def ot(i: int) -> int:
        return 2 * n + i % n

    def it(i: int) -> int:
        return 3 * n + i % n

    faces: list[tuple[int, int, int]] = []
    for i in range(n):
        j = i + 1
        faces += [(it(i), ot(i), ot(j)), (it(i), ot(j), it(j))]  # top, +z
        faces += [(ib(i), ob(j), ob(i)), (ib(i), ib(j), ob(j))]  # bottom, -z
        faces += [(ob(i), ob(j), ot(j)), (ob(i), ot(j), ot(i))]  # outer wall
        faces += [(ib(i), it(j), ib(j)), (ib(i), it(i), it(j))]  # bore wall
    return vertices, faces


def gear_stl(spec: GearSpec) -> bytes:
    return stl_bytes(*gear_mesh(spec), name=f"chamber spur gear z={spec.teeth}")


__all__ = ["PROFILE", "GearSpec", "gear_mesh", "gear_stl", "outline"]
