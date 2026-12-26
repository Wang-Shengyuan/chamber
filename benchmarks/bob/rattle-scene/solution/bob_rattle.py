"""The revolved-object family: a baby rattle (stdlib only; vendored into task solutions).

A rattle is one lathe-turned solid: a knob at the bottom, a straight handle, and a
spherical bulb on top, revolved about the z axis (bottom at z = 0). `rattle_mesh` returns
one closed, consistently wound, genus-0 triangle mesh; `render_preview` draws a shaded
orthographic side view with a z-buffer (a stand-in for Bob's path-traced render).
"""

import json
import math
from dataclasses import asdict, dataclass

try:  # Chamber installed: the shared helpers.
    from chamber.sdk.mesh import stl_bytes
    from chamber.sdk.png import encode_png
except ImportError:  # Vendored next to copies of `chamber.sdk.mesh` / `chamber.sdk.png`.
    from chamber_mesh import stl_bytes  # type: ignore[no-redef]
    from chamber_png import encode_png  # type: ignore[no-redef]

Vec = tuple[float, float, float]


@dataclass(frozen=True)
class RattleSpec:
    height_mm: float
    bulb_diameter_mm: float
    handle_diameter_mm: float
    image_width: int = 128
    image_height: int = 96
    segments: int = 32

    def __post_init__(self) -> None:
        if not 0 < self.handle_diameter_mm < self.bulb_diameter_mm < self.height_mm:
            raise ValueError("need 0 < handle diameter < bulb diameter < height")

    def to_json(self) -> str:
        data = {k: v for k, v in asdict(self).items() if k != "segments"}
        return json.dumps({"units": "mm", **data}, indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "RattleSpec":
        data = json.loads(text)
        return cls(
            height_mm=float(data["height_mm"]),
            bulb_diameter_mm=float(data["bulb_diameter_mm"]),
            handle_diameter_mm=float(data["handle_diameter_mm"]),
            image_width=int(data.get("image_width", 128)),
            image_height=int(data.get("image_height", 96)),
        )


def profile(spec: RattleSpec, arc_samples: int = 12) -> list[tuple[float, float]]:
    """`(radius, z)` of the lathe profile, bottom pole to top pole (both on the axis)."""
    h, big, rh = spec.height_mm, spec.bulb_diameter_mm / 2, spec.handle_diameter_mm / 2
    knob = rh * 1.4
    centre = h - big
    neck = centre - math.sqrt(big * big - rh * rh)
    points = [(0.0, 0.0), (knob, 0.0), (knob, 0.06 * h), (rh, 0.1 * h), (rh, neck)]
    start = -math.acos(rh / big)
    for k in range(1, arc_samples):
        phi = start + (math.pi / 2 - start) * k / arc_samples
        points.append((big * math.cos(phi), centre + big * math.sin(phi)))
    return [*points, (0.0, h)]


def rattle_mesh(spec: RattleSpec) -> tuple[list[Vec], list[tuple[int, int, int]]]:
    """The watertight rattle: the profile revolved in `segments` steps (outward winding)."""
    prof = profile(spec)
    s = spec.segments
    rings = prof[1:-1]
    vertices: list[Vec] = [(0.0, 0.0, prof[0][1])]
    for r, z in rings:
        for k in range(s):
            a = 2 * math.pi * k / s
            vertices.append((r * math.cos(a), r * math.sin(a), z))
    top = len(vertices)
    vertices.append((0.0, 0.0, prof[-1][1]))

    def v(ring: int, k: int) -> int:
        return 1 + ring * s + k % s

    faces: list[tuple[int, int, int]] = []
    for k in range(s):
        faces.append((0, v(0, k + 1), v(0, k)))  # bottom fan, -z
        for ring in range(len(rings) - 1):
            a, b = v(ring, k), v(ring, k + 1)
            c, d = v(ring + 1, k + 1), v(ring + 1, k)
            faces += [(a, b, c), (a, c, d)]
        last = len(rings) - 1
        faces.append((top, v(last, k), v(last, k + 1)))  # top fan, +z
    return vertices, faces


def rattle_stl(spec: RattleSpec) -> bytes:
    return stl_bytes(*rattle_mesh(spec), name="chamber rattle")


def render_preview(
    vertices: list[Vec], faces: list[tuple[int, int, int]], width: int, height: int
) -> bytes:
    """An RGB PNG: orthographic view from -y (x right, z up), Lambert-shaded, z-buffered."""
    xs = [p[0] for p in vertices]
    zs = [p[2] for p in vertices]
    span = max(max(xs) - min(xs), max(zs) - min(zs)) * 1.15 or 1.0
    cx, cz = (max(xs) + min(xs)) / 2, (max(zs) + min(zs)) / 2
    scale = min(width, height) / span
    light = (-0.4, -0.8, 0.45)
    norm = math.sqrt(sum(c * c for c in light))
    light = (light[0] / norm, light[1] / norm, light[2] / norm)
    depth = [math.inf] * (width * height)
    pixels = bytearray(bytes((238, 236, 230)) * (width * height))

    def screen(p: Vec) -> tuple[float, float]:
        return (width / 2 + (p[0] - cx) * scale, height / 2 - (p[2] - cz) * scale)

    for a, b, c in faces:
        pa, pb, pc = vertices[a], vertices[b], vertices[c]
        u = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2])
        w = (pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2])
        n = (u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0])
        length = math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2)
        if length == 0 or n[1] >= 0:  # Degenerate or facing away from the -y camera.
            continue
        shade = max(0.0, (n[0] * light[0] + n[1] * light[1] + n[2] * light[2]) / length)
        level = 0.25 + 0.75 * shade
        color = bytes((int(214 * level), int(96 * level), int(72 * level)))
        (x0, y0), (x1, y1), (x2, y2) = screen(pa), screen(pb), screen(pc)
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if area == 0:
            continue
        for py in range(max(0, int(min(y0, y1, y2))), min(height, int(max(y0, y1, y2)) + 1)):
            for px in range(max(0, int(min(x0, x1, x2))), min(width, int(max(x0, x1, x2)) + 1)):
                sx, sy = px + 0.5, py + 0.5
                l1 = ((x1 - sx) * (y2 - sy) - (x2 - sx) * (y1 - sy)) / area
                l2 = ((x2 - sx) * (y0 - sy) - (x0 - sx) * (y2 - sy)) / area
                l3 = 1.0 - l1 - l2
                if min(l1, l2, l3) < 0:
                    continue
                d = l1 * pa[1] + l2 * pb[1] + l3 * pc[1]
                i = py * width + px
                if d < depth[i]:
                    depth[i] = d
                    pixels[3 * i : 3 * i + 3] = color
    return encode_png(width, height, bytes(pixels), 3)


__all__ = ["RattleSpec", "profile", "rattle_mesh", "rattle_stl", "render_preview"]
