"""Grade the Sculta gear: re-check the agent's `gear.stl` against the read-only spec.

The mesh is re-checked with `chamber.sdk.mesh` (`ctx.mesh`), never with Sculta's own report.
Sub-scores in [0, 1] (`success` = all of them 1.0):

* `watertight`: every edge is shared by exactly two consistently wound triangles.
* `single_body`: one connected solid with genus 1 (the bore is the only through hole).
* `diameter_score`: tip diameter within 0.02 of `module * (teeth + 2)`.
* `thickness_score`: z extent within 0.02 of `thickness_mm`.
* `bore_score`: bore diameter (twice the smallest radius) within 0.05 of `bore_mm`.
* `teeth_score`: the number of tooth tips (vertex clusters beyond the mid radius) equals
  `teeth`.
"""

import json
import math

DIAMETER_TOL, THICKNESS_TOL, BORE_TOL = 0.02, 0.02, 0.05


def within(value: float, target: float, tol: float) -> float:
    """1.0 within `tol` (relative), falling linearly to 0.0 at 3 * `tol`."""
    err = abs(value - target) / max(abs(target), 1e-9)
    return 1.0 if err <= tol else max(0.0, 1.0 - (err - tol) / (2 * tol))


def tooth_tips(vertices, centre, mid: float, period: float) -> int:
    """Clusters of vertices beyond `mid` radius, split at angular gaps > 0.4 * period."""
    angles = sorted(
        math.atan2(y - centre[1], x - centre[0]) % (2 * math.pi)
        for x, y, _ in vertices
        if math.hypot(x - centre[0], y - centre[1]) > mid
    )
    if not angles:
        return 0
    gaps = [b - a for a, b in zip(angles, angles[1:], strict=False)]
    gaps.append(angles[0] + 2 * math.pi - angles[-1])
    return sum(1 for g in gaps if g > 0.4 * period)


def verify(ctx) -> dict[str, float]:
    spec = json.loads(ctx.input("gear_spec.json").read_text())
    mesh = ctx.mesh("gear.stl")
    teeth, module = int(spec["teeth"]), float(spec["module_mm"])
    lo, hi = mesh.bbox_min, mesh.bbox_max
    centre = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2)
    radii = [math.hypot(x - centre[0], y - centre[1]) for x, y, _ in mesh.vertices] or [0.0]
    tip, root = module * (teeth / 2 + 1), module * (teeth / 2 - 1.25)
    found = tooth_tips(mesh.vertices, centre, (tip + root) / 2, 2 * math.pi / teeth)
    ctx.note("mesh", mesh.report.as_dict() | {"teeth": found, "tip_d": 2 * max(radii)})
    one_hole = mesh.watertight and mesh.components == 1 and mesh.genus == 1
    return {
        "watertight": float(mesh.watertight),
        "single_body": float(one_hole),
        "diameter_score": within(2 * max(radii), 2 * tip, DIAMETER_TOL),
        "thickness_score": within(hi[2] - lo[2], float(spec["thickness_mm"]), THICKNESS_TOL),
        "bore_score": within(2 * min(radii), float(spec["bore_mm"]), BORE_TOL),
        "teeth_score": float(found == teeth),
    }
