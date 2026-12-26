"""Grade the CadQuery flange: the agent's `flange.stl` and `flange.py` vs. the spec.

The agent's program is parsed, never run; the mesh is re-checked with `chamber.sdk.mesh`
(`ctx.mesh`), never with CadQuery's own report. Sub-scores in [0, 1] (`success` = all of
them 1.0):

* `watertight`: every edge is shared by exactly two consistently wound triangles.
* `single_body`: one connected solid of genus `bolt_count + 1` (bore + bolt holes).
* `diameter_score`: outer diameter within 0.02 of `outer_diameter_mm`.
* `thickness_score`: z extent within 0.02 of `thickness_mm`.
* `bore_score`: bore diameter (twice the smallest radius) within 0.03 of `bore_mm`.
* `bolt_count_score`: the mid-plane section shows exactly `bolt_count` bolt holes.
* `bolt_circle_score`: their mean centre radius within 0.02 of `bolt_circle_mm / 2`
  and every centre within 0.02 of it.
* `bolt_hole_score`: their mean diameter within 0.06 of `bolt_hole_mm`.
* `code_score`: `flange.py` is Python that parses and uses CadQuery.
"""

import ast
import json
import math

DIAMETER_TOL, THICKNESS_TOL, BORE_TOL = 0.02, 0.02, 0.03
PATTERN_TOL, HOLE_TOL = 0.02, 0.06


def within(value: float, target: float, tol: float) -> float:
    """1.0 within `tol` (relative), falling linearly to 0.0 at 3 * `tol`."""
    err = abs(value - target) / max(abs(target), 1e-9)
    return 1.0 if err <= tol else max(0.0, 1.0 - (err - tol) / (2 * tol))


def section(vertices, faces, z0: float) -> list[tuple[float, float]]:
    """The points where mesh edges cross the plane z = z0."""
    points = []
    for face in faces:
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            pa, pb = vertices[a], vertices[b]
            if (pa[2] - z0) * (pb[2] - z0) < 0:
                t = (z0 - pa[2]) / (pb[2] - pa[2])
                points.append((pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1])))
    return points


def bolt_holes(points, centre, inner: float, outer: float, gap: float) -> list[tuple]:
    """Section points between radii `inner` and `outer`, clustered by angle (split at
    gaps > `gap` rad): one `(cx, cy, diameter)` per hole, from each cluster's bounding box."""
    ring = sorted(
        (math.atan2(y - centre[1], x - centre[0]) % (2 * math.pi), x, y)
        for x, y in points
        if inner < math.hypot(x - centre[0], y - centre[1]) < outer
    )
    if not ring:
        return []
    start = max(range(len(ring)), key=lambda i: (ring[i][0] - ring[i - 1][0]) % (2 * math.pi))
    ring = ring[start:] + ring[:start]
    clusters, current = [], [ring[0]]
    for prev, item in zip(ring, ring[1:], strict=False):
        if (item[0] - prev[0]) % (2 * math.pi) > gap:
            clusters.append(current)
            current = []
        current.append(item)
    clusters.append(current)
    holes = []
    for cluster in clusters:
        xs, ys = [p[1] for p in cluster], [p[2] for p in cluster]
        width, height = max(xs) - min(xs), max(ys) - min(ys)
        holes.append(((max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2, (width + height) / 2))
    return holes


def code_score(ctx) -> float:
    try:
        tree = ast.parse(ctx.text("flange.py"))
    except (OSError, SyntaxError, ValueError):
        return 0.0
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return 1.0 if "cadquery" in names else 0.0


def verify(ctx) -> dict[str, float]:
    spec = json.loads(ctx.input("flange_spec.json").read_text())
    scores = {"code_score": code_score(ctx)}
    try:
        mesh = ctx.mesh("flange.stl")
    except OSError as exc:  # The program is still graded.
        ctx.note("mesh", str(exc))
        return scores
    count = int(spec["bolt_count"])
    big, bore = float(spec["outer_diameter_mm"]) / 2, float(spec["bore_mm"]) / 2
    pitch, hole = float(spec["bolt_circle_mm"]) / 2, float(spec["bolt_hole_mm"]) / 2
    lo, hi = mesh.bbox_min, mesh.bbox_max
    centre = ((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2)
    radii = [math.hypot(x - centre[0], y - centre[1]) for x, y, _ in mesh.vertices] or [0.0]
    solid = mesh.watertight and mesh.components == 1 and mesh.genus == count + 1
    scores |= {
        "watertight": float(mesh.watertight),
        "single_body": float(solid),
        "diameter_score": within(2 * max(radii), 2 * big, DIAMETER_TOL),
        "thickness_score": within(hi[2] - lo[2], float(spec["thickness_mm"]), THICKNESS_TOL),
        "bore_score": within(2 * min(radii), 2 * bore, BORE_TOL),
    }
    points = section(mesh.vertices, mesh.faces, (lo[2] + hi[2]) / 2)
    inner, outer = (bore + pitch - hole) / 2, (pitch + hole + big) / 2
    holes = bolt_holes(points, centre, inner, outer, math.pi / count)
    scores["bolt_count_score"] = float(len(holes) == count)
    if holes:
        offsets = [math.hypot(cx - centre[0], cy - centre[1]) for cx, cy, _ in holes]
        mean = sum(offsets) / len(offsets)
        worst = min(within(r, pitch, PATTERN_TOL) for r in offsets)
        scores["bolt_circle_score"] = min(within(mean, pitch, PATTERN_TOL), worst)
        size = sum(d for _, _, d in holes) / len(holes)
        scores["bolt_hole_score"] = within(size, 2 * hole, HOLE_TOL)
    ctx.note("mesh", mesh.report.as_dict() | {"holes": len(holes), "od": 2 * max(radii)})
    return scores
