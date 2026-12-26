"""Grade the Bob rattle scene: the agent's `rattle.stl` and `render.png` vs. the brief.

The mesh is re-checked with `chamber.sdk.mesh` (`ctx.mesh`) and the image decoded with
`chamber.sdk.png` (`ctx.image`), never with Bob's own report. Sub-scores in [0, 1]
(`success` = all of them 1.0):

* `watertight`: every edge is shared by exactly two consistently wound triangles.
* `single_body`: one connected shell of genus 0.
* `height_score`: z extent within 0.02 of `height_mm`.
* `bulb_score`: twice the largest radius within 0.02 of `bulb_diameter_mm`.
* `handle_score`: twice the median radius of the mesh's cross-section at 40 % of the
  height (through the handle) within 0.08 of `handle_diameter_mm`.
* `render_valid`: `render.png` decodes at `image_width` x `image_height` and the object
  (pixels unlike the corner background) covers 0.05-0.8 of the frame.
"""

import json
import math
import statistics

SIZE_TOL, HANDLE_TOL = 0.02, 0.08
MIN_COVER, MAX_COVER = 0.05, 0.8


def within(value: float, target: float, tol: float) -> float:
    """1.0 within `tol` (relative), falling linearly to 0.0 at 3 * `tol`."""
    err = abs(value - target) / max(abs(target), 1e-9)
    return 1.0 if err <= tol else max(0.0, 1.0 - (err - tol) / (2 * tol))


def slice_radii(vertices, faces, z0: float, cx: float, cy: float) -> list[float]:
    """Radii (about `(cx, cy)`) of the points where mesh edges cross the plane z = z0."""
    radii = []
    for face in faces:
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            pa, pb = vertices[a], vertices[b]
            if (pa[2] - z0) * (pb[2] - z0) < 0:
                t = (z0 - pa[2]) / (pb[2] - pa[2])
                x, y = pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1])
                radii.append(math.hypot(x - cx, y - cy))
    return radii


def render_valid(ctx, width: int, height: int) -> float:
    try:
        w, h, channels, pixels = ctx.image("render.png")
    except (ValueError, OSError) as exc:
        ctx.note("render", f"unusable: {exc}")
        return 0.0
    if (w, h) != (width, height):
        ctx.note("render", f"render.png is {w}x{h}, not {width}x{height}")
        return 0.0
    background = pixels[:3]
    differ = sum(
        1
        for i in range(0, len(pixels), channels)
        if sum(abs(pixels[i + c] - background[c]) for c in range(3)) > 30
    )
    cover = differ / (w * h)
    ctx.note("render", {"cover": cover})
    return 1.0 if MIN_COVER <= cover <= MAX_COVER else 0.0


def verify(ctx) -> dict[str, float]:
    brief = json.loads(ctx.input("scene_brief.json").read_text())
    scores = {
        "render_valid": render_valid(ctx, int(brief["image_width"]), int(brief["image_height"]))
    }
    try:
        mesh = ctx.mesh("rattle.stl")
    except OSError as exc:  # The render is still graded.
        ctx.note("mesh", str(exc))
        return scores
    lo, hi = mesh.bbox_min, mesh.bbox_max
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    tall = hi[2] - lo[2]
    radii = [math.hypot(x - cx, y - cy) for x, y, _ in mesh.vertices] or [0.0]
    band = slice_radii(mesh.vertices, mesh.faces, lo[2] + 0.4 * tall, cx, cy)
    handle = 2 * statistics.median(band) if band else 0.0
    ctx.note("mesh", mesh.report.as_dict() | {"height": tall, "handle_d": handle})
    shell = mesh.watertight and mesh.components == 1 and mesh.genus == 0
    return scores | {
        "watertight": float(mesh.watertight),
        "single_body": float(shell),
        "height_score": within(tall, float(brief["height_mm"]), SIZE_TOL),
        "bulb_score": within(2 * max(radii), float(brief["bulb_diameter_mm"]), SIZE_TOL),
        "handle_score": within(handle, float(brief["handle_diameter_mm"]), HANDLE_TOL),
    }
