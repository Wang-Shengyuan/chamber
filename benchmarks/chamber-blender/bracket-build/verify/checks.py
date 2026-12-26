"""Grade the L-bracket independently, in the separate verifier's own headless Blender.

Inputs: the agent's `bracket.stl` and `bracket.blend` (uploaded back to the
build output dir) and the task's `world/spec.yaml` (`ctx.scene`). Nothing else
the agent wrote is read; the reward is recomputed from the geometry.

Continuous sub-scores (1.0 = within tolerance), `success` = all of them 1.0:

* `watertight`: the STL is closed, manifold, consistently wound, positive volume.
* `bbox_score`: bounding-box min corner and size vs. the spec (mm tolerance).
* `thickness_score`: base-plate and wall thickness, measured by probing the solid.
* `volume_score`: enclosed volume vs. the target (relative tolerance).
* `clearance_score`: each bolt hole's clearance cylinder is empty and cut through
  material (`geometry.check_mating_clearance`).
* `consistency_score`: the `.blend`'s renderable mesh (modifiers evaluated, loaded
  with auto-run scripts disabled) is the same solid as the STL.
* `render_score`: the 6-view Cycles render is lit and shows the part.
"""

import numpy as np

from chamber.engines.blender import geometry as g
from chamber.engines.blender.verify import (
    BuildVerifier,
    DeliverableError,
    dumped_meshes,
    tol_score,
)


def grade(v: BuildVerifier, spec: dict, stl: g.Mesh, blend_meshes: dict[str, g.Mesh]) -> None:
    report = g.inspect_mesh(stl)
    v.note("stl", {k: report[k] for k in report if k not in ("name",)})
    v.score("watertight", 1.0 if report["watertight"] else 0.0)

    box = spec["bbox"]
    tol = float(box["tolerance_mm"])
    lo, ext = np.asarray(report["bbox_min"]), np.asarray(report["extents"])
    errors = np.concatenate([np.abs(lo - box["min"]), np.abs(ext - box["size"])])
    v.score("bbox_score", min(tol_score(e, tol) for e in errors))

    ttol = float(spec["thickness_tolerance_mm"])
    sx, sy, sz = box["size"]
    px, py = spec["base_plate"]["probe_xy"]
    base = g.material_length(stl, (px, py, -2.0), (px, py, sz + 2.0))
    wy, wz = spec["wall"]["probe_yz"]
    wall = g.material_length(stl, (-2.0, wy, wz), (sx + 2.0, wy, wz))
    v.note("thickness_mm", {"base_plate": base, "wall": wall})
    v.score(
        "thickness_score",
        min(
            tol_score(base - spec["base_plate"]["thickness"], ttol),
            tol_score(wall - spec["wall"]["thickness"], ttol),
        ),
    )

    target = float(spec["volume"]["target_mm3"])
    rel = (report["volume"] - target) / target
    v.note("volume_rel_error", rel)
    v.score("volume_score", tol_score(rel, float(spec["volume"]["tolerance"])))

    clearance = g.check_mating_clearance(stl, spec["holes"])
    v.note("clearance", clearance)
    v.score("clearance_score", clearance["score"] if report["closed"] else 0.0)

    if not blend_meshes:
        v.note("blend", "no renderable mesh object in the .blend")
        v.score("consistency_score", 0.0)
        return
    solid = g.combine(blend_meshes.values(), "blend")
    blend_report = g.inspect_mesh(solid)
    vol_err = abs(blend_report["volume"] - report["volume"]) / max(report["volume"], 1e-9)
    box_err = max(
        np.abs(np.asarray(blend_report["bbox_min"]) - lo).max(),
        np.abs(np.asarray(blend_report["extents"]) - ext).max(),
    )
    v.note(
        "blend",
        {"objects": sorted(blend_meshes), "volume": blend_report["volume"], "bbox_err": box_err},
    )
    v.score(
        "consistency_score",
        min(tol_score(vol_err, 0.01), tol_score(box_err, tol)) if len(blend_meshes) == 1 else 0.0,
    )


def verify(ctx) -> dict[str, float]:
    v = BuildVerifier(
        output_dir=ctx.deliverables_dir, reward_path=ctx.reward_path, reward_keys=ctx.reward_keys
    )
    try:
        spec = ctx.scene
        v.note("spec", spec)
        names = spec["deliverables"]
        stl = v.mesh(names["stl"])
        try:
            blend_meshes = dumped_meshes(v.blend(names["blend"]))
        except DeliverableError as exc:  # Still grade the STL; consistency scores 0.
            v.note("blend_error", str(exc)[-1000:])
            blend_meshes = {}
        grade(v, spec, stl, blend_meshes)
        v.render(v.deliverable(names["stl"]), views=6, turntable_mp4=True)
    finally:
        ctx.notes.update(v.details)
    return v.rewards()
