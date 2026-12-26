"""Grade the block tower by opening `scene.blend` in the separate verifier's own Blender.

Inputs: the agent's `scene.blend` (loaded with auto-run scripts disabled, modifiers
evaluated) and `scene.stl`, uploaded back to the build output dir, and the task's
`world/spec.yaml` (`ctx.scene`). Nothing else the agent wrote is read.

Continuous sub-scores (1.0 = within tolerance), `success` = all of them 1.0:

* `object_count`: exactly the table + the spec's blocks as renderable mesh objects.
* `dims_score`: each block is a closed solid box of the right size (bbox + volume);
  the table top has the right size and height.
* `color_score`: each block's base colour vs. the spec.
* `placement_score`: each block centred at its support's centre + `offset_xy`.
* `contact_score`: each block rests on the right support (z-contact + footprint
  overlap), in the right bottom-to-top order.
* `penetration_score`: no pair of objects interpenetrates.
* `stability_score`: the centre of mass each block carries is inside its contact
  patch by `com_margin` (`geometry.check_stack_stability`).
* `consistency_score`: `scene.stl` has the same bounds and volume as the `.blend`.
* `render_score`: the 6-view Cycles render of the `.blend` is lit and shows the scene.
"""

import numpy as np

from chamber.engines.blender import geometry as g
from chamber.engines.blender.verify import BuildVerifier, DeliverableError, tol_score


def _top_face(mesh: g.Mesh, tol: float) -> tuple[float, np.ndarray]:
    zmax = float(mesh.bounds[1][2])
    top = mesh.vertices[np.abs(mesh.vertices[:, 2] - zmax) <= tol]
    return zmax, top[:, :2].max(axis=0) - top[:, :2].min(axis=0)


def grade(v: BuildVerifier, spec: dict, dump: dict, stl: g.Mesh | None) -> None:
    tol = spec["tolerance"]
    table, blocks = spec["table"], spec["blocks"]
    objs = {
        o["name"]: o
        for o in dump.get("objects", [])
        if o["type"] == "MESH" and not o["hide_render"]
    }
    meshes = {n: g.mesh_from_arrays(o["vertices"], o["triangles"], n) for n, o in objs.items()}
    expected = [table["name"]] + [b["name"] for b in blocks]
    matched = [n for n in expected if n in meshes]
    v.note("objects", sorted(meshes))
    v.score("object_count", len(matched) / max(len(expected), len(meshes)))

    # Dimensions: blocks are closed boxes of the right size; the table top is right.
    dims, colors, placement = [], [], []
    if table["name"] in meshes:
        z, top = _top_face(meshes[table["name"]], tol["contact"])
        dims.append(tol_score(z - table["top_z"], tol["size"]))
        dims += [tol_score(e, tol["size"]) for e in top - np.asarray(table["top_size"])]
        tmesh = meshes[table["name"]]
        lo, hi = tmesh.bounds
        support_xy = np.asarray(table["center_xy"], float)
        terr = float(np.linalg.norm((lo + hi)[:2] / 2 - support_xy))
        placement.append(tol_score(terr, tol["placement"]))
    else:
        dims.append(0.0)
        support_xy = np.asarray(table["center_xy"], float)
    block_notes = {}
    for b in blocks:
        mesh = meshes.get(b["name"])
        if mesh is None:
            for scores in (dims, colors, placement):
                scores.append(0.0)
            continue
        rep = g.inspect_mesh(mesh)
        size = np.asarray(b["size"], float)
        ext = np.asarray(rep["extents"])
        vol_err = (rep["volume"] - size.prod()) / size.prod()
        dims.append(
            min(
                1.0 if rep["watertight"] else 0.0,
                tol_score(vol_err, tol["volume"]),
                *(tol_score(e, tol["size"]) for e in ext - size),
            )
        )
        color = objs[b["name"]].get("base_color")
        cerr = float(np.linalg.norm(np.asarray(color) - b["color"])) if color else float("inf")
        colors.append(tol_score(cerr, tol["color"]))
        center = (np.asarray(rep["bbox_min"]) + np.asarray(rep["bbox_max"])) / 2
        want = support_xy + np.asarray(b["offset_xy"], float)
        perr = float(np.linalg.norm(center[:2] - want))
        placement.append(tol_score(perr, tol["placement"]))
        support_xy = center[:2]
        block_notes[b["name"]] = {
            "extents": rep["extents"],
            "volume_rel_error": vol_err,
            "watertight": rep["watertight"],
            "color": color,
            "color_error": cerr,
            "placement_error": perr,
        }
    v.note("blocks", block_notes)
    v.score("dims_score", min(dims))
    v.score("color_score", min(colors) if colors else 0.0)
    v.score("placement_score", min(placement) if placement else 0.0)

    stack_objs = [g.StackObject(n, meshes[n]) for n in matched]
    stack = g.check_stack_stability(
        stack_objs,
        base=table["name"] if table["name"] in meshes else None,
        contact_tol=tol["contact"],
        penetration_tol=tol["penetration"],
        com_margin=tol["com_margin"],
    )
    v.note("stack", stack)
    # Each block must sit on the expected support (bottom on the table, then in order).
    right = []
    for below, b in zip(expected[:-1], blocks, strict=True):
        entry = stack["objects"].get(b["name"], {})
        right.append(below in entry.get("supports", []))
    order_ok = stack["order"] == [b["name"] for b in blocks]
    v.score("contact_score", (sum(right) / len(right)) * (1.0 if order_ok else 0.5))
    v.score("penetration_score", stack["penetration_score"])
    v.score("stability_score", stack["stability_score"] if all(right) else 0.0)

    if stl is None or not meshes:
        v.score("consistency_score", 0.0)
        return
    solid = g.combine(meshes.values(), "blend")
    slo, shi = stl.bounds
    blo, bhi = solid.bounds
    box_err = float(max(np.abs(slo - blo).max(), np.abs(shi - bhi).max()))
    bvol, svol = g.signed_volume(solid), g.signed_volume(stl)
    vol_err = abs(svol - bvol) / max(abs(bvol), 1e-12)
    v.note("stl_vs_blend", {"bbox_err": box_err, "volume_rel_error": vol_err})
    v.score("consistency_score", min(tol_score(box_err, tol["size"]), tol_score(vol_err, 0.01)))


def verify(ctx) -> dict[str, float]:
    v = BuildVerifier(
        output_dir=ctx.deliverables_dir, reward_path=ctx.reward_path, reward_keys=ctx.reward_keys
    )
    try:
        spec = ctx.scene
        v.note("spec", spec)
        names = spec["deliverables"]
        dump = v.blend(names["blend"])
        try:
            stl = v.mesh(names["stl"])
        except (DeliverableError, ValueError) as exc:  # Still grade the .blend.
            v.note("stl_error", str(exc))
            stl = None
        grade(v, spec, dump, stl)
        v.render(v.deliverable(names["blend"]), views=6, turntable_mp4=True)
    finally:
        ctx.notes.update(v.details)
    return v.rewards()
