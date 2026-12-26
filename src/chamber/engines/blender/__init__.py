"""`blender@4.2`: headless Blender for `kind = "build"` 3D physical coding tasks.

* `render`: `render_multiview(input, out_dir)` renders 6 canonical lit views (front,
  back, left, right, top, iso) plus an optional turntable MP4 with Cycles, framing the
  object's bounding box automatically. The same file is the in-Blender script.
* `scene_dump`: in-Blender script that dumps a `.blend`'s mesh objects (world-space
  triangles, materials, visibility) to JSON with auto-run scripts disabled.
* `geometry`: numpy-only mesh checks: watertight / manifold, bbox, volume, area,
  centroid, point-in-mesh, bolt-hole clearance, stack stability (contacts,
  interpenetration, centre-of-mass over the support polygon).
* `verify`: helpers for a task's `verify/checks.py`: find Blender, dump a `.blend`,
  render, score with tolerances, write `/logs/verifier/reward.json`.

Nothing here imports `bpy`, numpy or trimesh at package import time.
"""
