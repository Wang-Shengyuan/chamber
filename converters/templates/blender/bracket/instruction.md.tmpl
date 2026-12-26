# Blender: model a parametric L-bracket

You have a headless **Blender 4.2 LTS** (`blender -b ...`, Cycles, bundled `bpy`) and a
Python with `numpy`, `trimesh` and `PyYAML` on your `PATH`. There is no display and no
network. Task:

**model the steel L-bracket specified in `$CHAMBER_TASK_WORLD_DIR/spec.yaml` and save it
as `bracket.blend` and `bracket.stl` in `$CHAMBER_BUILD_OUTPUT_DIR` (`/app/output`).**

The spec (millimetres, 1 Blender unit = 1 mm) fixes:

* the overall bounding box: 60 x 40 x 50 mm with its minimum corner at the origin,
* a 5 mm base plate on z = 0 and a 5 mm upright wall on the x = 0 plane,
* two M6 clearance holes (6.6 mm diameter) straight through the base plate at
  (40, 10) and (40, 30),
* the resulting volume (about 20 658 mm^3, within 5%).

`bracket.stl` must be a single closed, manifold, consistently wound solid (outward
normals). `bracket.blend` must contain the same solid as its only renderable mesh
object; modifiers are evaluated, so a Boolean-cut object is fine.

A separate verifier, which you cannot reach, loads both files in its own Blender,
measures the solid (watertightness, bounding box, wall thicknesses, volume, hole
clearance, STL vs. `.blend` consistency) and renders it from six views. You are not
told the score.
