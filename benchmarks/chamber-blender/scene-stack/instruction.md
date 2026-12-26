# Blender: build a stable block tower on a table

You have a headless **Blender 4.2 LTS** (`blender -b ...`, Cycles, bundled `bpy`) and a
Python with `numpy`, `trimesh` and `PyYAML` on your `PATH`. There is no display and no
network. Task:

**build the scene specified in `$CHAMBER_TASK_WORLD_DIR/spec.yaml`: a table and a
3-tier, colour-coded tower of solid boxes standing on it, and save it as `scene.blend`
and `scene.stl` in `$CHAMBER_BUILD_OUTPUT_DIR` (`/app/output`).**

The spec (metres, z up) fixes:

* `Table`: one mesh object whose top surface is 1.0 x 0.6 m, centred at the origin,
  at z = 0.75,
* three axis-aligned solid boxes named `Block_Bottom` (red, 0.30 x 0.30 x 0.10),
  `Block_Middle` (green, 0.22 x 0.22 x 0.10) and `Block_Top` (blue, 0.14 x 0.14 x 0.10),
  each centred at its support's centre plus the given `offset_xy`,
* colours as the Principled BSDF base colour of each object's first material.

Each block must rest exactly on the one below it (the bottom block on the table): no
gaps, no interpenetration, and the centre of mass of every block plus what it carries
must sit inside its contact patch. `scene.blend` must contain exactly these four
renderable mesh objects; `scene.stl` is the same four objects exported together.

A separate verifier, which you cannot reach, opens `scene.blend` in its own Blender
(scripts disabled), checks the object count, dimensions, colours, placement, contacts,
interpenetration and centre-of-mass stability, compares `scene.stl`, and renders the
scene from six views. You are not told the score.
