# Bob: a lathe-turned baby rattle, modelled and rendered

You have **Bob** (a single-binary 3D modeller, mesh checker and CPU BVH path tracer for
agents) on your `PATH`: `bob spec` prints the language, and

    bob eval --json --out rattle.stl --render render.png scene.pipe

builds every part of a script, reports its checks (closed solid, holes, volume, size),
exports the mesh and path-traces the script's `render(...)` call. There is no display and
no network.

**Brief:** `$CHAMBER_INPUT_DIR/scene_brief.json` (`/app/input/scene_brief.json`, read-only)
describes a baby rattle in millimetres: `height_mm`, `bulb_diameter_mm`,
`handle_diameter_mm`, and the render size `image_width` x `image_height`.

**Task:** model the rattle as **one** lathe-turned solid (a knob at the bottom, a straight
handle, a spherical bulb on top; axis on z, bottom at z = 0) and save in
`$CHAMBER_BUILD_OUTPUT_DIR` (`/app/output`):

* `rattle.stl`: the watertight mesh (millimetres, Z up; one closed shell, no holes),
* `render.png`: a lit render of the rattle, exactly `image_width` x `image_height` pixels.

The separate verifier re-checks the STL itself (watertightness, single shell, height, bulb
and handle diameters) and the image (size, the rattle fills part of the frame).
