# BlenderGym (upstream): relight the shelf scene (lighting11)

This is a verbatim instance of the upstream [BlenderGym](https://blendergym.github.io/)
benchmark (CVPR 2025; dataset `richard-guyunqi/BG_bench_data`, `bench_data/lighting11`).
You have **Blender 3.6** on your `PATH` (3.6.11, the version the upstream `.blend` was saved
with; `blender -b ...`; Cycles, no display, no network).
Three read-only upstream inputs are mounted in `$CHAMBER_INPUT_DIR` (`/app/input`):

* `scene.blend`: the upstream scene file `blender_files/lighting_11_20.blend` (a wooden
  shelf with books on a studio floor, PBR materials, camera `Camera1`),
* `start.py`: the upstream starting edit. It sets the energy, colour and location of the
  six lights `top_area`, `side_area_1`, `side_area_2`, `top_point`, `side_point_1`,
  `side_point_2`,
* `target.png`: the upstream goal render (512x512, Camera1).

Upstream renders an edit with
`blender scene.blend -b --python single_render_script.py -- <edit.py> <dir>`:
Cycles, 512x512, 512 samples, the edit `exec`-ed and then `Camera1` rendered.

**Task:** write a new edit of the same six lights so the scene renders like `target.png`,
and save in `$CHAMBER_BUILD_OUTPUT_DIR` (`/app/output`):

* `edit.py`: your bpy edit (same form as `start.py`),
* `lighting.json`: the six lights it sets,
  `{"<light>": {"energy": e, "color": [r, g, b], "location": [x, y, z]}, ...}`,
* `render.png`: your 512x512 Cycles render of `scene.blend` after `edit.py` from `Camera1`.

The separate verifier compares `lighting.json` with the hidden upstream goal edit and the
photometric error of `render.png` against `target.png` (mean absolute 8-bit error: full
marks up to 8, zero at 32). A byte copy of `target.png` scores zero. It never runs your code.
