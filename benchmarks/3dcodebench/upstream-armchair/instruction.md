# 3DCodeBench (upstream): image-to-3D, ArmChair_seed0

This is a verbatim instance of the upstream [3DCodeBench](https://www.3dcodebench.com/)
image-to-3D task (dataset `YipengGao/3DCodeBench`, MIT; category `ArmChair_seed0`).
You have a headless **Blender 4.2 LTS** (`blender -b ...`, bundled `bpy` and `numpy`) on
your `PATH`; there is no display and no network. Read-only inputs in `$CHAMBER_INPUT_DIR`
(`/app/input`):

* `references/Image_005.png`, `Image_015.png`, `Image_025.png`, `Image_035.png`: the four
  upstream reference views (1024x1024 RGBA, transparent background, 50 mm camera on a
  turntable around the object's bounding-box centre),
* `prompt_instruction.txt`: the upstream structured instruction.

**Task:** write Blender Python that procedurally builds this armchair (metres, Z up, the
seat facing -X like the reference factory) and save in `$CHAMBER_BUILD_OUTPUT_DIR`
(`/app/output`):

* `generate.py`: your script (runs with `blender -b --python generate.py`),
* `armchair.obj`: the evaluated mesh your script builds, exported as triangles or polygons
  (`v x y z` / `f i j k` lines; all parts in one file).

The separate verifier follows upstream `metrics/shape_chamfer.py`: both surfaces are
sampled, centred and scaled to the unit sphere, and it takes the symmetric squared Chamfer
distance, minimised over four 90-degree yaw rotations. It also compares your bounding-box
size in metres with the ground truth and checks that `generate.py` is real bpy code.
It never runs your code.
