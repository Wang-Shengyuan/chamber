"""Chamber native render of an upstream BlenderGym instance (Blender 3.6 Cycles CUDA).

blender -b <scene.blend> --python render_edit.py -- <edit.py> <out.png> [samples] [res]
Mirrors upstream bench_data/single_render_script.py (512x512, 512 samples, Camera1, Cycles
on the CUDA GPU) on the `.blend`'s own Blender (3.6.11, `blender@3.6`), which reproduces the
upstream goal render to 0.006/255 MAE. Blender 4.x lights the goal's 400 W area light ~21 %
brighter (5.8/255); `reports/waved/d5/goal_parity_check.md`.
"""

import json
import sys
import time

import bpy

argv = sys.argv[sys.argv.index("--") + 1 :]
code, out = argv[0], argv[1]
samples = int(argv[2]) if len(argv) > 2 else 512
res = int(argv[3]) if len(argv) > 3 else 512
sc = bpy.context.scene
sc.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "CUDA"
prefs.get_devices()
used = []
for d in prefs.devices:
    d.use = d.type == "CUDA"
    if d.use:
        used.append(d.name)
sc.cycles.device = "GPU"
sc.render.resolution_x = sc.render.resolution_y = res
sc.render.resolution_percentage = 100
sc.cycles.samples = samples
sc.render.image_settings.color_mode = "RGB"
with open(code) as fh:
    exec(fh.read())
sc.camera = bpy.data.objects["Camera1"]
sc.render.image_settings.file_format = "PNG"
sc.render.filepath = out
t = time.time()
bpy.ops.render.render(write_still=True)
print(
    "CHAMBER_RENDER",
    json.dumps(
        {
            "out": out,
            "devices": used,
            "seconds": round(time.time() - t, 2),
            "blender": bpy.app.version_string,
            "samples": samples,
            "res": res,
        }
    ),
)
