"""Upstream single_render_script.py settings (Cycles, 512 spp, 512x512, Camera1) on a chosen
compute device, plus JSON attribute overrides applied after the edit script:

    blender -b lighting_11_20.blend --python var_render.py -- <edit.py> <out.png> OPTIX|CUDA \
        '{"sc.cycles.use_denoising": false}'
"""

import json
import sys
import time
from pathlib import Path

import bpy

a = sys.argv[sys.argv.index("--") + 1 :]
code, out, dev, extra = a[0], a[1], a[2], json.loads(a[3])
sc = bpy.context.scene
sc.render.engine = "CYCLES"
p = bpy.context.preferences.addons["cycles"].preferences
p.compute_device_type = dev
p.get_devices()
used = []
for d in p.devices:
    d.use = d.type == dev
    if d.use:
        used.append(d.name)
sc.cycles.device = "GPU"
sc.render.resolution_x = sc.render.resolution_y = 512
sc.render.resolution_percentage = 100
sc.cycles.samples = 512
sc.render.image_settings.color_mode = "RGB"
exec(Path(code).read_text())
for k, v in extra.items():
    obj, _, attr = k.rpartition(".")
    setattr(eval(obj), attr, v)
sc.camera = bpy.data.objects["Camera1"]
sc.render.image_settings.file_format = "PNG"
sc.render.filepath = out
t = time.time()
bpy.ops.render.render(write_still=True)
print(
    "VR",
    json.dumps(
        {
            "out": out,
            "dev": used,
            "s": round(time.time() - t, 1),
            "v": bpy.app.version_string,
            "dn_gpu": getattr(sc.cycles, "denoising_use_gpu", None),
        }
    ),
)
