"""Linear (scene-referred) radiance of an edit, 128x128, 256 spp, no denoiser, 32-bit EXR:
prints the mean before any view transform. exr.py -- <edit.py> <out.exr>"""

import sys
from pathlib import Path

import bpy
import numpy as np

a = sys.argv[sys.argv.index("--") + 1 :]
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.samples = 256
sc.render.resolution_x = sc.render.resolution_y = 128
exec(Path(a[0]).read_text())
sc.camera = bpy.data.objects["Camera1"]
sc.render.image_settings.file_format = "OPEN_EXR"
sc.render.image_settings.color_depth = "32"
sc.cycles.use_denoising = False
sc.render.filepath = a[1]
bpy.ops.render.render(write_still=True)
img = bpy.data.images.load(a[1])
px = np.array(img.pixels[:]).reshape(-1, 4)[:, :3]
print("LIN", bpy.app.version_string, px.mean(), np.percentile(px, 99))
