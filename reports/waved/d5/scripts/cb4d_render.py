"""Chamber native render of a 4DCodeBench synthetic ground-truth world (Blender 4.2 Cycles OptiX).

    blender -b --python scene.py -- MESHES.npz CAMERA.json OUT_DIR W H SAMPLES [FRAME_STEP]

Rebuilds every upstream per-frame mesh (`meshes/<id>` vertices + faces, world metres, Z up),
places the camera from the upstream `camera.json` (OpenCV intrinsics K + camera-to-world
extrinsic E) and renders each frame. The upstream world ships geometry and motion only, no
materials/lights: those are approximated (base colours picked by eye from the reference video).
"""

import json
import os
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix

a = sys.argv[sys.argv.index("--") + 1 :]
npz, camf, out = a[0], a[1], a[2]
W, H, samples = int(a[3]), int(a[4]), int(a[5])
step = int(a[6]) if len(a) > 6 else 1
os.makedirs(out, exist_ok=True)
d = np.load(npz)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene


def mat(name, rgb, rough=0.5, metal=0.0, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat
    return m


M = {
    "ball": mat("ball", (0.22, 0.05, 0.42), 0.15, coat=1.0),
    "pin": mat("pin", (0.85, 0.85, 0.85), 0.2, coat=0.6),
    "lane": mat("lane", (0.13, 0.03, 0.008), 0.12, coat=1.0),
    "gutter": mat("gutter", (0.02, 0.02, 0.025), 0.3),
    "floor": mat("floor", (0.035, 0.035, 0.035), 0.3),
    "pit": mat("pit", (0.05, 0.05, 0.055), 0.6),
}


def role(k):
    k = int(k)
    return {1: "ball", 2: "floor", 3: "gutter", 4: "gutter", 5: "lane"}.get(
        k, "pin" if 6 <= k <= 15 else "pit"
    )


objs = {}
for key in sorted(k[2:] for k in d.files if k.startswith("v_")):
    V, F = d[f"v_{key}"], d[f"f_{key}"]
    me = bpy.data.meshes.new(f"mesh_{key}")
    me.from_pydata(V[0].tolist(), [], F.tolist())
    me.update()
    me.materials.append(M[role(key)])
    for p in me.polygons:
        p.use_smooth = role(key) in ("ball", "pin")
    ob = bpy.data.objects.new(f"obj_{key}", me)
    sc.collection.objects.link(ob)
    objs[key] = (ob, V)
with open(camf) as fh:
    cam_d = json.load(fh)
K = np.array(cam_d["intrinsics"])
E = np.array(cam_d["extrinsic"])
# Upstream `extrinsic` is camera-to-world in the OpenCV axis convention (x right, y down,
# z forward); Blender cameras look down -z with y up.
c2w = np.eye(4)
c2w[:3, :3] = E[:3, :3] @ np.diag([1, -1, -1])
c2w[:3, 3] = E[:3, 3]
cd = bpy.data.cameras.new("cam")
cam = bpy.data.objects.new("cam", cd)
sc.collection.objects.link(cam)
cam.matrix_world = Matrix(c2w.tolist())
sc.camera = cam
ref_w = 2 * K[0, 2]
cd.sensor_fit = "HORIZONTAL"
cd.sensor_width = 36.0
cd.lens = K[0, 0] * 36.0 / ref_w
cd.clip_end = 100
w = bpy.data.worlds.new("w")
sc.world = w
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.35, 0.35, 0.37, 1)
w.node_tree.nodes["Background"].inputs[1].default_value = 0.35
for name, loc, e, sz in (("key", (-2.0, -3.0, 4.0), 900, 3.0), ("top", (0.5, 0.0, 4.0), 600, 4.0)):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy = e
    ld.size = sz
    lo = bpy.data.objects.new(name, ld)
    lo.location = loc
    sc.collection.objects.link(lo)
    lo.rotation_euler = (lo.location * -1).to_track_quat("-Z", "Y").to_euler()
sc.render.engine = "CYCLES"
pr = bpy.context.preferences.addons["cycles"].preferences
pr.compute_device_type = "OPTIX"
pr.get_devices()
for dv in pr.devices:
    dv.use = dv.type == "OPTIX"
sc.cycles.device = "GPU"
sc.cycles.samples = samples
sc.cycles.use_denoising = True
sc.render.resolution_x, sc.render.resolution_y = W, H
sc.render.image_settings.file_format = "PNG"
sc.view_settings.view_transform = "AgX"
n = next(iter(objs.values()))[1].shape[0]
t0 = time.time()
done = 0
for f in range(0, n, step):
    for ob, V in objs.values():
        if not np.array_equal(V[f], V[0]) or f == 0:
            ob.data.vertices.foreach_set("co", V[f].ravel().astype(np.float32))
            ob.data.update()
    sc.render.filepath = os.path.join(out, f"frame_{f:04d}.png")
    bpy.ops.render.render(write_still=True)
    done += 1
print(
    "CHAMBER_RENDER",
    json.dumps(
        {
            "frames": done,
            "of": int(n),
            "seconds": round(time.time() - t0, 2),
            "lens_mm": round(cd.lens, 3),
            "blender": bpy.app.version_string,
            "devices": [x.name for x in pr.devices if x.use],
        }
    ),
)
