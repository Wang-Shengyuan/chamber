"""Chamber native render of a 3DCodeBench ground-truth factory (Blender 4.2 Cycles OptiX).

blender -b --python cb3d_render.py -- <factory.py> <out_dir> <res> <samples> <az0_deg> <az1_deg> <step_deg> [cam_h_ratio] [lens]
Scene setup mirrors upstream core/render.py `_setup_scene` (centered object, cam_r = 1.8*extent,
cam_h = 0.6*extent, 50 mm lens, Key/Fill/Rim area lights, transparent film), with only the
camera azimuth swept so the Chamber view can be aligned with the upstream reference views.
"""
import json, math, os, runpy, sys, time
import bpy
from mathutils import Vector
a = sys.argv[sys.argv.index("--") + 1:]
script, out = a[0], a[1]
res, samples = int(a[2]), int(a[3])
az0, az1, step = float(a[4]), float(a[5]), float(a[6])
hr = float(a[7]) if len(a) > 7 else 0.6
lens = float(a[8]) if len(a) > 8 else 50.0
os.makedirs(out, exist_ok=True)
bpy.ops.object.select_all(action="SELECT"); bpy.ops.object.delete()
runpy.run_path(script, run_name="__main__")
for o in list(bpy.context.scene.objects):
    if o.type in ("CAMERA", "LIGHT"):
        bpy.data.objects.remove(o, do_unlink=True)
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
bpy.context.view_layer.update()
cs = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
xs, ys, zs = zip(*[(v.x, v.y, v.z) for v in cs])
cx, cy, cz = (min(xs)+max(xs))/2, (min(ys)+max(ys))/2, (min(zs)+max(zs))/2
ext = max(max(xs)-min(xs), max(ys)-min(ys), max(zs)-min(zs)) or 1.0
for o in meshes:
    if o.parent is None:
        o.location = o.location - Vector((cx, cy, cz))
center = Vector((0, 0, 0)); cam_r, cam_h = ext*1.8, ext*hr
w = bpy.context.scene.world or bpy.data.worlds.new("World"); bpy.context.scene.world = w
w.use_nodes = True
for n in list(w.node_tree.nodes): w.node_tree.nodes.remove(n)
bg = w.node_tree.nodes.new("ShaderNodeBackground"); wo = w.node_tree.nodes.new("ShaderNodeOutputWorld")
bg.inputs[0].default_value = (0.012, 0.013, 0.021, 1); w.node_tree.links.new(bg.outputs[0], wo.inputs[0])
def light(name, loc, e, sz):
    bpy.ops.object.light_add(type="AREA", location=loc); lt = bpy.context.object
    lt.name, lt.data.energy, lt.data.size = name, e, ext*sz
    lt.rotation_euler = (center - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
light("Key", (cam_r*0.9, -cam_r*0.7, cam_h*1.7), 1200, 0.9)
light("Fill", (-cam_r*0.6, -cam_r*0.4, cam_h), 400, 1.2)
light("Rim", (0, cam_r*0.9, cam_h*1.3), 600, 0.7)
bpy.ops.object.camera_add(location=(cam_r, 0, cam_h)); cam = bpy.context.object
bpy.context.scene.camera = cam; cam.data.lens = lens; cam.data.clip_end = ext*25
sc = bpy.context.scene
sc.render.resolution_x = sc.render.resolution_y = res
sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"
sc.render.film_transparent = True; sc.render.engine = "CYCLES"
pr = bpy.context.preferences.addons["cycles"].preferences; pr.compute_device_type = "OPTIX"; pr.get_devices()
for d in pr.devices: d.use = d.type == "OPTIX"
sc.cycles.device = "GPU"; sc.cycles.samples = samples; sc.cycles.use_denoising = samples > 8
t = time.time(); az = az0; n = 0
while az < az1 + 1e-6:
    th = math.radians(az)
    cam.location = (cam_r*math.cos(th), cam_r*math.sin(th), cam_h)
    cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = os.path.join(out, f"az{az:06.1f}.png"); bpy.ops.render.render(write_still=True)
    az += step; n += 1
print("CHAMBER_RENDER", json.dumps({"views": n, "extent": ext, "seconds": round(time.time()-t, 2),
      "blender": bpy.app.version_string, "devices": [d.name for d in pr.devices if d.use]}))
