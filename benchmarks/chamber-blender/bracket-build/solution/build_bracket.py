"""Oracle (runs inside Blender): the L-bracket of world/spec.yaml, built parametrically.

    blender -b --factory-startup --python build_bracket.py -- SPEC.json OUT_DIR

An L-shaped profile in the XZ plane is extruded along +Y into a closed prism, each
clearance hole is cut with an EXACT Boolean (64-segment cylinder, longer than the
plate), the modifier stack is baked into the mesh, and the result is saved as
`bracket.blend` plus a binary `bracket.stl` written from the evaluated triangles.
"""

import json
import os
import struct
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

args = sys.argv[sys.argv.index("--") + 1 :]
with open(args[0]) as fh:
    spec = json.load(fh)
out_dir = args[1]

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = "METRIC"
scene.unit_settings.scale_length = 0.001  # 1 Blender unit = 1 mm.

ox, oy, oz = spec["bbox"]["min"]
sx, sy, sz = spec["bbox"]["size"]
tb = spec["base_plate"]["thickness"]
tw = spec["wall"]["thickness"]
profile = [(0, 0), (sx, 0), (sx, tb), (tw, tb), (tw, sz), (0, sz)]  # (x, z)

bm = bmesh.new()
front = [bm.verts.new((ox + x, oy, oz + z)) for x, z in profile]
back = [bm.verts.new((ox + x, oy + sy, oz + z)) for x, z in profile]
bm.faces.new(front)
bm.faces.new(list(reversed(back)))
for i in range(len(profile)):
    j = (i + 1) % len(profile)
    bm.faces.new([front[i], front[j], back[j], back[i]])
bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
mesh = bpy.data.meshes.new("Bracket")
bm.to_mesh(mesh)
bm.free()
bracket = bpy.data.objects.new("Bracket", mesh)
scene.collection.objects.link(bracket)

cutters = []
for hole in spec["holes"]:
    cbm = bmesh.new()
    r = hole["diameter"] / 2
    bmesh.ops.create_cone(
        cbm, cap_ends=True, cap_tris=False, segments=64, radius1=r, radius2=r,
        depth=hole["length"] + 2.0,
    )  # fmt: skip
    cmesh = bpy.data.meshes.new(f"Cutter-{hole['name']}")
    cbm.to_mesh(cmesh)
    cbm.free()
    cutter = bpy.data.objects.new(f"Cutter-{hole['name']}", cmesh)
    scene.collection.objects.link(cutter)
    rot = Vector(hole["axis"]).to_track_quat("Z", "Y").to_matrix().to_4x4()
    cutter.matrix_world = Matrix.Translation(Vector(hole["center"])) @ rot
    mod = bracket.modifiers.new(f"Hole-{hole['name']}", "BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.solver = "EXACT"
    mod.object = cutter
    cutters.append(cutter)

depsgraph = bpy.context.evaluated_depsgraph_get()
baked = bpy.data.meshes.new_from_object(bracket.evaluated_get(depsgraph))
bracket.modifiers.clear()
bracket.data = baked
baked.name = "Bracket"
for cutter in cutters:
    bpy.data.objects.remove(cutter, do_unlink=True)

steel = bpy.data.materials.new("BrushedSteel")
steel.use_nodes = True
bsdf = steel.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.55, 0.58, 0.62, 1.0)
bsdf.inputs["Metallic"].default_value = 0.6
bsdf.inputs["Roughness"].default_value = 0.4
bracket.data.materials.append(steel)

baked.calc_loop_triangles()
records = []
for tri in baked.loop_triangles:
    corners = [bracket.matrix_world @ baked.vertices[i].co for i in tri.vertices]
    normal = (corners[1] - corners[0]).cross(corners[2] - corners[0]).normalized()
    records.append(struct.pack("<12fH", *normal, *corners[0], *corners[1], *corners[2], 0))
with open(os.path.join(out_dir, spec["deliverables"]["stl"]), "wb") as fh:
    fh.write(b"chamber oracle L-bracket".ljust(80, b" "))
    fh.write(struct.pack("<I", len(records)))
    fh.writelines(records)

bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, spec["deliverables"]["blend"]))
print(f"bracket: {len(records)} triangles -> {out_dir}")
