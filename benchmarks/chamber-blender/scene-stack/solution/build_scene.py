"""Oracle (runs inside Blender): the table + block tower of world/spec.yaml.

    blender -b --factory-startup --python build_scene.py -- SPEC.json OUT_DIR

The table is a top slab plus four inset legs in one mesh object; each block is an
axis-aligned box resting exactly on its support's top at the support's centre plus
`offset_xy`. Saves `scene.blend` and a binary `scene.stl` of all four objects.
"""

import json
import os
import struct
import sys

import bmesh
import bpy

args = sys.argv[sys.argv.index("--") + 1 :]
with open(args[0]) as fh:
    spec = json.load(fh)
out_dir = args[1]

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def add_box(bm, center, size):
    geom = bmesh.ops.create_cube(bm, size=1.0)
    for v in geom["verts"]:
        v.co = (center[0] + v.co.x * size[0], center[1] + v.co.y * size[1],
                center[2] + v.co.z * size[2])  # fmt: skip


def make_object(name, boxes, color):
    bm = bmesh.new()
    for center, size in boxes:
        add_box(bm, center, size)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    mat = bpy.data.materials.new(f"{name}-mat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.5
    mat.diffuse_color = (*color, 1.0)
    mesh.materials.append(mat)
    return obj


table = spec["table"]
tx, ty = table["center_xy"]
lx, ly = table["top_size"]
top_z, slab, leg = table["top_z"], 0.04, 0.05
boxes = [((tx, ty, top_z - slab / 2), (lx, ly, slab))]
for sx in (-1, 1):
    for sy in (-1, 1):
        cx, cy = tx + sx * (lx / 2 - 0.05), ty + sy * (ly / 2 - 0.05)
        boxes.append(((cx, cy, (top_z - slab) / 2), (leg, leg, top_z - slab)))
objects = [make_object(table["name"], boxes, (0.45, 0.30, 0.18))]

support_xy, support_top = (tx, ty), top_z
for block in spec["blocks"]:
    sx, sy, sz = block["size"]
    cx = support_xy[0] + block["offset_xy"][0]
    cy = support_xy[1] + block["offset_xy"][1]
    objects.append(make_object(block["name"], [((cx, cy, support_top + sz / 2), (sx, sy, sz))],
                               block["color"]))  # fmt: skip
    support_xy, support_top = (cx, cy), support_top + sz

records = []
for obj in objects:
    mesh = obj.data
    mesh.calc_loop_triangles()
    for tri in mesh.loop_triangles:
        c = [obj.matrix_world @ mesh.vertices[i].co for i in tri.vertices]
        n = (c[1] - c[0]).cross(c[2] - c[0]).normalized()
        records.append(struct.pack("<12fH", *n, *c[0], *c[1], *c[2], 0))
with open(os.path.join(out_dir, spec["deliverables"]["stl"]), "wb") as fh:
    fh.write(b"chamber oracle block tower".ljust(80, b" "))
    fh.write(struct.pack("<I", len(records)))
    fh.writelines(records)

bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out_dir, spec["deliverables"]["blend"]))
print(f"scene: {len(objects)} objects, {len(records)} triangles -> {out_dir}")
