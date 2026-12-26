"""Export a 3DCodeBench factory's mesh: `blender -b --python export_obj.py -- FACTORY.py OUT.obj`.

Runs the factory, then writes its evaluated meshes (modifiers + geometry nodes applied)
as one Wavefront OBJ (world metres, Z up).
"""

import runpy
import sys

import bpy

a = sys.argv[sys.argv.index("--") + 1 :]
runpy.run_path(a[0], run_name="__main__")
dg = bpy.context.evaluated_depsgraph_get()
vs, fs = [], []
for ob in [o for o in bpy.context.scene.objects if o.type == "MESH"]:
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    me.transform(ob.matrix_world)
    me.calc_loop_triangles()
    base = len(vs)
    vs += [tuple(v.co) for v in me.vertices]
    fs += [tuple(base + i for i in t.vertices) for t in me.loop_triangles]
    ev.to_mesh_clear()
with open(a[1], "w") as f:
    f.write("".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in vs))
    f.write("".join(f"f {i + 1} {j + 1} {k + 1}\n" for i, j, k in fs))
print("CHAMBER_EXPORT", len(vs), len(fs))
