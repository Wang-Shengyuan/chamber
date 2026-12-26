"""The upstream goal edit, then every mesh gets one plain diffuse BSDF (rules out a material /
Principled-BSDF change between Blender versions)."""

from pathlib import Path

import bpy

GOAL = Path("/mnt/oss/chamber-assets/upstream-3d4d/blendergym/bench_data/lighting11/goal.py")
exec(GOAL.read_text())

m = bpy.data.materials.new("chamber_probe_diffuse")
m.use_nodes = True
nt = m.node_tree
nt.nodes.clear()
o = nt.nodes.new("ShaderNodeOutputMaterial")
d = nt.nodes.new("ShaderNodeBsdfDiffuse")
d.inputs["Color"].default_value = (0.6, 0.6, 0.6, 1)
nt.links.new(d.outputs[0], o.inputs[0])
for ob in bpy.data.objects:
    if ob.type == "MESH":
        ob.data.materials.clear()
        ob.data.materials.append(m)
