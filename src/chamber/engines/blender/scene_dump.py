"""In-Blender script: dump a `.blend`'s objects (world-space triangles, materials) to JSON.

Run by `chamber.engines.blender.verify.dump_blend` as

    blender -b --factory-startup --disable-autoexec --python scene_dump.py -- IN.blend OUT.json

so a verifier inspects the agent's `.blend` directly (exact object count, evaluated
geometry with modifiers applied, base colours) without trusting any exported file.
Embedded scripts and drivers never run (`--disable-autoexec`, `use_scripts=False`).

Stdlib + `bpy` only: this runs in Blender's bundled Python, not the engine venv.
"""

import json
import sys

MAX_TRIANGLES = 2_000_000


def _base_color(material):
    if material is None:
        return None
    if material.use_nodes and material.node_tree is not None:
        for node in material.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                value = node.inputs["Base Color"].default_value
                return [float(value[0]), float(value[1]), float(value[2])]
    value = material.diffuse_color
    return [float(value[0]), float(value[1]), float(value[2])]


def dump(blend_path, out_path):
    import bpy

    bpy.ops.wm.open_mainfile(filepath=blend_path, load_ui=False, use_scripts=False)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    scene = bpy.context.scene
    objects, total = [], 0
    for obj in scene.objects:
        entry = {
            "name": obj.name,
            "type": obj.type,
            "hide_render": bool(obj.hide_render),
            "visible": bool(obj.visible_get()) if hasattr(obj, "visible_get") else True,
            "location": [float(v) for v in obj.matrix_world.translation],
        }
        if obj.type == "MESH":
            evaluated = obj.evaluated_get(depsgraph)
            mesh = evaluated.to_mesh()
            mesh.calc_loop_triangles()
            matrix = obj.matrix_world
            verts = [list(matrix @ v.co) for v in mesh.vertices]
            tris = [list(t.vertices) for t in mesh.loop_triangles]
            total += len(tris)
            if total > MAX_TRIANGLES:
                raise SystemExit(f"scene has more than {MAX_TRIANGLES} triangles")
            slots = [s.material for s in obj.material_slots]
            entry |= {
                "vertices": [[float(c) for c in v] for v in verts],
                "triangles": tris,
                "materials": [m.name if m else None for m in slots],
                "base_color": _base_color(slots[0] if slots else None),
                "modifiers": [m.type for m in obj.modifiers],
            }
            evaluated.to_mesh_clear()
        objects.append(entry)
    payload = {
        "blender_version": bpy.app.version_string,
        "unit_system": scene.unit_settings.system,
        "scale_length": float(scene.unit_settings.scale_length),
        "objects": objects,
    }
    with open(out_path, "w") as fh:
        json.dump(payload, fh)


def main(argv):
    args = argv[argv.index("--") + 1 :] if "--" in argv else []
    if len(args) != 2:
        raise SystemExit("usage: blender -b --python scene_dump.py -- IN.blend OUT.json")
    dump(args[0], args[1])


if __name__ == "__main__":
    main(sys.argv)
