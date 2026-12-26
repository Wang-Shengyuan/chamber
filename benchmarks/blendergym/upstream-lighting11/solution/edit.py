# Oracle edit (the upstream lighting11 goal): only the top area light is on, at 400 W.
import bpy

LIGHTS = {
    "top_area": (400.0, (0.0, 0.0, 8.0)),
    "side_area_1": (0.0, (0.0, -5.0, 3.0)),
    "side_area_2": (0.0, (0.0, 5.0, 3.0)),
    "top_point": (0.0, (0.0, 0.0, 8.0)),
    "side_point_1": (0.0, (0.0, -5.0, 3.0)),
    "side_point_2": (0.0, (0.0, 5.0, 3.0)),
}
for name, (energy, location) in LIGHTS.items():
    light = bpy.data.objects[name]
    light.data.energy = energy
    light.data.color = (1.0, 1.0, 1.0)
    light.location = location
