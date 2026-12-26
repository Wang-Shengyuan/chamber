# ruff: noqa: E402
"""Final-B, run ONCE offline: Mind2Act's own PR1 mechanism builder (mind2act_eval 1.0.7,
`tasks/PR1/mechanism.py` `author_geometry`) exports the detailed sliding rheostat (numbered
0..40 ohm scale, 80-turn winding, terminals, guide bar, carriage) as a static USD asset.

    python final_export_pr1_rheostat.py <asset_root>    (CUDA_VISIBLE_DEVICES=7, RoboDojo env)

Writes `<asset_root>/pr1_rheostat.usd` (+ `pr1_rheostat_ruler.png`, referenced relatively).
`/World` is the default prim; the fixture is authored in the frame of Chamber's `rheostat`
object (`benchmarks/mind2act/pr1/world/scene.yaml`: its aabb centre), so `UsdSceneLoader`
references it at that object's pose. Geometry only: Chamber adds the physics itself. The
carriage sits at the spec's initial 10 ohm (x = -0.1 m in the station frame).
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
SPEC = ROOT / "specs/PR1/medium/clean/PR1_medium_04b867fb0d33c0b3.json"
sys.path.insert(0, "/mnt/workspace/chamber/envs/isaacsim51-overlay/site-packages")
CENTRE = (
    0.0,
    -0.085,
    0.778,
)  # scene.yaml rheostat aabb [[-0.285, -0.215, 0.768], [0.285, 0.045, 0.788]]

from isaacsim import SimulationApp

gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
app = SimulationApp({"headless": True, "active_gpu": gpu, "physics_gpu": 0, "multi_gpu": False})

from mind2act_eval.internal import _episode_assets, read_spec
from mind2act_eval.tasks._precision.textures import font_loader
from mind2act_eval.tasks.PR1 import mechanism
from mind2act_eval.tasks.PR1.evidence import ResistanceModel
from mind2act_eval.tasks.PR1.scene import _config
from pxr import Sdf, Usd, UsdGeom

spec = read_spec(SPEC)
assets = _episode_assets(spec, argparse.Namespace(asset_root=str(ROOT), variation_manifest=None))
levels, layout = _config("levels.json"), _config("layout.json")
model = ResistanceModel.from_config(levels)
z = float(layout["support_z_m"])
shift = (
    0.0 - CENTRE[0],
    float(layout["base_shift_y_m"]) + float(spec.config["fixture_y_offset_m"]) - CENTRE[1],
    0.0 - CENTRE[2],
)
out = ROOT / "pr1_rheostat.usd"
png = ROOT / "pr1_rheostat_ruler.png"
mechanism.write_scale_texture(png, font_loader(assets, spec))
stage = Usd.Stage.CreateNew(str(out))
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
world = UsdGeom.Xform.Define(stage, "/World")
stage.SetDefaultPrim(world.GetPrim())
carriage_x = model.position_m(float(spec.config["initial_ohm"]))
mechanism.author_geometry(stage, z, carriage_x, png.resolve(), shift)
tex = stage.GetPrimAtPath("/World/Materials/PR1v3_Ruler/Texture")
tex.GetAttribute("inputs:file").Set(Sdf.AssetPath("./" + png.name))
stage.GetRootLayer().customLayerData = {
    "chamber:source": "mind2act_eval 1.0.7 tasks/PR1/mechanism.py author_geometry",
    "chamber:spec": spec.instance_id,
    "chamber:frame": f"Chamber scene.yaml `rheostat` object (aabb centre {CENTRE})",
    "chamber:carriage_initial_ohm": float(spec.config["initial_ohm"]),
}
stage.GetRootLayer().Save()
prims = [str(p.GetPath()) for p in stage.Traverse()]
summary = {
    "usd": str(out),
    "texture": str(png),
    "prims": len(prims),
    "has": {
        k: any(p.endswith(k) for p in prims)
        for k in (
            "Scale",
            "ResistanceWindingMesh",
            "EndATerminal",
            "WiperTerminal",
            "Carriage",
            "GuideBar",
        )
    },
    "shift": shift,
    "carriage_x": carriage_x,
    "bytes": out.stat().st_size,
}
print("PR1_EXPORT", json.dumps(summary), flush=True)
app.close()
os._exit(0)
