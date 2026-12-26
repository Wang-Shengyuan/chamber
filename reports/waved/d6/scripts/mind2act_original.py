# ruff: noqa: E501
"""D6 parity, ORIGINAL side: Mind2Act's own episode stack (mind2act_eval 1.0.7, stock
SimulationApp, X5Robot, PR1 `build(spec, ctx)`) for PR1_medium_04b867fb0d33c0b3. Saves the
head / wrist RGB, the measured starting resistance and a probe JSON.

    python mind2act_original.py <out_dir>    (CUDA_VISIBLE_DEVICES=7, RoboDojo conda env)
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

OUT = Path(sys.argv[1])
ASSETS = "/mnt/workspace/chamber/assets/mind2act-mini"
SPEC = f"{ASSETS}/specs/PR1/medium/clean/PR1_medium_04b867fb0d33c0b3.json"
CACHE = "/mnt/workspace/chamber/cache/isaacsim51-kit"
sys.path.insert(0, "/mnt/workspace/chamber/envs/isaacsim51-overlay/site-packages")
os.environ.setdefault("MIND2ACT_KIT_START_INTERVAL_S", "0")
OUT.mkdir(parents=True, exist_ok=True)
work = OUT / "work"
work.mkdir(exist_ok=True)
if not (work / "kit").exists():
    (work / "kit").symlink_to(CACHE, target_is_directory=True)
t0 = time.time()
from mind2act_eval.contracts import Action, BuildContext  # noqa: E402
from mind2act_eval.internal import _episode_assets, _material_search_asset_ids, read_spec  # noqa: E402

spec = read_spec(Path(SPEC))
assets = _episode_assets(spec, argparse.Namespace(asset_root=ASSETS, variation_manifest=None))
receipt = None
ids = _material_search_asset_ids(spec)
if ids:
    from mind2act_eval.sim.material_closure import configure_mdl_search

    receipt = configure_mdl_search(assets, ids)
from mind2act_eval.robot import X5Robot  # noqa: E402
from mind2act_eval.sim import IsaacSimulator  # noqa: E402

sim = IsaacSimulator(
    spec.clock,
    work,
    physical_gpu=int(os.environ["CUDA_VISIBLE_DEVICES"]),
    cameras=spec.config.get("cameras"),
)
if receipt is not None:
    from mind2act_eval.sim.material_closure import verify_native_mdl_search

    verify_native_mdl_search(receipt)
robot = X5Robot(
    rgb_reader=sim.rgb,
    usd_path=assets.resolve("x5"),
    rest=spec.config.get("robot_rest"),
    physics_hz=spec.clock.physics_hz,
)
from mind2act_eval.sim.station_deployment import prepare_open_station  # noqa: E402

sim.open_stage(prepare_open_station(spec, assets, work))
from mind2act_eval.tasks.catalog import load_task  # noqa: E402

task = load_task(spec.task_id)
ctx = BuildContext(sim, robot, assets, work)
for service in (robot, sim):
    bind = getattr(service, "bind_task_instance", None)
    if bind is not None:
        bind(spec, work)
scene = task.build(spec, ctx)
robot.initialize(ctx.world)
sim.ready()
t_build = time.time() - t0
rest = list(spec.config["robot_rest"])
hold = Action(tuple(rest[:6]), tuple(rest[:6]), 1.0, 1.0)
ohm = []
for tick in range(1, 31):  # 0.25 s of physics at 120 Hz with the arms holding rest
    scene.before_step(tick)
    robot.apply(hold)
    sim.step(render=False)
    scene.after_step(tick)
    ohm.append(float(scene._model.ohm(scene._read()[0])))  # noqa: SLF001
sim.prepare_observation(True)
frames = sim.rgb()
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import UsdGeom  # noqa: E402

for name, img in frames.items():
    Image.fromarray(np.asarray(img)[..., :3].astype(np.uint8)).save(OUT / f"original_{name}.png")
stage = sim.stage
cache = UsdGeom.XformCache()
probe = {
    "spec": spec.instance_id,
    "build_s": round(t_build, 1),
    "instruction": scene.instruction,
    "ohm_start": ohm[0],
    "ohm_after_30_ticks": ohm[-1],
    "frames": {k: list(np.shape(v)) for k, v in frames.items()},
    "carriage_world": list(map(float, scene._read())),  # noqa: SLF001
    "prims": {},
}
for prim in stage.GetPseudoRoot().GetChildren():
    for child in prim.GetChildren():
        m = cache.GetLocalToWorldTransform(child)
        probe["prims"][str(child.GetPath())] = list(map(float, m.ExtractTranslation()))
for arm in ("Left", "Right"):
    for link in ("base_link", "link6", "camera"):
        p = stage.GetPrimAtPath(f"/World/Robot{arm}/Asset/{link}")
        if p.IsValid():
            m = cache.GetLocalToWorldTransform(p)
            probe["prims"][str(p.GetPath())] = [list(map(float, m.GetRow(i))) for i in range(4)]
for path in ("/World/HeadCamera", "/World/RobotLeft/Asset/camera/PhysCoWristCamera"):
    p = stage.GetPrimAtPath(path)
    if p.IsValid():
        m = cache.GetLocalToWorldTransform(p)
        cam = UsdGeom.Camera(p)
        probe["prims"][path] = {
            "matrix": [list(map(float, m.GetRow(i))) for i in range(4)],
            "focal": float(cam.GetFocalLengthAttr().Get()),
            "h_ap": float(cam.GetHorizontalApertureAttr().Get()),
            "v_ap": float(cam.GetVerticalApertureAttr().Get()),
        }
probe["total_s"] = round(time.time() - t0, 1)
(OUT / "original_probe.json").write_text(json.dumps(probe, indent=1))
print(
    "D6_ORIGINAL_DONE",
    probe["build_s"],
    probe["ohm_start"],
    probe["ohm_after_30_ticks"],
    flush=True,
)
scene.close()
sim.prepare_for_os_exit()
os._exit(0)
