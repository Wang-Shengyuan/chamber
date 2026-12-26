# ruff: noqa: E501
"""D6 parity, ORIGINAL side: RoboDojo's own EvalEnv (IsaacLab 2.3 / Isaac Sim 5.1) for
general_pickup eval layout 33 (seed set 0). Saves cam_head / wrist RGB and a probe JSON
(camera intrinsics + world poses, robot joints, pepper prim pose) for the native loader.

    python robodojo_original.py <out_dir>    (CUDA_VISIBLE_DEVICES=7, RoboDojo conda env)
"""

import argparse
import json
import os
import sys

OUT = sys.argv[1]
ROOT = "/root/robodojo_xjb/RoboDojo"
TASK, LAYOUT = "general_pickup", 33
CACHE = "/mnt/workspace/chamber/cache/isaacsim51-kit"
for i, p in enumerate((ROOT, os.path.join(ROOT, "XPolicyLab"))):
    sys.path.insert(i, p)
os.chdir(ROOT)
os.environ.setdefault("ROBODOJO_RUN_ID", "chamber_d6_parity")
os.makedirs(OUT, exist_ok=True)

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
kit = (
    f" --portable-root {CACHE} --enable isaacsim.replicator.behavior"
    " --enable isaacsim.sensors.camera"
    f" --/renderer/activeGpu={os.environ['CUDA_VISIBLE_DEVICES']} --/renderer/multiGpu/enabled=false"
)
app_args = parser.parse_args(["--enable_cameras", "--headless", "--kit_args", kit])
from env.camera_manager.capture.render_sync import add_zero_delay_kit_args  # noqa: E402

add_zero_delay_kit_args(app_args)
app = AppLauncher(app_args).app

import importlib  # noqa: E402
import time  # noqa: E402

import client_server.ws.model_client as model_client  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402


class _NoPolicy:
    def __init__(self, *a, **k):
        pass

    def call(self, *a, **k):
        return None

    def close(self):
        pass


model_client.WsModelClient = _NoPolicy
import src.eval_client.eval_env as eval_env_mod  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

eval_env_mod.WsModelClient = _NoPolicy
from env.global_configs import BENCHMARK, ROOT_DIR  # noqa: E402
from utils.load_file import load_yaml  # noqa: E402
from utils.pipeline_utils import process_config, process_randomization  # noqa: E402

t0 = time.time()
registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")
cfg_dir = os.path.join(ROOT_DIR, "env_cfg")
eval_cfg = load_yaml(os.path.join(cfg_dir, "arx_x5.yml"))
eval_cfg.update(
    task_name=TASK,
    num_envs=1,
    device_id=0,
    eval_batch=False,
    policy_name="chamber",
    additional_info="chamber",
    seed=0,
    physx_monitor_enabled=False,
)
deploy_cfg = {
    "policy_name": "chamber",
    "port": 1,
    "host": "localhost",
    "protocol": "ws",
    "policy_server_url": "ws://localhost:1",
    "evaluation_id": "chamber_d6",
    "trial_id": "chamber",
    "action_case_id": "chamber",
    "repeat_index": None,
}
c = eval_cfg["config"]
task_cfg = registry.task_config_path(os.path.join(ROOT_DIR, "task", BENCHMARK, "config"), TASK)
env_cfg = OmegaConf.create(
    {
        "sim": load_yaml(os.path.join(cfg_dir, "sim", c["sim"] + ".yml")),
        "scene": load_yaml(os.path.join(cfg_dir, "scene", c["scene"] + ".yml")),
        "camera": load_yaml(os.path.join(cfg_dir, "camera", c["camera"] + ".yml")),
        "robot": load_yaml(os.path.join(cfg_dir, "robot", c["robot"] + ".yml")),
        "task_env": load_yaml(task_cfg),
        "eval_cfg": eval_cfg,
        "deploy_cfg": deploy_cfg,
    }
)
OmegaConf.update(env_cfg, "sim.scene.num_envs", 1, force_add=True)
OmegaConf.update(env_cfg, "eval_cfg.num_envs", 1, force_add=True)
env_cfg = process_randomization(env_cfg)
env_cfg, eval_num = process_config(env_cfg, task_name=TASK)
eval_cfg["eval_num"] = eval_num
freq = eval_cfg["observation"].get("collect_freq", 0)
OmegaConf.update(env_cfg, "camera.default_frequency", freq, force_add=True)
env_cfg.sim.seed = [0]
env = eval_env_mod.create_eval_env(env_cfg, app, resume_state=None)
env._stream_vision = lambda *_a, **_k: None
t_build = time.time() - t0
env.reset(seed=[LAYOUT])
env.run_reward()
t_reset = time.time() - t0

import omni.usd  # noqa: E402
from pxr import UsdGeom  # noqa: E402

stage = omni.usd.get_context().get_stage()
cache = UsdGeom.XformCache()
probe = {
    "task": TASK,
    "layout": LAYOUT,
    "build_s": round(t_build, 1),
    "reset_s": round(t_reset, 1),
    "cameras": {},
    "prims": {},
    "robots": {},
}
for prim in stage.Traverse():
    path = str(prim.GetPath())
    if (
        prim.IsA(UsdGeom.Camera)
        and "/env_0/" in path
        or prim.IsA(UsdGeom.Camera)
        and "cam" in path.lower()
    ):
        cam = UsdGeom.Camera(prim)
        m = cache.GetLocalToWorldTransform(prim)
        probe["cameras"][path] = {
            "matrix": [list(map(float, m.GetRow(i))) for i in range(4)],
            "focal": float(cam.GetFocalLengthAttr().Get() or 0),
            "h_ap": float(cam.GetHorizontalApertureAttr().Get() or 0),
            "v_ap": float(cam.GetVerticalApertureAttr().Get() or 0),
            "clip": list(map(float, cam.GetClippingRangeAttr().Get() or (0, 0))),
        }
    depth = path.count("/")
    if path.startswith("/World/envs/env_0/") and depth <= 4:
        m = cache.GetLocalToWorldTransform(prim)
        refs = []
        for spec in prim.GetPrimStack():
            for r in spec.referenceList.prependedItems:
                refs.append(str(r.assetPath))
            for r in spec.payloadList.prependedItems:
                refs.append(str(r.assetPath))
        probe["prims"][path] = {
            "t": list(map(float, m.ExtractTranslation())),
            "type": str(prim.GetTypeName()),
            "refs": refs,
        }
rm = env.robot_manager
for robot in rm.robot_list:
    probe["robots"][robot.arm_name] = {
        "joints": [float(v) for v in rm.get_joint(robot, env_idx_list=[0])[0]],
        "ee_pose": [float(v) for v in rm.get_real_endpose(robot, env_idx_list=[0])[0]],
    }
env.obs_manager.render_for_capture()
data = env.obs_manager.get_obs(env_idx_list=[0])[0]
vision = data.get("vision") or {}
for name, v in vision.items():
    if isinstance(v, dict) and "color" in v:
        img = np.asarray(v["color"])[..., :3].astype(np.uint8)
        Image.fromarray(img).save(os.path.join(OUT, f"original_{name}.png"))
        probe.setdefault("frames", {})[name] = list(img.shape)
probe["instruction"] = str(env.obs_manager.instruction[0])
probe["total_s"] = round(time.time() - t0, 1)
with open(os.path.join(OUT, "original_probe.json"), "w") as f:
    json.dump(probe, f, indent=1)
print(
    "D6_ORIGINAL_DONE",
    json.dumps({k: probe[k] for k in ("build_s", "reset_s", "total_s")}),
    flush=True,
)
os._exit(0)
