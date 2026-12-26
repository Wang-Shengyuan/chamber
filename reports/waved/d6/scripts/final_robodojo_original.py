# ruff: noqa: E501
"""D6 Polish-2 probe (v2 of robodojo_original.py: + lights, RTX settings, settled object poses). ORIGINAL side: RoboDojo's own EvalEnv (IsaacLab 2.3 / Isaac Sim 5.1) for
general_pickup eval layout 33 (seed set 0). Saves cam_head / wrist RGB and a probe JSON
(camera intrinsics + world poses, robot joints, pepper prim pose) for the native loader.

    python robodojo_original.py <out_dir>    (CUDA_VISIBLE_DEVICES=7, RoboDojo conda env)
"""

import argparse
import json
import os
import sys

OUT = os.path.abspath(sys.argv[1])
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

# ---- Polish-2: lights, render settings and exact settled object poses
import carb.settings  # noqa: E402
from pxr import UsdLux  # noqa: E402


def _val(v):
    if v is None:
        return None
    if hasattr(v, "path"):
        return str(v.path)
    if isinstance(v, (bool, int, float, str)):
        return v
    try:
        return [float(x) for x in v]
    except (TypeError, ValueError):
        return [str(x) for x in v] if hasattr(v, "__iter__") else str(v)


def _pose(prim):
    m = cache.GetLocalToWorldTransform(prim)
    q = m.RemoveScaleShear().ExtractRotationQuat()
    t = m.ExtractTranslation()
    return [float(x) for x in t], [float(q.GetReal()), *map(float, q.GetImaginary())]


probe["lights"] = {}
for prim in stage.Traverse():
    if prim.HasAPI(UsdLux.LightAPI) or "Light" in str(prim.GetTypeName()):
        attrs = {}
        for a in prim.GetAttributes():
            n = a.GetName()
            if n.startswith(("inputs:", "xformOp", "visibility")) or "light" in n.lower():
                attrs[n] = _val(a.Get())
        pos, quat = _pose(prim)
        probe["lights"][str(prim.GetPath())] = {
            "type": str(prim.GetTypeName()),
            "pos": pos,
            "quat": quat,
            "attrs": attrs,
        }
probe["objects"] = {}
for root in (
    "/World/envs/env_0/rigid",
    "/World/envs/env_0/geometry",
    "/World/envs/env_0/Table",
    "/World/envs/env_0/Ground",
    "/World/envs/env_0/Rooms",
):
    p = stage.GetPrimAtPath(root)
    if not p:
        continue
    for ch in p.GetChildren():
        pos, quat = _pose(ch)
        m = cache.GetLocalToWorldTransform(ch)
        sc = [float(sum(m[i][j] ** 2 for j in range(3)) ** 0.5) for i in range(3)]
        probe["objects"][str(ch.GetPath())] = {
            "pos": pos,
            "quat": quat,
            "scale": sc,
            "type": str(ch.GetTypeName()),
        }
# Settled object poses live in PhysX (USD xforms stay at the spawn identity): read them through
# RoboDojo's own LayoutManager (world frame, w x y z).
lm = env.scene_manager.layout_manager
probe["object_poses"] = {}
for name, kind in lm.instance_type_by_env[0].items():
    try:
        pos, rot = lm.get_instance_pose(env_idx=0, inst_name=name, relative=False)
    except Exception as exc:  # noqa: BLE001
        probe["object_poses"][name] = {"type": kind, "error": repr(exc)}
        continue
    if pos is None:
        continue
    pos = np.asarray(pos.cpu() if hasattr(pos, "cpu") else pos, float).ravel()
    rot = np.asarray(rot.cpu() if hasattr(rot, "cpu") else rot, float).ravel()
    probe["object_poses"][name] = {"type": kind, "pos": pos.tolist(), "quat": rot.tolist()}
for path in list(probe["cameras"]):
    pos, quat = _pose(stage.GetPrimAtPath(path))
    probe["cameras"][path].update(pos=pos, quat=quat)

# ---- Final-B: the table / ground meshes exactly as EvalEnv authors them (UVs, xform ops, MDL)
from pxr import UsdShade  # noqa: E402

probe["meshes"] = {}
for root in ("/World/envs/env_0/Table", "/World/envs/env_0/Ground"):
    p = stage.GetPrimAtPath(root)
    if not p:
        continue
    for prim in [p, *list(p.GetAllChildren())] + [q for c in p.GetAllChildren() for q in c.GetAllChildren()]:
        info = {"type": str(prim.GetTypeName())}
        xf = UsdGeom.Xformable(prim) if prim.IsA(UsdGeom.Xformable) else None
        if xf is not None:
            info["ops"] = [[op.GetOpName(), _val(op.Get())] for op in xf.GetOrderedXformOps()]
            m = cache.GetLocalToWorldTransform(prim)
            info["world"] = [list(map(float, m.GetRow(i))) for i in range(4)]
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            pts = mesh.GetPointsAttr().Get()
            info["n_points"] = len(pts)
            info["extent"] = [list(map(float, min(pts, key=lambda v: v[0]+v[1]+v[2]))), list(map(float, max(pts, key=lambda v: v[0]+v[1]+v[2])))]
            pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
            if pv:
                st = pv.Get()
                info["st_interp"] = str(pv.GetInterpolation())
                info["st_n"] = len(st)
                info["st_head"] = [list(map(float, v)) for v in st[:12]]
                info["st_min"] = [float(min(v[0] for v in st)), float(min(v[1] for v in st))]
                info["st_max"] = [float(max(v[0] for v in st)), float(max(v[1] for v in st))]
            info["idx_head"] = list(map(int, mesh.GetFaceVertexIndicesAttr().Get()[:12]))
            info["pts_head"] = [list(map(float, v)) for v in pts[:12]]
            info["n_faces"] = len(mesh.GetFaceVertexCountsAttr().Get())
            info["normals_interp"] = str(mesh.GetNormalsInterpolation())
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if mat:
            info["material"] = str(mat.GetPath())
            sh = mat.ComputeSurfaceSource("mdl")[0]
            if sh:
                info["shader_inputs"] = {i.GetBaseName(): _val(i.Get()) for i in sh.GetInputs()}
                info["mdl"] = _val(sh.GetPrim().GetAttribute("info:mdl:sourceAsset").Get())
        probe["meshes"][str(prim.GetPath())] = info
s = carb.settings.get_settings()


def _flat(prefix, d, out):
    if isinstance(d, dict):
        for k, v in d.items():
            _flat(f"{prefix}/{k}", v, out)
    elif isinstance(d, (bool, int, float, str)) or d is None:
        out[prefix] = d
    elif isinstance(d, (list, tuple)) and len(d) <= 16:
        out[prefix] = list(d)


flat = {}
for root in (
    "/rtx",
    "/rtx-transient",
    "/renderer",
    "/omni/replicator",
    "/isaaclab",
    "/app/renderer",
):
    _flat(root, s.get(root), flat)
with open(os.path.join(OUT, "original_settings.json"), "w") as f:
    json.dump(flat, f, indent=0, sort_keys=True, default=str)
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
