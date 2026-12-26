"""Final-B, CHAMBER NATIVE side: a task through `IsaacSimNativeWorld` -> `IsaacSimUsdBackend`
(-> `UsdSceneLoader`) on real Isaac Sim 5.1, with no `import mind2act` and no RoboDojo code.

    python final_native.py <chamber_root> <robodojo/general-pickup | mind2act/pr1> <out>

* Renders every camera at 640x480 after reset + 0.5 s of PhysX settling (the parity frames).
* robodojo/general-pickup: runs the task's own oracle (`solution/solve.sh`, the same moves
  through `world.act`): the left ARX X5 is driven by the Tier-0 end-effector controller ->
  X5 IK -> joint PD targets, grasps the pepper by finger contact and lifts it. Records the
  pepper height, the fingers, the IK error, `grasped`, success and `UsdSceneLoader.attachments()`.
* mind2act/pr1: the rheostat is Mind2Act's exported static USD (`@mind2act-mini/
  pr1_rheostat.usd`); its Carriage is a PhysX prismatic body. The joint drive moves it to the
  target while the world steps (zero actions), so the task's `world/hooks.py` reads the PhysX
  joint through the episode tracker every control step.
"""

import json
import os
import sys
import time
from pathlib import Path

ROOT, TASK, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]).absolute()
sys.path.insert(0, str(ROOT / "src"))
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("CHAMBER_KIT_PORTABLE_ROOT", "/mnt/workspace/chamber/cache/isaacsim51-kit")
os.environ.setdefault("CHAMBER_ASSET_ROBODOJO_REPO", "/root/robodojo_xjb/RoboDojo")
os.environ.setdefault("CHAMBER_ASSET_MIND2ACT_MINI", "/mnt/workspace/chamber/assets/mind2act-mini")
t0 = time.time()

from PIL import Image  # noqa: E402

from chamber.engines.isaacsim.native import IsaacSimNativeWorld, IsaacSimUsdBackend  # noqa: E402
from chamber.engines.native_world import BatchEnvBackend  # noqa: E402
from chamber.sdk.config import WorldConfig  # noqa: E402
from chamber.sdk.world import Action, ObserveRequest  # noqa: E402

CAMS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
world_dir = ROOT / "benchmarks" / TASK / "world"
config = WorldConfig(
    scene_config=str(world_dir / "scene.yaml"),
    cameras=CAMS,
    image_hw=(480, 640),
    robot="arx_x5_dual",
    controller="bimanual_ee",
    task_name=TASK,
)
world = IsaacSimNativeWorld(config, max_steps=400, artifacts_dir=OUT / "artifacts")
backend = world.backend
assert isinstance(backend, BatchEnvBackend) and isinstance(backend.batch, IsaacSimUsdBackend)
usd = backend.batch
world.reset(0)
loader = usd.loader
t_build = time.time() - t0
loader.step(int(round(0.5 / loader.physics_dt)))
metrics: dict = {
    "task": TASK,
    "backend": usd.name,
    "scene_file": world.task.scene.raw.get("scene_file"),
    "build_s": round(t_build, 1),
    "look": loader.look,
    "objects": dict(loader.objects),
    "asset_objects": dict(loader.asset_objects),
    "spawned": list(loader.spawned),
    "joints": {k: {"path": v["path"], "asset": v["asset"]} for k, v in loader.joints.items()},
    "log": loader.log,
}


def shoot(tag: str) -> None:
    for cam in CAMS:
        img = loader.render(cam, warmup=8)
        if img is not None:
            Image.fromarray(img).save(OUT / f"native_{tag}_{cam}.png")


shoot("start")


def act(left, right=None, g_left=-1.0, g_right=-1.0):
    a = list(left) + [0.0, 0.0, 0.0, g_left] + list(right or [0.0] * 3) + [0.0, 0.0, 0.0, g_right]
    return world.act(Action(tool="step", args={"action": a}, cameras=[])).proprio


if TASK.startswith("robodojo"):
    pepper0 = loader.object_pose("pepper")[0]
    trace = []

    def rec(phase):
        z = float(loader.object_pose("pepper")[0][2])
        trace.append(
            {
                "phase": phase,
                "pepper_z": round(z, 5),
                "tool": [round(v, 4) for v in usd.measured(0)[0]],
                "fingers": [round(float(f), 4) for f in usd.fingers(0)],
                "ik_err_m": round(usd.ik_error[0], 4),
                "grasped": usd.state(0)["grasped"],
            }
        )

    def move(target, gripper, phase):
        pos = world.observe(ObserveRequest(cameras=[])).proprio["robot0_eef_pos"]
        for _ in range(40):
            delta = [t - p for t, p in zip(target, pos, strict=True)]
            if max(abs(d) for d in delta) < 1e-4:
                return
            left = [max(-1.0, min(1.0, d / 0.05)) for d in delta]
            pos = act(left, g_left=gripper)["robot0_eef_pos"]
            rec(phase)

    pep = [float(v) for v in pepper0]
    above = (pep[0], pep[1], 0.95)
    move(above, -1.0, "above")
    move(pep, -1.0, "descend")
    for _ in range(3):
        act([0.0] * 3, g_left=1.0)
        rec("close")
    shoot("grasp")
    move(above, 1.0, "lift")
    for _ in range(10):
        act([0.0] * 3, g_left=1.0)
        rec("hold")
    shoot("lifted")
    record = world.finish()
    z_settled = float(pepper0[2])
    metrics["grasp"] = {
        "pepper_settled_z": z_settled,
        "pepper_final_z": trace[-1]["pepper_z"],
        "pepper_lift_m": round(trace[-1]["pepper_z"] - z_settled, 4),
        "pepper_z_max": max(t["pepper_z"] for t in trace),
        "control_steps": len(trace),
        "attachments": loader.attachments(),
        "grasped_final": usd.state(0)["grasped"],
        "trace_every_5": trace[::5] + [trace[-1]],
    }
    metrics["record"] = {
        "total_steps": record.total_steps,
        "metrics": record.metrics,
    }
else:
    j = loader.joints["carriage"]
    metrics["carriage_q_reset"] = loader.joint_q("carriage")
    ohm = []
    j["drive_api"].GetStiffnessAttr().Set(200.0)
    j["drive_api"].GetDampingAttr().Set(20.0)
    j["drive_api"].CreateTargetPositionAttr(0.285)
    for step in range(1, 91):  # 3 s at 30 Hz, the world stepping (zero actions)
        act([0.0] * 3, [0.0] * 3)
        m = world.episode.metrics()
        ohm.append((step, round(loader.joint_q("carriage"), 5), m.get("resistance_ohm")))
    j["drive_api"].GetStiffnessAttr().Set(0.0)
    for _ in range(15):  # released: 0.5 s hold
        act([0.0] * 3, [0.0] * 3)
    shoot("adjusted")
    record = world.finish()
    metrics["hook"] = {
        "carriage_q_final_m": loader.joint_q("carriage"),
        "trace_every_15": ohm[::15],
        "record_metrics": record.metrics,
        "attachments": loader.attachments(),
    }
    rheo = loader.stage.GetPrimAtPath(loader.asset_objects.get("rheostat", "/none"))
    prefix = str(rheo.GetPath()) + "/" if rheo else "/none/"
    names = sorted(
        {p.GetName() for p in loader.stage.Traverse() if str(p.GetPath()).startswith(prefix)}
    )
    metrics["rheostat_prims"] = {
        k: any(n.endswith(k) for n in names)
        for k in ("Scale", "ResistanceWindingMesh", "EndATerminal", "WiperTerminal", "Carriage")
    }
metrics["mind2act_modules_loaded"] = sorted(m for m in sys.modules if "mind2act" in m.lower())
metrics["robodojo_modules_loaded"] = sorted(
    m for m in sys.modules if m.split(".")[0] in ("env", "task", "src") and "chamber" not in m
)
metrics["total_s"] = round(time.time() - t0, 1)
(OUT / "native_metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
print("FINAL_NATIVE_DONE", json.dumps({k: metrics[k] for k in ("build_s", "total_s")}), flush=True)
world.close()
os._exit(0)
