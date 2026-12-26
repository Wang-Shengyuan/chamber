"""D6 parity, CHAMBER NATIVE side: a chamber/0.4 task's `world/scene.yaml` + `scene_file` +
`scene.assets` loaded by `chamber.engines.isaacsim.usd_loader` on real Isaac Sim 5.1.

    python native_parity.py <chamber_root> <task: robodojo/general-pickup | mind2act/pr1> <out>

* Renders cam_head / cam_left_wrist / cam_right_wrist at 640x480 (RTX) after the scene
  settles under PhysX gravity + contacts.
* robodojo/general-pickup: the left ARX X5 articulation grasps the pepper with joint targets
  from a numeric IK (X5 URDF kinematics) and lifts it; friction only (no attach), checked by
  `UsdSceneLoader.attachments()` and the measured pepper height.
* mind2act/pr1: the carriage's PhysX prismatic joint is driven from the 10 ohm mark to the
  target; the task's own `world/hooks.py` reads the PhysX joint through `HookWorldView` every
  control step.
"""

import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT, TASK, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
sys.path.insert(0, str(ROOT / "src"))
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()
from chamber.engines.isaacsim import usd_loader as ul  # noqa: E402

CACHE = "/mnt/workspace/chamber/cache/isaacsim51-kit"
os.environ.setdefault("CHAMBER_KIT_PORTABLE_ROOT", CACHE)
app = ul.start_app(["--enable", "isaacsim.sensors.camera"])

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

from chamber.engines.native_world import HookWorldView, NativeScene  # noqa: E402

world_dir = ROOT / "benchmarks" / TASK / "world"
scene = NativeScene.parse(
    yaml.safe_load((world_dir / "scene.yaml").read_text()),
    world_dir=world_dir,
    robot="arx_x5_dual",
    controller="bimanual_ee",
)
assets = {
    "robodojo-repo": os.environ.get("CHAMBER_ASSET_ROBODOJO_REPO", "/root/robodojo_xjb/RoboDojo"),
    "mind2act-mini": os.environ.get(
        "CHAMBER_ASSET_MIND2ACT_MINI", "/mnt/workspace/chamber/assets/mind2act-mini"
    ),
}
cams = ("cam_head", "cam_left_wrist", "cam_right_wrist")
loader = ul.UsdSceneLoader(scene, assets, cameras=cams, hw=(480, 640), work_dir=OUT / "work")
loader.build()
t_build = time.time() - t0
metrics: dict = {
    "task": TASK,
    "scene_file": scene.raw.get("scene_file"),
    "resolved_scene_file": str(loader.scene_path),
    "physics_dt": loader.physics_dt,
    "build_s": round(t_build, 1),
    "bound_objects": {k: v for k, v in loader.objects.items() if k not in loader.spawned},
    "spawned_objects": list(loader.spawned),
    "robots": loader.robot_paths,
    "dof_names": [list(r.dof_names) for r in loader.robots],
    "camera_paths": loader.camera_paths,
}
print("BUILD", json.dumps(metrics), flush=True)
for i in range(len(loader.robots)):
    for link in ("base_link", "camera", "link6"):
        try:
            metrics.setdefault("links", {})[f"robot{i}/{link}"] = loader.link_pose(i, link).tolist()
        except Exception as exc:  # noqa: BLE001
            metrics.setdefault("links", {})[f"robot{i}/{link}"] = repr(exc)

# ----------------------------------------------------------------- settle (gravity + contacts)
track = [n for n in ("pepper",) if n in loader.objects]
z0 = {n: float(loader.object_pose(n)[0][2]) for n in track}
loader.step(int(round(0.5 / loader.physics_dt)))  # 0.5 s
settle = {n: float(loader.object_pose(n)[0][2]) for n in track}
metrics["settle"] = {n: {"z_init": z0[n], "z_after_0p5s": settle[n]} for n in track}


def shoot(tag: str) -> None:
    for cam in cams:
        img = loader.render(cam, warmup=8)
        if img is not None:
            Image.fromarray(img).save(OUT / f"native_{tag}_{cam}.png")
            metrics.setdefault("frames", {})[f"{tag}_{cam}"] = list(img.shape)


shoot("start")

# ----------------------------------------------------------------- X5 kinematics (URDF)
X5_JOINTS = (
    ((0.0, 0.0, 0.0605), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.02, 0.0, 0.04), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((-0.264, 0.0, 0.0), (3.1416, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((0.245, 0.0, -0.056), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((0.06775, 0.0005, -0.0865), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.02895, 0.0, 0.0865), (-3.1416, 0.0, 0.0), (1.0, 0.0, 0.0)),
)
# Elbow-up working range of the ARX X5 (Mind2Act's rest pose is inside it).
Q_LO = np.array([-1.6, 0.0, 0.0, -1.7, -1.7, -3.1])
Q_HI = np.array([1.6, 3.0, 3.0, 1.7, 1.7, 3.1])
X5_REST = np.array([0.0, 1.1345, 1.7453, -1.1345, 0.0, 0.0])
R_DOWN = np.array(((0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (-1.0, 0.0, 0.0)))


def axis_rot(axis, angle):
    x, y, z = axis
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def rpy(r, p, y):
    return axis_rot((0, 0, 1), y) @ axis_rot((0, 1, 0), p) @ axis_rot((1, 0, 0), r)


class X5:
    def __init__(self, base, offset):
        self.base, self.offset, self.links = base, offset, []
        for xyz, ang, axis in X5_JOINTS:
            t = np.eye(4)
            t[:3, :3], t[:3, 3] = rpy(*ang), xyz
            self.links.append((t, axis))

    def flange(self, q):
        t = self.base.copy()
        for a, (o, axis) in zip(q, self.links, strict=True):
            m = np.eye(4)
            m[:3, :3] = axis_rot(axis, float(a))
            t = t @ o @ m
        return t

    def grasp(self, q):
        t = self.flange(q)
        return t[:3, 3] + t[:3, 0] * self.offset, t[:3, :3]

    def ik(self, pos, rot, seed, iters=200):
        q = np.asarray(seed, float).copy()

        def err(qv):
            p, r = self.grasp(qv)
            dr = rot @ r.T
            aa = 0.5 * np.array([dr[2, 1] - dr[1, 2], dr[0, 2] - dr[2, 0], dr[1, 0] - dr[0, 1]])
            return np.concatenate([np.asarray(pos) - p, 0.3 * aa])

        for _ in range(iters):
            e = err(q)
            if np.linalg.norm(e) < 1e-6:
                break
            jac = np.zeros((6, 6))
            for j in range(6):
                dq = np.zeros(6)
                dq[j] = 1e-6
                jac[:, j] = (e - err(q + dq)) / 1e-6
            step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-3 * np.eye(6), e)
            q = np.clip(q + step, Q_LO, Q_HI)
        return q, float(np.linalg.norm(err(q)[:3]))


def arm_index(names):
    return [names.index(f"joint{i}") for i in range(1, 7)], [
        names.index(j) for j in ("joint7", "joint8") if j in names
    ]


def drive_to(robot, q_arm, grip, steps, *, extra=None):
    names = list(loader.robots[robot].dof_names)
    ai, gi = arm_index(names)
    start = loader.robot_q(robot)
    goal = start.copy()
    goal[ai] = q_arm
    for g in gi:
        goal[g] = grip
    sub = scene.n_substeps
    for k in range(1, steps + 1):
        a = k / steps
        target = start + (goal - start) * (0.5 - 0.5 * math.cos(math.pi * a))
        loader.set_robot_targets(robot, target)
        loader.step(sub)
        if extra is not None:
            extra()


if TASK.startswith("robodojo"):
    names = list(loader.robots[0].dof_names)
    ai, gi = arm_index(names)
    base = loader.link_pose(0, "base_link")
    q_now = loader.robot_q(0)[ai]
    kin = X5(base, 0.0)
    fk = kin.flange(q_now)
    real6 = loader.link_pose(0, "link6")
    props = loader.robots[0].dof_properties
    metrics["dof_limits"] = [[float(props["lower"][k]), float(props["upper"][k])] for k in ai]
    metrics["fk_check_link6_err_m"] = float(np.linalg.norm(fk[:3, 3] - real6[:3, 3]))
    kin = X5(base, 0.13)
    pep, pq = loader.object_pose("pepper")
    metrics["pepper_rest"] = pep.tolist()
    trace = []

    def rec():
        trace.append(float(loader.object_pose("pepper")[0][2]))

    def grasp_rot(theta, jaw_sign):
        """Approach axis leaning `theta` outward from straight down; jaw axis horizontal."""
        u = np.array([pep[0] - base[0, 3], pep[1] - base[1, 3], 0.0])
        u /= np.linalg.norm(u)
        a = math.sin(theta) * u + math.cos(theta) * np.array([0.0, 0.0, -1.0])
        j = jaw_sign * np.array([-u[1], u[0], 0.0])
        return np.column_stack([a, j, np.cross(a, j)])

    best = None
    for deg in range(0, 75, 5):
        for sign in (1.0, -1.0):
            rot = grasp_rot(math.radians(deg), sign)
            for seed0 in (
                X5_REST,
                np.array([0.3, 1.0, 1.0, -0.5, 0.0, 0.0]),
                np.array([0.3, 1.8, 1.2, -0.6, 0.0, 0.0]),
            ):
                q, err = kin.ik((pep[0], pep[1], pep[2]), rot, seed0)
                cand = (err, deg, sign, q, rot)
                if best is None or err < best[0] - 1e-4:
                    best = cand
        if best is not None and best[0] < 0.002:
            break
    _, tilt_deg, jaw_sign, q_grasp, rot = best
    approach = rot[:, 0]
    metrics["grasp_pose"] = {"tilt_deg": tilt_deg, "jaw_sign": jaw_sign, "ik_err_m": best[0]}
    plan = []
    seed = q_grasp
    drive_to(0, X5_REST, 0.044, 40, extra=rec)  # zero pose -> elbow-up rest first
    for label, off, grip, steps in (
        ("pregrasp", -0.10 * approach, 0.044, 60),
        ("descend", np.zeros(3), 0.044, 40),
        ("close", np.zeros(3), -0.01, 20),
        ("hold", np.zeros(3), -0.01, 10),
        ("lift", np.array([0.0, 0.0, 0.15]), -0.01, 50),
        ("hold_up", np.array([0.0, 0.0, 0.15]), -0.01, 25),
    ):
        q, perr = kin.ik(pep + off, rot, seed)
        seed = q
        drive_to(0, q, grip, steps, extra=rec)
        q_real = loader.robot_q(0)[ai]
        real_grasp = kin.grasp(q_real)[0]
        plan.append(
            {
                "phase": label,
                "ik_err_m": perr,
                "pepper_z": trace[-1],
                "target": (pep + off).tolist(),
                "grasp_point": real_grasp.tolist(),
                "q_track_err_rad": float(np.max(np.abs(q_real - q))),
                "q_target": q.tolist(),
                "q_real": q_real.tolist(),
                "fingers": [float(loader.robot_q(0)[g]) for g in gi],
            }
        )
        if label == "close":
            shoot("grasp")
    lifted = trace[-1] - metrics["settle"]["pepper"]["z_after_0p5s"]
    metrics["grasp"] = {
        "plan": plan,
        "pepper_lift_m": lifted,
        "pepper_z_max": max(trace),
        "success_lifted_gt_0p10": lifted > 0.10,
        "attachments": loader.attachments(),
        "control_steps": len(trace),
    }
    shoot("lifted")
else:
    spec = importlib.util.spec_from_file_location("pr1_hooks", world_dir / "hooks.py")
    hooks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hooks)

    class Episode:  # the slice of EpisodeTracker HookWorldView reads / writes
        def __init__(self):
            self.flags, self.hook_metrics, self.step, self.seed = {}, {}, 0, 0

        def state_dict(self):
            q = loader.joint_q("carriage")
            return {
                "bodies": {},
                "joints": {"carriage": {"q": q, "range": [0.0, 0.4]}},
                "flags": dict(self.flags),
                "grasped": [],
            }

    ep = Episode()
    view = HookWorldView(ep)
    hooks.on_reset(view)
    metrics["hook_reset"] = {"ohm": ep.hook_metrics["resistance_ohm"], "flags": dict(ep.flags)}
    j = loader.joints["carriage"]
    target_q = 0.285
    j["drive_api"].CreateStiffnessAttr(200.0)
    j["drive_api"].CreateDampingAttr(20.0)
    j["drive_api"].CreateTargetPositionAttr(float(target_q))
    trace = []
    for step in range(1, 91):  # 3 s at 30 Hz
        loader.step(scene.n_substeps)
        ep.step = step
        hooks.on_step(view)
        trace.append(
            (
                round(loader.joint_q("carriage"), 5),
                ep.hook_metrics["resistance_ohm"],
                ep.flags.get("resistance_in_range"),
            )
        )
    j["drive_api"].GetStiffnessAttr().Set(0.0)
    for step in range(91, 106):  # released: 0.5 s hold
        loader.step(scene.n_substeps)
        ep.step = step
        hooks.on_step(view)
    metrics["hook"] = {
        "carriage_q_final_m": loader.joint_q("carriage"),
        "resistance_ohm_final": ep.hook_metrics["resistance_ohm"],
        "resistance_in_range": ep.flags.get("resistance_in_range"),
        "trace_every_15": trace[::15],
        "first_in_range_step": next((k + 1 for k, t in enumerate(trace) if t[2]), None),
        "attachments": loader.attachments(),
    }
    shoot("adjusted")

metrics["total_s"] = round(time.time() - t0, 1)
(OUT / "native_metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
print("D6_NATIVE_DONE", json.dumps({k: metrics.get(k) for k in ("build_s", "total_s")}), flush=True)
loader.close()
os._exit(0)
