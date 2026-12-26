"""Wave D1, step 2 (runs on 5090b): Chamber's zero-pack `MujocoNativeWorld` vs Original LIBERO.

`import libero` / `import robosuite` are blocked for the whole process (a `sys.meta_path`
guard raises on any attempt), so everything below runs on Chamber + MuJoCo alone:

* builds `benchmarks/libero-spatial/spatial-0` exactly as the world process would
  (`chamber.generate.validate.world_config`: the `libero-assets` store asset resolves via
  `$CHAMBER_ASSET_LIBERO_ASSETS`), on real MuJoCo with the task's real MJCF;
* renders `agentview` / `robot0_eye_in_hand` at LIBERO's demo_0 initial state and scores
  them against Original LIBERO's frames (MAE, PSNR, SSIM);
* replays the dataset demos' recorded actions through `world.act` (real `OSC_POSE`
  torques, real finger contacts, no attach / weld grasp) and compares EE trajectories,
  bowl motion, grasp and `success` with Original LIBERO's replay of the same actions;
* runs `benchmarks/metaworld/{reach,button-press}` on real MuJoCo with their oracles'
  waypoints and renders them.

    python chamber_parity.py --repo ... --ref <extract_libero.py --out> --out ...
"""

import argparse
import dataclasses
import importlib.abc
import json
import os
import re
import sys
from pathlib import Path

BLOCKED = ("libero", "robosuite")


class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):  # noqa: ANN001, ANN201
        if name.split(".")[0] in BLOCKED:
            raise ImportError(f"wave-d1 guard: `import {name}` is forbidden in the Chamber run")
        return None


sys.meta_path.insert(0, Block())

import cv2  # noqa: E402
import numpy as np  # noqa: E402

SECRET = "wave-d1-parity"
os.environ.setdefault("CHAMBER_RECORD_SECRET", SECRET)


def make_world(task_dir: Path, artifacts: Path):
    """The task's world as its world process builds it: the `WorldConfig` lowered by
    `chamber.generate.validate.world_config` (`reports/waved/d1/world_configs.json`, made on
    a machine with Harbor), with store assets resolved like the host (`$CHAMBER_ASSET_<NAME>`).
    """
    from chamber.engines.mujoco.native import MujocoNativeWorld
    from chamber.sdk.config import WorldConfig
    from chamber.sdk.record import claim_process_secret

    configs = json.loads((Path(__file__).parents[1] / "world_configs.json").read_text())
    rel = task_dir.relative_to(task_dir.parents[1])
    data = dict(configs[str(rel)])
    data["scene_config"] = str(task_dir.parents[2] / data["scene_config"])
    # `chamber.spec.runtime_spec.asset_env_var` (that module needs `tomli_w`, absent here).
    env = {n: "CHAMBER_ASSET_" + re.sub(r"[^A-Za-z0-9]", "_", n).upper() for n in data["assets"]}
    data["assets"] = {n: os.environ.get(env[n], p) for n, p in data["assets"].items()}
    for key in ("cameras", "image_hw"):
        data[key] = tuple(data[key])
    config = WorldConfig(**data)
    os.environ["CHAMBER_TASK_WORLD_DIR"] = str(task_dir / "world")
    claim_process_secret()
    world = MujocoNativeWorld.from_config(
        config, seed=0, max_steps=100000, blind=True, artifacts_dir=str(artifacts)
    )
    return world, config


def step(world, action):
    from chamber.sdk.world import Action

    return world.act(Action(tool="step", args={"action": [float(a) for a in action]}))


# --------------------------------------------------------------------------- image metrics


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(float) - b.astype(float)) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Mean SSIM over RGB channels (Wang et al. 2004, 11x11 Gaussian, sigma 1.5)."""
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    out = []
    for ch in range(3):
        x, y = a[..., ch].astype(float), b[..., ch].astype(float)

        def blur(z):
            return cv2.GaussianBlur(z, (11, 11), 1.5)

        mx, my = blur(x), blur(y)
        sxx, syy, sxy = blur(x * x) - mx**2, blur(y * y) - my**2, blur(x * y) - mx * my
        num = (2 * mx * my + c1) * (2 * sxy + c2)
        den = (mx**2 + my**2 + c1) * (sxx + syy + c2)
        out.append(float(np.mean(num / den)))
    return float(np.mean(out))


def label(img: np.ndarray, text: str) -> np.ndarray:
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return img


# --------------------------------------------------------------------------- LIBERO


def replay(world, backend, load_demo, ref: dict) -> dict:
    """Chamber's replay of each demo's actions, compared with an Original-LIBERO replay."""
    demos = {}
    for name, theirs in ref["demos"].items():
        load_demo(name)
        ee, bowl, grasp, success, qpos = [], [], [], [], []
        start_bowl = np.array(backend.state()["bodies"]["black_bowl"]["pos"])
        for action in theirs["actions"]:
            step(world, action)
            state = backend.state()
            ee.append(backend.proprio()["robot0_eef_pos"])
            bowl.append(state["bodies"]["black_bowl"]["pos"])
            grasp.append("black_bowl" in state["grasped"])
            success.append(bool(world.episode.success))
            qpos.append(backend.data.qpos[:9].tolist())
        ee, bowl = np.array(ee), np.array(bowl)
        ref_ee, ref_bowl = np.array(theirs["ee"]), np.array(theirs["bowl"])
        err = np.linalg.norm(ee - ref_ee, axis=1)
        bowl_err = np.linalg.norm(bowl - ref_bowl, axis=1)
        ref_start = np.array(theirs["recorded_bowl"][0])
        first = next((i for i, s in enumerate(success) if s), None)
        grasp_first = next((i for i, g in enumerate(grasp) if g), None)
        ref_grasp_first = next((i for i, g in enumerate(theirs["grasped"]) if g), None)
        joint_err = np.abs(np.array(qpos)[:, :7] - np.array(theirs["arm_qpos"])[:, :7])
        demos[name] = {
            "steps": len(ee),
            "ee_err_mean_mm": round(float(err.mean()) * 1000, 2),
            "ee_err_max_mm": round(float(err.max()) * 1000, 2),
            "ee_err_first10_mean_mm": round(float(err[:10].mean()) * 1000, 3),
            "arm_joint_err_mean_rad": round(float(joint_err.mean()), 5),
            "bowl_err_final_mm": round(float(bowl_err[-1]) * 1000, 2),
            "bowl_err_max_mm": round(float(bowl_err.max()) * 1000, 2),
            "bowl_displacement_chamber_m": round(float(np.linalg.norm(bowl[-1] - start_bowl)), 4),
            "bowl_displacement_libero_m": round(float(np.linalg.norm(ref_bowl[-1] - ref_start)), 4),
            "bowl_lift_max_chamber_m": round(float(bowl[:, 2].max() - start_bowl[2]), 4),
            "bowl_lift_max_libero_m": round(float(ref_bowl[:, 2].max() - ref_start[2]), 4),
            "grasp_first_step_chamber": grasp_first,
            "grasp_first_step_libero": ref_grasp_first,
            "grasp_steps_agree_frac": round(
                float(np.mean(np.array(grasp) == np.array(theirs["grasped"]))), 4
            ),
            "success_final_chamber": bool(success[-1]),
            "success_final_libero": bool(theirs["success_final"]),
            "success_ever_chamber": first is not None,
            "success_ever_libero": theirs["first_success_step"] is not None,
            "first_success_step_chamber": first,
            "first_success_step_libero": theirs["first_success_step"],
        }
        print(name, json.dumps(demos[name]))
    n = len(demos)
    summary = {
        "demos": n,
        "success_ever_chamber": sum(d["success_ever_chamber"] for d in demos.values()),
        "success_ever_libero": sum(d["success_ever_libero"] for d in demos.values()),
        "success_final_chamber": sum(d["success_final_chamber"] for d in demos.values()),
        "success_final_libero": sum(d["success_final_libero"] for d in demos.values()),
        "ee_err_mean_mm": round(float(np.mean([d["ee_err_mean_mm"] for d in demos.values()])), 2),
        "ee_err_first10_mean_mm": round(
            float(np.mean([d["ee_err_first10_mean_mm"] for d in demos.values()])), 3
        ),
        "bowl_err_final_mm_median": round(
            float(np.median([d["bowl_err_final_mm"] for d in demos.values()])), 2
        ),
        "grasp_steps_agree_frac_mean": round(
            float(np.mean([d["grasp_steps_agree_frac"] for d in demos.values()])), 4
        ),
    }
    return {"summary": summary, "demos": demos}


def libero(args, out: dict) -> None:
    from chamber.engines.mujoco.native import resolve_scene_file

    task_dir = args.repo / "benchmarks" / "libero-spatial" / "spatial-0"
    world, config = make_world(task_dir, args.tmp / "libero-artifacts")
    world.reset(0)
    backend = world.backend
    assert backend.name == "mujoco", backend.name
    scene_xml = resolve_scene_file(world.task.scene, config.assets)
    init_file = json.loads((scene_xml.parent / "init_states.json").read_text())
    model = backend.model
    out["libero"] = {
        "scene_xml": str(scene_xml),
        "physics_backend": backend.name,
        "model": {
            "nq": model.nq,
            "nv": model.nv,
            "nu": model.nu,
            "nbody": model.nbody,
            "ngeom": model.ngeom,
            "nmesh": model.nmesh,
            "ntex": model.ntex,
            "mesh_vertices": int(model.nmeshvert),
            "timestep": float(model.opt.timestep),
            "n_substeps": backend.substeps,
        },
        "robot": {
            "arm_joints": [int(j) for j in backend.index.arm_joints["robot0"]],
            "ee_site": int(backend.index.ee_sites["robot0"]),
            "gripper_actuators": backend.index.gripper_actuators["robot0"],
            "finger_bodies": sorted(int(b) for b in backend.index.fingers),
            "mocap": bool(backend.index.mocap),
        },
        "seed0_init_state_applied": bool(
            np.allclose(backend.data.qpos, init_file["init_states"][0]["qpos"], atol=1e-6)
        ),
    }

    def load_demo(name: str) -> None:
        world.reset(0)
        state = init_file["demos"][name]
        init = dataclasses.replace(
            world.task.scene.episode_init(0),
            qpos=tuple(state["qpos"]),
            qvel=tuple(state["qvel"]),
        )
        backend.reset(init)
        world.episode.start(0, backend.state())

    # ---------------------------------------------------------------- visual parity
    load_demo("demo_0")
    rows, visual = [], {}
    for tag, cam in (("agentview", "agentview"), ("eye_in_hand", "robot0_eye_in_hand")):
        mine = backend.render(cam, (256, 256))
        theirs = cv2.cvtColor(
            cv2.imread(str(args.ref / f"libero_ref_{tag}.png")), cv2.COLOR_BGR2RGB
        )
        cv2.imwrite(str(args.out / f"chamber_{tag}.png"), cv2.cvtColor(mine, cv2.COLOR_RGB2BGR))
        diff = np.abs(mine.astype(int) - theirs.astype(int)).astype(np.uint8)
        visual[cam] = {
            "mae": round(float(diff.mean()), 4),
            "max_abs": int(diff.max()),
            "psnr_db": round(psnr(mine, theirs), 3),
            "ssim": round(ssim(mine, theirs), 5),
            "identical_pixels_frac": round(float(np.mean(np.all(diff == 0, axis=-1))), 5),
        }
        amp = np.clip(diff.astype(int) * 8, 0, 255).astype(np.uint8)
        m = visual[cam]
        rows.append(
            np.hstack(
                [
                    label(theirs, f"Original LIBERO  {cam}"),
                    label(mine, f"Chamber native MuJoCo  {cam}"),
                    label(amp, f"|diff|x8 MAE {m['mae']:.2f} PSNR {m['psnr_db']:.1f}"),
                ]
            )
        )
    grid = np.vstack(rows)
    cv2.imwrite(str(args.out / "libero_visual_parity.png"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    out["libero"]["visual"] = visual

    # ---------------------------------------------------------------- physics parity
    out["libero"]["replay"] = {}
    for variant, ref_file in (
        ("as_is", "libero_replay.json"),
        ("fresh_controller", "libero_replay_fresh.json"),
    ):
        ref_v = json.loads((args.ref / ref_file).read_text())
        out["libero"]["replay"][variant] = replay(world, backend, load_demo, ref_v)
        print(variant, json.dumps(out["libero"]["replay"][variant]["summary"]))
    record = world.finish()
    out["libero"]["last_record_metrics"] = {
        k: record.metrics.get(k) for k in ("physics_backend", "success", "first_success_step")
    }
    world.close()


# --------------------------------------------------------------------------- Meta-World


def metaworld(args, out: dict) -> None:
    tiles, results = [], {}
    for task in ("reach", "button-press"):
        task_dir = args.repo / "benchmarks" / "metaworld" / task
        solve = (task_dir / "solution" / "solve.sh").read_text()
        waypoints = eval(re.search(r"WAYPOINTS = (\[.*\])", solve).group(1))  # noqa: S307
        gripper = float(re.search(r"GRIPPER = (-?[0-9.]+)", solve).group(1))
        world, _ = make_world(task_dir, args.tmp / f"mw-{task}")
        world.reset(0)
        backend = world.backend
        assert backend.name == "mujoco", backend.name
        cam = world.config.cameras[0]
        before = backend.render(cam, (256, 256))
        start = np.array(backend.proprio()["robot0_eef_pos"])
        steps = 0
        for target in waypoints:
            for _ in range(200):
                ee = backend.proprio()["robot0_eef_pos"]
                delta = [t - p for t, p in zip(target, ee, strict=True)]
                if max(abs(d) for d in delta) < 1e-3:
                    break
                step(world, [max(-1.0, min(1.0, d / 0.01)) for d in delta] + [gripper])
                steps += 1
        after = backend.render(cam, (256, 256))
        record = world.finish()
        state = record.metrics["world_state"]
        results[task] = {
            "physics_backend": record.metrics["physics_backend"],
            "steps": steps,
            "success": record.metrics["success"],
            "stages": record.metrics.get("stages"),
            "ee_start": [round(v, 4) for v in start.tolist()],
            "ee_final": [round(v, 4) for v in backend.proprio()["robot0_eef_pos"]],
            "joints": state.get("joints"),
            "ncon_final": int(backend.data.ncon),
        }
        print(task, json.dumps(results[task]))
        tiles.append(
            np.hstack(
                [
                    label(before, f"metaworld/{task} reset ({cam})"),
                    label(after, f"after {steps} steps success={record.metrics['success']}"),
                ]
            )
        )
        world.close()
    cv2.imwrite(
        str(args.out / "metaworld_live.png"), cv2.cvtColor(np.vstack(tiles), cv2.COLOR_RGB2BGR)
    )
    out["metaworld"] = results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tmp", type=Path, default=Path("/tmp/chamber-waved/d1/tmp"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    out: dict = {}
    import mujoco

    out["env"] = {
        "mujoco": mujoco.__version__,
        "MUJOCO_GL": os.environ.get("MUJOCO_GL"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "chamber": sys.modules["chamber"].__file__ if "chamber" in sys.modules else None,
    }
    libero(args, out)
    metaworld(args, out)
    leaked = sorted(m for m in sys.modules if m.split(".")[0] in BLOCKED)
    out["env"]["chamber"] = sys.modules["chamber"].__file__
    out["env"]["libero_or_robosuite_modules_loaded"] = leaked
    assert not leaked, leaked
    (args.out / "chamber_parity.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["libero"]["visual"]))


if __name__ == "__main__":
    main()
