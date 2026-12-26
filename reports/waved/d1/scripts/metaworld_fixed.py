"""Wave D-Final C (runs on 5090b): `metaworld/{reach,button-press}` on real MuJoCo.

Builds each task's world as its world process does (`world_configs.json`), runs the
committed oracle's waypoints with the oracle's own loop (`solution/solve.sh`: 1e-4 m
tolerance, at most 200 steps per waypoint, the task's `max_steps`), and records the
grade, the button travel and before / after renders:

    CUDA_VISIBLE_DEVICES=4 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=4 PYTHONPATH=<repo>/src \\
    <mujoco venv>/bin/python metaworld_fixed.py --repo <repo> --out <dir>
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("CHAMBER_RECORD_SECRET", "wave-dfinal-c")


def label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 20), (0, 0, 0), -1)
    cv2.putText(out, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return out


def make_world(repo: Path, task: str, artifacts: Path):
    from chamber.engines.mujoco.native import MujocoNativeWorld
    from chamber.sdk.config import WorldConfig
    from chamber.sdk.record import claim_process_secret

    configs = json.loads((repo / "reports/waved/d1/world_configs.json").read_text())
    data = dict(configs[task])
    data["scene_config"] = str(repo / data["scene_config"])
    for key in ("cameras", "image_hw"):
        data[key] = tuple(data[key])
    os.environ["CHAMBER_TASK_WORLD_DIR"] = str(repo / "benchmarks" / task / "world")
    claim_process_secret()
    toml = (repo / "benchmarks" / task / "task.toml").read_text()
    max_steps = int(re.search(r"max_steps = (\d+)", toml).group(1))
    world = MujocoNativeWorld.from_config(
        WorldConfig(**data), seed=0, max_steps=max_steps, blind=True, artifacts_dir=str(artifacts)
    )
    return world, max_steps


def run(repo: Path, task: str, tmp: Path) -> tuple[dict, np.ndarray]:
    from chamber.sdk.world import Action

    solve = (repo / "benchmarks" / task / "solution" / "solve.sh").read_text()
    waypoints = eval(re.search(r"WAYPOINTS = (\[.*\])", solve).group(1))  # noqa: S307
    gripper = float(re.search(r"GRIPPER = (-?[0-9.]+)", solve).group(1))
    world, max_steps = make_world(repo, task, tmp / task.replace("/", "__"))
    world.reset(0)
    backend = world.backend
    assert backend.name == "mujoco", backend.name
    cam = world.config.cameras[0]
    before = backend.render(cam, (256, 256))
    steps, travel = 0, []
    for target in waypoints:
        for _ in range(200):
            ee = backend.proprio()["robot0_eef_pos"]
            delta = [t - p for t, p in zip(target, ee, strict=True)]
            if max(abs(d) for d in delta) < 1e-4:
                break
            action = [max(-1.0, min(1.0, d / 0.01)) for d in delta] + [gripper]
            world.act(Action(tool="step", args={"action": action}))
            steps += 1
            joints = backend.state().get("joints") or {}
            if "button" in joints:
                travel.append(round(float(joints["button"]["q"]), 5))
    after = backend.render(cam, (256, 256))
    record = world.finish()
    joints = record.metrics["world_state"].get("joints") or {}
    result = {
        "physics_backend": record.metrics["physics_backend"],
        "steps": steps,
        "max_steps": max_steps,
        "waypoints": waypoints,
        "success": record.metrics["success"],
        "stages": record.metrics.get("stages"),
        "first_success_step": record.metrics.get("first_success_step"),
        "ee_final": [round(v, 4) for v in backend.proprio()["robot0_eef_pos"]],
        "joints": joints,
    }
    if travel:
        result["button_travel_max"] = max(travel)
        result["button_travel_final"] = travel[-1]
    world.close()
    tile = np.hstack(
        [
            label(before, f"{task} reset ({cam})"),
            label(after, f"after {steps} steps, success={record.metrics['success']}"),
        ]
    )
    return result, tile


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tmp", type=Path, default=Path("/tmp/finalc/mw"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    import mujoco

    out = {
        "env": {
            "mujoco": mujoco.__version__,
            "MUJOCO_GL": os.environ.get("MUJOCO_GL"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "MUJOCO_EGL_DEVICE_ID": os.environ.get("MUJOCO_EGL_DEVICE_ID"),
        },
        "tasks": {},
    }
    tiles = []
    for task in ("metaworld/reach", "metaworld/button-press"):
        result, tile = run(args.repo, task, args.tmp)
        out["tasks"][task] = result
        tiles.append(tile)
        print(task, json.dumps(result), flush=True)
    out["env"]["chamber"] = sys.modules["chamber"].__file__
    cv2.imwrite(
        str(args.out / "metaworld_fixed.png"), cv2.cvtColor(np.vstack(tiles), cv2.COLOR_RGB2BGR)
    )
    (args.out / "metaworld_fixed.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
