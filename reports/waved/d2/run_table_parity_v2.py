"""Wave D-Final A: ManiSkill3 PickCube-v1 (seed 0) vs Chamber `ManiSkill3NativeWorld` parity.

Run on a GPU host with SAPIEN 3 + mani_skill (5090b, the `maniskill3` venv,
`CUDA_VISIBLE_DEVICES=5`), this checkout's `src/` and repo root first on `PYTHONPATH`:

    python reports/waved/d2/run_table_parity_v2.py OUT_DIR

Renders the untouched `gym.make("PickCube-v1").reset(seed=0)` (`render_camera` 512x512 via
`env.render()`, `base_camera` 128x128 from the observation) and the Chamber pick-cube world
(whose scene.yaml carries the same seed-0 qpos, cube and goal) at the same resolutions, in
that order (the original sets SAPIEN's process-wide shader first). Then reruns the pick-cube
and push-cube oracles through the official entrypoint + verify_runner path of `run_live.py`.
Writes `maniskill3_table_parity_v2.png` (original | Chamber | |diff| x 4),
`table_parity_v2.json` and `table_parity_v2.md` into OUT_DIR.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_live  # noqa: E402
import run_table_parity as v1  # noqa: E402

HW = v1.HW


def original() -> tuple[dict[str, np.ndarray], dict]:
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401

    env = gym.make("PickCube-v1", obs_mode="rgb", render_mode="rgb_array")
    obs, _ = env.reset(seed=0)
    raw = env.unwrapped
    frames = {
        "render_camera": np.asarray(env.render()[0].cpu(), np.uint8),
        "base_camera": np.asarray(obs["sensor_data"]["base_camera"]["rgb"][0].cpu(), np.uint8),
    }
    info = {
        "qpos": [round(float(v), 7) for v in raw.agent.robot.get_qpos()[0].cpu()],
        "cube_pose": [round(float(v), 7) for v in raw.cube.pose.raw_pose[0].cpu()],
        "goal_pos": [round(float(v), 7) for v in raw.goal_site.pose.p[0].cpu()],
        "tcp_pos": [round(float(v), 7) for v in raw.agent.tcp.pose.p[0].cpu()],
    }
    env.close()
    return frames, info


def chamber(tmp: Path) -> tuple[dict[str, np.ndarray], dict]:
    frames, info = v1.chamber(tmp)
    return frames, info


def chamber_state(tmp: Path) -> dict:
    """The Chamber world's reset qpos / TCP / cube pose (SAPIEN backend)."""
    from chamber.engines.maniskill3.native import ManiSkill3NativeWorld
    from chamber.sdk.config import WorldConfig
    from chamber.sdk.world import ObserveRequest

    _path, spec, config = run_live.staged("maniskill3/pick-cube", tmp)
    config.pop("entry", None)
    os.environ[run_live.SECRET_ENV] = run_live.SECRET
    run_live.reset_process_secret()
    run_live.claim_process_secret()
    world = ManiSkill3NativeWorld.from_config(
        WorldConfig.from_mapping(config),
        seed=0,
        max_steps=spec.world.max_steps,
        blind=True,
        artifacts_dir=str(tmp / "artifacts"),
    )
    inner = getattr(world.backend, "batch", world.backend)
    arm = inner.arms[0]
    cube = inner.actors["cube"].get_pose()
    proprio = world.observe(ObserveRequest(cameras=[])).proprio
    out = {
        "qpos": [round(float(v), 7) for v in arm.robot.get_qpos()],
        "cube_pose": [round(float(v), 7) for v in [*cube.p, *cube.q]],
        "tcp_pos": [round(float(v), 7) for v in proprio["robot0_eef_pos"]],
    }
    world.finish()
    return out


def sheet(orig: dict, cham: dict, out: Path) -> None:
    from PIL import Image, ImageDraw

    tile = 384
    img = Image.new("RGB", (3 * tile + 40, 2 * (tile + 26) + 10), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    for row, cam in enumerate(("render_camera", "base_camera")):
        y = 5 + row * (tile + 26)
        diff = np.abs(orig[cam].astype(int) - cham[cam].astype(int))
        diff = np.clip(diff * 4, 0, 255).astype(np.uint8)
        cols = (
            ("ManiSkill3 PickCube-v1 seed 0", orig[cam]),
            ("Chamber ManiSkill3NativeWorld", cham[cam]),
            ("|diff| x 4", diff),
        )
        for col, (label, frame) in enumerate(cols):
            x = 10 + col * (tile + 10)
            h, w = frame.shape[:2]
            draw.text((x, y + 4), f"{label} | {cam} {h}x{w}", fill=(0, 0, 0))
            pic = Image.fromarray(frame).resize((tile, tile), Image.NEAREST)
            img.paste(pic, (x, y + 22))
    img.save(out / "maniskill3_table_parity_v2.png")


def main() -> None:
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    import mani_skill
    import sapien

    orig, orig_info = original()
    cham, cham_info = chamber(out / "runs" / "parity")
    cham_info |= chamber_state(out / "runs" / "state")
    sheet(orig, cham, out)
    oracles = {}
    for task in ("maniskill3/pick-cube", "maniskill3/push-cube"):
        res = run_live.official(task, out / "runs" / task.replace("/", "_"))
        metrics = res.get("metrics") or {}
        oracles[task] = {
            "reward": res.get("verify", {}).get("reward"),
            "graded_by": res.get("verify", {}).get("graded_by"),
            "signed": res.get("signed"),
            "physics_backend": metrics.get("physics_backend"),
            "steps": metrics.get("steps"),
            "stages": metrics.get("stages"),
            "adapter_line": res.get("adapter_line"),
            "solve_wall_s": res.get("solve_wall_s"),
        }
        print(task, json.dumps(oracles[task]), flush=True)
    summary = {
        "host": os.uname().nodename,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "sapien": sapien.__version__,
        "mani_skill": mani_skill.__version__,
        "original": orig_info,
        "chamber": cham_info,
        "camera_hw": {k: list(v) for k, v in HW.items()},
        "render_parity": {cam: v1.compare(orig[cam], cham[cam]) for cam in HW},
        "oracles": oracles,
    }
    (out / "table_parity_v2.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
