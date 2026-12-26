"""Wave D-Polish 3: ManiSkill3 PickCube-v1 vs Chamber `ManiSkill3NativeWorld` render parity.

Run on a GPU host with SAPIEN 3 + mani_skill (5090b, the `maniskill3` venv,
`CUDA_VISIBLE_DEVICES=5`), this checkout's `src/` and repo root first on `PYTHONPATH`:

    python reports/waved/d2/run_table_parity.py OUT_DIR

Renders the original `gym.make("PickCube-v1")` (`render_camera` 512x512, `base_camera`
128x128; the cube moved to the Chamber task's layout) and the Chamber pick-cube world at the
same resolutions, then reruns the pick-cube and push-cube oracles through the official
entrypoint + verify_runner path of `run_live.py`. Writes `maniskill3_table_parity.png`,
`table_parity_summary.json` and `table_parity_summary.md` into OUT_DIR.
"""

import base64
import io
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_live  # noqa: E402

from chamber.sdk.config import WorldConfig  # noqa: E402
from chamber.sdk.world import ObserveRequest  # noqa: E402

HW = {"render_camera": (512, 512), "base_camera": (128, 128)}
CUBE = (0.02, -0.03, 0.02)
GOAL = (0.06, 0.05, 0.2)


def original() -> tuple[dict[str, np.ndarray], dict]:
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401
    import torch

    env = gym.make("PickCube-v1", obs_mode="rgb", render_mode="rgb_array")
    env.reset(seed=0)
    raw = env.unwrapped
    raw.cube.set_pose(raw.cube.pose.__class__.create_from_pq(torch.tensor([CUBE])))
    raw.goal_site.set_pose(raw.goal_site.pose.__class__.create_from_pq(torch.tensor([GOAL])))
    obs = raw.get_obs()
    frames = {
        "render_camera": np.asarray(env.render()[0].cpu(), np.uint8),
        "base_camera": np.asarray(obs["sensor_data"]["base_camera"]["rgb"][0].cpu(), np.uint8),
    }
    info = {"enable_shadow": bool(getattr(raw, "enable_shadow", False))}
    env.close()
    return frames, info


def chamber(tmp: Path) -> tuple[dict[str, np.ndarray], dict]:
    from PIL import Image

    from chamber.engines.maniskill3.native import ManiSkill3NativeWorld

    _path, spec, config = run_live.staged("maniskill3/pick-cube", tmp)
    config.pop("entry", None)
    config.setdefault("observe", {})["camera_hw"] = {k: list(v) for k, v in HW.items()}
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
    pngs = world.observe(ObserveRequest(cameras=None)).images_png_b64
    frames = {
        cam: np.asarray(Image.open(io.BytesIO(base64.b64decode(p))).convert("RGB"))
        for cam, p in pngs.items()
    }
    inner = getattr(world.backend, "batch", world.backend)
    info = {
        "physics_backend": world.backend.name,
        "real_panda_arms": len(getattr(inner, "arms", [])),
        "scenery_loaded": dict(getattr(inner, "scenery_loaded", {})),
    }
    world.finish()
    return frames, info


def compare(a: np.ndarray, b: np.ndarray) -> dict:
    a, b = a.astype(float), b.astype(float)
    mse = float(np.mean((a - b) ** 2))
    return {
        "mean_abs_diff": round(float(np.mean(np.abs(a - b))), 2),
        "psnr_db": round(10 * np.log10(255**2 / mse), 2) if mse else None,
        "mean_rgb_original": [round(float(v), 1) for v in a.reshape(-1, 3).mean(0)],
        "mean_rgb_chamber": [round(float(v), 1) for v in b.reshape(-1, 3).mean(0)],
    }


def sheet(orig: dict, cham: dict, out: Path) -> None:
    from PIL import Image, ImageDraw

    tile = 384
    img = Image.new("RGB", (2 * tile + 30, 2 * (tile + 26) + 10), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    for row, cam in enumerate(("render_camera", "base_camera")):
        y = 5 + row * (tile + 26)
        pair = (("ManiSkill3 PickCube-v1", orig), ("Chamber", cham))
        for col, (label, frames) in enumerate(pair):
            x = 10 + col * (tile + 10)
            h, w = frames[cam].shape[:2]
            draw.text((x, y + 4), f"{label} | {cam} {h}x{w}", fill=(0, 0, 0))
            pic = Image.fromarray(frames[cam]).resize((tile, tile), Image.NEAREST)
            img.paste(pic, (x, y + 22))
    img.save(out / "maniskill3_table_parity.png")


def main() -> None:
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    import mani_skill
    import sapien

    # Chamber first: gym.make switches SAPIEN's process-wide camera shader for later cameras.
    cham, cham_info = chamber(out / "runs" / "parity")
    orig, orig_info = original()
    sheet(orig, cham, out)
    oracles = {}
    for task in ("maniskill3/pick-cube", "maniskill3/push-cube"):
        res = run_live.official(task, out / "runs" / task.replace("/", "_"))
        oracles[task] = {
            "reward": res.get("verify", {}).get("reward"),
            "graded_by": res.get("verify", {}).get("graded_by"),
            "signed": res.get("signed"),
            "metrics": res.get("metrics"),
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
        "render_parity": {cam: compare(orig[cam], cham[cam]) for cam in HW},
        "oracles": oracles,
    }
    (out / "table_parity_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
