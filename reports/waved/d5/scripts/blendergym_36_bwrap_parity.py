"""Side-by-side parity of the `blender@3.6` bwrap oracle render vs upstream BlenderGym's goal.

    uv run --with pillow --with numpy python blendergym_36_bwrap_parity.py \
        --target target.png --render render.png --details details.json \
        --trial <trial name> --out-png ... --out-json ...

`target.png`: upstream `bench_data/lighting11/renders/goal/render1.png` (store asset
`target.png@bg-lighting11-goal-render1`); `render.png`: the oracle's deliverable from
`chamber run -p benchmarks/blendergym/upstream-lighting11 -e bwrap -a oracle --gpu-ids 4`.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("target", "render", "details", "out_png", "out_json"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    ap.add_argument("--trial", required=True)
    ap.add_argument("--nop-trial", default=None)
    ap.add_argument("--extra", type=Path, default=None, help="JSON merged into the output")
    args = ap.parse_args()

    target, render = load(args.target), load(args.render)
    diff = np.abs(render - target)
    mae = float(diff.mean())
    mse = float((diff.astype(np.float64) ** 2).mean())
    psnr = 10 * math.log10(255**2 / mse) if mse else float("inf")
    details = json.loads(args.details.read_text())

    h, w, _ = target.shape
    label_h, pad = 28, 8
    canvas = Image.new("RGB", (3 * w + 4 * pad, h + label_h + 2 * pad), "white")
    panels = [
        ("Original Goal (upstream render1.png)", target),
        ("Chamber blender@3.6 in bwrap", render),
        (f"|diff| x 8 (MAE {mae:.4f}/255, {psnr:.1f} dB)", np.clip(diff * 8, 0, 255)),
    ]
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for i, (title, img) in enumerate(panels):
        x = pad + i * (w + pad)
        canvas.paste(Image.fromarray(img.astype(np.uint8)), (x, label_h + pad))
        draw.text((x + 4, pad), title, fill="black", font=font)
    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out_png)

    out = {
        "task": "blendergym/upstream-lighting11",
        "engine": "blender@3.6",
        "environment": "bwrap",
        "gpu_ids": [4],
        "oracle_trial": args.trial,
        "nop_trial": args.nop_trial,
        "verifier_rewards": details.get("rewards"),
        "verifier_photometric_mae_8bit": details.get("photometric_mae"),
        "parity_vs_upstream_goal": {
            "mae_8bit": round(mae, 6),
            "psnr_db": round(psnr, 2),
            "max_abs_8bit": int(diff.max()),
            "identical_pixels_frac": round(float((diff.max(axis=2) == 0).mean()), 5),
            "mean_8bit_render": round(float(render.mean()), 3),
            "mean_8bit_goal": round(float(target.mean()), 3),
        },
        "sha256": {
            "target.png": hashlib.sha256(args.target.read_bytes()).hexdigest(),
            "render.png": hashlib.sha256(args.render.read_bytes()).hexdigest(),
        },
    }
    if args.extra is not None:
        out |= json.loads(args.extra.read_text())
    args.out_json.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["parity_vs_upstream_goal"]))


if __name__ == "__main__":
    main()
