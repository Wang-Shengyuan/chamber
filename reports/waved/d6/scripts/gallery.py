"""D6: stitch the Original vs Chamber Native gallery and score each pair.

    python gallery.py <out_root> <report_dir>

<out_root> holds robodojo/ + robodojo_native/ + mind2act/ + mind2act_native/ from
robodojo_original.py, mind2act_original.py and native_parity.py. Writes
isaac_original_parity_gallery.png, the full-res PNGs and parity.json to <report_dir>.
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT, REPORT = Path(sys.argv[1]), Path(sys.argv[2])
REPORT.mkdir(parents=True, exist_ok=True)
PAIRS = [  # (row label, original png, native png)
    (
        "RoboDojo general_pickup/33 - cam_head",
        "robodojo/original_cam_head.png",
        "robodojo_native/native_start_cam_head.png",
    ),
    (
        "RoboDojo general_pickup/33 - cam_left_wrist",
        "robodojo/original_cam_left_wrist.png",
        "robodojo_native/native_start_cam_left_wrist.png",
    ),
    (
        "RoboDojo general_pickup/33 - cam_right_wrist",
        "robodojo/original_cam_right_wrist.png",
        "robodojo_native/native_start_cam_right_wrist.png",
    ),
    (
        "Mind2Act PR1_medium_04b8 - cam_head",
        "mind2act/original_head.png",
        "mind2act_native/native_start_cam_head.png",
    ),
    (
        "Mind2Act PR1_medium_04b8 - cam_left_wrist",
        "mind2act/original_left_wrist.png",
        "mind2act_native/native_start_cam_left_wrist.png",
    ),
]
PHYSICS = [
    (
        "Chamber Native: real PhysX friction grasp (no attach)",
        "robodojo_native/native_grasp_cam_head.png",
    ),
    ("Chamber Native: pepper lifted", "robodojo_native/native_lifted_cam_head.png"),
    (
        "Chamber Native: PR1 carriage at 28.5 ohm (hooks.py)",
        "mind2act_native/native_adjusted_cam_head.png",
    ),
]
TILE = (480, 360)
LABEL_H = 28


def load(rel):
    return np.asarray(Image.open(OUT / rel).convert("RGB"))


def scores(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    mse = float(np.mean((a - b) ** 2))
    small = [
        np.asarray(Image.fromarray(x.astype(np.uint8)).convert("L").resize((80, 60)), float)
        for x in (a, b)
    ]
    corr = float(np.corrcoef(small[0].ravel(), small[1].ravel())[0, 1])
    return {
        "mean_abs_diff": round(float(np.mean(np.abs(a - b))), 2),
        "psnr_db": round(10 * np.log10(255.0**2 / max(mse, 1e-9)), 2),
        "gray_80x60_correlation": round(corr, 4),
    }


font = ImageFont.load_default()
rows = len(PAIRS) + 1
W = 3 * TILE[0]
H = 40 + rows * (TILE[1] + LABEL_H)
canvas = Image.new("RGB", (W, H), (245, 245, 245))
draw = ImageDraw.Draw(canvas)
draw.text(
    (10, 12),
    "Wave D6 - Original benchmark render (left) vs Chamber 0.4 native USD render "
    "(middle) on Isaac Sim 5.1 RTX, GPU 7 | right: |difference|",
    fill=(0, 0, 0),
    font=font,
)
result = {}
y = 40
for label, orig, nat in PAIRS:
    a, b = load(orig), load(nat)
    s = scores(a, b)
    result[label] = {"original": orig, "native": nat, **s}
    diff = np.clip(np.abs(a.astype(int) - b.astype(int)) * 2, 0, 255).astype(np.uint8)
    for k, img in enumerate((a, b, diff)):
        canvas.paste(Image.fromarray(img).resize(TILE), (k * TILE[0], y + LABEL_H))
    text = (
        f"{label}   PSNR {s['psnr_db']} dB   mean|diff| {s['mean_abs_diff']}   "
        f"structure corr {s['gray_80x60_correlation']}"
    )
    draw.text((10, y + 8), text, fill=(0, 0, 0), font=font)
    y += TILE[1] + LABEL_H
for k, (label, rel) in enumerate(PHYSICS):
    canvas.paste(Image.open(OUT / rel).convert("RGB").resize(TILE), (k * TILE[0], y + LABEL_H))
    draw.text((k * TILE[0] + 10, y + 8), label, fill=(0, 0, 0), font=font)
canvas.save(REPORT / "isaac_original_parity_gallery.png")
full = REPORT / "full_res"
full.mkdir(exist_ok=True)
for rel in {p for _, o, n in PAIRS for p in (o, n)} | {r for _, r in PHYSICS}:
    shutil.copy(OUT / rel, full / rel.replace("/", "__"))
(REPORT / "parity.json").write_text(json.dumps(result, indent=1))
print(json.dumps(result, indent=1))
