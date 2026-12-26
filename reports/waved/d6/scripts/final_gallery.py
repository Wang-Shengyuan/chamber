"""Final-B: score Original vs Chamber Native (before = Polish 2 / D6, after = Final-B) and
stitch `final_isaac_parity.png`.

    python final_gallery.py <report_dir> <orig_rd> <nat_rd> <nat_m2a>

<orig_rd> is a fresh RoboDojo EvalEnv run (`robodojo_original_v2.py` + the table / ground mesh
probe); <nat_rd> / <nat_m2a> are `final_native.py` runs. The "before" frames are the published
`full_res/robodojo_v2_native_v2_*` (Polish 2) and `full_res/mind2act_native__native_start_*`
(D6); the Mind2Act original is `full_res/mind2act__original_*` (D6, Mind2Act's own stack).
Scores are those of gallery.py: MAE, PSNR, 80x60 grey correlation, all at 640x480.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

REPORT, ORIG_RD, NAT_RD, NAT_M2A = (Path(p) for p in sys.argv[1:5])
FULL = REPORT / "full_res"
TILE = (320, 240)
LABEL_H = 22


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


def load(path):
    return np.asarray(Image.open(path).convert("RGB"))


def tile(img, label):
    out = Image.new("RGB", (TILE[0], TILE[1] + LABEL_H), (255, 255, 255))
    out.paste(Image.fromarray(img).resize(TILE), (0, LABEL_H))
    ImageDraw.Draw(out).text((4, 4), label, fill=(0, 0, 0))
    return out


def diff(a, b):
    return np.clip(2 * np.abs(a.astype(int) - b.astype(int)), 0, 255).astype(np.uint8)


def short(s):
    return f"PSNR {s['psnr_db']} dB, MAE {s['mean_abs_diff']}, corr {s['gray_80x60_correlation']}"


result: dict = {"robodojo": {}, "mind2act": {}}
rows = []
for cam in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
    o = load(ORIG_RD / f"original_{cam}.png")
    b = load(FULL / f"robodojo_v2_native_v2_{cam}.png")
    a = load(NAT_RD / f"native_start_{cam}.png")
    sb, sa = scores(o, b), scores(o, a)
    result["robodojo"][cam] = {"before_polish2": sb, "after_final_b": sa}
    rows.append(
        [
            tile(o, f"RoboDojo EvalEnv (original) - {cam}"),
            tile(b, f"Polish 2: {short(sb)}"),
            tile(a, f"Final-B: {short(sa)}"),
            tile(diff(o, a), "2x |original - Final-B|"),
        ]
    )
m2a = {"cam_head": "head", "cam_left_wrist": "left_wrist"}
for cam, ocam in m2a.items():
    o = load(FULL / f"mind2act__original_{ocam}.png")
    b = load(FULL / f"mind2act_native__native_start_{cam}.png")
    a = load(NAT_M2A / f"native_start_{cam}.png")
    sb, sa = scores(o, b), scores(o, a)
    result["mind2act"][cam] = {"before_d6_box_twin": sb, "after_final_b": sa}
    rows.append(
        [
            tile(o, f"Mind2Act stack (original) - {cam}"),
            tile(b, f"D6 box twin: {short(sb)}"),
            tile(a, f"Final-B rheostat USD: {short(sa)}"),
            tile(diff(o, a), "2x |original - Final-B|"),
        ]
    )
# Physics evidence: the oracle grasp / lift (contact only) and the hook-read rheostat at 28.5 ohm.
adj = load(NAT_M2A / "native_adjusted_cam_head.png")
crop = np.asarray(Image.fromarray(adj).crop((160, 150, 480, 300)).resize((640, 300)))
rows.append(
    [
        tile(load(NAT_RD / "native_grasp_cam_left_wrist.png"), "RoboDojo: X5 IK grasp (wrist)"),
        tile(load(NAT_RD / "native_lifted_cam_head.png"), "RoboDojo: pepper lifted +15.0 cm"),
        tile(adj, "PR1: carriage at 28.5 ohm (hooks.py)"),
        tile(crop, "PR1: numbered scale + winding (2x)"),
    ]
)
sheet = Image.new("RGB", (TILE[0] * 4, (TILE[1] + LABEL_H) * len(rows)), (255, 255, 255))
for r, row in enumerate(rows):
    for i, t in enumerate(row):
        sheet.paste(t, (i * TILE[0], r * (TILE[1] + LABEL_H)))
sheet.save(REPORT / "final_isaac_parity.png", optimize=True)
print(json.dumps(result))
