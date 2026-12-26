"""D6 Polish-2: score Original RoboDojo vs Chamber Native (before / after calibration) and stitch
`robodojo_parity_v2.png`.

    python gallery_v2.py <original_dir> <before_dir> <after_dir> <report_dir>

<original_dir> is robodojo_original_v2.py's output; <before_dir> / <after_dir> are
native_parity_v2.py runs without and with the calibration (RoboDojo EvalEnv look + settled
object poses). Scores are those of gallery.py (D6): MAE, PSNR, 80x60 grey correlation.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ORIG, BEFORE, AFTER, REPORT = (Path(p) for p in sys.argv[1:5])
(REPORT / "full_res").mkdir(parents=True, exist_ok=True)
CAMS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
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


result, rows = {}, []
for cam in CAMS:
    o = load(ORIG / f"original_{cam}.png")
    b = load(BEFORE / f"native_start_{cam}.png")
    a = load(AFTER / f"native_start_{cam}.png")
    sb, sa = scores(o, b), scores(o, a)
    result[cam] = {"before": sb, "after": sa}
    diff = np.clip(2 * np.abs(o.astype(int) - a.astype(int)), 0, 255).astype(np.uint8)
    tiles = [
        tile(o, f"Original RoboDojo EvalEnv - {cam}"),
        tile(b, f"Native before: PSNR {sb['psnr_db']} dB, corr {sb['gray_80x60_correlation']}"),
        tile(a, f"Native after: PSNR {sa['psnr_db']} dB, corr {sa['gray_80x60_correlation']}"),
        tile(diff, f"2x |Original - after|, MAE {sa['mean_abs_diff']}"),
    ]
    row = Image.new("RGB", (TILE[0] * 4, TILE[1] + LABEL_H), (255, 255, 255))
    for i, t in enumerate(tiles):
        row.paste(t, (i * TILE[0], 0))
    rows.append(row)
sheet = Image.new("RGB", (TILE[0] * 4, (TILE[1] + LABEL_H) * len(rows)), (255, 255, 255))
for i, r in enumerate(rows):
    sheet.paste(r, (0, i * (TILE[1] + LABEL_H)))
sheet.save(REPORT / "robodojo_parity_v2.png")
for d, tag in ((ORIG, "original"), (AFTER, "native_v2")):
    for cam in CAMS:
        src = d / (f"original_{cam}.png" if tag == "original" else f"native_start_{cam}.png")
        Image.open(src).save(REPORT / "full_res" / f"robodojo_v2_{tag}_{cam}.png")
(REPORT / "robodojo_parity_v2.json").write_text(json.dumps(result, indent=1))
print(json.dumps(result))
