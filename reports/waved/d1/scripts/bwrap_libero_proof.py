"""Wave D-Final C, step 3 (runs on 5090b): score bwrap trials of libero-spatial/spatial-0.

Reads two `chamber run -e bwrap` trial dirs (the probe agent `bwrap_libero_probe_solve.sh`
and the committed oracle) plus Original LIBERO's frames from `libero_init0_ref.py`, and
writes `bwrap_libero_proof.json` and `bwrap_libero_parity.png`:

* the sandbox plan (`chamber-bwrap-agent.json`): `libero-assets` bound read-only at its
  declared mount, the GPU lease;
* the world's signed episode record: `physics_backend`, steps, success;
* the separate verifier's rewards;
* the agent-visible reset frames from INSIDE the sandbox vs Original LIBERO (MAE, PSNR,
  SSIM).

    python bwrap_libero_proof.py --probe <trial dir> --oracle <trial dir> --ref <dir> --out <dir>
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

CAMERAS = {"agentview": "agentview", "eye_in_hand": "robot0_eye_in_hand"}


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(float) - b.astype(float)) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Mean SSIM over RGB (11x11 Gaussian window, sigma 1.5)."""
    a, b = a.astype(float), b.astype(float)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def blur(z: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(z, (11, 11), 1.5)

    mu_a, mu_b = blur(a), blur(b)
    var_a = blur(a * a) - mu_a**2
    var_b = blur(b * b) - mu_b**2
    cov = blur(a * b) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * cov + c2)
    den = (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    return float(np.mean(num / den))


def rgb(path: Path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 18), (0, 0, 0), -1)
    cv2.putText(out, text, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
    return out


def trial_summary(trial: Path) -> dict:
    result = json.loads((trial / "result.json").read_text())
    plan = json.loads((trial / "chamber-bwrap-agent.json").read_text())
    record_path = trial / "artifacts/logs/artifacts/episode_record.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {}
    metrics = record.get("metrics", {})
    reward = trial / "verifier/reward.json"
    exc = result.get("exception_info") or {}
    return {
        "trial": trial.name,
        "verifier_rewards": json.loads(reward.read_text()) if reward.exists() else None,
        "exception": exc.get("exception_type"),
        "exception_message": (exc.get("exception_message") or "")[:200] or None,
        "environment": plan.get("environment"),
        "network": plan.get("network"),
        "gpu_ids": plan.get("gpu_ids"),
        "asset_binds": [
            b for b in plan.get("engine_binds", []) if "/opt/chamber/assets" in b["target"]
        ],
        "world": {
            "physics_backend": metrics.get("physics_backend"),
            "total_steps": record.get("total_steps"),
            "success": metrics.get("success"),
            "first_success_step": metrics.get("first_success_step"),
            "stages": metrics.get("stages"),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", type=Path, required=True)
    ap.add_argument("--oracle", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = {
        "task": "libero-spatial/spatial-0",
        "seed": 0,
        "init_state": "LIBERO benchmark init_states[0] (libero_spatial/0)",
        "probe": trial_summary(args.probe),
        "committed_oracle": trial_summary(args.oracle),
        "visual_parity_sandbox_vs_original_libero": {},
    }
    rows = []
    for tag, cam in CAMERAS.items():
        mine = rgb(args.probe / "agent" / f"sandbox_{cam}.png")
        theirs = rgb(args.ref / f"libero_init0_{tag}.png")
        diff = np.abs(mine.astype(int) - theirs.astype(int))
        m = {
            "mae": round(float(diff.mean()), 4),
            "max_abs": int(diff.max()),
            "psnr_db": round(psnr(mine, theirs), 3),
            "ssim": round(ssim(mine, theirs), 5),
            "identical_pixels_frac": round(float(np.mean(np.all(diff == 0, axis=-1))), 5),
        }
        out["visual_parity_sandbox_vs_original_libero"][cam] = m
        amp = np.clip(diff * 8, 0, 255).astype(np.uint8)
        rows.append(
            np.hstack(
                [
                    label(theirs, f"Original LIBERO {cam}"),
                    label(mine, f"Chamber in bwrap {cam}"),
                    label(amp, f"|diff|x8 PSNR {m['psnr_db']:.1f} dB"),
                ]
            )
        )
        print(cam, json.dumps(m))
    cv2.imwrite(
        str(args.out / "bwrap_libero_parity.png"), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR)
    )
    (args.out / "bwrap_libero_proof.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["probe"]), json.dumps(out["committed_oracle"]), sep="\n")


if __name__ == "__main__":
    main()
