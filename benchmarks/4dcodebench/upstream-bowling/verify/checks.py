"""Grade the upstream 4DCodeBench B_03 reconstruction (offline: the agent's code never runs).

Inputs: the agent's deliverables and the hidden `ground_truth.json` (vertex centroids of the
upstream world's ball and ten pins, `worlds/B_03.h5`). Sub-scores in [0, 1]
(`success` = all of them 1.0):

* `media_valid`: `render.mp4` has the declared frames / fps / size (`build.media`).
* `ball_score`: ball-centre RMSE over the 130 frames (full <= 0.05 m, zero >= 0.5 m).
* `pins_score`: mean final pin-centre error after greedy one-to-one matching (full <= 0.05 m,
  zero >= 0.3 m). Leaving every pin where it starts scores 0 (mean error 0.79 m).
* `code_score`: `scene.py` parses, imports bpy and has >= 30 code lines.
"""

import ast
import json

import numpy as np

from chamber.runtime.visual_check import check_media


def tol(error: float, full: float, zero: float) -> float:
    if error <= full:
        return 1.0
    return max(0.0, 1.0 - (error - full) / (zero - full))


def greedy_match_error(mine: np.ndarray, truth: np.ndarray) -> float:
    d = np.linalg.norm(mine[:, None, :] - truth[None, :, :], axis=-1)
    errors = []
    for _ in range(len(truth)):
        i, j = np.unravel_index(np.argmin(d), d.shape)
        errors.append(d[i, j])
        d[i, :], d[:, j] = np.inf, np.inf
    return float(np.mean(errors))


def verify(ctx) -> dict[str, float]:
    truth = json.loads(ctx.task_file("ground_truth.json").read_text())
    scores: dict[str, float] = {}
    media = check_media(ctx.deliverables_dir, ctx.media)
    ctx.note("media", media["deliverables"])
    scores["media_valid"] = float(media["ok"])
    try:
        traj = ctx.json("trajectory.json")
        ball = np.asarray(traj["ball"], float)
        want = np.asarray(truth["ball"], float)
        if ball.shape != want.shape:
            raise ValueError(f"ball has shape {ball.shape}, want {want.shape}")
        rmse = float(np.sqrt(((ball - want) ** 2).sum(-1).mean()))
        ctx.note("ball_rmse_m", rmse)
        scores["ball_score"] = tol(rmse, 0.05, 0.5)
        pins = np.asarray(traj["pins_final"], float)
        want_pins = np.asarray(truth["pins_final"], float)
        if pins.shape != want_pins.shape:
            raise ValueError(f"pins_final has shape {pins.shape}, want {want_pins.shape}")
        err = greedy_match_error(pins, want_pins)
        ctx.note("pins_mean_error_m", err)
        scores["pins_score"] = tol(err, 0.05, 0.3)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        ctx.note("trajectory", f"unusable: {exc}")
    try:
        source = ctx.text("scene.py")
        tree = ast.parse(source)
        imports = {
            alias.name.split(".")[0]
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        lines = [ln for ln in source.splitlines() if ln.strip() and not ln.strip().startswith("#")]
        ctx.note("code_lines", len(lines))
        scores["code_score"] = float("bpy" in imports and len(lines) >= 30)
    except (OSError, SyntaxError, ValueError) as exc:
        ctx.note("code", f"unusable: {exc}")
    return scores
