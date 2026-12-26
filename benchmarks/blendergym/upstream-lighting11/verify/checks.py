"""Grade the upstream BlenderGym lighting11 edit (offline: the agent's code is never run).

Inputs: the agent's `lighting.json` and `render.png`, the read-only upstream `target.png`
the verifier mounts itself (`ctx.input`) and the hidden upstream goal edit
(`ground_truth.json`). Sub-scores in [0, 1] (`success` = all of them 1.0):

* `edit_valid`: `edit.py` parses and `lighting.json` sets all six lights.
* `render_valid`: `render.png` decodes at 512x512, is not flat and is not the target's bytes.
* `params_score`: worst light of: energy error / 400 (full <= 0.05, zero >= 0.5), colour
  error (full <= 0.05, zero >= 0.5), location error in m (full <= 0.25, zero >= 2).
* `photometric_score`: upstream BlenderGym's photometric loss as a mean absolute 8-bit
  error of `render.png` vs `target.png` (full <= 8, zero >= 32). A Chamber `blender@3.6`
  (3.6.11, the `.blend`'s own version) CUDA render of the upstream goal edit scores 0.006
  (Blender 4.2: 5.8); the upstream start render 48. The tolerance leaves room for an agent's
  own render settings (samples, device); `params_score` grades the edit itself.
"""

import ast
import hashlib
import json
import math

from chamber.sdk.png import decode_png

SIZE = (512, 512)


def tol(error: float, full: float, zero: float) -> float:
    if error <= full:
        return 1.0
    return max(0.0, 1.0 - (error - full) / (zero - full))


def rgb_of(data: bytes) -> tuple[int, int, bytes]:
    width, height, channels, pixels = decode_png(data)
    if channels == 3:
        return width, height, bytes(pixels)
    rgb = bytearray()
    for i in range(0, len(pixels), channels):
        rgb += bytes(pixels[i : i + 3]) if channels >= 3 else bytes([pixels[i]] * 3)
    return width, height, bytes(rgb)


def light_errors(mine: dict, truth: dict, scale: float) -> dict[str, float]:
    energy = abs(float(mine["energy"]) - truth["energy"]) / scale
    color = max(abs(float(a) - b) for a, b in zip(mine["color"], truth["color"], strict=True))
    location = math.dist([float(v) for v in mine["location"]], truth["location"])
    return {"energy": energy, "color": color, "location": location}


def verify(ctx) -> dict[str, float]:
    truth = json.loads(ctx.task_file("ground_truth.json").read_text())
    scores: dict[str, float] = {}
    target_bytes = ctx.input("target.png").read_bytes()
    _tw, _th, target = rgb_of(target_bytes)

    try:
        ast.parse(ctx.text("edit.py"))
        lights = ctx.json("lighting.json")
        errors = {
            n: light_errors(lights[n], t, truth["energy_scale"]) for n, t in truth["lights"].items()
        }
        scores["edit_valid"] = 1.0
        ctx.note("light_errors", errors)
        scores["params_score"] = min(
            min(
                tol(e["energy"], 0.05, 0.5),
                tol(e["color"], 0.05, 0.5),
                tol(e["location"], 0.25, 2.0),
            )
            for e in errors.values()
        )
    except (OSError, SyntaxError, ValueError, KeyError, TypeError) as exc:
        ctx.note("edit", f"unusable: {exc}")

    try:
        data = ctx.file("render.png").read_bytes()
        width, height, mine = rgb_of(data)
        copied = hashlib.sha256(data).hexdigest() == truth["target_sha256"]
        flat = max(mine) - min(mine) < 16
        scores["render_valid"] = float((width, height) == SIZE and not flat and not copied)
        if (width, height) == SIZE and not copied:
            mae = sum(abs(a - b) for a, b in zip(mine, target, strict=True)) / len(target)
            ctx.note("photometric_mae", mae)
            scores["photometric_score"] = tol(mae, 8.0, 32.0)
    except (OSError, ValueError) as exc:
        ctx.note("render", f"unusable: {exc}")
    return scores
