#!/usr/bin/env bash
# Oracle: read the top camera, locate the red agent and the green goal, walk to
# the goal, then finish. Uses only the Chamber client (no privileged world info).
set -euo pipefail
exec python3 - <<'PY'
import base64

from chamber.runtime.client import WorldClient
from chamber.runtime.png import decode_png

AGENT, GOAL = (220, 40, 40), (40, 170, 70)

client = WorldClient()
client.wait_ready(timeout_s=60)
spec = client.spec()
camera = spec.cameras[0].name
obs = client.observe(cameras=[camera])
width, height, channels, pixels = decode_png(base64.b64decode(obs.images_png_b64[camera]))


def box(color):
    xs, ys = [], []
    for y in range(height):
        row = y * width * channels
        for x in range(width):
            i = row + x * channels
            if tuple(pixels[i : i + 3]) == color:
                xs.append(x)
                ys.append(y)
    if not xs:
        raise SystemExit(f"color {color} not found in the {camera!r} image")
    return min(xs), min(ys), max(xs), max(ys)


ax0, ay0, ax1, ay1 = box(AGENT)
gx0, gy0, gx1, gy1 = box(GOAL)
cell = (ax1 - ax0 + 1) + 2  # Cell interior plus its two grid lines.
dx = round(((gx0 + gx1) - (ax0 + ax1)) / 2 / cell)
dy = round(((gy0 + gy1) - (ay0 + ay1)) / 2 / cell)
print(f"world={spec.world_id} cell={cell}px move dx={dx} dy={dy}")
for _ in range(abs(dx)):
    client.act("move", {"direction": "right" if dx > 0 else "left"})
for _ in range(abs(dy)):
    client.act("move", {"direction": "down" if dy > 0 else "up"})
print("finish:", client.finish().model_dump())
PY
