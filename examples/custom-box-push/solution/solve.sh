#!/usr/bin/env bash
# Oracle: find the blue box in the top camera, route the red pusher around it, push the box
# onto the goal row, then along the row onto the goal, and finish. Uses only the Chamber
# client (image + own pusher position; no privileged world state).
set -euo pipefail
exec python3 - <<'PY'
import base64
import math

from chamber.runtime.client import WorldClient
from chamber.runtime.png import decode_png

BOX, PUSHER = (40, 90, 220), (220, 40, 40)
GOAL = (0.75, 0.5)  # From the instruction's scene (world/scene.yaml).

client = WorldClient()
client.wait_ready(timeout_s=60)
spec = client.spec()
camera = spec.cameras[0].name
step_m = float(spec.action_schema["max_step_m"])


def look():
    obs = client.observe(cameras=[camera])
    width, height, channels, pixels = decode_png(base64.b64decode(obs.images_png_b64[camera]))

    def bbox(color):
        cols, rows = [], []
        for row in range(height):
            base = row * width * channels
            for col in range(width):
                i = base + col * channels
                if tuple(pixels[i : i + 3]) == color:
                    cols.append(col)
                    rows.append(row)
        if not cols:
            raise SystemExit(f"color {color} not found in the {camera!r} image")
        x0, x1 = (min(cols) + 0.5) / width, (max(cols) + 0.5) / width
        y0, y1 = 1 - (max(rows) + 0.5) / height, 1 - (min(rows) + 0.5) / height
        return (x0 + x1) / 2, (y0 + y1) / 2, (max(cols) - min(cols) + 1) / 2 / width

    bx, by, box_half = bbox(BOX)
    _, _, pusher_half = bbox(PUSHER)
    return obs.proprio["ee_pos"], (bx, by), box_half + pusher_half


def goto(target):
    pos = client.observe(cameras=[]).proprio["ee_pos"]
    dx, dy = target[0] - pos[0], target[1] - pos[1]
    n = max(1, math.ceil(max(abs(dx), abs(dy)) / step_m - 1e-9))
    client.act("step_chunk", {"actions": [[dx / n / step_m, dy / n / step_m]] * n})


pusher, (bx, by), reach = look()
clear = reach + 0.03
gx, gy = GOAL
print(f"world={spec.world_id} box=({bx:.3f}, {by:.3f}) reach={reach:.3f}")
side = 1.0 if by >= gy else -1.0
if abs(by - gy) > 0.01:
    # Come at the box from the side away from the goal row, then push it onto the row.
    goto((pusher[0], by + side * clear))
    goto((bx, by + side * clear))
    goto((bx, gy + side * reach))
    goto((bx, gy + side * clear))
    goto((bx - clear, gy + side * clear))
goto((bx - clear, gy))
goto((gx - reach, gy))  # Push along the goal row until the box centre is on the goal.
_, (bx, by), _ = look()
print(f"box=({bx:.3f}, {by:.3f}) goal={GOAL}")
print("finish:", client.finish().model_dump())
PY
