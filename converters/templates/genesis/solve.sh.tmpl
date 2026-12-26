#!/usr/bin/env bash
# Oracle: closed-loop pushing from the top camera. A disc pushing a cube is rotationally
# unstable in real contact physics (the block yaws and drifts sideways), so an open-loop
# straight push misses the goal. Each round the oracle finds the red block in the `top`
# image, re-aims the pusher behind the block on the block -> goal line (going around the
# block when it is not behind it), pushes a little and looks again; at the goal it backs
# the pusher off. Pixels map to table coordinates by the layout of the instruction (block
# and pusher start positions) plus one small sideways pusher move for the y direction.
set -euo pipefail
exec python3 - <<'PY'
import base64
import math

from chamber.runtime.client import WorldClient
from chamber.runtime.world import Action
from chamber.sdk.png import decode_png

GOAL = (0.12, 0.0)
BLOCK0 = (-0.1, 0.0)
SPEED, DT = 0.15, 0.05
STEP = SPEED * DT  # metres per full-speed control step
CONTACT = 0.02 + 0.03  # pusher radius + block half size
MAX_STEPS = 150
client = WorldClient()
client.wait_ready(timeout_s=300)
used = 0


def look():
    obs = client.observe(cameras=["top"])
    w, h, c, px = decode_png(base64.b64decode(obs.images_png_b64["top"]))
    red, green, blue = [], [], []
    for v in range(h):
        row = (v * w) * c
        for u in range(w):
            r, g, b = px[row + u * c], px[row + u * c + 1], px[row + u * c + 2]
            if r > 130 and g < 100 and b < 100 and r - g > 70:
                red.append((u, v))
            elif b > 100 and r < 110 and b - r > 50:
                blue.append((u, v))
            elif g > 130 and r < 110 and b < 110 and g - r > 50:
                green.append((u, v))

    def mean(pts):
        if not pts:
            return None
        return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))

    return mean(red), mean(green), mean(blue), obs.proprio["pusher_pos"][:2]


def step(action):
    global used
    used += 1
    return client.act_action(Action(tool="step", args={"action": action}, cameras=[])).proprio


def move(target, max_steps=100):
    pos = client.observe(cameras=[]).proprio["pusher_pos"][:2]
    for _ in range(max_steps):
        delta = [t - p for t, p in zip(target, pos)]
        if max(abs(d) for d in delta) < 1e-5 or used >= MAX_STEPS - 1:
            return pos
        action = [max(-1.0, min(1.0, d / STEP)) for d in delta]
        pos = step(action)["pusher_pos"][:2]
    return pos


def closed_loop():
    """Calibrate the top camera, then push from what it shows."""
    # Calibration: x scale from the known block start and goal centre, y sign from a small
    # sideways pusher move.
    red0, green0, blue0, p0 = look()
    ax = (GOAL[0] - BLOCK0[0]) / (green0[0] - red0[0])
    move((p0[0], p0[1] + 3 * STEP))
    _, _, blue1, p1 = look()
    ay = abs(ax) * (1.0 if (blue1[1] - blue0[1]) * (p1[1] - p0[1]) > 0 else -1.0)
    move(p0)

    def block_xy(red):
        return (BLOCK0[0] + ax * (red[0] - red0[0]), BLOCK0[1] + ay * (red[1] - red0[1]))

    def go_behind(b, u, pos):
        """Move to the push start behind the block, around it if the pusher is in front."""
        start = (b[0] - u[0] * (CONTACT + 0.03), b[1] - u[1] * (CONTACT + 0.03))
        rel = (pos[0] - b[0], pos[1] - b[1])
        if rel[0] * u[0] + rel[1] * u[1] > -0.03:  # beside / in front: detour sideways
            n = (-u[1], u[0])
            side = 1.0 if rel[0] * n[0] + rel[1] * n[1] >= 0 else -1.0
            r = 0.075
            move((b[0] + n[0] * side * r, b[1] + n[1] * side * r))
            move((start[0] + n[0] * side * r, start[1] + n[1] * side * r))
        return move(start)

    b = BLOCK0
    for _ in range(80):
        if used >= MAX_STEPS - 12:
            break
        red, _, _, pos = look()
        b = block_xy(red) if red is not None else b
        d = (GOAL[0] - b[0], GOAL[1] - b[1])
        dist = math.hypot(*d)
        if dist < 0.008:
            break
        u = (d[0] / dist, d[1] / dist)
        rel = (pos[0] - b[0], pos[1] - b[1])
        along = rel[0] * u[0] + rel[1] * u[1]
        lateral = abs(rel[0] * -u[1] + rel[1] * u[0])
        if along > -0.035 or lateral > 0.02:
            pos = go_behind(b, u, pos)
        push = min(0.7 * dist, 0.02)  # short pushes near the goal: the block slides on
        target = (b[0] - u[0] * (CONTACT - push), b[1] - u[1] * (CONTACT - push))
        print(f"step {used}: block {b[0]:+.3f} {b[1]:+.3f} pusher {pos[0]:+.3f} {pos[1]:+.3f}")
        before = used
        move(target, max_steps=4)
        if used == before:  # Already at the push target: the block sits on its estimate.
            break

    red, _, _, pos = look()
    b = block_xy(red) if red is not None else b
    away = (pos[0] - b[0], pos[1] - b[1])
    norm = math.hypot(*away) or 1.0
    move((b[0] + away[0] / norm * 0.1, b[1] + away[1] / norm * 0.1))
    print("steps used:", used, "block estimate:", b)


if "top" in getattr(client.observe(cameras=["top"]), "images_png_b64", {}):
    closed_loop()
else:  # A client without camera images: the open-loop straight push of the layout.
    move((GOAL[0] - CONTACT, 0.0))
    move((GOAL[0] - CONTACT - 0.08, 0.0))
print("finish:", client.finish().model_dump())
PY
