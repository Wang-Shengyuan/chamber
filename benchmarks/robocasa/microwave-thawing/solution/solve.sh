#!/usr/bin/env bash
# Oracle: drive to the microwave, pull its door open, put the food inside, push the door shut and press the start button.
# Uses only the agent-visible end-effector / base pose and the kitchen layout the cameras show.
set -euo pipefail
exec python3 - <<'PY'
from chamber.runtime.client import WorldClient

OPEN, CLOSE = -1.0, 1.0
# (op, target, gripper): `base` drives the base to x = target (base mode, the arm holds);
# `move` brings the end effector to the target point; `hold` keeps still for 3 steps.
PLAN = [
    ("base", 0.7, OPEN),
    ("move", (1.12, 0.62, 1.2), OPEN),
    ("move", (1.12, 0.62, 1.0), OPEN),
    ("move", (1.12, 0.52, 1.0), OPEN),
    ("move", (1.12, 0.52, 1.2), OPEN),
    ("move", (0.55, 0.62, 1.1), OPEN),
    ("move", (0.55, 0.62, 0.925), OPEN),
    ("hold", None, CLOSE),
    ("move", (0.55, 0.62, 1.0), CLOSE),
    ("move", (0.98, 0.5, 1.0), CLOSE),
    ("move", (0.98, 0.8, 1.0), CLOSE),
    ("move", (0.98, 0.8, 0.925), CLOSE),
    ("hold", None, OPEN),
    ("move", (0.98, 0.8, 1.05), OPEN),
    ("move", (0.98, 0.5, 1.05), OPEN),
    ("move", (1.12, 0.52, 1.2), OPEN),
    ("move", (1.12, 0.52, 1.0), OPEN),
    ("move", (1.12, 0.64, 1.0), OPEN),
    ("move", (1.12, 0.64, 1.2), OPEN),
    ("move", (1.24, 0.62, 1.2), OPEN),
    ("move", (1.24, 0.62, 0.98), OPEN),
    ("move", (1.24, 0.665, 0.98), OPEN),
    ("move", (1.24, 0.665, 1.2), OPEN),
]
client = WorldClient()
client.wait_ready(timeout_s=120)


def proprio():
    return client.observe(cameras=[]).proprio


def act(arm, gripper, base_vx=0.0, base_mode=-1.0):
    clip = [max(-1.0, min(1.0, v)) for v in arm]
    action = clip + [0.0, 0.0, 0.0, gripper, base_vx, 0.0, 0.0, 0.0, base_mode]
    client.act("step", {"action": action})


for op, target, gripper in PLAN:
    if op == "hold":
        client.act("step", {"action": [0.0] * 6 + [gripper] + [0.0] * 4 + [-1.0], "repeat": 3})
    for _ in range(80 if op != "hold" else 0):
        if op == "base":
            dx = target - proprio()["robot0_base_pose"][0]
            if abs(dx) < 1e-4:
                break
            act([0.0, 0.0, 0.0], gripper, base_vx=max(-1.0, min(1.0, dx / 0.025)), base_mode=1.0)
        else:
            delta = [t - p for t, p in zip(target, proprio()["robot0_eef_pos"])]
            if max(abs(d) for d in delta) < 1e-4:
                break
            act([d / 0.05 for d in delta], gripper)
print("finish:", client.finish().model_dump())
PY
