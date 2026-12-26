#!/usr/bin/env bash
# Oracle: take the mug off the cabinet shelf, drive to the coffee machine, set the mug in the drip area and press the start button.
# Uses only the agent-visible end-effector / base pose and the kitchen layout the cameras show.
set -euo pipefail
exec python3 - <<'PY'
from chamber.runtime.client import WorldClient

OPEN, CLOSE = -1.0, 1.0
# (op, target, gripper): `base` drives the base to x = target (base mode, the arm holds);
# `move` brings the end effector to the target point; `hold` keeps still for 3 steps.
PLAN = [
    ("move", (0.0, 0.45, 1.45), OPEN),
    ("move", (0.0, 0.75, 1.45), OPEN),
    ("move", (0.0, 0.75, 1.27), OPEN),
    ("hold", None, CLOSE),
    ("move", (0.0, 0.75, 1.45), CLOSE),
    ("move", (0.0, 0.4, 1.45), CLOSE),
    ("move", (0.0, 0.4, 1.1), CLOSE),
    ("base", 1.05, CLOSE),
    ("move", (1.05, 0.73, 1.1), CLOSE),
    ("move", (1.05, 0.73, 0.96), CLOSE),
    ("hold", None, OPEN),
    ("move", (1.05, 0.73, 1.08), OPEN),
    ("move", (1.05, 0.5, 1.08), OPEN),
    ("move", (1.15, 0.55, 1.28), OPEN),
    ("move", (1.15, 0.625, 1.28), OPEN),
    ("move", (1.15, 0.5, 1.28), OPEN),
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
