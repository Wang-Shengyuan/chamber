#!/usr/bin/env bash
# Oracle: move the tool point over the cube, descend, grasp, carry the cube into the goal
# and hold it there. Uses only the agent-visible tool point and the layout of the instruction.
set -euo pipefail
exec python3 - <<'PY'
from chamber.runtime.client import WorldClient

CUBE, GOAL = [-0.0007487, 0.0536444, 0.02], [0.0268157, -0.0019813, 0.2889335]
STEP = 0.01  # osc_position: metres per unit action per control step
client = WorldClient()
client.wait_ready(timeout_s=120)


def ee():
    return client.observe(cameras=[]).proprio["robot0_eef_pos"]


def move(target, gripper, tol=1e-4):
    for _ in range(100):
        # Axes already within `tol` stay still (no sub-millimetre sideways nudges).
        delta = [t - p if abs(t - p) >= tol else 0.0 for t, p in zip(target, ee())]
        if not any(delta):
            return
        action = [max(-1.0, min(1.0, d / STEP)) for d in delta] + [gripper]
        client.act("step", {"action": action})


move((CUBE[0], CUBE[1], 0.1), -1.0)
move(CUBE, -1.0)
client.act("step", {"action": [0.0, 0.0, 0.0, 1.0], "repeat": 3})
move(GOAL, 1.0)
print("finish:", client.finish().model_dump())
PY
