#!/usr/bin/env bash
# Oracle: with the gripper a little over half closed (the two fingers, closer together than
# the cube is wide, make one pushing face without grasping), slide the tool point along +x
# at the cube's height so it pushes the cube onto the target. Uses only the agent-visible
# tool point and the layout of the instruction.
set -euo pipefail
exec python3 - <<'PY'
from chamber.runtime.client import WorldClient

CUBE, GOAL = [-0.1, 0, 0.02], [0.1, 0, 0.02]
STEP = 0.01  # osc_position: metres per unit action per control step
CUBE_HALF, CONTACT = 0.02, 0.012  # cube half size, tool point contact radius
PUSH_GRIP = 0.18  # gripper action: 59% closed (grasping needs 60%)
client = WorldClient()
client.wait_ready(timeout_s=120)


def ee():
    return client.observe(cameras=[]).proprio["robot0_eef_pos"]


def move(target, gripper):
    for _ in range(100):
        delta = [t - p for t, p in zip(target, ee())]
        if max(abs(d) for d in delta) < 1e-4:
            return
        action = [max(-1.0, min(1.0, d / STEP)) for d in delta] + [gripper]
        client.act("step", {"action": action})


# Stop where the pushed cube's centre is at the target's centre.
move((GOAL[0] - CUBE_HALF - CONTACT, CUBE[1], CUBE[2]), PUSH_GRIP)
print("finish:", client.finish().model_dump())
PY
