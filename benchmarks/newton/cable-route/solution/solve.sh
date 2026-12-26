#!/usr/bin/env bash
# Oracle: push the plug straight up through the clip to the goal's height, go around it,
# then push it right onto the goal's centre. Uses the layout of the instruction.
set -euo pipefail
exec python3 - <<'PY'
from chamber.runtime.client import WorldClient
from chamber.runtime.world import Action

GOAL, REACH, SPEED, DT = (0.12, 0.16), 0.02 + 0.015, 0.2, 0.05
client = WorldClient()
client.wait_ready(timeout_s=120)


def step(action):
    return client.act_action(Action(tool="step", args={"action": action}, cameras=[])).proprio


def move(target):
    pos = client.observe(cameras=[]).proprio["pusher_pos"]
    for _ in range(100):
        delta = [t - p for t, p in zip(target, pos[:2])]
        if max(abs(d) for d in delta) < 1e-5:
            return
        action = [max(-1.0, min(1.0, d / (SPEED * DT))) for d in delta]
        pos = step(action)["pusher_pos"]


move((0.0, GOAL[1] - REACH))  # through the clip, up to the goal's height
move((0.0, 0.08))  # back off below the plug ...
move((-0.07, 0.08))  # ... go around its left side ...
move((-0.07, GOAL[1]))
move((GOAL[0] - REACH, GOAL[1]))  # ... and push it right onto the goal
print("finish:", client.finish().model_dump())
PY
