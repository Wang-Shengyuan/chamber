#!/usr/bin/env bash
# Oracle: the left gripper comes down on the carriage from above, grips it, slides it from
# the 10 ohm mark to the target (1 ohm per cm along x), releases it and lifts off.
# Uses only the gripper pose and the rheostat geometry of the instruction.
set -euo pipefail
exec python3 - <<'PY'
import re

from chamber.runtime.client import WorldClient
from chamber.runtime.world import Action

client = WorldClient()
client.wait_ready(timeout_s=120)
target = float(re.search(r"to ([0-9.]+) ohm", client.spec().task_text).group(1))
START_OHM, BAR_Y, GRIP_Z, CLEAR_Z = 10, -0.036, 0.935, 1.15
x0, x1 = -0.2 + START_OHM / 100.0, -0.2 + target / 100.0


def act(action):
    return client.act_action(Action(tool="step", args={"action": action}, cameras=[])).proprio


def move(target, gripper):
    pos = client.observe(cameras=[]).proprio["robot0_eef_pos"]
    for _ in range(40):
        delta = [t - p for t, p in zip(target, pos)]
        if max(abs(d) for d in delta) < 1e-5:
            return
        left = [max(-1.0, min(1.0, d / 0.05)) for d in delta] + [0.0, 0.0, 0.0, gripper]
        pos = act(left + [0.0] * 6 + [-1.0])["robot0_eef_pos"]


def grip(gripper):
    for _ in range(3):
        act([0.0] * 6 + [gripper] + [0.0] * 6 + [-1.0])


start = client.observe(cameras=[]).proprio["robot0_eef_pos"]
move((start[0], start[1], CLEAR_Z), -1.0)
move((x0, BAR_Y, CLEAR_Z), -1.0)
move((x0, BAR_Y, GRIP_Z), -1.0)
grip(1.0)
move((x1, BAR_Y, GRIP_Z), 1.0)
grip(-1.0)
move((x1, BAR_Y, CLEAR_Z), -1.0)
print("finish:", client.finish().model_dump())
PY
