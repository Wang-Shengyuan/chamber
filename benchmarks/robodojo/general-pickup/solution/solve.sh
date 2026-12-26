#!/usr/bin/env bash
# Oracle: the left gripper goes over the pepper, descends, closes and lifts it ~15 cm; the
# right arm holds still. Uses only the gripper pose and the scene layout.
set -euo pipefail
exec python3 - <<'PY'
from chamber.runtime.client import WorldClient
from chamber.runtime.world import Action

PEPPER = [-0.04278, -0.08311, 0.79379]
client = WorldClient()
client.wait_ready(timeout_s=120)


def act(action):
    return client.act_action(Action(tool="step", args={"action": action}, cameras=[])).proprio


def move(target, gripper):
    pos = client.observe(cameras=[]).proprio["robot0_eef_pos"]
    for _ in range(40):
        delta = [t - p for t, p in zip(target, pos)]
        if max(abs(d) for d in delta) < 1e-4:
            return
        left = [max(-1.0, min(1.0, d / 0.05)) for d in delta] + [0.0, 0.0, 0.0, gripper]
        pos = act(left + [0.0] * 6 + [-1.0])["robot0_eef_pos"]


above = (PEPPER[0], PEPPER[1], 0.95)
move(above, -1.0)
move(PEPPER, -1.0)
for _ in range(3):
    act([0.0] * 6 + [1.0] + [0.0] * 6 + [-1.0])
move(above, 1.0)
print("finish:", client.finish().model_dump())
PY
