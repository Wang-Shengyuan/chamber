#!/usr/bin/env bash
# Oracle: a two-beat trot in joint space. Swing FR + RL forward (thigh 0.45, calf folded to
# -2.0) while FL + RR sweep back (thigh 1.05), swap the diagonals, then return to the
# standing pose; each pose is held until the joints settle on their targets.
set -euo pipefail
exec python3 - <<'PY'
from chamber.runtime.client import WorldClient
from chamber.runtime.world import Action

SCALE = 0.1  # rad of target change per unit action
STAND, SWING, STANCE = (0.0, 0.8, -1.5), (0.0, 0.45, -2.0), (0.0, 1.05, -1.5)
client = WorldClient()
client.wait_ready(timeout_s=120)
target = list(client.observe(cameras=[]).proprio["joint_pos"])  # FR, FL, RR, RL


def step(action):
    client.act_action(Action(tool="step", args={"action": action}, cameras=[]))


def pose(*legs, settle=15):
    global target
    goal = [q for leg in legs for q in leg]
    while max(abs(g - t) for g, t in zip(goal, target)) > 1e-9:
        action = [max(-1.0, min(1.0, (g - t) / SCALE)) for g, t in zip(goal, target)]
        target = [t + a * SCALE for t, a in zip(target, action)]
        step(action)
    for _ in range(settle):
        step([0.0] * len(goal))


pose(SWING, STANCE, STANCE, SWING)  # first stride: FR + RL swing
pose(STANCE, SWING, SWING, STANCE)  # second stride: FL + RR swing
pose(STAND, STAND, STAND, STAND)
print("finish:", client.finish().model_dump())
PY
