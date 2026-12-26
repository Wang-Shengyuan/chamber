#!/usr/bin/env bash
# Oracle: read the leaning posture once, walk every joint target back to the standing pose
# (0 rad) in steps of at most 0.1 rad, then hold while the joints settle on their targets.
set -euo pipefail
exec python3 - <<'PY'
from chamber.runtime.client import WorldClient
from chamber.runtime.world import Action

SCALE = 0.1  # rad of target change per unit action
client = WorldClient()
client.wait_ready(timeout_s=120)


def step(action):
    client.act_action(Action(tool="step", args={"action": action}, cameras=[]))


remaining = [-q for q in client.observe(cameras=[]).proprio["joint_pos"]]
while any(abs(r) > 1e-9 for r in remaining):
    action = [max(-1.0, min(1.0, r / SCALE)) for r in remaining]
    remaining = [r - a * SCALE for r, a in zip(remaining, action)]
    step(action)
for _ in range(20):
    step([0.0] * len(remaining))
print("finish:", client.finish().model_dump())
PY
