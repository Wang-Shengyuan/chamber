#!/usr/bin/env bash
# Oracle: line the closed gripper up in front of the red button, then push it all the way in (+y).
# Uses only the agent-visible hand position and the layout the cameras show.
set -euo pipefail
exec python3 - <<'PY'
from chamber.runtime.client import WorldClient

WAYPOINTS = [(0.0, 0.74, 0.115), (0.0, 0.789, 0.115)]
GRIPPER = 1.0
client = WorldClient()
client.wait_ready(timeout_s=120)


def hand():
    return client.observe(cameras=[]).proprio["robot0_eef_pos"]


def move(target):
    for _ in range(200):
        delta = [t - p for t, p in zip(target, hand())]
        if max(abs(d) for d in delta) < 1e-4:
            return
        client.act("step", {"action": [max(-1.0, min(1.0, d / 0.01)) for d in delta] + [GRIPPER]})


for waypoint in WAYPOINTS:
    move(waypoint)
print("finish:", client.finish().model_dump())
PY
