#!/usr/bin/env bash
# Oracle: pinch the named black bowl's near (-y) wall, carry it over the plate, lower it
# onto the plate and release. LIBERO's bowl is wider than the Panda's opening, so the
# fingers take the rim (a real contact grasp). Uses only the agent-visible end-effector
# pose and the layout the cameras show.
set -euo pipefail
exec python3 - <<'PY'
from chamber.runtime.client import WorldClient

BOWL, PLATE = (-0.063, 0.202), (0.053, 0.205)  # table-top (x, y) centres
RIM = 0.05  # grip site: this far from the bowl centre towards -y (on its wall)
GRASP_Z, PLACE_Z, CARRY_Z = 0.94, 0.96, 1.1
client = WorldClient()
client.wait_ready(timeout_s=120)


def ee():
    return client.observe(cameras=[]).proprio["robot0_eef_pos"]


def move(target, gripper, tol=0.004, limit=40):
    for _ in range(limit):
        delta = [t - p for t, p in zip(target, ee())]
        if max(abs(d) for d in delta) < tol:
            return
        action = [max(-1.0, min(1.0, d / 0.05)) for d in delta] + [0.0, 0.0, 0.0, gripper]
        client.act("step", {"action": action})


def hold(gripper, steps=10):
    client.act("step", {"action": [0.0] * 6 + [gripper], "repeat": steps})


grip = (BOWL[0], BOWL[1] - RIM)
place = (PLATE[0], PLATE[1] - RIM)
move((*grip, CARRY_Z), -1.0)
move((*grip, GRASP_Z), -1.0)
hold(1.0)
move((*grip, CARRY_Z), 1.0)
move((*place, CARRY_Z), 1.0)
move((*place, PLACE_Z), 1.0)
hold(-1.0)
move((*place, CARRY_Z), -1.0)
print("finish:", client.finish().model_dump())
PY
