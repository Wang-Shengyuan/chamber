#!/usr/bin/env bash
# Wave D-Final C bwrap probe agent for libero-spatial/spatial-0 on the REAL LIBERO scene
# (used as `solution/solve.sh` of a scratch copy of the task, never committed as the oracle).
#
# 1. Saves the agent-visible reset frames (seed 0 = LIBERO benchmark init state 0) to
#    /logs/agent/sandbox_<camera>.png, for `bwrap_libero_proof.py` to score against
#    Original LIBERO's own render of that state.
# 2. Picks the named black bowl by its rim and places it on the plate. The poses are LIBERO's
#    init state 0 (bowl centre (-0.063, 0.202), plate (0.053, 0.205), resting at z ~0.957),
#    measured on the host; the committed oracle instead follows the declarative
#    `scene.yaml` layout of the reference backend.
set -euo pipefail
exec python3 - <<'PY'
import base64
import json
from pathlib import Path

from chamber.runtime.client import WorldClient

OUT = Path("/logs/agent")
BOWL, PLATE = (-0.063, 0.202), (0.053, 0.205)
RIM = (0.0, -0.065)  # Close the fingers on the bowl wall nearest the robot's -y side.
GRASP_Z, CARRY_Z = 0.94, 1.1
client = WorldClient()
client.wait_ready(timeout_s=120)
obs = client.observe(cameras=["agentview", "robot0_eye_in_hand"])
for cam, png in obs.images_png_b64.items():
    (OUT / f"sandbox_{cam}.png").write_bytes(base64.b64decode(png))
(OUT / "sandbox_reset_proprio.json").write_text(json.dumps(obs.proprio))


def ee():
    return client.observe(cameras=[]).proprio["robot0_eef_pos"]


def move(target, gripper, tol=0.004, limit=40):
    for _ in range(limit):
        delta = [t - p for t, p in zip(target, ee())]
        if max(abs(d) for d in delta) < tol:
            return
        arm = [max(-1.0, min(1.0, d / 0.05)) for d in delta]
        client.act("step", {"action": arm + [0.0, 0.0, 0.0, gripper]})


def hold(gripper, steps=10):
    client.act("step", {"action": [0.0] * 6 + [gripper], "repeat": steps})


grip = (BOWL[0] + RIM[0], BOWL[1] + RIM[1])
place = (PLATE[0] + RIM[0], PLATE[1] + RIM[1])
move((*grip, CARRY_Z), -1.0)
move((*grip, GRASP_Z), -1.0)
hold(1.0)
move((*grip, CARRY_Z), 1.0)
move((*place, CARRY_Z), 1.0)
move((*place, GRASP_Z + 0.02), 1.0)
hold(-1.0)
move((*place, CARRY_Z), -1.0)
print("finish:", client.finish().model_dump())
PY
