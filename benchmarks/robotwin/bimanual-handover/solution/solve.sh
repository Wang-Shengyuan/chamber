#!/usr/bin/env bash
# Oracle: an in-air handover. The left arm grasps the upper half of the block from above and
# carries it to the handover point, just above the table; the right arm turns its gripper
# sideways (tool axis +y), approaches from the right and closes on the lower half of the
# block; the left arm lets go and backs off; the right arm carries the block over the
# target, releases it just above it and lifts off. Uses only the agent-visible gripper
# poses and the layout of the instruction.
set -euo pipefail
exec python3 - <<'PY'
import math

from chamber.runtime.client import WorldClient

BLOCK, HANDOVER, TARGET = [0, 0.22, 0.025], [0, 0, 0.025], [0, -0.22, 0.025]
STEP, ROT = 0.05, 0.5  # bimanual_ee: metres / radians per unit action per control step
LEFT, RIGHT = 0, 1
# Height of the block centre during the handover: in the air (3.5 cm clear of the table),
# low enough that the sideways right hand clears the table and stays within reach of
# the block's resting place.
AIR = 0.06
TOP = 0.02  # the left gripper holds the block this far above its centre
BELOW = 0.01  # the right gripper holds it this far below its centre
SIDE = 0.015  # the right gripper takes the block this far right of its centre
RELEASE = 0.045  # height of the right tool point (hand clear of the table) when it lets go
client = WorldClient()
client.wait_ready(timeout_s=120)
grip = [-1.0, -1.0]


def ee(arm):
    return client.observe(cameras=[]).proprio[f"robot{arm}_eef_pos"]


ZERO = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


def act(deltas=ZERO, turns=ZERO, repeat=1):
    action = []
    for arm in (LEFT, RIGHT):
        action += [max(-1.0, min(1.0, d / STEP)) for d in deltas[arm]]
        action += [r / ROT for r in turns[arm]] + [grip[arm]]
    client.act("step", {"action": action, "repeat": repeat})


def move(arm, target):
    for _ in range(60):
        delta = [t - p for t, p in zip(target, ee(arm))]
        if max(abs(d) for d in delta) < 1e-3:
            return
        deltas = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)]
        deltas[arm] = delta
        act(deltas)


def turn(arm, rotvec, steps=4):
    turns = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)]
    turns[arm] = tuple(r / steps for r in rotvec)
    act(turns=turns, repeat=steps)


def set_grip(arm, value):
    grip[arm] = value
    act(repeat=3)


held = (HANDOVER[0], HANDOVER[1] + SIDE, AIR)  # block centre during the handover
move(LEFT, (BLOCK[0], BLOCK[1], 0.1))
move(LEFT, (BLOCK[0], BLOCK[1], BLOCK[2] + TOP))
set_grip(LEFT, 1.0)
move(LEFT, (BLOCK[0], BLOCK[1], 0.1 + TOP))
move(LEFT, (held[0], held[1], 0.1 + TOP))
move(LEFT, (held[0], held[1], AIR + TOP))
turn(RIGHT, (math.pi / 2, 0.0, 0.0))  # tool axis from -z to +y, fingers along x
take = (held[0], held[1] - SIDE, AIR - BELOW)
move(RIGHT, (take[0], take[1] - 0.12, take[2]))
move(RIGHT, take)
set_grip(RIGHT, 1.0)
set_grip(LEFT, -1.0)
move(LEFT, (held[0], held[1], AIR + 0.15))
move(LEFT, (BLOCK[0], BLOCK[1], AIR + 0.15))
place = (TARGET[0], TARGET[1] - SIDE, RELEASE)
move(RIGHT, (place[0], place[1], take[2]))
move(RIGHT, place)
set_grip(RIGHT, -1.0)
move(RIGHT, (place[0], place[1], place[2] + 0.05))  # straight up, clear of the block
print("finish:", client.finish().model_dump())
PY
