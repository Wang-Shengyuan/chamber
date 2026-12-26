# RoboTwin: bimanual block handover

An ALOHA dual-arm robot faces a table in a RoboTwin 2.0 (SAPIEN 3) scene. Task:

**Pick the block up with the left arm, hand it over to the right arm and place it on the
green target, then call `finish`.**

A red 5 cm block rests on the table on the left arm's side, centred at
[0, 0.22, 0.025]. The green target is a 8 cm square on the right arm's side, centred
at [0, -0.22, 0.025]. Coordinates are metres: x points away from the robot, y to its left, z
up from the table top. The grippers start open at (0, 0.32, 0.15) (left) and
(0, -0.32, 0.15) (right). A released block drops onto the table, so hand it over at table
height: set it down with the left gripper still closed, close the right gripper on it,
then open the left one.

The world runs next to you at `http://127.0.0.1:$CHAMBER_WORLD_PORT`. Drive it with the
MCP server `chamber-mcp-stdio` (`world_spec`, `world_observe`, `world_act`,
`world_finish`) or the Python client `from chamber.runtime.client import WorldClient`.

* Cameras: `head_camera` (120x160, looking down at the whole table from behind the robot)
  and `left_wrist` / `right_wrist` (64x64, looking down from each gripper).
* Proprioception: `robot0_eef_pos` / `robot1_eef_pos` (left / right gripper position),
  `robot0_eef_quat` / `robot1_eef_quat` and `robot0_gripper_qpos` / `robot1_gripper_qpos`
  (closed fraction, 0 = open).
* Actions: `step` with a 14-d `action` in [-1, 1] and `repeat` (`bimanual_ee`): left
  `[dx, dy, dz, drx, dry, drz, gripper]` then right `[...]`. A position value of 1 moves
  that gripper 5 cm per control step; gripper `+1` closes (it grasps the block when it
  closes within 1.5 cm of the block's faces), `-1` opens. One control step is 0.05 s.
  Observing never advances time.

You have 200 control steps. You are not told whether you succeeded. When you
call `finish`, the stages are scored in order (grasp the block with the left arm, then hand it over to the right arm, then release it on the target with the right arm); `success` is judged on the
final state: the block released on the target by the right arm, with the left arm away
from it.
