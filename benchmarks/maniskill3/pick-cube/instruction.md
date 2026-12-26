# ManiSkill3: pick the cube up into the goal

A Franka Panda arm stands at a table in a ManiSkill3 (SAPIEN 3) scene modelled on
`PickCube-v1`. Task:

**Pick up the red cube and hold it inside the green goal, then call `finish`.**

A red 4 cm cube rests on the table with its centre at (-0.0007, 0.0536, 0.02),
turned 110.7 degrees about z. The goal, a green 2 cm sphere marking a 5 cm box, is
centred at (0.0268, -0.002, 0.2889) in the air above the table (as in ManiSkill3,
only `render_camera` draws it). The tool point starts at (0.0123, 0.038, 0.1822)
with the gripper open.

The world runs next to you at `http://127.0.0.1:$CHAMBER_WORLD_PORT`. Drive it with the
MCP server `chamber-mcp-stdio` (`world_spec`, `world_observe`, `world_act`,
`world_finish`) or the Python client `from chamber.runtime.client import WorldClient`.

* Cameras: `base_camera` (in front of the robot, looking down at the table) and
  `render_camera` (diagonal view from the front right), 128x128 RGB.
* Proprioception: `robot0_eef_pos` (the gripper's tool point in metres; x points away
  from the robot, z up, the table top is z = 0), `robot0_eef_quat` and
  `robot0_gripper_qpos` (closed fraction, 0 = open).
* Actions: `step` with `action = [dx, dy, dz, gripper]` in [-1, 1] and `repeat`
  (`osc_position`: the tool point moves up to 1 cm per axis per control step; gripper
  `+1` closes, `-1` opens). One control step is 0.05 s. Observing never advances time.

You have 100 control steps. You are not told whether you succeeded; the episode
is graded on the state it is in when you call `finish`.
