# ManiSkill3: push the cube onto the target

A Franka Panda arm stands at a table in a ManiSkill3 (SAPIEN 3) scene modelled on
`PushCube-v1`. Task:

**Push the blue cube along the table until it sits on the red target, then call `finish`.**

A blue 4 cm cube rests on the table with its centre at (-0.1, 0, 0.02). The red
target is a 14 cm square on the table centred at (0.1, 0). The tool point starts
behind the cube at (-0.2, 0, 0.02), at the cube's height, with the gripper open.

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

You have 80 control steps. You are not told whether you succeeded; the episode
is graded on the state it is in when you call `finish`.
