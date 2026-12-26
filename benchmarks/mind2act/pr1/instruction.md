# Mind2Act PR1: set a sliding rheostat to 28.5 ohm

Two ARX X5 arms stand at a table with a sliding rheostat in an Isaac Sim simulation. Task:

**Adjust the resistance between the left terminal and the wiper to 28.5 ohm, then
release the carriage.**

The rheostat's dark guide bar runs along x from x = -0.2 m to x = +0.2 m at y = -0.036 m,
its top at z = 0.923 m. The carriage rides on the bar: grip it from above (z = 0.935 m) and
slide it along x. The resistance grows linearly along the bar, from 0 ohm at the left end to
40 ohm at the right end (1 ohm per cm); the carriage starts at the 10 ohm mark.
Within 0.15 ohm of the target at the end of the episode counts as a success.

The world runs next to you at `http://127.0.0.1:$CHAMBER_WORLD_PORT`. Drive it with the MCP
server `chamber-mcp-stdio` (`world_spec`, `world_observe`, `world_act`, `world_finish`) or
the Python client `chamber.runtime.client.WorldClient`.

* Cameras (240x320 RGB): `cam_head` (behind the robots, looking at the table) and
  `cam_left_wrist` / `cam_right_wrist` (on each gripper).
* Proprioception: `robot0_eef_pos` / `robot1_eef_pos` (left / right gripper, metres; z up,
  the table top is at z = 0.768), `robot0_eef_quat` / `robot1_eef_quat` and
  `robot0_gripper_qpos` / `robot1_gripper_qpos` (closed fraction, 0 open .. 1 closed).
* Actions: `step` with a 14-d `action` in [-1, 1], `(dx, dy, dz, drx, dry, drz, gripper)`
  for the left arm then the same for the right arm (end-effector deltas of up to 5 cm and
  0.5 rad per step; gripper `+1` closes, `-1` opens), and `repeat`, or `step_chunk`. One
  control step is 1/30 s. Moving a gripper along x while it is on the bar also moves the
  carriage, so approach the bar from above. Observing never advances time.

You have 300 control steps. You are not told whether you succeeded.
