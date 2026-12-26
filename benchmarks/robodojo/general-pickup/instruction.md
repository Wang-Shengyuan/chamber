# RoboDojo: pick up the red bell pepper

Two ARX X5 arms stand at a cluttered table in an Isaac Sim simulation. Task:

**Pick up the red bell pepper and lift it more than 10 cm above where it rests.**

The world runs next to you at `http://127.0.0.1:$CHAMBER_WORLD_PORT`. Drive it with the MCP
server `chamber-mcp-stdio` (`world_spec`, `world_observe`, `world_act`, `world_finish`) or
the Python client `chamber.runtime.client.WorldClient`.

* Cameras (240x320 RGB): `cam_head` (behind the robots, looking at the table) and
  `cam_left_wrist` / `cam_right_wrist` (on each gripper).
* Proprioception: `robot0_eef_pos` / `robot1_eef_pos` (left / right gripper, metres; z up,
  the table top is at z = 0.765), `robot0_eef_quat` / `robot1_eef_quat` and
  `robot0_gripper_qpos` / `robot1_gripper_qpos` (closed fraction, 0 open .. 1 closed).
* Actions: `step` with a 14-d `action` in [-1, 1], `(dx, dy, dz, drx, dry, drz, gripper)`
  for the left arm then the same for the right arm (end-effector deltas of up to 5 cm and
  0.5 rad per step; gripper `+1` closes, `-1` opens), and `repeat`, or `step_chunk`. One
  control step is 0.04 s. Observing never advances time.

You have 200 control steps. You are not told whether you succeeded. When you call
`finish`, success means the pepper is more than 10 cm above its starting height.
