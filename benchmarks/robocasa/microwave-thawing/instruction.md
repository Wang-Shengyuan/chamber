# RoboCasa MicrowaveThawing: defrost food in the microwave

A PandaOmron mobile manipulator (Franka Panda arm on a holonomic base with a torso lift)
stands at a kitchen counter in a MuJoCo simulation (RoboCasa). Task:

**Pick the food from the counter and place it in the microwave. Then turn on the microwave.**

This is a long-horizon task with several stages: open the closed microwave door, then grasp the food, then put it inside the microwave, then close the door, then press the start button.

The world runs next to you at `http://127.0.0.1:$CHAMBER_WORLD_PORT`. Drive it with
the MCP server `chamber-mcp-stdio` (`world_spec`, `world_observe`, `world_act`,
`world_hold`, `world_finish`) or the Python client
`from chamber.runtime.client import WorldClient`.

* Cameras (256x256 RGB): `robot0_agentview_left` and `robot0_agentview_right` (looking at
  the counter from behind the robot) and `robot0_eye_in_hand` (wrist).
* Proprioception: `robot0_eef_pos` (m), `robot0_eef_quat` (w, x, y, z),
  `robot0_gripper_qpos` (closed fraction), `robot0_base_pose` (x, y, yaw) and
  `robot0_torso_height`.
* Actions: `step` with a 12-d `action` in [-1, 1] and `repeat` (control steps), or
  `step_chunk` with `actions = [[...], ...]` (one per control step):
  `[dx, dy, dz, drx, dry, drz]` end-effector delta (up to 5 cm and 0.5 rad per step),
  `gripper` (+1 closes, -1 opens), `[base_vx, base_vy, base_vyaw]` base velocity (up to
  0.5 m/s and 0.75 rad/s, in the base frame), `torso` lift velocity and `base_mode`
  (> 0 drives the base while the arm holds its pose; otherwise the arm moves). One control
  step is 0.05 s. Observing never advances time.

You have 1000 control steps. You are not told whether you succeeded or which stages
you completed. When you call `finish`, success is judged on the final state, and partial
credit goes to each stage you reached along the way.
