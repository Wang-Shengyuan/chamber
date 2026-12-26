# LIBERO-Spatial: pick up the black bowl between the plate and the ramekin and place it on the plate

A Franka Panda robot arm stands at a table in a MuJoCo simulation (LIBERO). Two identical
black bowls, a white plate and a ramekin sit on the table. Task:

**Pick up the black bowl between the plate and the ramekin and place it on the plate.**

The world runs next to you at `http://127.0.0.1:$CHAMBER_WORLD_PORT`. Drive it with
the MCP server `chamber-mcp-stdio` (`world_spec`, `world_observe`, `world_act`,
`world_hold`, `world_finish`) or the Python client
`from chamber.runtime.client import WorldClient`.

* Cameras: `agentview` (fixed, facing the robot) and `robot0_eye_in_hand` (wrist), 256x256 RGB.
* Proprioception: `robot0_eef_pos` (m), `robot0_eef_quat` (w, x, y, z) and
  `robot0_gripper_qpos` (closed fraction, 0 open .. 1 closed).
* Actions: `step` with `action = [dx, dy, dz, drx, dry, drz, gripper]` in [-1, 1]
  (end-effector delta of up to 5 cm and 0.5 rad per step; gripper +1 closes, -1 opens) and
  `repeat` (control steps), or `step_chunk` with `actions = [[...], ...]` (one per control
  step). One control step is 0.05 s. Observing never advances time.

You have 220 control steps. You are not told whether you succeeded; the episode is
graded on the state it is in when you call `finish`: the right bowl must rest on the plate,
released from the gripper.
