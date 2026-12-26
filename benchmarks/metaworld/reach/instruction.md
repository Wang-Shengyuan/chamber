# Meta-World: reach the red sphere

A Sawyer robot arm stands at a table in a MuJoCo simulation (Meta-World reach-v3). Task:

**Move the gripper fingertips onto the small red sphere floating above the table.**

The world runs next to you at `http://127.0.0.1:$CHAMBER_WORLD_PORT`. Drive it with
the MCP server `chamber-mcp-stdio` (`world_spec`, `world_observe`, `world_act`,
`world_hold`, `world_finish`) or the Python client
`from chamber.runtime.client import WorldClient`.

* Cameras: `corner` (fixed, diagonal view of the table) and `topview` (looking straight
  down), 256x256 RGB.
* Proprioception: `robot0_eef_pos` (hand x, y, z in m), `robot0_eef_quat` and
  `robot0_gripper_qpos` (closed fraction, 0 open .. 1 closed).
* Actions: `step` with `action = [dx, dy, dz, gripper]` in [-1, 1] (end-effector delta of
  up to 1 cm per unit per step; gripper +1 closes, -1 opens) and `repeat` (control steps),
  or `step_chunk` with `actions = [[...], ...]` (one per control step). One control step is
  0.0125 s. Observing never advances time.

You have 500 control steps. You are not told whether you succeeded; the episode is
graded on the state it is in when you call `finish`.
