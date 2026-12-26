# MotrixSim: Unitree Go2 trot

A Unitree Go2 quadruped (12 actuated joints) stands at the start of a straight lane in a
MotrixSim simulation. Task:

**Trot forward: take two diagonal strides, then stand square and upright again.**

* First stride: swing the front-right and rear-left legs forward (thigh below
  0.55 rad, calf folded below -1.8 rad to lift the foot) while the
  front-left and rear-right legs sweep back (thigh above 0.95 rad).
* Second stride: the same with the diagonals swapped.
* Then return every joint to within 0.1 rad of the standing pose (hip 0, thigh 0.8,
  calf -1.5 rad) and hold it.

The world runs next to you at `http://127.0.0.1:$CHAMBER_WORLD_PORT`. Drive it with the MCP
server `chamber-mcp-stdio` (`world_spec`, `world_observe`, `world_act`, `world_finish`) or
the Python client `chamber.runtime.client.WorldClient`.

* Camera (96 high x 160 wide RGB): `track`, looking at the lane from the side (forward is
  to the right, the finish line is 1 m ahead).
* Proprioception: `joint_pos` and `joint_vel` (12 joints, rad and rad/s, in the order of
  `world_spec`'s `action_schema.names`: FR, FL, RR, RL legs, each hip, thigh, calf),
  `base_pos` and `base_quat`.
* Actions: `step` with a 12-d `action` in [-1, 1] and `repeat`, or `step_chunk`: joint
  position target deltas of up to 0.1 rad per step, one per joint in action order. The
  joints follow their targets with a short lag. One control step is 0.02 s. Observing never
  advances time.

You have 300 control steps. You are not told whether you succeeded. When you call
`finish`, success is judged on the final posture after both strides; partial credit goes
to each stride you completed.
