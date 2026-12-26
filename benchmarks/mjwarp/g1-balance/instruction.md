# MuJoCo Warp: Unitree G1 push recovery

A Unitree G1 humanoid (29 actuated joints) stands on flat ground in a MuJoCo Warp
simulation. It has just been shoved and is caught in a leaning posture: its hips, ankles
and waist are bent away from the standing pose. Task:

**Recover a level upright stance: bring every hip and ankle pitch / roll joint and the
waist roll / pitch joint back within 0.05 rad of the standing pose and hold it there.**

The world runs next to you at `http://127.0.0.1:$CHAMBER_WORLD_PORT`. Drive it with the MCP
server `chamber-mcp-stdio` (`world_spec`, `world_observe`, `world_act`, `world_finish`) or
the Python client `chamber.runtime.client.WorldClient`.

* Cameras (128x128 RGB): `front` and `side`.
* Proprioception: `joint_pos` and `joint_vel` (29 joints, rad and rad/s, in the order of
  `world_spec`'s `action_schema.names`: left leg, right leg, waist, left arm, right arm),
  `base_pos` and `base_quat`.
* Actions: `step` with a 29-d `action` in [-1, 1] and `repeat`, or `step_chunk`: joint
  position target deltas of up to 0.1 rad per step, one per joint in action order. The
  joints follow their targets with a short lag. One control step is 0.02 s. Observing never
  advances time.

You have 200 control steps. You are not told whether you succeeded. When you call
`finish`, success is judged on the final posture; partial credit goes to the stages you
reached: ankles level, then hips level.
