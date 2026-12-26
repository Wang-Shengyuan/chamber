# Genesis: push a block onto a goal

A red foam block lies on a table in a Genesis physics scene. You control a blue disc pusher
seen from above. Task:

**Push the red block onto the green goal so its centre is within 0.02 m of the
goal's centre, then move the pusher away from the block.**

The world runs next to you at `http://127.0.0.1:$CHAMBER_WORLD_PORT`. Drive it with the MCP
server `chamber-mcp-stdio` (`world_spec`, `world_observe`, `world_act`, `world_finish`) or
the Python client `chamber.runtime.client.WorldClient`.

* Camera (128x128 RGB): `top`, looking straight down at the middle of the table.
* Layout (metres, table frame, the table top at z = 0.4): the block (6 cm cube) starts at
  `(-0.1, 0.0)`, the goal is centred at `(0.12, 0.0)`, the pusher (2 cm radius) at
  `(-0.25, 0.0)`.
* Proprioception: `pusher_pos` and `pusher_vel` (metres, m/s).
* Actions: `step` with a 2-d `action = [vx, vy]` in [-1, 1] (a fraction of the pusher's
  0.15 m/s top speed) and `repeat`, or `step_chunk`. One control step is 0.05 s. The pusher
  shoves the block ahead of it; observing never advances time.

You have 150 control steps. You are not told whether you succeeded. When you call
`finish`, success is judged on the final state; partial credit goes to the stages you
reached: touch the block, then get it onto the goal.
