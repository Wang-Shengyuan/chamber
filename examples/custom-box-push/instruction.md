# Push the box onto the goal

A simulated world is running next to you at `http://127.0.0.1:$CHAMBER_WORLD_PORT`.
Its `top` camera shows a 1 m x 1 m table from above (100 x 100 px, 1 px = 1 cm, +y up):
the red square is your pusher, the blue square is a box, and the green disc is the goal.

Push the blue box until its centre is on the green goal, then call `finish`.

You can drive the world with:

* the MCP server `chamber-mcp-stdio` (tools `world_spec`, `world_observe`,
  `world_act`, `world_hold`, `world_finish`), or
* the Python client: `from chamber.runtime.client import WorldClient`.

`step` moves the pusher by `[dx, dy]` (each in [-1, 1]) times 3 cm per control step;
`step_chunk` applies a list of such moves in one call. The pusher shoves the box when they
touch. Observing never advances time; every action does. You have a limited step budget,
and the episode is graded only after `finish`.
