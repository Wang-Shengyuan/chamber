# Reach the goal

A simulated world is running next to you at `http://127.0.0.1:$CHAMBER_WORLD_PORT`.
It shows a 5x5 grid from above: the red square is you, the green square is the goal.

Move the red square onto the green square, then call `finish`.

You can drive the world with:

* the MCP server `chamber-mcp-stdio` (tools `world_spec`, `world_observe`,
  `world_act`, `world_hold`, `world_finish`), or
* the Python client: `from chamber.runtime.client import WorldClient`.

`world_spec` lists the action tools (`move` with `direction` in
`up`/`down`/`left`/`right`). Observing never advances time; every action does.
You have a limited step budget, and the episode is graded only after `finish`.
