# Newton: route a cable through a clip

A red cable lies on the floor in a Newton (GPU Warp) physics scene. One end is fixed to a
black anchor on the left; the other end is a free plug. You control a blue disc pusher seen
from above. There is a grey clip in the middle and a green goal on the upper right. Task:

**Engage the cable's free end with the pusher, push it into the clip, then lay it on the
goal.**

The world runs next to you at `http://127.0.0.1:$CHAMBER_WORLD_PORT`. Drive it with the MCP
server `chamber-mcp-stdio` (`world_spec`, `world_observe`, `world_act`, `world_finish`) or
the Python client `chamber.runtime.client.WorldClient`.

* Camera (128x128 RGB): `top`, looking straight down at the floor.
* Layout (metres, floor frame): the plug (3 cm cube) starts at `(0.0, -0.12)`, the clip is
  centred at `(0.0, 0.12)` (5 cm square), the goal at `(0.12, 0.16)` (5 cm square),
  the pusher (2 cm radius) at `(0.0, -0.2)`.
* Proprioception: `pusher_pos` and `pusher_vel` (metres, m/s).
* Actions: `step` with a 2-d `action = [vx, vy]` in [-1, 1] (a fraction of the pusher's
  0.2 m/s top speed) and `repeat`, or `step_chunk`. One control step is 0.05 s. The
  pusher shoves the plug ahead of it; observing never advances time.

You have 150 control steps. You are not told whether you succeeded. When you call
`finish`, the stages are scored in order: engage the free end, seat it in the clip, then
lay it on the goal (judged on the final state, after it has been through the clip).
