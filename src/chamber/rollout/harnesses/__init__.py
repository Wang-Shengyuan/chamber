"""Lazy world episode plugins. Direct policies never provision an agent."""

from importlib import import_module
from typing import Literal, get_args

Harness = Literal["direct", "direct-vlm", "mini-swe-agent", "open-rua", "agent2act", "vlm-tools"]
DIRECT_HARNESSES = ("direct", "direct-vlm")
# Engine interpreters receive Chamber on PYTHONPATH, without distribution metadata.
# Only these bundled controllers may run next to the simulator.
CONTROLLERS = {"pear": "chamber.rollout.harnesses.pear_motion"}
HARNESSES = get_args(Harness)
RUNNERS = {
    "vlm-tools": "chamber.rollout.harnesses.vlm_tools:run_vlm_tools_episode",
    "mini-swe-agent": "chamber.rollout.harness:run_mini_swe_agent_episode",
    "open-rua": "chamber.rollout.harnesses.open_rua:run_open_rua_episode",
    "agent2act": "chamber.rollout.harnesses.agent2act:run_agent2act_episode",
}


def controller_options(cfg):
    if cfg.harness == "direct-vlm" and cfg.harness_runtime in CONTROLLERS:
        return {"_chamber_controller": cfg.harness_runtime}
    return {}


async def run_agent_episode(worker, request, *, cfg, harness_install=None, **kwargs):
    from dataclasses import replace

    from chamber.rollout.session_bridge import agent_options

    module, name = RUNNERS[cfg.harness].split(":")
    runner = getattr(import_module(module), name)
    request = replace(
        request, metadata=agent_options(request.metadata, stop_on_success=cfg.stop_on_success)
    )
    if cfg.harness == "mini-swe-agent":
        kwargs["harness_install"] = harness_install
    return await runner(worker, request, cfg=cfg, **kwargs)
