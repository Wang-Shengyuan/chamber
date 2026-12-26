"""Common accounting and verification for agents driving a world bridge."""

import time

from chamber.rollout.episode import _now, apply_verdict


async def finish_session(episode, bridge, worker, cfg, started):
    episode.agent_done_at = _now()
    episode.sim_steps = bridge.stats.sim_steps
    episode.sim_step_sec = bridge.stats.sim_step_sec
    episode.rejected_actions = bridge.stats.rejected_actions
    episode.policy_sec = max(0.0, time.monotonic() - started - episode.sim_step_sec)
    episode.submitted = bridge.submitted is not None
    episode.reset_info = bridge.reset_info
    start = time.monotonic()
    await bridge.ensure_submitted_state()
    verdict = await worker.verify()
    episode.verify_sec = time.monotonic() - start
    episode.finished_at = _now()
    apply_verdict(episode, verdict, cfg)
    return episode
