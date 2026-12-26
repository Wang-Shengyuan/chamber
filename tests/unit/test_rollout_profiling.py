import asyncio
import sys
from collections import Counter

import pytest

from chamber.rollout.episode import EpisodeConfig, run_episode
from chamber.rollout.harnesses.direct_vlm import DirectVLM
from chamber.rollout.protocol import RolloutRequest
from chamber.rollout.remote import RemoteClient
from chamber.rollout.single_pool import BootGate
from chamber.rollout.v1 import ProfiledTimings, RolloutOutput, Timings
from chamber.rollout.warm_pool import MultiTaskWorldPool, WarmWorldPool, WorkerSpec
from chamber.rollout.wire import SubprocessWorldWorker, step_timings
from tests.unit.test_rollout_pool import FakeWorld, gpu_pool

CHILD = """
import time
from chamber.rollout.adapters.worker import AdapterHandler
from chamber.rollout.wire import serve_worker
import numpy as np

class World:
    def reset(self, seed, options):
        self.x = 0
        return {"proprio":[self.x]}
    def action_space_info(self):
        return {"dim":1}
    def step(self, action):
        self.x += 1
        return {"proprio":[self.x]}, 1, False, False, {}
    def render(self):
        return {"cam":np.zeros((8,8,3),np.uint8)}
    def grade(self):
        return {"success": self.x == 4}
    def close(self):
        pass

serve_worker(AdapterHandler(World(), max_steps=8), capabilities={}, boot_started=time.monotonic())
"""


def test_profile_is_scoped_and_exclusive(monkeypatch):
    async def post(*args):
        return 200, {"choices": [{"message": {"content": "{}"}}]}

    async def execute(self, worker, action):
        await worker.step([0])
        return await worker.step_chunk([[0]])

    monkeypatch.setattr(DirectVLM, "execute", execute)

    async def run():
        worker = SubprocessWorldWorker("worker", [sys.executable, "-c", CHILD])
        await worker.start()
        try:
            for enabled in (False, True, False):
                cfg = EpisodeConfig(
                    harness="direct-vlm",
                    max_turns=2,
                    profile_steps=enabled,
                    remote_rollout_urls=("http://local",),
                )
                options = RemoteClient(cfg)._episode_options()
                assert ("profile_steps" in options) is enabled
                ep = await run_episode(
                    worker,
                    RolloutRequest("task", 1),
                    base_url="http://local",
                    model="m",
                    post=post,
                    config=cfg,
                )
                assert ep.success and ep.sim_steps == 2 and ep.turns == 2
                assert step_timings.get() is None
                spans = ep.timings_ms
                if not enabled:
                    assert set(spans) == {"policy_http_ms"}
                    assert "worker_ms" not in Timings(**spans).model_dump()
                    continue
                assert all(v > 0 for v in spans.values())
                assert spans["format_turn_ms"] > 0
                assert spans["worker_roundtrip_ms"] <= spans["sim_step_ms"]
                assert spans["worker_roundtrip_ms"] == pytest.approx(
                    spans["worker_ms"] + spans["worker_ipc_ms"]
                )
                assert (
                    sum(spans[f"adapter_{k}_ms"] for k in ("step", "render", "observe"))
                    <= (spans["worker_ms"])
                )
                assert ProfiledTimings(**spans).model_dump(exclude_none=True) == spans
                response = RolloutOutput(
                    reward=1,
                    success=True,
                    turns=2,
                    sim_steps=2,
                    stop_reason="ok",
                    breakdown={},
                    timings_ms=spans,
                )
                decoded = RolloutOutput.model_validate(response.model_dump()).episode()
                assert decoded.timings_ms["worker_ms"] == spans["worker_ms"]
        finally:
            await worker.close()

    asyncio.run(run())


@pytest.mark.parametrize("multi", [False, True])
def test_gpu_gate_allows_other_cards_during_cold_boot(multi):
    async def run():
        devices = gpu_pool(4, 2)
        active, peak = Counter(), Counter()
        overlap = asyncio.Event()

        class Worker(FakeWorld):
            async def start(self):
                gpu = self.gpu
                active[gpu] += 1
                peak[gpu] = max(active[gpu], peak[gpu])
                if all(active[i] for i in (0, 1)):
                    overlap.set()
                await overlap.wait()
                await super().start()
                active[gpu] -= 1

        def factory(spec, lease, name):
            worker = Worker(name)
            (worker.gpu,) = lease.gpu_indices
            return worker

        specs = [WorkerSpec(k, task_dir=k, vram_gb=2) for k in ("a", "b")]
        if multi:
            pool = MultiTaskWorldPool(
                specs, factory, devices, sizes=2, max_parallel_boots_per_gpu=1
            )
        else:
            pool = WarmWorldPool(specs[0], factory, devices, size=4, max_parallel_boots_per_gpu=1)
        async with pool:
            if multi:
                await pool.warmup({"a": 2, "b": 2})
            assert peak == {0: 1, 1: 1}
            assert pool.live_workers == 4
        assert all(devices.free_gb(i) == 4 for i in (0, 1))

    asyncio.run(asyncio.wait_for(run(), 3))


def test_cancelled_boot_releases_partial_multigpu_gate():
    from types import SimpleNamespace

    with pytest.raises(ValueError):
        BootGate(0)

    async def run():
        gate = BootGate(1)

        async def boot():
            async with gate.hold(SimpleNamespace(gpu_indices=[1, 0])):
                pass

        async with gate.hold(SimpleNamespace(gpu_indices=[1])):
            task = asyncio.create_task(boot())
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        await boot()

    asyncio.run(asyncio.wait_for(run(), 2))
