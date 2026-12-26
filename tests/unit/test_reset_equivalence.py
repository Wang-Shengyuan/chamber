"""Probe the real scalar pool and speculative reset path with a buffer-reusing world."""

import asyncio

import numpy as np
import pytest

from chamber.gpu.pool import GpuPool
from chamber.rollout.equivalence import probe_reset_equivalence
from chamber.rollout.protocol import StepResult, WorkerCapabilities
from chamber.rollout.warm_pool import WarmWorldPool, WorkerSpec


class World:
    capabilities = WorkerCapabilities()
    boot_sec = 0.0

    def __init__(self, worker_id, fault):
        self.worker_id = worker_id
        self.fault = fault
        self.history = []
        self.pixels = np.zeros((4, 4, 3), np.uint8)

    async def start(self):
        pass

    async def close(self):
        pass

    def observe(self):
        self.pixels.fill(self.x)
        return {
            "front": self.pixels,
            "proprio": [self.x],
            "depths": {"front": np.full((4, 4), self.x, np.float32)},
            "snapshot_id": len(self.history),
        }

    async def reset(self, seed, options=None):
        await asyncio.sleep(0)
        self.history.append((seed, []))
        self.x = seed
        obs = self.observe()
        if len(self.history) == 2 and self.fault == "warm":
            self.pixels.fill(99)  # Only the initial observation differs.
        if self.history[-2:-1] == [(7, [])] and self.fault == "prefetch_miss":
            obs["depths"]["front"][0, 0] += 1
        return obs

    async def step(self, action):
        turns = self.history[-1][1]
        turns.append(action[0])
        self.x += action.pop()
        obs = self.observe()
        if self.history[-2:-1] == [(7, [1, 2])] and self.fault == "out_of_order":
            obs["proprio"][0] += 1
        done = len(turns) == 2 or (len(self.history) == 2 and self.fault == "terminal")
        reward = float(len(self.history) == 2 and self.fault == "reward")
        return StepResult(obs, reward=reward, done=done)


@pytest.mark.parametrize(
    "fault,case,step,field",
    [
        (None, None, None, None),
        ("warm", "warm", 0, "front"),
        ("out_of_order", "out_of_order", 1, "proprio"),
        ("prefetch_miss", "prefetch_miss", 0, "depths"),
        ("terminal", "warm", 1, "outcome"),
        ("reward", "warm", 1, "outcome"),
    ],
)
def test_reset_equivalence(fault, case, step, field):
    async def run():
        spec = WorkerSpec("offline")
        workers = []

        def factory(spec, lease, worker_id):
            workers.append(World(worker_id, fault))
            return workers[-1]

        cold = WarmWorldPool(spec, factory, GpuPool([]), mode="eval")
        warm = WarmWorldPool(spec, factory, GpuPool([]))
        actions = [[1], [2], [3]]
        async with cold, warm:
            result = await probe_reset_equivalence(cold, warm, 3, 7, iter(actions))
            assert warm.prefetch_queue.summary()["prefetch_displaced"] == 1
        assert actions == [[1], [2], [3]]
        assert len(workers) == 2
        assert workers[1].history == [(3, [1, 2])]
        assert [s for s, _ in workers[0].history] == [3, 3, 7, 3, 7, 3]
        assert workers[0].history[-2:] == [(7, []), (3, [1, 2])]
        assert result["passed"] is (fault is None)
        expected = dict.fromkeys(("warm", "out_of_order", "prefetch_miss"))
        if case:
            expected[case] = {"step": step, "field": field}
        assert result["differences"] == expected

    asyncio.run(run())


def test_reset_probe_rejects_ambiguous_histories():
    cold = WarmWorldPool(WorkerSpec("cold"), World, GpuPool([]), mode="eval")
    warm = WarmWorldPool(WorkerSpec("warm"), World, GpuPool([]))
    with pytest.raises(ValueError, match="cold pool"):
        asyncio.run(probe_reset_equivalence(warm, warm, 1, 2, [0]))
    with pytest.raises(ValueError, match="distinct seeds"):
        asyncio.run(probe_reset_equivalence(cold, warm, 1, 1, [0]))
    with pytest.raises(ValueError, match="nonempty"):
        asyncio.run(probe_reset_equivalence(cold, warm, 1, 2, []))
