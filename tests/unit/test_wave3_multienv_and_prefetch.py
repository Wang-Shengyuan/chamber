"""Native batching and independent sessions over a real frame pipe, plus reset races."""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from chamber.gpu.pool import GpuPool
from chamber.rollout.adapters.gymnasium import GymnasiumAdapter
from chamber.rollout.adapters.worker import AdapterHandler
from chamber.rollout.policies import RandomActionPolicy
from chamber.rollout.protocol import RolloutRequest, WorkerCapabilities, is_batched
from chamber.rollout.scheduler import AsyncRolloutPool
from chamber.rollout.warm_pool import (
    MultiTaskWorldPool,
    WarmWorldPool,
    WorkerSpec,
    subprocess_worker_factory,
)

ADAPTER = """
class Base:
    def __init__(self, num_envs):
        self.values = [0]*num_envs
    def action_space_info(self):
        return dict(dim=1,low=-1,high=1)
    def obs(self,i):
        return dict(state=dict(value=self.values[i]))

class Lanes(Base):
    def reset_lane(self,lane,seed,options):
        self.values[lane]=seed
        return self.obs(lane)
    def step_lane(self,lane,action):
        self.values[lane]+=1
        return self.obs(lane),1,False,False,{}
    def grade_lane(self,lane):
        return dict(success=False,reward=self.values[lane]/100)

class Batch(Base):
    def reset_batch(self,seeds,options):
        assert len(seeds)==len(self.values)
        self.values=list(seeds)
        return [self.obs(i) for i in range(len(seeds))]
    def step_batch(self,actions):
        # Even retired rows drift in shared physics.
        self.values=[v+1 for v in self.values]
        return [(self.obs(i),1,self.values[i]==5,False,{}) for i in range(len(actions))]
    def verify_batch(self):
        return [dict(success=False,reward=v/100) for v in self.values]
"""


def recipe(tmp_path: Path, kind="Lanes"):
    (tmp_path / "dataset.toml").write_text(
        '[dataset]\nname="tiny"\n[runtime]\nmax_envs=4\nvram_per_env_gb=0.25\n'
    )
    (tmp_path / "adapter.py").write_text(ADAPTER)
    task = tmp_path / kind
    task.mkdir()
    (task / "task.toml").write_text(f"""
schema_version="1.1"
[task]
name="tiny/{kind}"
description="count"
[metadata.chamber]
format="chamber/0.4"
kind="world"
resources={{gpus=1,vram_gb=1.0}}
[metadata.chamber.world]
adapter="../adapter.py:{kind}"
max_envs=2
max_steps=5
""")
    return WorkerSpec.from_task(task, num_envs=2)


def test_sync_vector_gym(monkeypatch):
    class Vector:
        single_action_space = SimpleNamespace(shape=(1,), low=-1, high=1)

        @property
        def unwrapped(self):
            return self

        def reset(self, seed, options):
            assert seed == [2, 7]
            return np.array([[2.0], [7.0]]), {}

        def step(self, actions):
            assert actions.shape == (2, 1)
            return (
                actions,
                np.array([0.0, 1.0]),
                [False, True],
                [False, False],
                {"success": [False, True]},
            )

        def render(self):
            return np.stack([np.full((8, 8, 3), i, dtype=np.uint8) for i in (11, 17)])

    def make_vec(env_id, num_envs, vectorization_mode, **kwargs):
        assert num_envs == 2 and vectorization_mode == "sync"
        return Vector()

    monkeypatch.setitem(sys.modules, "gymnasium", SimpleNamespace(make_vec=make_vec))
    handler = AdapterHandler(GymnasiumAdapter("test", num_envs=2), max_steps=2, num_envs=2)
    obs = handler.reset_batch([2, 7])
    assert [o["agentview"][0, 0, 0] for o in obs] == [11, 17]
    handler.step_batch([[0], [1]])
    handler.step_batch([[0], None])
    assert [g["success"] for g in handler.verify_batch()] == [False, True]


def test_capacity(tmp_path):
    spec = recipe(tmp_path)
    assert spec.max_envs == 2 and spec.vram_gb == 1.25
    assert spec.with_num_envs(1).vram_gb == 1.0
    with pytest.raises(ValueError, match="num_envs"):
        WorkerSpec.from_task(spec.task_dir, num_envs=3)


@pytest.mark.parametrize("multi", [True, False])
def test_one_process_two_sessions(tmp_path, multi):
    spec = recipe(tmp_path)

    async def run():
        pool = (
            MultiTaskWorldPool([spec], subprocess_worker_factory(), GpuPool([]), sizes=1)
            if multi
            else WarmWorldPool(spec, subprocess_worker_factory(), GpuPool([]))
        )
        async with pool:
            a, b = await asyncio.gather(pool.acquire(spec.task_dir), pool.acquire(spec.task_dir))
            assert a.worker.pid == b.worker.pid
            assert a.worker.worker_id != b.worker.worker_id
            await asyncio.gather(a.worker.reset(2), b.worker.reset(9))
            await a.worker.step_chunk([[0], [1]])
            assert (await b.worker.verify()).reward == 0.09
            assert (await a.worker.verify()).reward == 0.04
            await pool.release(a)
            assert await pool.prefetch(spec.task_dir, 40)
            a = await pool.acquire(RolloutRequest(spec.task_dir, 40))
            assert (await a.worker.reset(40))["state"]["value"] == 40
            assert pool.summary()["prefetched_resets"] == 1
            await pool.release(a, broken=True)
            await pool.release(b)
            c = await pool.acquire(spec.task_dir)
            assert c.worker.pid != a.worker.pid
            await pool.release(c)
        assert pool.summary()["teardowns"] == 2

    asyncio.run(asyncio.wait_for(run(), 10))


@pytest.mark.parametrize("kind", ["Batch", "Lanes"])
def test_scheduler_uses_all_rows_and_freezes_grade(tmp_path, kind):
    spec = recipe(tmp_path, kind)

    async def run():
        pool = WarmWorldPool(spec, subprocess_worker_factory(), GpuPool([]))
        async with AsyncRolloutPool(pool, RandomActionPolicy(), max_turns=3) as rollout:
            if kind == "Batch":
                assert await rollout.prefetch(spec.task_dir, [4, 8])
                assert is_batched(next(iter(pool._live.values())).worker)
            reqs = [RolloutRequest(spec.task_dir, s) for s in [4, 8, 13]]
            results = [r async for r in rollout.stream(reqs)]
            assert all(r.error is None for r in results), [r.error for r in results]
            assert {r.request.seed: r.episode_reward for r in results} == {
                4: 0.05 if kind == "Batch" else 0.07,
                8: 0.11,
                13: 0.16,
            }
            assert len({r.worker_id for r in results}) == (1 if kind == "Batch" else 2)
            assert pool.counters.boots == 1
            assert pool.counters.prefetched_resets == (kind == "Batch")

    asyncio.run(asyncio.wait_for(run(), 10))


class Slow:
    def __init__(self, spec, lease, name):
        self.worker_id = name
        self.boot_sec = 0
        self.capabilities = WorkerCapabilities(replayable=spec.name != "online")
        self.calls = []
        self.busy = False
        self.closed = False
        self.gate = asyncio.Event()

    async def start(self):
        pass

    async def reset(self, seed, options=None):
        assert not self.busy and not self.closed
        self.busy = True
        self.calls.append((seed, options))
        await self.gate.wait()
        self.busy = False
        return {"seed": seed}

    async def close(self):
        assert not self.busy
        self.closed = True


@pytest.mark.parametrize(
    "seed,opts,hit", [(1, {"x": 2}, True), (1, {}, False), (3, {"x": 2}, False)]
)
def test_prefetch_drain_and_match(seed, opts, hit):
    async def run():
        async with WarmWorldPool(WorkerSpec("offline"), Slow, GpuPool([])) as pool:
            options = {"x": 2}
            assert await pool.prefetch("offline", 1, options)
            options["x"] = 3
            async with pool.checkout() as slot:
                worker = slot.worker
                assert not await pool.prefetch("offline", 9)
                task = asyncio.create_task(worker.reset(seed, opts))
                await asyncio.sleep(0)
                assert worker.calls == [(1, {"x": 2})] and not task.done()
                worker.gate.set()
                assert (await task)["seed"] == seed
                assert len(worker.calls) == (1 if hit else 2)
                assert pool.counters.prefetched_resets == hit
                await worker.reset(seed, opts)
                assert len(worker.calls) == (2 if hit else 3)
            worker.gate.clear()
            assert await pool.prefetch("offline", 5)
            close = asyncio.create_task(pool.close())
            await asyncio.sleep(0)
            assert not worker.closed
            worker.gate.set()
            await close
            assert worker.closed

    asyncio.run(run())


def test_eviction_drains_prefetch():
    async def run():
        specs = [WorkerSpec(s, task_dir=s) for s in ("a", "b")]
        async with MultiTaskWorldPool(specs, Slow, GpuPool([]), max_resident_workers=1) as pool:
            slot = await pool.acquire("a")
            await pool.release(slot)
            assert await pool.prefetch("a", 2)
            other = asyncio.create_task(pool.acquire("b"))
            await asyncio.sleep(0)
            assert not other.done() and not slot.worker.closed
            slot.worker.gate.set()
            await pool.release(await other)
            assert slot.worker.closed and pool.summary()["evictions"] == 1

    asyncio.run(asyncio.wait_for(run(), 5))


def test_completed_prefetch_routed_by_seed_and_consumed_once():
    async def run():
        async with WarmWorldPool(WorkerSpec("offline"), Slow, GpuPool([]), size=2) as pool:
            for slot in pool._live.values():
                slot.worker.gate.set()
            for seed in (2, 3):
                assert await pool.prefetch("offline", seed)
            await asyncio.sleep(0)
            for seed in (3, 2):
                slot = await pool.acquire(RolloutRequest("offline", seed))
                assert (await slot.worker.reset(seed))["seed"] == seed
                assert len(slot.worker.calls) == 1
                await pool.release(slot)
            assert pool.counters.prefetched_resets == 2 and pool.counters.reset_saved_sec > 0

    asyncio.run(run())


def test_no_preparation_for_eval_and_online():
    async def run():
        for mode, name in [("eval", "offline"), ("rl", "online")]:
            async with WarmWorldPool(WorkerSpec(name), Slow, GpuPool([]), mode=mode) as pool:
                assert not await pool.prefetch(name, 2)
                assert pool.counters.boots == (mode == "rl")

    asyncio.run(run())
