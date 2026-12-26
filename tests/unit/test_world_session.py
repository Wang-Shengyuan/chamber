"""Scalar leases, shared admission, and speculative resets on local worker pools."""

import asyncio

import pytest

from chamber.gpu.pool import GpuPool
from chamber.rollout import (
    GrpoGroupRequest,
    MultiTaskWorldPool,
    PolicyError,
    RolloutRequest,
    StepResult,
    VerifyResult,
    WarmWorldPool,
    WorkerCapabilities,
    WorkerCrashedError,
    WorkerSpec,
    WorldSession,
)
from chamber.rollout.coalescing import EpisodePool


class World:
    capabilities = WorkerCapabilities()
    boot_sec = 0.0

    def __init__(self, spec, lease, worker_id):
        self.worker_id = worker_id
        self.busy = False
        self.closed = False
        self.resets = []
        self.grades = 0
        self.started = asyncio.Event()
        self.resume = asyncio.Event()

    async def start(self):
        pass

    async def close(self):
        self.closed = True

    async def reset(self, seed, options):
        assert not self.busy
        self.resets.append((seed, options))
        self.obs = {"seed": seed, **options}
        return self.obs

    async def step(self, action):
        assert not self.busy
        self.busy = True
        try:
            self.started.set()
            if action == "wait":
                await self.resume.wait()
            if action == "crash":
                raise WorkerCrashedError("failed")
            await asyncio.sleep(0)
            return StepResult({"action": action})
        finally:
            self.busy = False

    async def step_chunk(self, actions):
        return StepResult({"actions": actions}, steps=len(actions))

    async def verify(self):
        assert not self.busy
        self.grades += 1
        return VerifyResult(1, True)


@pytest.fixture(params=["single", "multi"])
def pool(request):
    spec = WorkerSpec("task")
    if request.param == "multi":
        return MultiTaskWorldPool(
            [spec, WorkerSpec("other")],
            World,
            GpuPool([]),
            sizes=1,
            max_resident_workers=1,
            eager=True,
        )
    return WarmWorldPool(spec, World, GpuPool([]))


@pytest.mark.parametrize("explicit", [False, True])
def test_sibling_hits_and_actions(pool, explicit):
    async def run():
        options = {"init_state_idx": 2}
        group = GrpoGroupRequest(
            "task",
            42,
            2,
            metadata={"schedule": 5} if explicit else options,
            reset_options=options if explicit else None,
        )
        async with pool:
            for index, request in enumerate(group.expand()):
                assert request.metadata["group_index"] == index
                assert await pool.prefetch("task", 42, options)
                (intent,) = pool.prefetch_queue.items
                prepared = await intent.owner.pending
                worker = intent.owner.worker
                async with pool.lease_session(request) as session:
                    assert isinstance(session, WorldSession)
                    assert session.initial_observation is prepared
                    assert worker.resets == [(42, options)] * (index + 1)
                    assert intent.owner.reset_wait_ms == 0
                    command = {"target": {"x": 3}}
                    results = await asyncio.gather(session.step(command), session.step([1]))
                    assert [r.observation["action"] for r in results] == [command, [1]]
                    assert (await session.step_chunk([command, command])).applied_steps == 2
                    first, second = await asyncio.gather(session.verify(), session.verify())
                    assert first is second and worker.grades == index + 1
                    with pytest.raises(RuntimeError, match="verified"):
                        await session.step([1])
                with pytest.raises(RuntimeError, match="closed"):
                    _ = session.initial_observation
                for operation in (session.step([1]), session.step_chunk([[1]]), session.verify()):
                    with pytest.raises(RuntimeError, match="closed"):
                        await operation
                if isinstance(pool, MultiTaskWorldPool):
                    assert not pool._owner
                    assert len(pool._idle) == 1
                else:
                    assert pool._idle.qsize() == 1
            assert pool.summary()["prefetched_resets"] == pool.summary()["prefetch_consumed"] == 2
            assert pool.summary()["boots"] == 1

    asyncio.run(run())


def test_caller_aborts_keep_world_and_crashes_retire_it(pool):
    async def run():
        request = RolloutRequest("task", 0, metadata={"unrelated": 1}, reset_options={})
        async with pool:
            for exc in (ValueError(), RuntimeError(), PolicyError()):
                with pytest.raises(type(exc)):
                    async with pool.lease_session(request) as env:
                        assert env.initial_observation == {"seed": 0}
                        raise exc

            async def callback(worker):
                raise ValueError("caller")

            with pytest.raises(ValueError, match="caller"):
                await EpisodePool(pool).run(request, callback)
            async with pool.lease_session(request) as env:
                assert pool.summary()["boots"] == 1
                with pytest.raises(WorkerCrashedError):
                    await env.step("crash")
                with pytest.raises(RuntimeError, match="closed"):
                    await env.verify()

            entered = asyncio.Event()

            async def block():
                async with pool.lease_session(request) as env:
                    entered.set()
                    await env.step("wait")

            task = asyncio.create_task(block())
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            async with pool.lease_session(request):
                assert pool.summary()["boots"] == 3
                assert pool.summary()["teardowns"] == 2
            if isinstance(pool, MultiTaskWorldPool):
                async with pool.lease_session(RolloutRequest("other", 2)):
                    assert pool.live_workers == 1
                assert not pool._owner

    asyncio.run(asyncio.wait_for(run(), 5))


def test_context_drains_in_flight_step_before_releasing(pool):
    async def run():
        request = RolloutRequest("task", 1)
        async with pool:
            assert await pool.prefetch("task", 1)
            worker = pool.prefetch_queue.items[0].owner.worker

            async def episode():
                async with pool.lease_session(request) as env:
                    step = asyncio.create_task(env.step("wait"))
                    await worker.started.wait()
                await step

            task = asyncio.create_task(episode())
            await worker.started.wait()
            await asyncio.sleep(0)
            assert not task.done()
            worker.resume.set()
            await task
            async with pool.lease_session(request):
                assert len(worker.resets) == 2

    asyncio.run(asyncio.wait_for(run(), 5))


def test_vector_session_rejected_before_checkout():
    async def run():
        spec = WorkerSpec("task", num_envs=2)
        pool = WarmWorldPool(spec, World, GpuPool([]))
        with pytest.raises(ValueError, match="scalar"):
            async with pool.lease_session(RolloutRequest("task", 0)):
                pytest.fail("unexpected scalar checkout")
        assert pool.counters.acquires == 0

    asyncio.run(run())
