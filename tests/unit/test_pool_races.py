"""Force interleavings with barriers rather than timing lucky scheduler turns."""

import asyncio
import sys
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from chamber.gpu.pool import GpuDevice, GpuPool
from chamber.rollout.admission import CapacityError, LiveAdmission
from chamber.rollout.protocol import RolloutRequest
from chamber.rollout.warm_pool import MultiTaskWorldPool, WorkerSpec, subprocess_worker_factory
from chamber.rollout.wire import SubprocessWorldWorker, WorkerCrashedError
from tests.unit.test_rollout_pool import WORKER, FakeVectorWorld, FakeWorld


def pool_for(world=FakeWorld, *, size=2, reader=None):
    return MultiTaskWorldPool(
        [WorkerSpec(k, task_dir=k, vram_gb=2) for k in ("a", "b")],
        lambda spec, lease, name: world(name),
        GpuPool([GpuDevice(0, None, 12)]),
        sizes=size,
        max_resident_workers=size,
        max_parallel_resets=1,
        live=LiveAdmission(1, reader=reader) if reader else None,
    )


def test_single_worker_never_replays_a_foreground_reset_on_release():
    async def run():
        async with pool_for(size=1) as pool:
            # No idle worker at submission, first during cold start and then while busy.
            assert (await pool.prefetch_batch([("a", 7)], {}, queue=True))["queued"] == 1
            slot = await pool.acquire(RolloutRequest("a", 7))
            await slot.worker.reset(7)
            assert (await pool.prefetch_batch([("a", 8)], {}, queue=True))["queued"] == 1
            waiter = asyncio.create_task(pool.acquire(RolloutRequest("a", 8)))
            await asyncio.sleep(0)
            await pool.release(slot)
            assert await waiter is slot
            await slot.worker.reset(8)
            await pool.release(slot)
            await asyncio.sleep(0)
            assert slot.worker.resets == [7, 8]
            stats = pool.summary()
            assert stats["prefetch_consumed"] == 2
            assert stats["prefetch_scheduled"] == stats["prefetch_queued"] == 0

    asyncio.run(asyncio.wait_for(run(), 3))


def test_foreground_consumes_exactly_one_queued_replica():
    async def run():
        async with pool_for() as pool:
            held = [await pool.acquire("a") for _ in range(2)]
            req = RolloutRequest("a", 3, metadata={"mode": [1]})
            waiter = asyncio.create_task(pool.acquire(req))
            await asyncio.sleep(0)
            assert (await pool.prefetch_batch([("a", 3)] * 2, req.metadata, queue=True))[
                "queued"
            ] == 2
            await pool.release(held.pop())
            first = await waiter
            assert pool.summary()["prefetch_queued"] == 1
            await first.worker.reset(3, req.metadata)
            await pool.release(first)
            second = await pool.acquire(req)
            await second.worker.reset(3, req.metadata)
            await pool.release(second)
            await pool.release(held.pop())
            await asyncio.sleep(0)
            assert first.worker.resets == [3, 3]
            stats = pool.summary()
            assert stats["prefetch_consumed"] == 2 and stats["prefetch_hits"] == 1
            assert stats["prefetch_scheduled"] == 1 and not stats["prefetch_queued"]

    asyncio.run(asyncio.wait_for(run(), 3))


def test_vector_selection_matches_every_seed_and_options():
    async def run():
        async with pool_for(FakeVectorWorld) as pool:
            await pool.warmup({"a": 2})
            for end in (2, 3):
                assert await pool.prefetch("a", [1, end], {"x": 1})
            for end in (3, 2):
                req = RolloutRequest("a", 1, metadata={"x": 1}, reset_seeds=(1, end))
                slot = await pool.acquire(req)
                await slot.worker.reset_batch([1, end], req.metadata)
                await pool.release(slot)
            assert pool.summary()["prefetch_hits"] == 2

    asyncio.run(run())


@pytest.mark.parametrize("replace", [True, False])
def test_waiting_reset_is_revocable_and_rechecks_deadline(replace):
    async def run():
        async with pool_for(size=1) as pool:
            slot = await pool.acquire("a")
            await pool.release(slot)
            async with pool.reset_limiter.semaphore:
                await pool.prefetch_batch(
                    [("a", 2)], {}, ttl_s=1 if replace else 0.01, batch_id="one"
                )
                await asyncio.sleep(0)
                if replace:
                    result = await pool.prefetch_batch([("a", 3)], {}, batch_id="two")
                    assert result["scheduled"] == 1
                else:
                    await asyncio.sleep(0.02)
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert slot.worker.resets == ([3] if replace else [])
            assert pool.summary()["prefetch_superseded" if replace else "prefetch_expired"] == 1

    asyncio.run(run())


def test_cross_reset_sample_cannot_shrink_either_lease():
    entered, release = threading.Event(), threading.Event()

    def sample(devices, pids):
        if pids:
            entered.set()
            assert release.wait(5)
        return 100, {0: 12}, {pid: (1, {0: 0.5}) for pid in pids}

    async def run():
        live = LiveAdmission(1, reader=sample)
        spec = WorkerSpec("a", task_dir="a", command=(sys.executable, "-c", WORKER), vram_gb=2)
        async with MultiTaskWorldPool(
            [spec],
            subprocess_worker_factory(),
            GpuPool([GpuDevice(0, None, 12)]),
            sizes=2,
            max_resident_workers=4,
            live=live,
        ) as pool:
            first = await pool.acquire("a")
            release.set()
            second = await pool.acquire("a")
            release.clear()
            entered.clear()
            assert pool.pool_for("a").size == 2
            live.calibrate = True
            for seed in (1, 2):
                task = asyncio.create_task(live.sample(pool.gpu_pool))
                assert await asyncio.to_thread(entered.wait, 2)
                await first.worker.reset(seed)
                release.set()
                await task
                assert first.worker.reset_generation == seed
                assert first.lease.vram_gb == live.budget(pool.pool_for("a")).vram == 2
                entered.clear()
                release.clear()
            release.set()
            _, free = await live.sample(pool.gpu_pool)
            assert first.lease.vram_gb == 0.75 and second.lease.vram_gb == 2
            assert free[0] == 11 - 0.25 - 1.5
            await pool.release(first)
            await pool.release(second)

    asyncio.run(asyncio.wait_for(run(), 12))


def test_double_cancel_cannot_release_before_close():
    entered, release = asyncio.Event(), asyncio.Event()

    class Slow(FakeWorld):
        async def close(self):
            entered.set()
            await release.wait()
            await super().close()

    async def run():
        pool = pool_for(Slow, reader=lambda *_: (100, {0: 12}, {}))
        slot = await pool.acquire("a")
        job = asyncio.create_task(pool.release(slot, broken=True))
        await entered.wait()
        for _ in range(2):
            job.cancel()
            await asyncio.sleep(0)
        shutdown = asyncio.create_task(pool.close())
        await asyncio.sleep(0)
        assert not shutdown.done() and not slot.worker.closed
        assert slot.retired and not slot.group.closed
        assert pool.live_workers == 1 and slot.lease.lease_id in pool.live.workers
        assert pool.gpu_pool.free_gb(0) == 10
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await job
        await shutdown
        assert slot.group.closed and slot.worker.closed
        assert not pool.live.workers and not pool.live_workers
        assert pool.gpu_pool.free_gb(0) == 12

    asyncio.run(asyncio.wait_for(run(), 3))


def test_unconfirmed_process_exit_keeps_leases_until_shutdown_retry(monkeypatch):
    proc = SimpleNamespace(
        pid=123, returncode=None, stdin=None, stdout=None, wait=AsyncMock(side_effect=TimeoutError)
    )
    monkeypatch.setattr("os.killpg", Mock(side_effect=ProcessLookupError))

    class Unreaped(SubprocessWorldWorker):
        def __init__(self, name):
            super().__init__(name, [])

        async def start(self):
            self._proc = proc

        async def call(self, *args):
            raise BrokenPipeError

    async def run():
        pool = pool_for(Unreaped, reader=lambda *_: (100, {0: 12}, {}))
        slot = await pool.acquire("a")
        with pytest.raises(WorkerCrashedError, match="exit"):
            await pool.release(slot, broken=True)
        assert slot.worker.alive and slot.lease.lease_id in pool.live.workers
        assert pool.gpu_pool.free_gb(0) == 10
        proc.returncode = -9
        await pool.close()
        assert not pool.live.workers and pool.gpu_pool.free_gb(0) == 12

    asyncio.run(asyncio.wait_for(run(), 3))


@pytest.mark.parametrize("error", [OSError, TimeoutError])
def test_telemetry_failure_does_not_block_or_evict_warm_checkout(error):
    entered, release = threading.Event(), threading.Event()
    broken = False

    def reader(*_):
        if broken:
            entered.set()
            assert release.wait(3)
            raise error
        return 100, {0: 12}, {}

    async def run():
        nonlocal broken
        async with pool_for(size=1, reader=reader) as pool:
            first = await pool.acquire("a")
            await pool.release(first)
            broken = True
            cold = asyncio.create_task(pool.acquire("b"))
            assert await asyncio.to_thread(entered.wait, 1)
            try:
                # Exceed the fairness threshold while the oldest ticket is off-loop.
                for _ in range(3):
                    warm = await asyncio.wait_for(pool.acquire("a"), 0.5)
                    assert warm is first
                    await pool.release(warm)
            finally:
                release.set()
            with pytest.raises(CapacityError, match="telemetry"):
                await cold
            assert pool.live_workers == 1 and not first.worker.closed
            assert pool.summary()["evictions"] == 0

    asyncio.run(asyncio.wait_for(run(), 5))


def test_supersession_drains_running_reset_and_rejects_stale_retry():
    entered, release = asyncio.Event(), asyncio.Event()

    class Slow(FakeWorld):
        async def reset(self, seed, options=None):
            if seed == 1:
                entered.set()
                await release.wait()
            return await super().reset(seed, options)

    async def run():
        async with pool_for(Slow, size=1) as pool:
            await pool.warmup({"a": 1})
            await pool.prefetch_batch([("a", 1)], {}, batch_id="old")
            await entered.wait()
            assert pool.summary()["prefetch_running"] == 1
            result = await pool.prefetch_batch([("a", 2)], {}, queue=True, batch_id="new")
            assert result["queued"] == 1
            stale = await pool.prefetch_batch([("a", 1)], {}, queue=True, batch_id="old")
            assert stale["skipped"] == 1
            release.set()
            while not pool.summary()["prefetch_ready"]:
                await asyncio.sleep(0)
            slot = await pool.acquire(RolloutRequest("a", 2))
            await slot.worker.reset(2)
            await pool.release(slot)
            assert slot.worker.resets == [1, 2]
            assert pool.summary()["prefetch_superseded"] == 1

    asyncio.run(asyncio.wait_for(run(), 3))


@pytest.mark.parametrize("ram, free, dimension", [(100, 2, "vram"), (1, 12, "ram")])
def test_eviction_cannot_recover_external_memory_pressure(ram, free, dimension):
    async def run():
        reading = (100, {0: 12}, {})
        async with pool_for(size=1, reader=lambda *_: reading) as pool:
            first = await pool.acquire("a")
            await pool.release(first)
            # Even returning the entire idle lease cannot satisfy the next boot.
            reading = (ram, {0: free}, {})
            with pytest.raises(CapacityError, match=dimension):
                await pool.acquire("b")
            assert pool.summary()["evictions"] == 0
            assert await pool.acquire("a") is first
            await pool.release(first)

    asyncio.run(asyncio.wait_for(run(), 3))


def test_evict_only_on_device_where_idle_lease_can_enable_placement():
    async def run():
        free = {0: 12, 1: 11}
        async with MultiTaskWorldPool(
            [WorkerSpec("small", vram_gb=2), WorkerSpec("large", vram_gb=4)],
            lambda spec, lease, name: FakeWorld(name),
            GpuPool([GpuDevice(0, None, 12), GpuDevice(1, None, 11)]),
            sizes=2,
            max_resident_workers=2,
            live=LiveAdmission(1, reader=lambda *_: (100, free.copy(), {})),
        ) as pool:
            older, newer = await pool.acquire("small"), await pool.acquire("small")
            assert (older.gpu_index, newer.gpu_index) == (0, 1)
            await pool.release(older)
            await pool.release(newer)
            free.update({0: 2, 1: 5})
            large = await pool.acquire("large")
            assert large.gpu_index == 1
            assert newer.worker.closed and not older.worker.closed
            assert pool.summary()["evictions"] == 1
            await pool.release(large)

    asyncio.run(asyncio.wait_for(run(), 3))


def test_impossible_gpu_request_preserves_resident():
    async def run():
        live = LiveAdmission(1, reader=lambda *_: (100, {0: 12}, {}))
        async with MultiTaskWorldPool(
            [WorkerSpec("small", vram_gb=2), WorkerSpec("large", vram_gb=13)],
            lambda spec, lease, name: FakeWorld(name),
            GpuPool([GpuDevice(0, None, 12)]),
            sizes=1,
            max_resident_workers=1,
            live=live,
        ) as pool:
            first = await pool.acquire("small")
            await pool.release(first)
            with pytest.raises(CapacityError, match="vram"):
                await pool.acquire("large")
            assert not first.worker.closed and pool.summary()["evictions"] == 0

    asyncio.run(asyncio.wait_for(run(), 3))
