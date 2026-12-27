"""Exercise lease hand-offs with explicit barriers at each cancellation point."""

import asyncio
import os
import sys
from unittest.mock import AsyncMock

import pytest

from chamber.gpu.pool import GpuDevice, GpuPool
from chamber.rollout.protocol import RolloutError
from chamber.rollout.single_pool import WarmWorldPool
from chamber.rollout.wire import SubprocessWorldWorker
from chamber.rollout.worker_spec import WorkerSpec
from tests.unit.test_rollout_pool import REPO, WORKER, FakeWorld


def _gpus():
    return GpuPool([GpuDevice(0, None, 16)])


def _assert_drained(pool):
    assert not pool.live_workers and not pool._replacing and not pool._waiting
    assert not pool._unreaped_boots
    assert not pool.gpu_pool.active_leases()
    stats = pool.gpu_pool.stats
    assert stats.leases_granted == stats.leases_released > 0
    assert pool.gpu_pool.free_gb(0) == 16


async def _waiters(pool):
    tasks = [asyncio.create_task(pool.acquire()) for _ in range(4)]
    await asyncio.sleep(0)
    assert pool._waiting == len(tasks)
    return tasks


async def _assert_woken(tasks, reason):
    results = await asyncio.gather(*tasks, return_exceptions=True)
    assert all(isinstance(error, RolloutError) and reason in str(error) for error in results)


@pytest.mark.parametrize("reading", [1, 2])
def test_cancel_probe_releases_unbound_or_live_lease(monkeypatch, reading):
    async def run():
        entered = asyncio.Event()
        calls = 0
        workers = []

        async def measure(reader, gpu):
            nonlocal calls
            calls += 1
            if calls == reading:
                entered.set()
                await asyncio.Future()
            return 1

        def factory(spec, lease, name):
            worker = FakeWorld(name)
            worker.close = AsyncMock(wraps=worker.close)
            workers.append(worker)
            return worker

        monkeypatch.setattr("chamber.rollout.single_pool._read_vram", measure)
        pool = WarmWorldPool.auto_size(
            WorkerSpec("probe", vram_gb=2), factory, _gpus(), calibrate_vram=True, max_workers=2
        )
        pool.gpu_pool.release = AsyncMock(wraps=pool.gpu_pool.release)
        startup = asyncio.create_task(pool.start())
        await entered.wait()
        assert len(pool.gpu_pool.active_leases()) == 1
        assert pool.live_workers == len(workers) == reading - 1
        waiters = await _waiters(pool)
        startup.cancel()
        with pytest.raises(asyncio.CancelledError):
            await startup
        await _assert_woken(waiters, "closed")
        _assert_drained(pool)
        await pool.close()
        pool.gpu_pool.release.assert_awaited_once()
        for worker in workers:
            worker.close.assert_awaited_once()
            assert worker.closed

    asyncio.run(asyncio.wait_for(run(), 3))


@pytest.mark.parametrize("stall", [True, False])
def test_cancel_boot_waits_for_confirmed_exit_before_releasing_lease(stall):
    async def run():
        entered = asyncio.Event()
        aborted = asyncio.Event()
        gpus = _gpus()
        gpus.release = AsyncMock(wraps=gpus.release)

        class World(FakeWorld):
            close_timeout_s = 0.01
            closes = 0

            async def start(self):
                entered.set()
                await asyncio.Future()

            def abort(self):
                assert len(gpus.active_leases()) == 1
                aborted.set()
                return True

            async def close(self):
                self.closes += 1
                if stall:
                    await aborted.wait()
                elif self.closes == 1:
                    raise OSError("process exit unconfirmed")
                assert len(gpus.active_leases()) == 1
                self.closed = True

        worker = World("boot-w1")
        pool = WarmWorldPool(WorkerSpec("boot", vram_gb=2), lambda *_: worker, gpus)
        startup = asyncio.create_task(pool.start())
        await entered.wait()
        startup.cancel()
        with pytest.raises(asyncio.CancelledError):
            await startup
        assert aborted.is_set() == stall
        assert worker.closed and worker.closes == (1 if stall else 2)
        _assert_drained(pool)
        gpus.release.assert_awaited_once()

    asyncio.run(asyncio.wait_for(run(), 3))


@pytest.mark.parametrize("calibrate", [False, True])
def test_cancel_parallel_boot_reaps_processes_without_publishing_partial_pool(calibrate):
    pytest.importorskip("numpy")

    async def run():
        ready = asyncio.Event()
        blocked = asyncio.Event()
        draining = asyncio.Event()
        resume = asyncio.Event()
        workers = []

        class Child(SubprocessWorldWorker):
            async def start(self):
                await super().start()
                if self.worker_id.endswith("w1"):
                    ready.set()
                else:
                    blocked.set()
                    await asyncio.Future()

            async def close(self):
                draining.set()
                await resume.wait()
                await super().close()

        def factory(spec, lease, name):
            worker = Child(
                name, [sys.executable, "-c", WORKER], env={"PYTHONPATH": str(REPO / "src")}
            )
            worker.close = AsyncMock(wraps=worker.close)
            workers.append(worker)
            return worker

        pool = WarmWorldPool.auto_size(
            WorkerSpec("parallel", vram_gb=2),
            factory,
            _gpus(),
            calibrate_vram=calibrate,
            vram_reader=lambda _: 1,
            max_workers=2,
            policy_reserved_gb=1,
        )
        startup = asyncio.create_task(pool.start())
        try:
            await ready.wait()
            await blocked.wait()
            assert pool.live_workers == 1 and len(pool.gpu_pool.active_leases()) == 3
            assert len(workers) == 2 and all(child.alive for child in workers)
            waiters = await _waiters(pool)
            startup.cancel()
            await draining.wait()
            startup.cancel()
            await asyncio.sleep(0)
            assert not startup.done()
            assert len(pool.gpu_pool.active_leases()) == 3
            resume.set()
            with pytest.raises(asyncio.CancelledError):
                await startup
            await _assert_woken(waiters, "closed")
            _assert_drained(pool)
            for child in workers:
                child.close.assert_awaited_once()
                assert not child.alive
                with pytest.raises(ProcessLookupError):
                    os.kill(child.pid, 0)
        finally:
            resume.set()
            startup.cancel()
            await asyncio.gather(startup, return_exceptions=True)
            await pool.close()

    asyncio.run(asyncio.wait_for(run(), 15))


@pytest.mark.parametrize("stage", ["teardown", "boot"])
def test_cancel_last_replacement_wakes_every_waiter_and_fails_future_acquires(stage):
    async def run():
        entered = asyncio.Event()
        resume = asyncio.Event()
        workers = []

        class World(FakeWorld):
            async def start(self):
                if self.worker_id.endswith("w2"):
                    entered.set()
                    await asyncio.Future()
                await super().start()

            async def close(self):
                if stage == "teardown":
                    entered.set()
                    await resume.wait()
                await super().close()

        def factory(spec, lease, name):
            worker = World(name)
            worker.close = AsyncMock(wraps=worker.close)
            workers.append(worker)
            return worker

        pool = WarmWorldPool(WorkerSpec("last", vram_gb=2), factory, _gpus(), reserve_policy_gb=1)
        slot = await pool.acquire()
        waiters = await _waiters(pool)
        replacement = asyncio.create_task(pool.release(slot, broken=True))
        await entered.wait()
        replacement.cancel()
        resume.set()
        with pytest.raises(asyncio.CancelledError):
            await replacement
        await _assert_woken(waiters, "no live worker")
        with pytest.raises(RolloutError, match="no live worker"):
            await pool.acquire()
        assert pool.size == 0 and pool.counters.boot_failures == 0
        _assert_drained(pool)
        await pool.close()
        assert len(workers) == (1 if stage == "teardown" else 2)
        for worker in workers:
            worker.close.assert_awaited_once()
            assert worker.closed

    asyncio.run(asyncio.wait_for(run(), 3))


def test_cancel_one_of_two_replacements_leaves_waiters_for_the_other_boot():
    async def run():
        started = {name: asyncio.Event() for name in ("two-w3", "two-w4")}
        resume = asyncio.Event()

        class World(FakeWorld):
            async def start(self):
                if self.worker_id in started:
                    started[self.worker_id].set()
                    await resume.wait()
                await super().start()

        pool = WarmWorldPool(
            WorkerSpec("two", vram_gb=2), lambda s, lease, name: World(name), _gpus(), size=2
        )
        async with pool:
            slots = [await pool.acquire(), await pool.acquire()]
            waiter = asyncio.create_task(pool.acquire())
            jobs = [asyncio.create_task(pool.release(s, broken=True)) for s in slots]
            await asyncio.gather(*(event.wait() for event in started.values()))
            jobs[0].cancel()
            with pytest.raises(asyncio.CancelledError):
                await jobs[0]
            assert not waiter.done() and pool.size == pool._replacing == 1
            resume.set()
            await jobs[1]
            replacement = await waiter
            assert pool.live_workers == 1 and replacement.worker.worker_id in started
            await pool.release(replacement)
        _assert_drained(pool)

    asyncio.run(asyncio.wait_for(run(), 3))
