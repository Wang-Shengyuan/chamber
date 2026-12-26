import asyncio
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from chamber.gpu.pool import GpuDevice, GpuLease, GpuPool, GpuRequest
from chamber.rollout import remote
from chamber.rollout.admission import Budget, LiveAdmission
from chamber.rollout.episode import EpisodeConfig, EpisodeResult
from chamber.rollout.harness import HarnessStart
from chamber.rollout.protocol import RolloutError, RolloutRequest
from chamber.rollout.warm_pool import MultiTaskWorldPool, WorkerSpec, subprocess_worker_factory
from tests.unit.test_rollout_pool import FakeWorld
from tests.unit.test_rollout_remote import PAYLOAD, TASK


def make_pool(reader=None, size=2, calibrate=False):
    def factory(spec, lease, name):
        world = FakeWorld(name)
        world.reset_generation = 0
        world.reset_completed = False
        world.pid = int(name.rsplit("w", 1)[1])
        return world

    return MultiTaskWorldPool(
        [WorkerSpec("world", task_dir=str(TASK), vram_gb=2)],
        factory,
        GpuPool([GpuDevice(0, None, 16), GpuDevice(1, None, 12)]),
        sizes=size,
        max_resident_workers=size,
        max_parallel_resets=1,
        live=LiveAdmission(4, calibrate, reader) if reader else None,
    )


def test_reroute_and_resident_credit():
    free = {0: 16, 1: 10}
    usage = {}

    async def run():
        async with make_pool(lambda *_: (50, free.copy(), usage), 4) as pool:
            first = await pool.acquire(TASK)
            assert first.gpu_index == 0
            free[0] = 2
            second = await pool.acquire(TASK)
            assert second.gpu_index == 1
            assert (await pool.live.sample(pool.gpu_pool)) == (34.5, {0: -1, 1: 7})
            usage[1] = (3, {0: 1.5})
            assert (await pool.live.sample(pool.gpu_pool)) == (37.5, {0: 0.5, 1: 7})
            free[1] = 3
            await pool.release(first)
            await pool.release(second)
            assert await pool.warmup({TASK: 4}) == 0
            assert pool.summary()["capacity"]["dimension"] == "vram"

    asyncio.run(run())


@pytest.mark.parametrize("cancel", [False, True])
def test_unbound_boot_reserves_live_memory_and_releases_on_failure(monkeypatch, cancel):
    async def run():
        async with make_pool(lambda *_: (20, {0: 3.5, 1: 3}, {})) as pool:
            world = pool.pool_for(TASK)
            start = world.start_worker
            reserved, resume = asyncio.Event(), asyncio.Event()

            async def pause_first(name, lease):
                if not reserved.is_set():
                    assert lease.gpu_indices == (0,)
                    reserved.set()
                    await resume.wait()
                return await start(name, lease)

            monkeypatch.setattr(world, "start_worker", pause_first)
            first = asyncio.create_task(pool.acquire(TASK))
            await reserved.wait()
            assert await pool.live.sample(pool.gpu_pool) == (13, {0: 0.5, 1: 2})
            second = await pool.acquire(TASK)
            assert second.gpu_index == 1
            if cancel:
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await first
            else:
                monkeypatch.setattr(FakeWorld, "start", AsyncMock(side_effect=RuntimeError("boot")))
                resume.set()
                with pytest.raises(RuntimeError, match="boot"):
                    await first
            assert set(pool.live.workers) == {second.lease.lease_id}
            assert pool.gpu_pool.free_gb(0) == 16
            assert await pool.live.sample(pool.gpu_pool) == (13, {0: 2.5, 1: 0})
            await pool.release(second)

    asyncio.run(asyncio.wait_for(run(), 3))


def test_calibration_requires_reset_and_only_ratchets_up():
    b = Budget(2, 4)
    b.observe(2, 0.45, ready=False)
    assert b.vram == 2
    b.observe(2, 0, ready=True)
    assert b.vram == 2
    b.observe(2, 0.4, ready=True)
    assert b.vram == 0.7
    b.observe(5, 3, ready=False)
    b.observe(2, 0.45, ready=True)
    assert b.vram == pytest.approx(3.45) and b.ram_gb == pytest.approx(5.75)


def test_calibration_replans_after_real_reset():
    async def run():
        async with make_pool(lambda *_: (80, {0: 3, 1: 1}, {1: (2, {0: 0.5})}), 3, True) as pool:
            first = await pool.acquire(TASK)
            assert first.lease.vram_gb == 2
            first.worker.worker.reset_completed = True
            second = await pool.acquire(TASK)
            assert second.lease.vram_gb == 0.75
            assert first.lease.vram_gb == 0.75
            assert pool.gpu_pool.free_gb(0) == 14.5
            await pool.release(first)
            await pool.release(second)
        assert pool.live.monitor.done() and not pool.live.workers

    asyncio.run(run())


def test_calibrated_resident_releases_excess_before_placement():
    async def run():
        usage = {1: (2, {0: 0.5})}
        async with make_pool(lambda *_: (80, {0: 3, 1: 1}, usage), 3, True) as pool:
            # Leave just two GiB of logical capacity on the usable device.
            other = pool.gpu_pool.try_acquire("other", GpuRequest("agent", 1, 14))
            first = await pool.acquire(TASK)
            await pool.live.sample(pool.gpu_pool)
            assert pool.gpu_pool.free_gb(0) == 0
            first.worker.worker.reset_completed = True
            await pool.release(first)
            assert await pool.warmup({TASK: 2}) == 1
            assert pool.gpu_pool.free_gb(0) == 0.5
            usage[1] = (2, {0: 1.0})
            await pool.live.sample(pool.gpu_pool)
            assert pool.gpu_pool.free_gb(0) == pytest.approx(-0.5)
            assert pool.gpu_pool.get(other.lease_id) == other
            await pool.gpu_pool.release(other)
        assert pool.gpu_pool.free_gb(0) == 16

    asyncio.run(run())


@pytest.mark.parametrize("ram, dimension", [(1, "ram"), (None, "telemetry"), (100, "vram")])
def test_capacity_http(ram, dimension):
    async def run():
        pool = make_pool(lambda *_: (ram, {0: 1, 1: 1}, {}))
        app = remote.RolloutServer(pool, {("demo", "task", "1"): TASK}, token="test")
        headers = {"Authorization": "Bearer test"}
        async with await asyncio.start_server(app.handle, "127.0.0.1", 0) as server:
            url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/"
            warm = {"tasks": [dict(dataset="demo@1", task_id="task", count=2)]}
            status, body = await remote.post_json(url + "warmup", warm, headers, 2)
            assert status == 200 and body["capacity"]["dimension"] == dimension
            status, body = await remote.post_json(url + "rollout", PAYLOAD, headers, 2)
            assert status == 429 and body["capacity"]["dimension"] == dimension
            assert pool.live_workers == 0
        await app.close()

    asyncio.run(run())


def test_start_permits_released_before_inference(monkeypatch):
    async def run():
        sem = asyncio.Semaphore(2)
        active = peak = launched = 0
        inference = asyncio.Event()

        async def spawn():
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.01)

        monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)

        async def launch():
            nonlocal active, launched
            start = HarnessStart(sem)
            ep = EpisodeResult()
            await start.spawn(ep)
            await asyncio.sleep(0.01)
            active -= 1
            start.release(first_request=True)
            start.release()
            launched += 1
            if launched == 6:
                inference.set()
            await inference.wait()
            assert ep.timings_ms["harness_first_req_ms"] >= ep.timings_ms["harness_launch_ms"]
            return ep.timings_ms["harness_start_wait_ms"]

        waits = await asyncio.gather(*(launch() for _ in range(6)))
        assert peak == 2 and max(waits) >= 20 and sem._value == 2
        monkeypatch.setattr(
            asyncio, "create_subprocess_exec", AsyncMock(side_effect=asyncio.CancelledError)
        )
        with pytest.raises(asyncio.CancelledError):
            await HarnessStart(sem).spawn(EpisodeResult())
        assert sem._value == 2

    asyncio.run(asyncio.wait_for(run(), 2))


def test_release_on_first_request_before_http_response(monkeypatch):
    from types import SimpleNamespace

    from aiohttp import ClientSession, web
    from aiohttp.test_utils import TestServer

    from chamber.rollout.harnesses.open_rua import _gateway

    async def run():
        entered = asyncio.Event()
        unblock = asyncio.Event()
        sem = asyncio.Semaphore(1)
        start = HarnessStart(sem)
        ep = EpisodeResult()
        bridge = SimpleNamespace(render=lambda: {"images": []})
        monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock())
        await start.spawn(ep)
        assert sem.locked()

        async def forward(request):
            entered.set()
            await unblock.wait()
            choice = dict(message=dict(role="assistant", content="done"), finish_reason="stop")
            return web.json_response({"choices": [choice]})

        app = web.Application()
        app.router.add_post("/chat/completions", forward)
        async with (
            TestServer(app) as server,
            ClientSession() as client,
            _gateway(
                bridge, ep, EpisodeConfig(), str(server.make_url("/")), None, "m", None, start
            ) as route,
        ):
            body = {"messages": [{"role": "user", "content": "prompt"}]}
            task = asyncio.create_task(client.post(route[0] + "/chat/completions", json=body))
            await entered.wait()
            assert not sem.locked() and not task.done()
            assert ep.timings_ms["harness_first_req_ms"] >= ep.timings_ms["harness_launch_ms"]
            unblock.set()
            assert (await task).status == 200

    asyncio.run(asyncio.wait_for(run(), 3))


def test_queue_release_and_waiter_priority():
    async def run():
        async with make_pool(size=1) as pool:
            first = await pool.acquire(TASK)
            waiter = asyncio.create_task(pool.acquire(RolloutRequest(TASK, 7)))
            await asyncio.sleep(0)
            result = await pool.prefetch_batch([(TASK, 1), (TASK, 2)], {}, queue=True)
            assert result["queued"] == result["skipped"] == 1
            await pool.release(first)
            second = await waiter
            assert not second.worker.pending
            await second.worker.reset(7)
            await pool.release(second)
            third = await pool.acquire(RolloutRequest(TASK, 1))
            assert (await third.worker.reset(1))["goal"] == 1
            assert third.worker.resets == [7, 1]
            assert pool.summary()["prefetch_hits"] == 1
            await pool.release(third)

    asyncio.run(asyncio.wait_for(run(), 2))


def test_prefetch_idempotency_expiration_and_duplicates():
    async def run():
        pool = make_pool()
        app = remote.RolloutServer(pool, {("demo", "task", "1"): TASK}, token="test")
        headers = {"Authorization": "Bearer test"}
        busy = [await pool.acquire(TASK) for _ in range(2)]
        async with await asyncio.start_server(app.handle, "127.0.0.1", 0) as server:
            url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/prefetch"

            async def post(**kw):
                return await remote.post_json(url, dict(queue=True, **kw), headers, 2)

            tasks = [dict(dataset="demo@1", task_id="task", seed=2)] * 2
            assert (await post(tasks=tasks, ttl_s=0.01))[1]["queued"] == 2
            await asyncio.sleep(0.02)
            assert (await post(tasks=tasks))[1]["expired"] == 2
            result = await post(tasks=tasks, request_id="batch", replace=True)
            assert result[1]["queued"] == 2
            assert await post(tasks=tasks, request_id="batch", replace=True) == result
            assert (await post(tasks=tasks[:1], request_id="batch"))[0] == 400
            for slot in busy:
                await pool.release(slot)
            # Both bound jobs are still queued until the reset permit is acquired.
            assert pool.summary()["prefetch_queued"] == 2
            for _ in range(2):
                opts = remote._reset_options(EpisodeConfig())
                slot = await pool.acquire(RolloutRequest(TASK, 2, metadata=opts))
                await slot.worker.reset(2, opts)
                await pool.release(slot)
            assert pool.summary()["prefetch_hits"] == 2
        await app.close()

    asyncio.run(asyncio.wait_for(run(), 3))


def test_private_shm_fail_closed_and_threads(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    with pytest.raises(RolloutError, match="bwrap"):
        subprocess_worker_factory(private_shm=True)
    factory = subprocess_worker_factory(base_env={"MKL_NUM_THREADS": "32"})
    worker = factory(
        WorkerSpec("test", command=("python",), env={"OMP_NUM_THREADS": "3"}),
        GpuLease("id", "test", "agent", (), 0),
        "worker",
    )
    assert worker.env["OMP_NUM_THREADS"] == "3"
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert worker.env[key] == "1"


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or not shutil.which("bwrap"), reason="Linux bwrap"
)
def test_private_shm_live():
    factory = subprocess_worker_factory(private_shm=True)
    spec = WorkerSpec("test", sandbox="local", command=("/usr/bin/stat", "-c", "%d", "/dev/shm"))
    worker = factory(spec, GpuLease("id", "test", "agent", (), 0), "worker")
    assert int(subprocess.check_output(worker.command)) != os.stat(Path("/dev/shm")).st_dev
