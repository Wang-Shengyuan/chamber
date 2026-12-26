"""Single-probe VRAM calibration of `WarmWorldPool.auto_size(calibrate_vram=True)`.

A fake "GPU" (a dict of used GB per host index) stands in for `nvidia-smi`: each fake world
allocates its real working set on its leased GPU at its first `reset`, and the injected
`vram_reader` reads that dict. Everything is local and deterministic.
"""

import asyncio
from typing import Any

import pytest

from chamber.gpu.pool import GpuDevice, GpuLease, GpuPool, GpuPoolError
from chamber.rollout.warm_pool import MIN_PROBE_VRAM_GB, WarmWorldPool, WorkerSpec
from tests.unit.test_rollout_pool import FakeWorld

# 1x 32 GB GPU at the default 85% target: a 27.2 GB budget; per-worker headroom 0.5 GB.
BUDGET_GB = 0.85 * 32.0


class FakeGpu:
    """Used VRAM per host GPU, with an optional broken reader."""

    def __init__(self, used: dict[int, float] | None = None) -> None:
        self.used = dict(used or {0: 3.0})  # Another process already holds 3 GB.
        self.reads: list[int] = []

    def reader(self, index: int) -> float | None:
        self.reads.append(index)
        return self.used[index]


class VramWorld(FakeWorld):
    """A world that allocates `alloc_gb` on its GPU at its first reset (CUDA/EGL warm-up)."""

    def __init__(self, worker_id: str, gpu: FakeGpu, lease: GpuLease, alloc_gb: float) -> None:
        super().__init__(worker_id)
        self.gpu, self.lease, self.alloc_gb = gpu, lease, alloc_gb
        self.allocated = False

    async def reset(self, seed: int, options: Any = None) -> dict[str, Any]:
        if not self.allocated and self.lease.gpu_indices:
            self.gpu.used[self.lease.gpu_indices[0]] += self.alloc_gb
            self.allocated = True
        return await super().reset(seed, options)

    async def close(self) -> None:
        if self.allocated:
            self.gpu.used[self.lease.gpu_indices[0]] -= self.alloc_gb
        await super().close()


def factory(gpu: FakeGpu, alloc_gb: float) -> Any:
    def make(spec: WorkerSpec, lease: GpuLease, wid: str) -> VramWorld:
        return VramWorld(wid, gpu, lease, alloc_gb)

    return make


def gpus(n: int = 1, total: float = 32.0) -> GpuPool:
    return GpuPool([GpuDevice(i, None, total) for i in range(n)])


def calibrated(
    static_gb: float, alloc_gb: float, pool: GpuPool, gpu: FakeGpu, **kw: Any
) -> WarmWorldPool:
    return WarmWorldPool.auto_size(
        WorkerSpec("w", vram_gb=static_gb),
        factory(gpu, alloc_gb),
        pool,
        calibrate_vram=True,
        vram_reader=gpu.reader,
        **kw,
    )


def assert_leases_consistent(worlds: WarmWorldPool, pool: GpuPool) -> None:
    """Every live worker's lease is the pool's record of it, at the calibrated size."""
    held = {lease.lease_id: lease for lease in pool.active_leases()}
    assert len(held) == worlds.live_workers
    for slot in worlds._live.values():
        assert held[slot.lease.lease_id] == slot.lease
        assert slot.lease.vram_gb == pytest.approx(worlds.vram_per_worker_gb)


def test_probe_respects_allowed_initial_states() -> None:
    async def main():
        gpu = FakeGpu()
        spec = WorkerSpec("restricted", vram_gb=4, options={"allowed_init_range": [7, 10]})
        pool = WarmWorldPool.auto_size(
            spec,
            factory(gpu, 1),
            gpus(),
            calibrate_vram=True,
            vram_reader=gpu.reader,
            max_workers=1,
        )
        async with pool, pool.checkout() as slot:
            assert slot.worker.resets == [7]

    asyncio.run(main())


def test_a_light_scene_scales_up_and_the_probe_is_worker_one() -> None:
    async def main() -> None:
        pool, gpu = gpus(), FakeGpu()
        worlds = calibrated(4.0, 1.0, pool, gpu)
        assert worlds.size == 6  # static: 27.2 // (4.0 + 0.5)
        async with worlds:
            cal = worlds.summary()["vram_calibration"]
            assert cal == {
                "enabled": True,
                "static_vram_gb": 4.0,
                "measured_vram_gb": 1.0,
                "planned_workers_before": 6,
                "planned_workers_after": 18,  # 27.2 // (1.0 + 0.5)
                "probe_gpu": 0,
                "before_gb": 3.0,
                "after_gb": 4.0,
                "min_probe_vram_gb": MIN_PROBE_VRAM_GB,
            }
            assert worlds.size == worlds.live_workers == 18
            assert worlds.counters.boots == worlds.size  # the probe was never booted twice
            assert worlds.decision.total_workers == 18 and worlds.spec.vram_gb == 1.0
            assert_leases_consistent(worlds, pool)
            assert pool.free_gb(0) == pytest.approx(32.0 - 18 * 1.5)
            assert gpu.reads == [0, 0]  # one reading before, one after the probe's reset
            # The probe (worker #1) serves episodes like any other warm worker.
            probe = worlds._live["w-w1"]
            assert probe.worker.resets == [0] and probe.episodes == 0
        assert pool.active_leases() == [] and pool.free_gb(0) == pytest.approx(32.0)

    asyncio.run(main())


def test_a_heavy_scene_scales_down_within_the_vram_budget() -> None:
    async def main() -> None:
        pool, gpu = gpus(), FakeGpu()
        worlds = calibrated(2.0, 8.0, pool, gpu)
        assert worlds.size == 10  # static: 27.2 // 2.5 would OOM at 8 GB each
        async with worlds:
            cal = worlds.summary()["vram_calibration"]
            assert (cal["measured_vram_gb"], cal["planned_workers_before"]) == (8.0, 10)
            assert cal["planned_workers_after"] == worlds.size == 3  # 27.2 // 8.5
            assert worlds.counters.boots == 3 and worlds.counters.restarts == 0
            assert_leases_consistent(worlds, pool)
            reserved = sum(lease.total_vram_gb for lease in pool.active_leases())
            assert reserved == pytest.approx(3 * 8.5) and reserved <= BUDGET_GB
            assert worlds.counters.peak_reserved_vram_gb <= BUDGET_GB
        assert pool.active_leases() == [] and pool.free_gb(0) == pytest.approx(32.0)

    asyncio.run(main())


def test_the_replan_respects_max_workers_the_policy_share_and_the_floor() -> None:
    async def main() -> None:
        pool, gpu = gpus(), FakeGpu()
        worlds = calibrated(4.0, 1.0, pool, gpu, max_workers=5)
        async with worlds:
            assert worlds.size == worlds.counters.boots == 5
        pool, gpu = gpus(), FakeGpu()
        worlds = calibrated(4.0, 1.0, pool, gpu, policy_reserved_gb=10.0)
        async with worlds:
            assert worlds.size == 11  # (27.2 - 10) // 1.5
            [policy] = pool.job_leases()
            assert policy.vram_gb == 10.0
        assert pool.active_leases() == [] and pool.job_leases() == []
        # An OSMesa / CPU-rendered world allocates nothing: the floor bounds the count.
        pool, gpu = gpus(), FakeGpu()
        worlds = calibrated(4.0, 0.0, pool, gpu, max_workers=4)
        async with worlds:
            cal = worlds.summary()["vram_calibration"]
            assert cal["measured_vram_gb"] == MIN_PROBE_VRAM_GB and worlds.size == 4
            assert worlds.spec.vram_gb == MIN_PROBE_VRAM_GB

    asyncio.run(main())


def test_the_probe_reuses_its_gpu_across_a_multi_gpu_replan() -> None:
    async def main() -> None:
        pool, gpu = gpus(2), FakeGpu({0: 0.0, 1: 0.0})
        worlds = calibrated(6.0, 2.0, pool, gpu)
        assert worlds.size == 8  # 2 x (27.2 // 6.5)
        async with worlds:
            assert worlds.size == worlds.counters.boots == 20  # 2 x (27.2 // 2.5)
            assert_leases_consistent(worlds, pool)
            assert all(pool.free_gb(i) >= 32.0 - BUDGET_GB - 1e-6 for i in (0, 1))
        assert pool.active_leases() == []

    asyncio.run(main())


def test_a_cpu_only_host_keeps_the_static_plan() -> None:
    async def main() -> None:
        gpu = FakeGpu()
        worlds = calibrated(4.0, 1.0, GpuPool([]), gpu, max_workers=2)
        async with worlds:
            cal = worlds.summary()["vram_calibration"]
            assert cal["enabled"] and "CPU-only" in cal["fallback_reason"]
            assert cal["planned_workers_before"] == cal["planned_workers_after"] == 2
            assert cal["measured_vram_gb"] is None
            assert worlds.size == worlds.counters.boots == 2
        assert gpu.reads == []

    asyncio.run(main())


@pytest.mark.parametrize("fail", ["none_before", "raises", "none_after"])
def test_a_failing_reader_keeps_the_static_plan_and_the_probe(fail: str) -> None:
    class BrokenGpu(FakeGpu):
        def reader(self, index: int) -> float | None:
            self.reads.append(index)
            if fail == "raises":
                raise RuntimeError("nvidia-smi: driver/library version mismatch")
            if fail == "none_before" or len(self.reads) > 1:
                return None
            return self.used[index]

    async def main() -> None:
        pool, gpu = gpus(), BrokenGpu()
        worlds = calibrated(4.0, 1.0, pool, gpu)
        async with worlds:
            cal = worlds.summary()["vram_calibration"]
            assert "vram_reader gave no reading" in cal["fallback_reason"]
            assert cal["planned_workers_after"] == cal["planned_workers_before"] == 6
            assert worlds.size == worlds.counters.boots == 6  # the probe is still worker #1
            assert worlds.spec.vram_gb == 4.0
            assert_leases_consistent(worlds, pool)
        assert pool.active_leases() == []

    asyncio.run(main())


def test_a_probe_whose_reset_fails_is_replaced_by_the_static_plan() -> None:
    class BadReset(VramWorld):
        async def reset(self, seed: int, options: Any = None) -> dict[str, Any]:
            raise RuntimeError("EGL: no display")

    async def main() -> None:
        pool, gpu = gpus(), FakeGpu()
        make = factory(gpu, 1.0)
        first: list[bool] = []

        def flaky(spec: WorkerSpec, lease: GpuLease, wid: str) -> VramWorld:
            if not first:
                first.append(True)
                return BadReset(wid, gpu, lease, 1.0)
            return make(spec, lease, wid)

        worlds = WarmWorldPool.auto_size(WorkerSpec("w", vram_gb=4.0), flaky, pool,
                                         calibrate_vram=True, vram_reader=gpu.reader)  # fmt: skip
        async with worlds:
            cal = worlds.summary()["vram_calibration"]
            assert "reset(0) failed" in cal["fallback_reason"]
            assert worlds.size == worlds.live_workers == 6
            assert worlds.counters.teardowns == 1 and worlds.counters.boots == 7
        assert pool.active_leases() == []

    asyncio.run(main())


def test_eval_pools_and_uncalibrated_pools_report_accordingly() -> None:
    gpu = FakeGpu()
    cold = calibrated(4.0, 1.0, gpus(), gpu, mode="eval")
    assert "cold lifecycle" in cold.summary()["vram_calibration"]["fallback_reason"]
    plain = WarmWorldPool.auto_size(WorkerSpec("w", vram_gb=4.0), factory(gpu, 1.0), gpus())
    assert "vram_calibration" not in plain.summary()


def test_gpu_pool_resize_keeps_the_books_and_refuses_foreign_leases() -> None:
    async def main() -> None:
        pool = gpus()
        lease = await pool.acquire("t", "agent", 1, 4.0)
        grown = await pool.resize(lease, 30.0)
        assert grown.lease_id == lease.lease_id and grown.gpu_indices == lease.gpu_indices
        assert pool.get(lease.lease_id) == grown and pool.free_gb(0) == pytest.approx(2.0)
        shrunk = await pool.resize(lease, 1.0)
        assert pool.free_gb(0) == pytest.approx(31.0) and shrunk.vram_gb == 1.0
        assert await pool.release(lease) and pool.free_gb(0) == pytest.approx(32.0)
        with pytest.raises(GpuPoolError):
            await pool.resize(lease, 1.0)
        exclusive = await pool.acquire("x", "agent", 1, 0.0)
        with pytest.raises(GpuPoolError):
            await pool.resize(exclusive, 1.0)
        await pool.release(exclusive)

    asyncio.run(main())
