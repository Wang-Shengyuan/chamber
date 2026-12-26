"""Job-scoped GPU leases (`GpuPool.acquire_job_lease`): the managed policy server's GPU.

Shared leases deduct VRAM at grant time (before the policy allocates anything),
exclusive leases take whole devices, and both show up in
`chamber-gpu-scheduler.json` with granted == released and 0 leaks.
"""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from chamber.agents.policy_host import ManagedPolicyHost, PolicyHostConfig
from chamber.format.stage import stage_task
from chamber.gpu import GpuDevice, GpuLeaseBroker, GpuPool, GpuRequestError
from chamber.plugins.gpu import SUMMARY_FILE, GpuSlotPlugin

REPO = Path(__file__).resolve().parents[2]
# chamber/0.4, staged per test: resources from maniskill3@3.0 (gpus = 1, vram_gb = 4.0).
PICK_CUBE = REPO / "benchmarks" / "maniskill3" / "pick-cube"
DEMO0 = REPO / "tests" / "fixtures" / "replay" / "demo_actions.json"


def _pool(n: int = 1, gb: float = 32.0, reserved: float = 0.0) -> GpuPool:
    return GpuPool([GpuDevice(i, f"GPU-uuid-{i}", gb, reserved) for i in range(n)])


def test_shared_job_lease_deducts_vram_before_any_allocation() -> None:
    async def main() -> None:
        pool = _pool(1, 32.0, reserved=2.0)  # 30 GB usable after the nvidia-smi baseline.
        lease = await pool.acquire_job_lease("job:policy", 1, 8.0)
        assert lease.scope == "job" and lease.role == "policy" and not lease.exclusive
        # Accounted the moment it is granted: nothing has touched CUDA yet.
        assert pool.free_gb(0) == pytest.approx(22.0)
        # A 4 GB trial co-locates on the same GPU right away.
        trial = await pool.acquire("t1", "agent", 1, 4.0, timeout_s=0.5)
        assert trial.gpu_indices == (0,) and trial.wait_s == 0.0
        assert pool.free_gb(0) == pytest.approx(18.0)
        # A trial that would only fit if the policy were not there fails fast, never waits.
        with pytest.raises(GpuRequestError, match="job-level lease"):
            await pool.acquire("t-big", "agent", 1, 25.0, timeout_s=0.5)
        # One that fits once t1 is done waits for t1, not for the job lease.
        waiter = asyncio.create_task(pool.acquire("t2", "agent", 1, 20.0, timeout_s=5))
        await asyncio.sleep(0.05)
        assert not waiter.done()
        await pool.release(trial)
        t2 = await waiter
        assert pool.free_gb(0) == pytest.approx(2.0)
        await pool.release(t2)
        assert await pool.release_job_lease(lease) is True
        assert await pool.release_job_lease(lease) is False  # Idempotent.
        assert pool.free_gb(0) == pytest.approx(30.0)
        summary = pool.summary()
        assert summary["leases_granted"] == summary["leases_released"] == 3
        assert summary["leaked_leases"] == 0
        [job] = summary["job_leases"]
        assert job["role"] == "policy" and job["scope"] == "job"
        assert job["vram_gb_per_gpu"] == 8.0 and job["released_at"] >= job["granted_at"]

    asyncio.run(main())


def test_exclusive_job_lease_leaves_trials_the_other_gpus() -> None:
    async def main() -> None:
        pool = _pool(3)
        lease = await pool.acquire_job_lease("job:policy", 1, exclusive=True)
        assert lease.exclusive and pool.free_gb(lease.gpu_indices[0]) == 0.0
        others = sorted(set(pool.devices) - set(lease.gpu_indices))
        trials = [await pool.acquire(f"t{i}", "agent", 1, 16.0) for i in range(4)]
        assert all(t.gpu_indices[0] in others for t in trials)
        # 3 GPUs can never hold a 3-GPU trial beside an exclusive policy GPU.
        with pytest.raises(GpuRequestError, match="job-level lease"):
            await pool.acquire("wide", "agent", 3, 1.0, timeout_s=0.5)
        for t in trials:
            await pool.release(t)
        await pool.release_job_lease(lease)
        assert pool.active_leases() == [] and pool.summary()["leaked_leases"] == 0

    asyncio.run(main())


def test_job_lease_validation() -> None:
    async def main() -> None:
        pool = _pool(1)
        with pytest.raises(GpuRequestError):
            await pool.acquire_job_lease("j", 0, 4.0)
        with pytest.raises(GpuRequestError, match="vram_gb > 0"):
            await pool.acquire_job_lease("j", 1, 0.0)
        with pytest.raises(GpuRequestError):
            await pool.acquire_job_lease("j", 1, 64.0)
        assert pool.summary()["leases_granted"] == 0

    asyncio.run(main())


class _FakeJob:
    def __init__(self, job_dir: Path) -> None:
        self.job_dir = job_dir
        self.hooks: dict[str, list] = {}

    def on_environment_started(self, cb):
        self.hooks.setdefault("start", []).append(cb)

    def on_trial_ended(self, cb):
        self.hooks.setdefault("end", []).append(cb)

    def on_trial_cancelled(self, cb):
        self.hooks.setdefault("cancel", []).append(cb)


def _event(task: Path, trials_dir: Path, trial: str) -> SimpleNamespace:
    (trials_dir / trial).mkdir(parents=True, exist_ok=True)
    config = SimpleNamespace(
        task=SimpleNamespace(get_local_path=lambda: task), trials_dir=trials_dir, trial_name=trial
    )
    return SimpleNamespace(trial_name=trial, config=config)


@pytest.fixture
def broker() -> Any:
    import chamber.gpu.broker as broker_mod

    fresh = GpuLeaseBroker()
    original = broker_mod._BROKER
    broker_mod._BROKER = fresh
    yield fresh
    broker_mod._BROKER = original


def test_policy_host_lease_shares_one_gpu_with_two_trials_and_reports_zero_leaks(
    tmp_path: Path, broker: GpuLeaseBroker
) -> None:
    """The `_run_job` order: plugin start -> policy host start -> trials -> host stop -> summary."""
    pool = _pool(1, 32.0, reserved=1.0)
    plugin = GpuSlotPlugin(pool=pool, broker=broker)
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    cfg = PolicyHostConfig(model=f"replay:{DEMO0}", gpus=1, vram_gb=4.0)
    host = ManagedPolicyHost(cfg, job_id="job")

    async def main() -> None:
        job = _FakeJob(job_dir)
        await plugin.on_job_start(job)
        await host.start(job_dir, broker.active_pool(), trial_vram_gb=4.0)
        assert host.placement == "shared" and pool.free_gb(0) == pytest.approx(27.0)
        task = stage_task(PICK_CUBE, tmp_path / "cache")
        events = [_event(task, job_dir, f"pick-cube__{i}") for i in range(2)]
        for ev in events:  # Both trials fit next to the policy on the single GPU.
            await job.hooks["start"][0](ev)
        assert pool.free_gb(0) == pytest.approx(19.0)
        holders = pool.snapshot()[0]["holders"]
        assert len(holders) == 3
        for ev in events:
            await job.hooks["end"][0](ev)
        await host.stop()
        await plugin.on_job_end(None)

    asyncio.run(main())
    summary = json.loads((job_dir / SUMMARY_FILE).read_text())
    assert summary["leases_granted"] == summary["leases_released"] == 3
    assert summary["leaked_leases"] == 0 and summary["leaked"] == []
    [job_lease] = summary["job_leases"]
    assert job_lease["trial_id"] == "job:policy" and job_lease["released_at"] is not None
    record = json.loads((job_dir / "chamber-policy-host.json").read_text())
    assert record["gpu_lease"]["lease_id"] == job_lease["lease_id"]
    assert record["gpu_lease_released"] is True and record["cuda_visible_devices"] == "GPU-uuid-0"


def test_unreleased_job_lease_is_swept_and_reported_as_leak(
    tmp_path: Path, broker: GpuLeaseBroker
) -> None:
    pool = _pool(1)
    plugin = GpuSlotPlugin(pool=pool, broker=broker)

    async def main() -> None:
        await plugin.on_job_start(_FakeJob(tmp_path))
        await pool.acquire_job_lease("job:policy", 1, 4.0)
        await plugin.on_job_end(None)

    asyncio.run(main())
    summary = json.loads((tmp_path / SUMMARY_FILE).read_text())
    assert summary["leaked_leases"] == 1 and summary["leaked"][0]["scope"] == "job"
