"""`chamber.gpu` admission control, run anywhere: a mock multi-GPU pool, demand
parsing, `GpuSlotPlugin` hooks, and the broker -> environment device pinning
(environments are constructed and planned, never started)."""

import asyncio
import json
import shutil
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import tomli_w
from harbor.environments.docker.docker import DockerEnvironment
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.config import NetworkMode, NetworkPolicy, TaskConfig
from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
from harbor.models.trial.paths import TrialPaths
from typer.testing import CliRunner

from chamber.cli import main as cli
from chamber.environments.bwrap import BwrapEnvironment
from chamber.environments.docker import ChamberDockerEnvironment
from chamber.gpu import (
    GPU_IDS_ENV,
    GpuAdmissionTimeout,
    GpuDevice,
    GpuDiscoveryError,
    GpuLeaseBroker,
    GpuPool,
    GpuRequest,
    GpuRequestError,
    discover_devices,
    parse_gpu_ids,
    task_gpu_demand,
)
from chamber.plugins.gpu import SUMMARY_FILE, TRIAL_LEASE_FILE, GpuSlotPlugin

GB = 1024  # nvidia-smi reports MiB.


def _pool(n: int = 2, gb: float = 16.0, **kw: Any) -> GpuPool:
    return GpuPool([GpuDevice(i, f"GPU-uuid-{i}", gb) for i in range(n)], **kw)


class Tracker:
    """Records how many holders run at once and which GPUs overlapping holders use."""

    def __init__(self) -> None:
        self.active: dict[str, tuple[int, ...]] = {}
        self.peak = 0
        self.overlaps: list[dict[str, tuple[int, ...]]] = []

    def enter(self, name: str, gpus: tuple[int, ...]) -> None:
        self.active[name] = gpus
        self.peak = max(self.peak, len(self.active))
        self.overlaps.append(dict(self.active))

    def exit(self, name: str) -> None:
        del self.active[name]


# --------------------------------------------------------------------------- pool


def test_two_gpus_four_10gb_trials_run_two_at_a_time() -> None:
    pool = _pool(2, 16.0)
    tracker = Tracker()

    async def trial(name: str) -> None:
        lease = await pool.acquire(name, "agent", 1, 10.0)
        try:
            tracker.enter(name, lease.gpu_indices)
            await asyncio.sleep(0.05)
        finally:
            tracker.exit(name)
            await pool.release(lease)

    async def main() -> None:
        await asyncio.gather(*(trial(f"t{i}") for i in range(4)))

    asyncio.run(main())
    assert tracker.peak == 2
    for snapshot in tracker.overlaps:
        used = [g for gpus in snapshot.values() for g in gpus]
        assert len(used) == len(set(used))  # Concurrent trials never share a 16 GB card.
    summary = pool.summary()
    assert summary["leases_granted"] == 4 and summary["leases_released"] == 4
    assert summary["leaked_leases"] == 0 and not pool.active_leases()
    assert summary["peak_gpus_in_use"] == 2 and summary["peak_vram_gb"] == 20.0
    assert summary["waited"] == 2 and summary["wait_s_max"] >= 0.04
    assert all(pool.free_gb(i) == 16.0 for i in (0, 1))


def test_light_trials_pack_onto_one_gpu() -> None:
    pool = _pool(1, 16.0)
    tracker = Tracker()

    async def trial(name: str) -> None:
        lease = await pool.acquire(name, "agent", 1, 3.0)
        tracker.enter(name, lease.gpu_indices)
        await asyncio.sleep(0.02)
        tracker.exit(name)
        await pool.release(lease)

    async def main() -> None:
        await asyncio.gather(*(trial(f"t{i}") for i in range(5)))

    asyncio.run(main())
    assert tracker.peak == 5  # 5 x 3 GB fit one 16 GB card.
    assert pool.summary()["waited"] == 0

    async def placements(placement: str) -> list[tuple[int, ...]]:
        p = _pool(2, 16.0, placement=placement)
        leases = [await p.acquire(f"t{i}", "agent", 1, 4.0) for i in range(3)]
        return [lease.gpu_indices for lease in leases]

    assert asyncio.run(placements("pack")) == [(0,), (0,), (0,)]
    assert asyncio.run(placements("spread")) == [(0,), (1,), (0,)]


def test_exclusive_request_takes_the_whole_card() -> None:
    async def main() -> None:
        pool = _pool(1, 16.0)
        light = await pool.acquire("a", "agent", 1, 1.0)
        waiter = asyncio.create_task(pool.acquire("b", "agent", 1, 0.0))
        await asyncio.sleep(0.02)
        assert not waiter.done()  # A card with any holder is not exclusive-free.
        await pool.release(light)
        excl = await asyncio.wait_for(waiter, 1)
        assert excl.exclusive and excl.vram_gb == 16.0 and pool.free_gb(0) == 0.0
        blocked = asyncio.create_task(pool.acquire("c", "agent", 1, 0.5))
        await asyncio.sleep(0.02)
        assert not blocked.done()
        await pool.release(excl)
        await pool.release(await asyncio.wait_for(blocked, 1))
        assert not pool.active_leases()

    asyncio.run(main())


def test_cancel_exception_and_timeout_release_cleanly() -> None:
    async def main() -> None:
        pool = _pool(1, 16.0)
        holder = await pool.acquire("holder", "agent", 1, 12.0)
        # Cancelled while waiting: nothing granted, nothing leaked.
        waiter = asyncio.create_task(pool.acquire("w", "agent", 1, 8.0))
        await asyncio.sleep(0.02)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        assert [lease.trial_id for lease in pool.active_leases()] == ["holder"]
        with pytest.raises(GpuAdmissionTimeout):
            await pool.acquire("late", "agent", 1, 8.0, timeout_s=0.05)
        await pool.release(holder)
        assert await pool.release(holder) is False  # Idempotent.

        async def crashing_trial() -> None:
            lease = await pool.acquire("crash", "agent", 1, 8.0)
            try:
                raise RuntimeError("agent crashed")
            finally:
                await pool.release(lease)

        with pytest.raises(RuntimeError):
            await crashing_trial()
        assert not pool.active_leases() and pool.free_gb(0) == 16.0

    asyncio.run(main())


def test_impossible_requests_fail_fast() -> None:
    async def main() -> None:
        pool = _pool(2, 16.0)
        with pytest.raises(GpuRequestError):
            await pool.acquire("t", "agent", 3, 1.0)
        with pytest.raises(GpuRequestError):
            await pool.acquire("t", "agent", 1, 20.0)
        with pytest.raises(GpuRequestError):
            await pool.acquire("t", "agent", 0, 2.0)
        reqs = [GpuRequest("agent", 2, 10.0), GpuRequest("verifier", 1, 10.0)]
        with pytest.raises(GpuRequestError):  # Each fits alone, never together.
            await pool.acquire_many("t", reqs)
        empty = await pool.acquire("t", "agent", 0, 0.0)
        assert empty.empty and not pool.active_leases()

    asyncio.run(main())


def test_acquire_many_is_all_or_nothing() -> None:
    async def main() -> None:
        pool = _pool(2, 16.0)
        blocker = await pool.acquire("b", "agent", 1, 10.0)
        reqs = [GpuRequest("agent", 1, 10.0), GpuRequest("verifier", 1, 10.0)]
        pending = asyncio.create_task(pool.acquire_many("t", reqs))
        await asyncio.sleep(0.02)
        assert not pending.done() and len(pool.active_leases()) == 1  # No partial grant.
        await pool.release(blocker)
        agent, verifier = await asyncio.wait_for(pending, 1)
        assert {agent.gpu_indices, verifier.gpu_indices} == {(0,), (1,)}

    asyncio.run(main())


def test_release_from_another_thread_wakes_waiters() -> None:
    async def main() -> None:
        pool = _pool(1, 16.0)
        lease = await pool.acquire("a", "agent", 1, 12.0)
        waiter = asyncio.create_task(pool.acquire("b", "agent", 1, 12.0))
        await asyncio.sleep(0.02)
        await asyncio.to_thread(pool.release_nowait, lease)
        await pool.release(await asyncio.wait_for(waiter, 1))

    asyncio.run(main())


# --------------------------------------------------------------------------- discovery

SMI = (
    f"0, GPU-aaa, {32 * GB}, {6 * GB}\n"
    f"1, GPU-bbb, {32 * GB}, {18 * GB}\n"
    f"7, GPU-ccc, {32 * GB}, {1 * GB}\n"
)


def test_discovery_respects_ids_usage_headroom_and_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    devices = discover_devices([7, 0], headroom_gb=2.0, query=lambda: SMI)
    assert [(d.index, d.uuid) for d in devices] == [(7, "GPU-ccc"), (0, "GPU-aaa")]
    assert [d.capacity_gb for d in devices] == [29.0, 24.0]  # 32 - used - headroom.
    capped = discover_devices("0,7", headroom_gb=1.0, max_vram_per_gpu_gb=10, query=lambda: SMI)
    assert [d.capacity_gb for d in capped] == [10.0, 10.0]
    monkeypatch.setenv(GPU_IDS_ENV, "1")
    [only] = discover_devices(headroom_gb=0, query=lambda: SMI)
    assert only.index == 1 and only.capacity_gb == 14.0
    monkeypatch.delenv(GPU_IDS_ENV)
    assert len(GpuPool.discover(query=lambda: SMI).devices) == 3
    with pytest.raises(GpuDiscoveryError):
        discover_devices([3], query=lambda: SMI)
    with pytest.raises(GpuDiscoveryError):
        discover_devices(query=lambda: "garbage\n")
    assert parse_gpu_ids("5, 7") == [5, 7] and parse_gpu_ids("") is None
    with pytest.raises(ValueError):
        parse_gpu_ids("1,1")


# --------------------------------------------------------------------------- tasks


def gpu_task(root: Path, example_task: Path, **resources: Any) -> Path:
    """A copy of dummy-reach whose `[metadata.chamber].resources` asks for GPUs."""
    task = root / "gpu-task"
    shutil.copytree(example_task, task)
    data = tomllib.loads((task / "task.toml").read_text())
    data["metadata"]["chamber"]["resources"].update(resources)
    (task / "task.toml").write_text(tomli_w.dumps(data))
    return task


def test_demand_reads_agent_and_verifier_resources(example_task: Path, tmp_path: Path) -> None:
    assert not task_gpu_demand(example_task).any
    task = gpu_task(tmp_path, example_task, gpus=1, vram_gb=10.0, verifier_gpus=1,
                    verifier_vram_gb=2.5)  # fmt: skip
    demand = task_gpu_demand(task)
    assert demand.agent == GpuRequest("agent", 1, 10.0)
    assert demand.verifier == GpuRequest("verifier", 1, 2.5)
    assert demand.requests() == [demand.agent, demand.verifier]


# --------------------------------------------------------------------------- plugin + environments


class FakeJob:
    def __init__(self, job_dir: Path) -> None:
        self.job_dir = job_dir
        self.hooks: dict[str, list] = {}

    def _add(self, name: str, cb) -> "FakeJob":
        self.hooks.setdefault(name, []).append(cb)
        return self

    def on_environment_started(self, cb):
        return self._add("environment_start", cb)

    def on_trial_ended(self, cb):
        return self._add("end", cb)

    def on_trial_cancelled(self, cb):
        return self._add("cancel", cb)


def _event(task: Path, trials_dir: Path, trial: str) -> SimpleNamespace:
    (trials_dir / trial).mkdir(parents=True, exist_ok=True)
    config = SimpleNamespace(
        task=SimpleNamespace(get_local_path=lambda: task), trials_dir=trials_dir, trial_name=trial
    )
    return SimpleNamespace(trial_name=trial, config=config)


def _bwrap(task: Path, trials_dir: Path, trial: str, role: str = "agent", **kw: Any):
    config = TaskConfig.model_validate_toml((task / "task.toml").read_text())
    env_dir = task / ("environment" if role == "agent" else "tests")
    env = EnvironmentFactory.create_environment_from_config(
        config=TrialEnvironmentConfig(import_path="chamber.environments.bwrap:BwrapEnvironment",
                                      kwargs=kw),
        environment_dir=env_dir,
        environment_name=task.name,
        session_id=f"{trial}__{role}",
        trial_paths=TrialPaths(trials_dir / trial),
        task_env_config=config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
    )  # fmt: skip
    assert isinstance(env, BwrapEnvironment)
    return env


@pytest.fixture
def broker() -> GpuLeaseBroker:
    import chamber.gpu.broker as broker_mod

    fresh = GpuLeaseBroker()
    original = broker_mod._BROKER
    broker_mod._BROKER = fresh
    yield fresh
    broker_mod._BROKER = original


def test_plugin_admits_two_of_four_and_environments_pin_leased_gpu(
    example_task: Path, tmp_path: Path, broker: GpuLeaseBroker
) -> None:
    task = gpu_task(tmp_path, example_task, gpus=1, vram_gb=10.0)
    trials_dir = tmp_path / "trials"
    job = FakeJob(tmp_path / "job")
    job.job_dir.mkdir()
    plugin = GpuSlotPlugin(pool=_pool(2, 16.0))
    tracker = Tracker()
    layouts: dict[str, Any] = {}

    async def trial(name: str) -> None:
        event = _event(task, trials_dir, name)
        await job.hooks["environment_start"][0](event)  # Admission happens here.
        env = _bwrap(task, trials_dir, name)
        try:
            await env._acquire_gpus()
            assert env.gpu_slot is not None and not env.gpu_slot.owned
            layout = env.plan(tmp_path / "sbx" / name)
            layouts[name] = layout
            tracker.enter(name, tuple(layout.gpu_ids))
            await asyncio.sleep(0.05)
        finally:
            tracker.exit(name)
            await env.stop(delete=True)  # Not started: releases nothing it does not own.
            await job.hooks["end"][0](event)

    async def main() -> None:
        await plugin.on_job_start(job)
        await asyncio.gather(*(trial(f"trial-{i}") for i in range(4)))
        await plugin.on_job_end(None)

    asyncio.run(main())
    assert tracker.peak == 2
    for snapshot in tracker.overlaps:
        used = [g for gpus in snapshot.values() for g in gpus]
        assert len(used) == len(set(used))
    for name, layout in layouts.items():
        env = layout.sandbox_env()
        assert len(layout.gpu_ids) == 1 and env["CUDA_VISIBLE_DEVICES"] == "0"
        assert env["CHAMBER_HOST_GPU"] == str(layout.gpu_ids[0])
        assert env["CHAMBER_HOST_GPU_UUIDS"] == f"GPU-uuid-{layout.gpu_ids[0]}"
        stamp = json.loads((trials_dir / name / TRIAL_LEASE_FILE).read_text())
        assert stamp[0]["gpu_indices"] == layout.gpu_ids
    summary = json.loads((job.job_dir / SUMMARY_FILE).read_text())
    assert summary["leases_granted"] == 4 and summary["leaked_leases"] == 0
    assert summary["peak_concurrent_trials"] == 2 and summary["peak_gpus_in_use"] == 2
    assert summary["waited"] == 2
    assert broker.published() == {} and broker.pool_or_none is None


def test_plugin_reserves_verifier_with_agent(
    example_task: Path, tmp_path: Path, broker: GpuLeaseBroker
) -> None:
    task = gpu_task(tmp_path, example_task, gpus=1, vram_gb=10.0, verifier_gpus=1,
                    verifier_vram_gb=10.0)  # fmt: skip
    trials_dir = tmp_path / "trials"
    job = FakeJob(tmp_path)
    plugin = GpuSlotPlugin(pool=_pool(2, 16.0))
    seen: list[tuple[int, ...]] = []

    async def trial(name: str) -> None:
        event = _event(task, trials_dir, name)
        await plugin.on_environment_start(event)
        try:
            agent = _bwrap(task, trials_dir, name)
            await agent._acquire_gpus()
            await asyncio.sleep(0.02)
            verifier = _bwrap(task, trials_dir, name, role="verifier")
            await asyncio.wait_for(verifier._acquire_gpus(), 1)  # Reserved: no deadlock.
            assert verifier.gpu_slot is not None and not verifier.gpu_slot.owned
            seen.append(tuple(agent.pinned_gpu_ids + verifier.pinned_gpu_ids))
        finally:
            await plugin.on_trial_end(event)

    async def main() -> None:
        await plugin.on_job_start(job)
        await asyncio.wait_for(asyncio.gather(*(trial(f"t{i}") for i in range(3))), 5)
        await plugin.on_job_end(None)

    asyncio.run(main())
    assert len(seen) == 3 and all(set(s) == {0, 1} for s in seen)
    assert plugin.summary["leaked_leases"] == 0 and plugin.summary["leases_granted"] == 6


def test_unreserved_verifier_acquires_in_start_and_releases_in_stop(
    example_task: Path, tmp_path: Path, broker: GpuLeaseBroker
) -> None:
    task = gpu_task(tmp_path, example_task, verifier_gpus=1, verifier_vram_gb=6.0)
    trials_dir = tmp_path / "trials"
    pool = _pool(1, 16.0)
    broker.set_pool(pool)

    async def main() -> None:
        verifier = _bwrap(task, trials_dir, "t0", role="verifier")
        assert verifier.gpu_request() == GpuRequest("verifier", 1, 6.0)

        async def fake_start(force_build: bool) -> None:
            verifier.layout = verifier.plan(tmp_path / "sbx")

        verifier._start = fake_start
        await verifier.start(force_build=False)
        assert verifier.gpu_slot.owned and verifier.pinned_gpu_ids == [0]
        assert verifier.layout.sandbox_env()["CHAMBER_HOST_GPU"] == "0"
        assert pool.free_gb(0) == 10.0
        verifier.layout = None  # Skip the real teardown; stop() still releases.
        await verifier.stop(delete=True)
        assert not pool.active_leases()

        failing = _bwrap(task, trials_dir, "t1", role="verifier")

        async def boom(force_build: bool) -> None:
            raise RuntimeError("bwrap failed")

        failing._start = boom
        with pytest.raises(RuntimeError):
            await failing.start(force_build=False)
        assert not pool.active_leases()  # Released when start() fails.

        explicit = _bwrap(task, trials_dir, "t2", role="verifier", pinned_gpu_ids=[0])
        await explicit._acquire_gpus()
        assert explicit.gpu_slot is None and explicit.pinned_gpu_ids == [0]

    asyncio.run(main())


def test_no_active_pool_keeps_explicit_pinning(
    example_task: Path, tmp_path: Path, broker: GpuLeaseBroker
) -> None:
    task = gpu_task(tmp_path, example_task, gpus=1, vram_gb=4.0)
    env = _bwrap(task, tmp_path / "trials", "t0")
    asyncio.run(env._acquire_gpus())
    assert env.gpu_slot is None
    with pytest.raises(RuntimeError, match="pinned_gpu_ids"):
        env.plan(tmp_path / "sbx")


def test_plugin_end_releases_on_cancel_and_sweeps_leaks(
    example_task: Path, tmp_path: Path, broker: GpuLeaseBroker
) -> None:
    task = gpu_task(tmp_path, example_task, gpus=1, vram_gb=10.0)
    trials_dir = tmp_path / "trials"
    pool = _pool(1, 16.0)
    plugin = GpuSlotPlugin(pool=pool, admission_timeout_s=5)
    job = FakeJob(tmp_path)

    async def main() -> None:
        await plugin.on_job_start(job)
        first = _event(task, trials_dir, "first")
        await plugin.on_environment_start(first)
        second = asyncio.create_task(plugin.on_environment_start(_event(task, trials_dir, "s")))
        await asyncio.sleep(0.02)
        second.cancel()  # Harbor cancels a trial still waiting for admission.
        with pytest.raises(asyncio.CancelledError):
            await second
        await job.hooks["cancel"][0](first)  # CANCEL then END both release, idempotently.
        await job.hooks["end"][0](first)
        assert not pool.active_leases()
        leaked = await pool.acquire("orphan", "agent", 1, 1.0)  # Acquired outside the plugin.
        await plugin.on_job_end(None)
        assert plugin.summary["leaked_leases"] == 1
        assert plugin.summary["leaked"][0]["lease_id"] == leaked.lease_id
        assert not pool.active_leases()

    asyncio.run(main())


def test_plugin_ignores_cpu_only_tasks(example_task: Path, tmp_path: Path, broker) -> None:
    pool = _pool(1, 16.0)
    plugin = GpuSlotPlugin(pool=pool)

    async def main() -> None:
        await plugin.on_job_start(FakeJob(tmp_path))
        event = _event(example_task, tmp_path / "trials", "t0")
        await plugin.on_environment_start(event)
        await plugin.on_trial_end(event)
        await plugin.on_job_end(None)

    asyncio.run(main())
    assert plugin.summary["leases_granted"] == 0 and plugin.summary["leaked_leases"] == 0


def test_plugin_is_a_harbor_entry_point_and_job_plugin() -> None:
    from harbor.cli.plugin_registry import resolve_plugin_import_path
    from harbor.models.job.plugin import JobPlugin

    assert resolve_plugin_import_path("gpu") == "chamber.plugins.gpu:GpuSlotPlugin"
    plugin = GpuSlotPlugin(gpu_ids="0,1", headroom_gb="2", reserve_verifier="false",
                           pool=_pool())  # fmt: skip
    assert isinstance(plugin, JobPlugin)
    assert plugin.gpu_ids == [0, 1] and plugin.headroom_gb == 2.0 and not plugin.reserve_verifier


@pytest.fixture
def _no_daemon_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        DockerEnvironment, "_egress_control_kernel_support", classmethod(lambda cls: True)
    )


def test_docker_environment_pins_brokered_lease(
    example_task: Path, tmp_path: Path, broker: GpuLeaseBroker, _no_daemon_probe,
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    task = gpu_task(tmp_path, example_task, gpus=1, vram_gb=10.0)
    trials_dir = tmp_path / "trials"
    pool = _pool(2, 16.0)
    broker.set_pool(pool)
    config = TaskConfig.model_validate_toml((task / "task.toml").read_text())
    paths = TrialPaths(trials_dir / "t0")
    paths.mkdir()
    env = EnvironmentFactory.create_environment_from_config(
        config=TrialEnvironmentConfig(
            import_path="chamber.environments.docker:ChamberDockerEnvironment"
        ),
        environment_dir=task / "environment",
        environment_name=task.name,
        session_id="t0__env",
        trial_paths=paths,
        task_env_config=config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
    )
    assert isinstance(env, ChamberDockerEnvironment)
    compose: dict[str, Any] = {}

    async def fake_start(self, force_build: bool) -> None:
        # Harbor merges the Chamber overlay through its public extra_docker_compose_paths.
        (path,) = self.extra_docker_compose_paths
        compose.update(json.loads(path.read_text()))

    async def fake_stop(self, delete: bool) -> None:
        return None

    monkeypatch.setattr(DockerEnvironment, "start", fake_start)
    monkeypatch.setattr(DockerEnvironment, "stop", fake_stop)

    async def main() -> None:
        blocker = await pool.acquire("other", "agent", 1, 10.0)  # Takes GPU 0.
        await env.start(force_build=False)
        assert env.gpu_slot.owned and env.pinned_gpu_ids == [1]
        assert env._persistent_env["CHAMBER_HOST_GPU"] == "1"
        assert env.stamp["gpu_lease"]["gpu_indices"] == [1]
        devices = compose["services"]["main"]["deploy"]["resources"]["reservations"]["devices"]
        assert devices == [{"driver": "nvidia", "device_ids": ["1"], "capabilities": ["gpu"]}]
        await env.stop(delete=True)
        await pool.release(blocker)
        assert not pool.active_leases()

    asyncio.run(main())


# --------------------------------------------------------------------------- CLI


def test_cli_attaches_gpu_plugin_only_when_needed(
    example_task: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(GPU_IDS_ENV, raising=False)
    gpu = gpu_task(tmp_path, example_task, gpus=1, vram_gb=4.0)
    kw = {"gpu_ids": None, "vram_headroom_gb": 1.0, "no_gpu_scheduler": False}
    assert cli.gpu_plugin_configs([example_task], **kw) == []
    [conf] = cli.gpu_plugin_configs([gpu], **kw)
    assert conf.import_path == cli.GPU_PLUGIN and conf.kwargs == {"headroom_gb": 1.0}
    [conf] = cli.gpu_plugin_configs([example_task], **(kw | {"gpu_ids": "3,5"}))
    assert conf.kwargs["gpu_ids"] == [3, 5]
    assert cli.gpu_plugin_configs([gpu], **(kw | {"no_gpu_scheduler": True})) == []
    monkeypatch.setenv(GPU_IDS_ENV, "2")
    [conf] = cli.gpu_plugin_configs([example_task], **kw)
    assert conf.kwargs["gpu_ids"] == [2]

    seen: dict[str, Any] = {}

    async def fake_run_job(config, plugin_configs=()):
        seen["plugins"] = list(plugin_configs)
        return SimpleNamespace(job_dir=tmp_path / "jobs" / "j"), SimpleNamespace(trial_results=[])

    monkeypatch.setattr(cli, "_run_job", fake_run_job)
    result = CliRunner().invoke(cli.app, [
        "run", str(gpu), "--skip-lint", "--jobs-dir", str(tmp_path / "jobs"),
        "--gpu-ids", "0,1", "--vram-headroom-gb", "2.5",
    ])  # fmt: skip
    assert result.exit_code == 0, result.output
    [conf] = seen["plugins"]
    assert conf.kwargs == {"headroom_gb": 2.5, "gpu_ids": [0, 1]}
    assert "gpu_scheduler:" in result.output
    result = CliRunner().invoke(cli.app, ["run", str(gpu), "--skip-lint", "--no-gpu-scheduler"])
    assert result.exit_code == 0 and seen["plugins"] == []
    result = CliRunner().invoke(cli.app, ["run", str(gpu), "--skip-lint", "--gpu-ids", "x"])
    assert result.exit_code != 0
