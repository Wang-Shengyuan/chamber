"""Bounded multi-task admission, execution affinity, dataset runtime and offline plans."""

import asyncio
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chamber.cli.main import app
from chamber.cli.run_config import RolloutJobConfig, RunConfigError, shard_tasks
from chamber.gpu.pool import GpuDevice, GpuPool
from chamber.rollout.protocol import RolloutError, RolloutRequest
from chamber.rollout.scheduler import AsyncRolloutPool
from chamber.rollout.warm_pool import MultiTaskWorldPool, WorkerSpec, subprocess_worker_factory
from tests.unit.test_native_adapter import make_slider_suite
from tests.unit.test_rollout_pool import FakePolicy, FakeWorld
from tests.unit.test_rollout_vram_packing import _fake, gpus


def test_ten_tasks_share_two_slots_and_keep_request_identity() -> None:
    async def run():
        devices = gpus(1, total=10)
        specs = [WorkerSpec(str(i), vram_gb=4 if i < 9 else 4.5) for i in range(10)]
        boot_order = []

        def factory(spec, lease, worker_id):
            boot_order.append(spec.name)
            assert len(devices.active_leases()) <= 2
            return FakeWorld(worker_id)

        worlds = MultiTaskWorldPool.auto_size(specs, factory, devices, target_vram_utilization=1)
        assert worlds.size == 2
        requests = [
            RolloutRequest(s.name, seed, group_id=s.name, metadata={"policy_version": seed})
            for seed in range(4)
            for s in specs
        ]
        async with AsyncRolloutPool(worlds, FakePolicy(), max_turns=1) as rollout:
            assert worlds.live_workers == 0
            results = await rollout.run(requests)
        assert boot_order[:2] == ["9", "9"]
        assert all(t.request is r and not t.error for t, r in zip(results, requests, strict=True))
        stats = worlds.summary()
        assert stats["evictions"] > 0 and stats["reuses"] > 0
        assert stats["boots"] == stats["teardowns"] == len(boot_order)
        assert stats["acquires"] == stats["boots"] + stats["reuses"] == 40
        assert not devices.active_leases()

    asyncio.run(asyncio.wait_for(run(), 5))


def test_lru_busy_wait_crash_and_eviction_are_distinct() -> None:
    async def run():
        devices = gpus(1, 12)
        worlds = MultiTaskWorldPool.auto_size(
            [WorkerSpec(k, vram_gb=4) for k in "abc"],
            _fake,
            devices,
            policy_reserved_gb=1,
            target_vram_utilization=1,
        )
        async with worlds:
            a, b = await asyncio.gather(worlds.acquire("a"), worlds.acquire("b"))
            await worlds.release(a)
            await worlds.release(b)
            assert await worlds.acquire("a") is a
            await worlds.release(a)
            c = await worlds.acquire("c")
            assert b.worker.closed and not a.worker.closed
            assert await worlds.acquire("a") is a
            waiting = asyncio.create_task(worlds.acquire("b"))
            await asyncio.sleep(0)
            assert not waiting.done()
            await worlds.release(c)
            b = await waiting
            await worlds.release(b, broken=True)
            fresh = await worlds.acquire("b")
            assert fresh is not b and b.worker.closed
            await worlds.release(fresh)
            await worlds.release(a)
        stats = worlds.summary()
        assert (stats["boots"], stats["reuses"], stats["restarts"], stats["evictions"]) == (
            5,
            2,
            1,
            2,
        )
        assert not devices.active_leases()

    asyncio.run(asyncio.wait_for(run(), 3))


def test_eight_gpus_scale_two_tasks_and_eval_never_reuses() -> None:
    async def run(mode):
        devices = gpus(8, 32)
        worlds = MultiTaskWorldPool.auto_size(
            [WorkerSpec(k, vram_gb=24) for k in "ab"], _fake, devices, mode=mode
        )
        assert worlds.size == 8
        async with worlds:
            for _ in range(2):
                slots = await asyncio.gather(*(worlds.acquire(k) for k in "ab" * 4))
                assert len({s.gpu_index for s in slots}) == 8
                assert all(p.live_workers == 4 for p in worlds.pools.values())
                await asyncio.gather(*(worlds.release(s) for s in slots))
        assert worlds.summary()["boots"] == (8 if mode == "rl" else 16)
        assert worlds.summary()["reuses"] == (8 if mode == "rl" else 0)
        assert not devices.active_leases()

    for mode in ("eval", "rl"):
        asyncio.run(asyncio.wait_for(run(mode), 3))


def test_cancelled_waiter_and_failed_boot_do_not_block_the_next_request() -> None:
    async def run():
        devices = gpus(1, 10)

        def factory(spec, lease, worker_id):
            if spec.name == "bad":
                raise RuntimeError("broken factory")
            return FakeWorld(worker_id)

        specs = [WorkerSpec(name, vram_gb=4) for name in ("first", "bad", "last")]
        worlds = MultiTaskWorldPool.auto_size(specs, factory, devices, max_resident_workers=1)
        async with worlds:
            first = await worlds.acquire("first")
            wait = asyncio.create_task(worlds.acquire("last"))
            await asyncio.sleep(0)
            wait.cancel()
            with pytest.raises(asyncio.CancelledError):
                await wait
            bad = asyncio.create_task(worlds.acquire("bad"))
            last = asyncio.create_task(worlds.acquire("last"))
            await worlds.release(first)
            with pytest.raises(RuntimeError, match="broken factory"):
                await bad
            slot = await last
            assert slot.worker.worker_id.startswith("last-")
            await worlds.release(slot)
        assert worlds.summary()["boot_failures"] == 1
        assert not devices.active_leases()

    asyncio.run(asyncio.wait_for(run(), 3))


def test_large_task_can_use_soft_headroom_but_not_policy_reservation() -> None:
    devices = gpus(1, 32)
    specs = [WorkerSpec("big", vram_gb=32), WorkerSpec("small", vram_gb=4)]
    worlds = MultiTaskWorldPool.auto_size(specs, _fake, devices)
    assert worlds.pool_for("big").vram_per_worker_gb == 32
    with pytest.raises(RolloutError, match="big.*nothing fits"):
        MultiTaskWorldPool.auto_size(specs, _fake, devices, policy_reserved_gb=1)


def test_mixed_vram_evicts_multiple_idle_workers_to_admit_large_task() -> None:
    async def run():
        devices = gpus(1, 32)
        specs = [WorkerSpec("big", vram_gb=32), WorkerSpec("small", vram_gb=4)]
        worlds = MultiTaskWorldPool.auto_size(specs, _fake, devices)
        async with worlds:
            slots = await asyncio.gather(*(worlds.acquire("small") for _ in range(worlds.size)))
            for slot in slots:
                await worlds.release(slot)
            big = await worlds.acquire("big")
            assert devices.free_gb(0) == 0
            assert worlds.summary()["evictions"] == len(slots) == 6
            await worlds.release(big)
        assert not devices.active_leases()

    asyncio.run(asyncio.wait_for(run(), 3))


def test_shards_are_stable_disjoint_and_complete() -> None:
    tasks = [Path(f"task-{i}") for i in range(53)]
    shards = [shard_tasks(tasks, f"{i}/4") for i in range(4)]
    assert shards == [shard_tasks(tasks[::-1], f"{i}/4") for i in range(4)]
    assert set().union(*shards) == set(tasks)
    assert sum(map(len, shards)) == len(tasks)
    for bad in ("1/1", "-1/2", "0/0", "one", "1/2/3"):
        with pytest.raises(RunConfigError, match="shard"):
            RolloutJobConfig(shard=bad).validate()


def test_runtime_precedence_graphics_and_local_warning(tmp_path, monkeypatch) -> None:
    suite = make_slider_suite(tmp_path)
    task = suite / "slide-a"
    path = suite / "dataset.toml"
    path.write_text(
        path.read_text()
        + """
[runtime]
graphics = "egl"
startup_timeout_s = 480
reset_timeout_s = 900
verify_timeout_s = 720
episode_timeout_s = 2400.5
required_env = ["ASSET_DIR"]
warm_reset = false
"""
    )
    monkeypatch.delenv("CHAMBER_RESET_TIMEOUT_S", raising=False)
    monkeypatch.delenv("CHAMBER_VERIFY_TIMEOUT_S", raising=False)
    spec = WorkerSpec.from_task(task)
    assert (
        spec.startup_timeout_s,
        spec.reset_timeout_s,
        spec.verify_timeout_s,
        spec.episode_timeout_s,
        spec.warm_reset,
    ) == (480, 900, 720, 2400.5, False)
    monkeypatch.setenv("CHAMBER_RESET_TIMEOUT_S", "650")
    monkeypatch.setenv("CHAMBER_VERIFY_TIMEOUT_S", "540")
    assert WorkerSpec.from_task(task).reset_timeout_s == 650
    assert WorkerSpec.from_task(task).verify_timeout_s == 540
    explicit = WorkerSpec.from_task(
        task, startup_timeout_s=20, reset_timeout_s=30, verify_timeout_s=45, episode_timeout_s=90
    )
    assert (
        explicit.startup_timeout_s,
        explicit.reset_timeout_s,
        explicit.verify_timeout_s,
        explicit.episode_timeout_s,
    ) == (20, 30, 45, 90)
    devices = GpuPool([GpuDevice(6, None, 32)])
    lease = asyncio.run(devices.acquire("worker", "agent", 1, 4))
    try:
        with pytest.warns(RuntimeWarning, match="ASSET_DIR"):
            worker = subprocess_worker_factory(base_env={})(spec, lease, "worker")
        assert worker.verify_timeout_s == 720
        assert worker.env["MUJOCO_EGL_DEVICE_ID"] == worker.env["EGL_DEVICE_ID"] == "6"
        env = {"EGL_DEVICE_ID": "2", "ASSET_DIR": "/data"}
        worker = subprocess_worker_factory(base_env=env)(spec, lease, "worker")
        assert worker.env["EGL_DEVICE_ID"] == "2"
    finally:
        devices.release_nowait(lease)
    for invalid in (
        "graphics=3",
        "reset_timeout_s=0",
        "verify_timeout_s=0",
        "episode_timeout_s=0",
        "episode_timeout_s=-1",
        "episode_timeout_s=nan",
        "episode_timeout_s=inf",
        "episode_timeout_s=true",
        "episode_timeout_s='120'",
        "warm_reset=1",
        "required_env='X'",
    ):
        path.write_text("[runtime]\n" + invalid)
        with pytest.raises(ValueError, match="runtime"):
            WorkerSpec.from_task(task)


def test_plan_370_tasks_on_one_gpu(tmp_path) -> None:
    suite = make_slider_suite(tmp_path)
    template = (
        (suite / "slide-a" / "task.toml")
        .read_text()
        .replace('kind = "world"', 'kind = "world"\nresources = { gpus = 1, vram_gb = 4.0 }')
    )
    for task in ["slide-a", "slide-b", *(f"task-{i}" for i in range(368))]:
        (suite / task).mkdir(exist_ok=True)
        (suite / task / "task.toml").write_text(template.replace("slide-a", task))
    result = CliRunner().invoke(
        app, ["run", str(suite), "--mode", "rl", "--gpu-vram-gb", "32", "--print-config"]
    )
    assert result.exit_code == 0, result.output
    plan = json.loads(result.output)["plan"]
    assert plan["total_tasks"] == 370 and plan["max_resident_workers"] == 6
    assert plan["will_evict"] and "evicted" in plan["warning"]


@pytest.mark.parametrize("mode", ["rl", "eval"])
def test_cli_plan_and_execution_match(tmp_path, monkeypatch, mode) -> None:
    from chamber.cli import rollout

    suites = [make_slider_suite(tmp_path, name) for name in ("first", "second")]
    config = tmp_path / "mix.json"
    config.write_text(
        json.dumps(
            {
                "paths": list(map(str, suites)),
                "shard": "1/2",
                "workers": 4,
                "world_python_map": {"first": "/py311", "second": "/py312"},
            }
        )
    )
    args = [
        "run",
        "-c",
        str(config),
        "--mode",
        mode,
        "--env",
        "local",
        "--gpu-ids",
        "6",
        "--gpu-vram-gb",
        "32",
        "--workers",
        "1",
        "--shard",
        "0/2",
    ]
    runner = CliRunner()
    result = runner.invoke(app, [*args, "--print-config"])
    assert result.exit_code == 0, result.output
    plan = json.loads(result.output)["plan"]
    assert plan["max_resident_workers"] == 1 and plan["sim_gpus"] == [6]
    assert [r["world_python"] for r in plan["tasks"]] == ["/py311", "/py312"]
    assert all(r["sandbox"] == "local" for r in plan["tasks"])
    captured = []

    def capture(cfg, tasks, *, world_mode="rl"):
        opts = cfg.rollout_opts(tmp_path, world_mode=world_mode)
        captured.extend(rollout._world_specs(tasks, opts))
        assert opts["workers"] == "1" and opts["sim_gpus"] == "6"
        return {}

    monkeypatch.setattr(rollout, "run_rollout_job", capture)
    result = runner.invoke(app, [*args, "--skip-lint"])
    assert result.exit_code == 0, result.output
    assert [list(s.command) for s in captured] == [r["command"] for r in plan["tasks"]]
