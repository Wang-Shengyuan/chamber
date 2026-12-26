"""Admission fairness, portable dataset defaults and episode protocol boundaries."""

import asyncio
import json
import tomllib
from pathlib import Path

import pytest
import tomli_w
from typer.testing import CliRunner

from chamber.cli.main import app
from chamber.format.stage import export_task, stage_task
from chamber.rollout.adapters.task import native_world_config
from chamber.rollout.adapters.worker import AdapterHandler
from chamber.rollout.atif import to_atif_dict
from chamber.rollout.protocol import RolloutRequest, StepResult
from chamber.rollout.scheduler import AsyncRolloutPool, breaks_world
from chamber.rollout.session_bridge import BridgeRequestError, WarmWorldBridge, WorldCrashed
from chamber.rollout.skyrl_adapter import run_skycap_episode, world_broken
from chamber.rollout.warm_pool import MultiTaskWorldPool, WarmWorldPool, WorkerSpec
from chamber.rollout.wire import SubprocessWorldWorker, WorkerCallError, WorkerCrashedError
from chamber.spec.dataset import read_task
from tests.unit.test_native_adapter import write_native_task
from tests.unit.test_rollout_pool import FakePolicy, FakeVectorWorld, FakeWorld
from tests.unit.test_rollout_vram_packing import _fake, gpus
from tests.unit.test_stage import _world_task


def test_busy_task_does_not_block_an_idle_worker() -> None:
    async def run():
        specs = [WorkerSpec(k, vram_gb=2) for k in "ab"]
        async with MultiTaskWorldPool(specs, _fake, gpus(1, 4), sizes=1) as pool:
            a = await pool.acquire("a")
            b = await pool.acquire("b")
            await pool.release(b)
            queued = asyncio.create_task(pool.acquire("a"))
            await asyncio.sleep(0)
            assert len(pool._waiters) == 1 and not queued.done()
            ready = asyncio.create_task(pool.acquire("b"))
            await asyncio.sleep(0)
            assert ready.done() and ready.result() is b and not queued.done()
            await pool.release(a)
            assert await queued is a
            await pool.release(a)
            await pool.release(b)

    asyncio.run(asyncio.wait_for(run(), 3))


def test_checkout_can_reuse_an_idle_worker_during_slow_eviction():
    async def run():
        closing, resume = asyncio.Event(), asyncio.Event()

        class SlowExit(FakeWorld):
            async def close(self):
                closing.set()
                await resume.wait()
                await super().close()

        def factory(spec, lease, worker_id):
            return SlowExit(worker_id) if spec.name == "a" else FakeWorld(worker_id)

        specs = [WorkerSpec(k, vram_gb=2) for k in "abc"]
        async with MultiTaskWorldPool(specs, factory, gpus(1, 4), sizes=1) as pool:
            a = await pool.acquire("a")
            b = await pool.acquire("b")
            await pool.release(a)
            await pool.release(b)
            replacing = asyncio.create_task(pool.acquire("c"))
            await closing.wait()
            ready = asyncio.create_task(pool.acquire("b"))
            try:
                await asyncio.sleep(0)
                assert ready.done() and ready.result() is b and not replacing.done()
            finally:
                resume.set()
            await pool.release(await replacing)
            await pool.release(b)

    asyncio.run(asyncio.wait_for(run(), 3))


def test_large_waiter_eventually_drains_capacity():
    async def run():
        specs = [WorkerSpec(k, vram_gb=v) for k, v in (("a", 2), ("b", 2), ("large", 4))]
        async with MultiTaskWorldPool(specs, _fake, gpus(1, 4), sizes=1) as pool:
            a = await pool.acquire("a")
            b = await pool.acquire("b")
            large = asyncio.create_task(pool.acquire("large"))
            await asyncio.sleep(0)
            for _ in range(pool.size):
                await pool.release(b)
                assert await pool.acquire("b") is b
            await pool.release(b)
            waiting = asyncio.create_task(pool.acquire("b"))
            await asyncio.sleep(0)
            assert not waiting.done()
            await pool.release(a)
            await pool.release(await large)
            await pool.release(await waiting)

    asyncio.run(asyncio.wait_for(run(), 3))


def test_dataset_defaults_are_single_level_and_portable(tmp_path: Path):
    (tmp_path / "dataset.toml").write_text("[defaults.chamber]\nunknown = true")
    root = tmp_path / "suite"
    task = root / "tasks" / "a"
    task.mkdir(parents=True)
    manifest = root / "dataset.toml"
    manifest.write_text(
        """[dataset]
name = "suite"
tasks = ["tasks/*"]
[defaults.chamber]
kind = "world"
format = "chamber/0.4"
[defaults.chamber.world]
adapter = "./adapter.py:make"
adapter_kwargs = {x=1, y=2}
observe = {cameras=["front", "side"]}
[defaults.chamber.resources]
gpus = 1
vram_gb = 3.0
[defaults.chamber.verify]
entry = "./verify/check.py"
reward_keys = ["success", "score"]
"""
    )
    (root / "adapter.py").write_text("# shared")
    (root / "verify").mkdir()
    (root / "verify/check.py").write_text("# shared verifier")
    source = task / "task.toml"
    body = """schema_version = "1.1"
[task]
name = "suite/a"
description = "Go!"
[metadata.chamber.world]
adapter_kwargs = {y=5}
observe = {cameras=["side"]}
[metadata.chamber.verify]
reward_keys = ["success"]
"""
    source.write_text(body)
    config = native_world_config(task)
    assert config["adapter_kwargs"] == {"x": 1, "y": 5}
    assert config["adapter"] == "../../adapter.py:make"
    assert config["cameras"] == ["side"] and config["instruction"] == "Go!"
    assert config["vram_gb"] == 3
    assert read_task(task)["metadata"]["chamber"]["verify"]["reward_keys"] == ["success"]
    staged = stage_task(task, tmp_path / "cache")
    for bundle in (staged, export_task(task, tmp_path / "export")):
        assert (bundle / "instruction.md").read_text() == "Go!\n"
        assert (bundle / "adapter.py").read_text() == "# shared"
        assert (bundle / "verify/check.py").is_file()
        assert native_world_config(bundle)["adapter"] == "adapter.py:make"
    assert not (task / "instruction.md").exists() and source.read_text() == body
    manifest.write_text(manifest.read_text().replace("3.0", "4.0"))
    assert stage_task(task, tmp_path / "cache") != staged
    source.write_text(body.replace("adapter_kwargs", 'adapter = "./local.py:make"\nadapter_kwargs'))
    assert native_world_config(task)["adapter"] == "./local.py:make"
    source.write_text(body + "unknown_field = 42\n")
    with pytest.raises(ValueError, match="unknown_field"):
        native_world_config(task)


def test_harbor_stage_uses_expanded_source(tmp_path: Path):
    task = _world_task(tmp_path / "suite")
    data = tomllib.loads((task / "task.toml").read_text())
    data["task"]["description"] = "Use description"
    table = data["metadata"]["chamber"]
    defaults = {k: table.pop(k) for k in ("format", "kind", "engine")}
    (task.parent / "dataset.toml").write_text(tomli_w.dumps({"defaults": {"chamber": defaults}}))
    (task / "task.toml").write_text(tomli_w.dumps(data))
    (task / "instruction.md").rename(task / "old.md")
    bundle = export_task(task, tmp_path / "export")
    assert (bundle / "instruction.md").read_text().strip() == "Use description"
    expanded = tomllib.loads((bundle / "task.toml").read_text())["metadata"]["chamber"]
    assert expanded["engine"] == defaults["engine"] and expanded["engine_lock"]
    assert (bundle / ".chamber/runtime_spec.json").is_file()


def test_registry_suite_paths_and_drift(tmp_path: Path):
    root = tmp_path / "hub"
    view = root / "group/suites/demo"
    view.mkdir(parents=True)
    (view / "dataset.toml").write_text('[dataset]\nname = "demo"\ntasks = ["tasks/z", "tasks/*"]')
    for name in ("z", "a"):
        write_native_task(root / "tasks", name, 'adapter = "world:make"')
    (view / "tasks").symlink_to(root / "tasks")
    target = tmp_path / "registry.json"
    runner = CliRunner()
    args = ["registry", "build", str(root), "--output", str(target)]
    assert runner.invoke(app, args).exit_code == 0
    entry = json.loads(target.read_text())[0]
    assert [t["path"] for t in entry["tasks"]] == ["tasks/a", "tasks/z"]
    assert runner.invoke(app, [*args, "--check"]).exit_code == 0
    target.write_text("[]")
    result = runner.invoke(app, [*args, "--check"])
    assert result.exit_code and "stale" in result.output and target.read_text() == "[]"


def test_wire_errors_replay_and_partial_progress(tmp_path: Path):
    task = write_native_task(tmp_path, "test", 'adapter = "adapter.py:World"')
    (task / "adapter.py").write_text(
        """class World:
    replayable = False
    def action_space_info(self):
        return {"dim": 1}
    def reset(self, seed, options=None):
        return {}
    def step(self, action):
        if action[0] < 0:
            raise ValueError("unstable")
        return {}, 0, action[0] > 0, False, {"success": action[0] > 0}
"""
    )

    async def run():
        spec = WorkerSpec.from_task(task)
        worker = SubprocessWorldWorker("wire", spec.command)
        await worker.start()
        try:
            await worker.reset(1)
            with pytest.raises(WorkerCallError) as rejected:
                await worker.step_chunk([[0], [0, 0]])
            assert rejected.value.retryable and rejected.value.error_kind == "invalid_action"
            res = await worker.step([1])
            assert res.done and res.terminated and not res.truncated and res.end_reason == "success"
            assert res.applied_steps == res.observation["step"] == 1
            obs = await worker.reset(1)
            async with WarmWorldBridge(
                worker, seed=1, observation=obs, workspace=tmp_path
            ) as bridge:
                assert not bridge.summary()["replayable"]
                with pytest.raises(BridgeRequestError, match="not replayable"):
                    bridge.handle("POST", "/submit", {"actions": [[1]]})
                assert not bridge.stats.resets and bridge.submitted is None
                with pytest.raises(WorldCrashed):
                    await asyncio.to_thread(bridge.handle, "POST", "/step", {"action": [[0], [-1]]})
                exc = bridge.crash
                assert isinstance(exc, WorkerCallError) and exc.error_kind == "env_unstable"
                assert exc.applied_steps == 1 and bridge.stats.rejected_actions == 0
                assert breaks_world(exc) and world_broken(exc)
        finally:
            await worker.close()

    asyncio.run(run())
    assert WorkerCrashedError("down").error_kind == "infra_error"


def test_truncation_and_legacy_results():
    class World:
        def step(self, action):
            return {}, 0, False, False, {}

    handler = AdapterHandler(World(), max_steps=2)
    result = handler.step_chunk([[0], [0], [0]])
    assert result["done"] and result["truncated"] and not result["terminated"]
    assert result["end_reason"] == "max_steps" and result["applied_steps"] == 2
    assert StepResult({}, done=True).terminated
    assert StepResult({}, truncated=True).done


def test_skyrl_does_not_retry_unstable_world():
    class World(FakeWorld):
        async def step(self, action):
            raise WorkerCallError("unstable", error_kind="env_unstable")

    async def post(*args):
        return 200, {"choices": [{"message": {"content": "[0]"}}]}

    with pytest.raises(WorkerCallError, match="unstable"):
        asyncio.run(
            run_skycap_episode(
                World("test"), RolloutRequest("task", 1), model="test", base_url="test", post=post
            )
        )


def test_scheduler_and_atif_keep_failure_progress_and_budget():
    class World(FakeWorld):
        async def step_chunk(self, actions):
            if self.seed == 1:
                raise WorkerCallError("oops", error_kind="env_unstable", applied_steps=2)
            return StepResult({}, steps=3)

    async def run():
        worlds = WarmWorldPool(WorkerSpec("task", gpus=0), lambda s, lease, w: World(w), gpus(0))
        async with AsyncRolloutPool(worlds, FakePolicy(), max_turns=1) as rollout:
            failed, budget = await rollout.run([RolloutRequest("task", i) for i in (1, 2)])
        assert failed.end_reason == "env_unstable" and failed.applied_steps == 2
        assert worlds.counters.restarts == 1
        meta = to_atif_dict(budget)["final_metrics"]["extra"]
        assert meta["end_reason"] == "policy_budget" and meta["truncated"]
        assert meta["applied_steps"] == 3 and not meta["terminated"]

    asyncio.run(run())


def test_batch_failure_preserves_each_environments_progress():
    class World(FakeVectorWorld):
        async def step_batch(self, actions):
            raise WorkerCallError(
                "unstable", error_kind="env_unstable", applied_steps=2, applied_steps_by_env=[1, 2]
            )

    async def run():
        worlds = WarmWorldPool(WorkerSpec("task", gpus=0), lambda s, lease, w: World(w, 2), gpus(0))
        async with AsyncRolloutPool(worlds, FakePolicy(), max_turns=1) as rollout:
            results = await rollout.run([RolloutRequest("task", i) for i in (1, 2)])
        assert [t.applied_steps for t in results] == [1, 2]
        assert all(t.error_kind == "env_unstable" and t.truncated for t in results)

    asyncio.run(run())
