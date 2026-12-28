"""Probe the real scalar pool and speculative reset path with a buffer-reusing world."""

import asyncio
import json
import tempfile

import numpy as np
import pytest
from typer.testing import CliRunner

from chamber.cli.main import app
from chamber.gpu.pool import GpuPool
from chamber.rollout.equivalence import probe_reset_equivalence
from chamber.rollout.protocol import StepResult, VerifyResult, WorkerCapabilities
from chamber.rollout.warm_pool import WarmWorldPool, WorkerSpec
from tests.unit.test_native_adapter import make_slider_suite


class World:
    capabilities = WorkerCapabilities()
    boot_sec = 0.0

    def __init__(self, worker_id, fault):
        self.worker_id = worker_id
        self.fault = fault
        self.history = []
        self.pid = id(self)
        self.pixels = np.zeros((4, 4, 3), np.uint8)

    async def start(self):
        pass

    async def close(self):
        pass

    def observe(self):
        self.pixels.fill(self.x)
        return {
            "front": self.pixels,
            "proprio": [self.x],
            "depths": {"front": np.full((4, 4), self.x, np.float32)},
            "snapshot_id": len(self.history),
        }

    async def reset(self, seed, options=None):
        await asyncio.sleep(0)
        if self.fault == "pid" and self.history:
            self.pid += 1
        seed = (options or {}).get("init_state_idx", seed)
        self.history.append((seed, []))
        self.x = seed
        obs = self.observe()
        if len(self.history) == 2 and self.fault == "warm":
            self.pixels.fill(99)  # Only the initial observation differs.
        if self.history[-2:-1] == [(7, [])] and self.fault == "prefetch_miss":
            obs["depths"]["front"][0, 0] += 1
        return obs

    async def step(self, action):
        turns = self.history[-1][1]
        turns.append(action[0])
        self.x += action.pop()
        obs = self.observe()
        if self.history[-2:-1] == [(7, [1, 2])] and self.fault == "out_of_order":
            obs["proprio"][0] += 1
        done = len(turns) == 2 or (len(self.history) == 2 and self.fault == "terminal")
        reward = float(len(self.history) == 2 and self.fault == "reward")
        if self.fault == "after_abort" and self.history[-2:-1] == [(3, [1])]:
            self.pixels.fill(88)
        leaked = self.fault == "receipt" and len(self.history) == 2
        return StepResult(
            obs, reward=reward, done=done, info={"receipt": {"action": {"x": self.x + leaked}}}
        )

    async def verify(self):
        leaked = self.fault == "verify" and len(self.history) == 2
        return VerifyResult(0, False, {"score": float(leaked)})


@pytest.mark.parametrize(
    "fault,case,step,field",
    [
        (None, None, None, None),
        ("warm", "warm", 0, "front"),
        ("out_of_order", "out_of_order", 1, "proprio"),
        ("prefetch_miss", "prefetch_miss", 0, "depths"),
        ("terminal", "warm", 1, "outcome"),
        ("reward", "warm", 1, "outcome"),
        ("receipt", "warm", 1, "receipt"),
        ("verify", "warm", 2, "verify"),
        ("after_abort", "after_abort", 1, "front"),
    ],
)
def test_reset_equivalence(fault, case, step, field):
    async def run():
        spec = WorkerSpec("offline")
        workers = []

        def factory(spec, lease, worker_id):
            workers.append(World(worker_id, fault))
            return workers[-1]

        cold = WarmWorldPool(spec, factory, GpuPool([]), mode="eval")
        warm = WarmWorldPool(spec, factory, GpuPool([]))
        actions = [[1], [2], [3]]
        async with cold, warm:
            result = await probe_reset_equivalence(
                cold,
                warm,
                42,
                42,
                iter(actions),
                reset_options={"init_state_idx": 3},
                other_init_state_idx=7,
            )
            assert warm.prefetch_queue.summary()["prefetch_displaced"] == 1
            assert warm.counters.prefetched_resets == 1
            assert result["warm_pid"] == workers[0].pid
        assert actions == [[1], [2], [3]]
        assert len(workers) == 2
        assert workers[1].history == [(3, [1, 2])]
        assert [s for s, _ in workers[0].history] == [3, 3, 7, 3, 7, 3, 3, 3, 3]
        assert workers[0].history[4:6] == [(7, []), (3, [1, 2])]
        assert workers[0].history[-2:] == [(3, [1]), (3, [1, 2])]
        assert result["passed"] is (fault is None)
        expected = dict.fromkeys(
            ("warm", "out_of_order", "prefetch_miss", "prefetch_hit", "after_abort")
        )
        if case:
            expected[case] = {"step": step, "field": field}
        assert result["differences"] == expected

    asyncio.run(run())


def test_reset_probe_rejects_ambiguous_histories():
    cold = WarmWorldPool(WorkerSpec("cold"), World, GpuPool([]), mode="eval")
    warm = WarmWorldPool(WorkerSpec("warm"), World, GpuPool([]))
    with pytest.raises(ValueError, match="cold pool"):
        asyncio.run(probe_reset_equivalence(warm, warm, 1, 2, [0]))
    with pytest.raises(ValueError, match="distinct seeds"):
        asyncio.run(probe_reset_equivalence(cold, warm, 1, 1, [0]))
    with pytest.raises(ValueError, match="nonempty"):
        asyncio.run(probe_reset_equivalence(cold, warm, 1, 2, []))


def test_changed_warm_pid_fails_probe():
    async def run():
        def factory(spec, lease, worker_id):
            return World(worker_id, "pid")

        spec = WorkerSpec("offline")
        cold = WarmWorldPool(spec, factory, GpuPool([]), mode="eval")
        warm = WarmWorldPool(spec, factory, GpuPool([]))
        async with cold, warm:
            with pytest.raises(RuntimeError, match="PID changed"):
                await probe_reset_equivalence(cold, warm, 3, 7, [[1], [2]])

    asyncio.run(run())


def test_reset_cli_reports_worker_import_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    task = make_slider_suite(tmp_path) / "slide-a"
    (task.parent / "adapter.py").write_text("import missing_reset_dependency\n")
    actions = tmp_path / "actions.json"
    actions.write_text("[[1]]")
    result = CliRunner().invoke(
        app, ["verify-warm-reset", str(task), "--actions", str(actions), "--sandbox", "local"]
    )
    assert result.exit_code == 1
    assert "ModuleNotFoundError" in result.output and "missing_reset_dependency" in result.output
    assert "see None" not in result.output
    (log,) = tmp_path.glob("chamber-reset-*/cold/*.log")
    assert str(log) in result.stderr and log.is_file()


def test_runtime_cli_with_real_worker_processes(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    task = make_slider_suite(tmp_path) / "slide-a"
    actions = tmp_path / "actions.json"
    actions.write_text("[[1], [1]]")
    args = ["verify-warm-reset", str(task), "--actions", str(actions), "--sandbox", "local"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, (result.output, result.exception)
    report = json.loads(result.stdout)
    assert report["passed"] and report["warm_pid"] > 0
    assert CliRunner().invoke(app, [*args, "--reset-options", "[]"]).exit_code == 1
    assert CliRunner().invoke(app, [*args, "--adapter-kwargs", "[]"]).exit_code == 1
    assert not list(tmp_path.glob("chamber-reset-*"))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    (tmp_path / "custom").mkdir()
    (tmp_path / "custom/world.py").write_text(
        (task.parent / "adapter.py").read_text()
        + "\ndef test_factory(target, speed):\n    return Slider(target, speed)\n"
    )
    override = ["--adapter", "custom.world:test_factory", "--adapter-kwargs", '{"speed":0.2}']
    logs = tmp_path / "logs"
    result = CliRunner().invoke(app, [*args, *override, "--log-dir", str(logs)])
    assert result.exit_code == 0, (result.output, result.exception)
    assert json.loads(result.stdout)["passed"]
    (run,) = logs.iterdir()
    assert str(run) in result.stderr
    assert not run.stat().st_mode & 0o077
    for phase in ("cold", "warm"):
        assert (run / phase).stat().st_mode & 0o777 == 0o700
        assert list((run / phase).glob("*.log"))
    again = CliRunner().invoke(app, [*args, "--log-dir", str(logs)])
    assert again.exit_code == 0
    assert len(list(logs.iterdir())) == 2


def test_reset_probe_retains_drift_logs_without_polluting_json(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    task = make_slider_suite(tmp_path) / "slide-a"
    adapter = task.parent / "adapter.py"
    adapter.write_text(
        adapter.read_text()
        + """
class DriftingSlider(Slider):
    resets = 0

    def reset(self, seed, options=None):
        obs = super().reset(seed, options)
        self.resets += 1
        obs["proprio"] = [self.resets]
        return obs

make_world = DriftingSlider
"""
    )
    actions = tmp_path / "actions.json"
    actions.write_text("[[1], [1]]")
    result = CliRunner().invoke(
        app, ["verify-warm-reset", str(task), "--actions", str(actions), "--sandbox", "local"]
    )
    assert result.exit_code == 1
    assert json.loads(result.stdout)["differences"]["warm"] == {"step": 0, "field": "proprio"}
    (logs,) = tmp_path.glob("chamber-reset-*")
    assert str(logs) in result.stderr
    assert list((logs / "warm").glob("*.log"))


@pytest.mark.parametrize("phase", ["cold", "warm"])
def test_reset_probe_reports_boot_error_and_retains_private_log(tmp_path, monkeypatch, phase):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    task = make_slider_suite(tmp_path) / "slide-a"
    adapter = task.parent / "adapter.py"
    marker = tmp_path / "booted"
    if phase == "cold":
        marker.touch()
    # On the warm path the first process boots normally and leaves the marker.
    adapter.write_text(
        adapter.read_text()
        + f"""
from pathlib import Path
import sys

marker = Path({str(marker)!r})
if marker.exists():
    print("Authorization: Bearer private-value", file=sys.stderr)
    import missing_reset_dependency
marker.touch()
"""
    )
    actions = tmp_path / "actions.json"
    actions.write_text("[[1], [1]]")
    result = CliRunner().invoke(
        app, ["verify-warm-reset", str(task), "--actions", str(actions), "--sandbox", "local"]
    )
    assert result.exit_code == 1
    assert "ModuleNotFoundError" in result.output and "missing_reset_dependency" in result.output
    assert not result.stdout
    assert "private-value" not in result.stderr and "see None" not in result.stderr
    (log,) = tmp_path.glob(f"chamber-reset-*/{phase}/*.log")
    assert str(log) in result.output
    assert not log.parent.parent.stat().st_mode & 0o077
    assert "missing_reset_dependency" in log.read_text()
