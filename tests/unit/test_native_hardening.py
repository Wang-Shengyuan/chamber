"""Native eval contract, without simulator packages or a container daemon."""

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chamber.cli.main import app
from chamber.gpu.pool import GpuLease
from chamber.rollout.adapters.worker import AdapterHandler
from chamber.rollout.atif import harness_episode_atif_dict
from chamber.rollout.harness import read_trajectory
from chamber.rollout.skyrl_adapter import SkycapEpisode
from chamber.rollout.warm_pool import WorkerSpec, subprocess_worker_factory
from chamber.rollout.wire import SubprocessWorldWorker, WorkerCrashedError
from chamber.spec.resolve import resolve_task
from tests.unit.test_native_adapter import make_slider_suite


@pytest.mark.parametrize("refresh_state", [True, False])
def test_terminal_snapshot_overrides_only_supplied_fields(refresh_state):
    import numpy as np

    class Adapter:
        def step(self, action, render=True):
            assert not render
            obs = {"proprio": [1], "robot_state": {"grip": 1}, "state": {"goal": 3}}
            return (obs, {"source": "step"}), 1, True, False, {}

        def render(self):
            pytest.fail("snapshot already supplied the image")

        def render_snapshot(self):
            snapshot = {"images": {"cam": np.full((4, 4, 3), 2, np.uint8)}}
            if refresh_state:
                snapshot.update(proprio=[2], robot_state={"grip": 2})
            return snapshot

    result = AdapterHandler(Adapter(), max_steps=3).step_chunk([[0], [0]])
    assert result["applied_steps"] == 1 and result["done"]
    assert result["info"]["source"] == "step"
    obs = result["observation"]
    expected = 2 if refresh_state else 1
    assert obs["proprio"].tolist() == [expected] and obs["robot_state"] == {"grip": expected}
    assert (obs["cam"] == 2).all() and obs["state"] == {"goal": 3}


def test_native_grade():
    handler = AdapterHandler(object(), max_steps=1)
    grade = handler._grade
    assert grade({"success": True, "reward": 0.25})["reward"] == 1
    assert grade(False)["reward"] == 0
    assert grade({"success": False, "reward": 0.25, "raw_score": 25}) == {
        "success": False,
        "reward": 0.25,
        "breakdown": {"raw_score": 25, "success": 0},
    }
    for key, value in (
        ("success", "False"),
        ("success", 2),
        ("raw_score", float("inf")),
        ("reward", float("nan")),
        ("reward", [0, 1]),
        ("reward", 25),
    ):
        with pytest.raises(ValueError, match=key):
            grade({"success": False, key: value})


def test_harness_metrics(tmp_path):
    path = tmp_path / "trajectory.json"
    path.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "extra": {"interrupt_type": "FormatError"}},
                    {"role": "user", "content": "RepeatedFormatError"},
                ]
            }
        )
    )
    episode = SkycapEpisode(breakdown={"raw_score": 25}, reward=0.25, sim_steps=4)
    read_trajectory(path, episode)
    doc = harness_episode_atif_dict(episode, session_id="s", task_dir="t", seed=1)
    expected = dict(
        reward_valid=True,
        trainable=True,
        valid_agent_turns=1,
        format_errors=1,
        sim_steps=4,
        stop_reason="repeated_format_error",
        raw_score=25,
    )
    assert episode.metrics() == expected
    assert expected.items() <= doc["final_metrics"]["extra"].items()


@pytest.mark.parametrize("reset", [True, False])
def test_warm_eval_and_tags(tmp_path, reset):
    suite = make_slider_suite(tmp_path)
    manifest = suite / "dataset.toml"
    manifest.write_text(manifest.read_text() + f"\n[runtime]\nwarm_reset={str(reset).lower()}\n")
    task = suite / "slide-a" / "task.toml"
    task.write_text(
        task.read_text().replace("[metadata.chamber]", '[metadata.chamber]\ntags=["atomic"]')
    )
    assert resolve_task(task.parent).meta.tags == ("atomic",)
    result = CliRunner().invoke(
        app,
        [
            "run",
            "-p",
            str(suite),
            "--mode",
            "eval",
            "--env",
            "local",
            "--tag",
            "atomic",
            "--eval-lifecycle",
            "warm",
            "--workers",
            "1",
            "-k",
            "2",
            "-o",
            str(tmp_path),
            "--job-name",
            "test",
        ],
    )
    assert result.exit_code == 0, result.output
    out = tmp_path / "test"
    stats = json.loads((out / "stats.json").read_text())["stats"]
    rollout = stats["extra"]["rollout"]
    assert rollout["mode"] == stats["mode"] == "eval"
    pool = rollout["worlds"]
    assert pool["reuses"] == int(reset)
    assert pool["boots"] == pool["teardowns"] == (1 if reset else 2)
    docs = [json.loads(p.read_text()) for p in (out / "trajectories").glob("*.atif.json")]
    assert sorted(d["extra"]["seed"] for d in docs) == [0, 1]
    assert all(Path(d["extra"]["task_dir"]).name == "slide-a" for d in docs)


def test_optional_loader_paths(tmp_path):
    suite = make_slider_suite(tmp_path)
    manifest = suite / "dataset.toml"
    manifest.write_text(
        manifest.read_text() + "\n[runtime.prepend_path]\n"
        'LD_LIBRARY_PATH=["$BUNDLE/lib", "$MISSING/lib"]\n'
    )
    spec = WorkerSpec.from_task(suite / "slide-a", sandbox="local")
    make = subprocess_worker_factory(base_env={"BUNDLE": "/bundle", "LD_LIBRARY_PATH": "/prev"})
    worker = make(spec, GpuLease("a", "b", "c", (2,), 1), "worker")
    assert worker.env["LD_LIBRARY_PATH"] == "/bundle/lib:/prev"
    assert worker.env["CHAMBER_GPU_INDEX"] == "2"


CHILD = """
import os,signal,subprocess,sys,time
from chamber.rollout.wire import serve_worker
class World:
    def reset(self, seed, options):
        self.child = subprocess.Popen([sys.executable, "-c",
            "import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);"
            "print('ready',flush=True);time.sleep(60)"],
            stdout=subprocess.PIPE)
        assert self.child.stdout.readline()
        return dict(pid=self.child.pid, scratch=os.environ["CHAMBER_WORKER_SCRATCH"],
                    tmp=os.environ["TMPDIR"],cache=os.environ["XDG_CACHE_HOME"])
    def step(self, action):
        time.sleep(60)
    def close(self):
        pass
serve_worker(World(), capabilities={},boot_started=time.monotonic())
"""


@pytest.mark.parametrize("timeout", [False, True])
def test_grandchild_and_private_scratch(tmp_path, timeout):
    async def run():
        env = dict(os.environ, TMPDIR=str(tmp_path))
        env.pop("XDG_CACHE_HOME", None)
        env.pop("CHAMBER_SCRATCH_DIR", None)
        if timeout:
            env["CHAMBER_SCRATCH_DIR"] = str(tmp_path / "custom")
        w = SubprocessWorldWorker("w", [sys.executable, "-c", CHILD], env=env, call_timeout_s=2)
        await w.start()
        try:
            obs = await w.reset(0)
            scratch = Path(obs["scratch"])
            assert scratch.parent == Path(env.get("CHAMBER_SCRATCH_DIR", tmp_path)).resolve()
            assert scratch.is_dir() and obs["tmp"] == str(scratch)
            assert Path(obs["cache"]).parent == scratch
            if timeout:
                with pytest.raises(WorkerCrashedError):
                    await w.call({"op": "step", "action": []}, timeout_s=0.05)
        finally:
            await w.close()
        assert not scratch.exists()
        return obs["pid"]

    pid = asyncio.run(run())
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.01)
    pytest.fail(f"helper {pid} survived teardown")
