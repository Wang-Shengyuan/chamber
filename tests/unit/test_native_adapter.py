"""Native adapter tasks (`chamber.rollout.adapters`): zero-glue Gymnasium and thin file
adapters, served by the generic worker under `WarmWorldPool`, `chamber run --mode rl|eval`
and the mini-swe-agent session bridge. Local and deterministic: a fake `gymnasium`
package (no real simulator), no network, no Docker.
"""

import asyncio
import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from chamber.cli.main import app
from chamber.gpu.pool import GpuLease, GpuPool
from chamber.rollout.adapters import AdapterError, adapter_file, dataset_root, load_adapter
from chamber.rollout.adapters.task import (
    check_native_task,
    is_native_adapter_task,
    native_worker_launch,
)
from chamber.rollout.adapters.worker import AdapterHandler, png_rgb, to_frame
from chamber.rollout.episode import world_broken
from chamber.rollout.protocol import RolloutRequest
from chamber.rollout.session_bridge import WarmWorldBridge, install_client
from chamber.rollout.task_env import load_task_launch
from chamber.rollout.warm_pool import WarmWorldPool, WorkerSpec, subprocess_worker_factory
from chamber.rollout.wire import InvalidActionError, SubprocessWorldWorker, WorkerCallError
from chamber.spec.schema import ChamberMeta, WorldSpec

runner = CliRunner()

# --------------------------------------------------------------------------- fixtures

FAKE_GYMNASIUM = '''
"""A fake `gymnasium`: `make("Line-v0")` -> a 2-D point that must reach (1, 1)."""
import numpy as np

MADE = []


class Box:
    def __init__(self, low, high, shape):
        self.low = np.full(shape, low, dtype=np.float32)
        self.high = np.full(shape, high, dtype=np.float32)
        self.shape = shape
        self.dtype = np.float32


class LineEnv:
    def __init__(self, render_mode=None, goal=1.0):
        self.render_mode = render_mode
        self.goal = float(goal)
        self.action_space = Box(-1.0, 1.0, (2,))
        self.pos = np.zeros(2, dtype=np.float32)
        self.closed = False

    def reset(self, seed=None, options=None):
        self.pos = np.zeros(2, dtype=np.float32) + 0.001 * (seed or 0)
        return self.pos.copy(), {"seed": seed}

    def step(self, action):
        assert isinstance(action, np.ndarray) and action.shape == (2,), action
        self.pos = self.pos + 0.5 * action
        dist = float(np.abs(self.pos - self.goal).max())
        success = dist < 0.1
        return self.pos.copy(), -dist, success, False, {"success": success, "dist": dist}

    def render(self):
        assert self.render_mode == "rgb_array"
        img = np.zeros((16, 16, 3), dtype=np.uint8)
        img[..., 0] = min(255, int(abs(float(self.pos[0])) * 100))
        return img

    def close(self):
        self.closed = True


def make(env_id, **kwargs):
    assert env_id == "Line-v0", env_id
    env = LineEnv(**kwargs)
    MADE.append(env)
    return env
'''

# One thin adapter for a whole suite (no numpy needed): a 1-D slider that renders PNG bytes.
SUITE_ADAPTER = """
import struct, zlib


def _png(value):
    raw = b"".join(b"\\x00" + bytes([value, 0, 255 - value]) * 8 for _ in range(6))
    def chunk(kind, body):
        crc = struct.pack(">I", zlib.crc32(kind + body))
        return struct.pack(">I", len(body)) + kind + body + crc
    header = struct.pack(">IIBBBBB", 8, 6, 8, 2, 0, 0, 0)
    body = chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return b"\\x89PNG\\r\\n\\x1a\\n" + body


class Slider:
    def __init__(self, target=0.5, speed=0.25):
        self.target, self.speed, self.x = float(target), float(speed), 0.0

    def action_space_info(self):
        return {"dim": 1, "low": -1.0, "high": 1.0}

    def reset(self, seed, options=None):
        self.x = 0.0
        return {"proprio": [self.x], "instruction": f"slide x to {self.target}"}

    def step(self, action):
        self.x += self.speed * float(action[0])
        done = abs(self.x - self.target) < 0.05
        return {"obs": {"proprio": [self.x]}, "reward": -abs(self.x - self.target),
                "terminated": done, "truncated": False, "info": {"success": done}}

    def render(self):
        return _png(max(0, min(255, int(self.x * 200))))

    def grade(self):
        ok = abs(self.x - self.target) < 0.05
        return {"success": ok, "reward": 1.0 if ok else 0.0, "distance": abs(self.x - self.target)}


def make_world(**kwargs):
    return Slider(**kwargs)
"""

DATASET_TOML = """[dataset]
name = "{name}"
version = "1.0"
description = "Native adapter suite."
kind = "world"
tasks = ["*"]
"""

NATIVE_TASK = """schema_version = "1.1"

[task]
name = "hub/{name}"
description = "{description}"

[metadata.chamber]
format = "chamber/0.4"
kind = "world"
max_steps = {max_steps}

[metadata.chamber.world]
{world}
"""


def write_native_task(root: Path, name: str, world: str, *, max_steps: int = 8) -> Path:
    task = root / name
    task.mkdir(parents=True, exist_ok=True)
    body = NATIVE_TASK.format(
        name=name, description=f"Native task {name}.", max_steps=max_steps, world=world
    )
    (task / "task.toml").write_text(body)
    return task


def make_slider_suite(root: Path, name: str = "slider-suite") -> Path:
    """`<root>/<name>/`: one `adapter.py` at the suite root shared by two tasks."""
    suite = root / name
    suite.mkdir(parents=True)
    (suite / "dataset.toml").write_text(DATASET_TOML.format(name=name))
    (suite / "adapter.py").write_text(SUITE_ADAPTER)
    for task, target in (("slide-a", 0.5), ("slide-b", 0.25)):
        world = f'adapter = "../adapter.py:make_world"\nadapter_kwargs = {{ target = {target} }}'
        write_native_task(suite, task, world)
    return suite


@pytest.fixture
def fake_gym_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake `gymnasium` package on the workers' PYTHONPATH (and in this process)."""
    pkg = tmp_path / "fakegym" / "gymnasium"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(FAKE_GYMNASIUM)
    module = types.ModuleType("gymnasium")
    exec(compile(FAKE_GYMNASIUM, str(pkg / "__init__.py"), "exec"), module.__dict__)
    monkeypatch.setitem(sys.modules, "gymnasium", module)
    monkeypatch.setenv("PYTHONPATH", str(pkg.parent))
    monkeypatch.delenv("CHAMBER_WORLD_PYTHON", raising=False)
    return pkg.parent


def gym_task(root: Path) -> Path:
    world = 'adapter = "gymnasium"\nenv_id = "Line-v0"\nenv_kwargs = { goal = 1.0 }'
    return write_native_task(root, "line", world, max_steps=6)


# --------------------------------------------------------------------------- schema


def _meta(world: dict[str, Any], **top: Any) -> dict[str, Any]:
    return {"format": "chamber/0.4", "kind": "world", "world": world, **top}


def test_world_spec_needs_scene_adapter_or_entry() -> None:
    assert WorldSpec(adapter="gymnasium", env_id="CartPole-v1").is_native
    assert WorldSpec(adapter="../adapter.py:make_world", adapter_kwargs={"suite": 1}).is_native
    assert not WorldSpec(scene={}).is_native
    with pytest.raises(ValidationError, match="needs a scene"):
        WorldSpec()
    with pytest.raises(ValidationError, match="env_id"):
        WorldSpec(adapter="gymnasium")
    with pytest.raises(ValidationError, match="env_id / env_kwargs need"):
        WorldSpec(adapter="../adapter.py:make", env_id="X-v0")
    with pytest.raises(ValidationError, match="adapter_kwargs need a factory"):
        WorldSpec(adapter="gymnasium", env_id="X-v0", adapter_kwargs={"a": 1})


def test_chamber_meta_native_world_needs_no_scene_nor_engine() -> None:
    meta = ChamberMeta.model_validate(
        _meta({"adapter": "../adapter.py:make_world", "adapter_kwargs": {"task_id": 3}})
    )
    assert meta.is_native and meta.engine is None and meta.world.scene is None
    assert meta.verify.entry == "verify/checks.py"  # chamber/0.4's implicit verifier entry
    gym = ChamberMeta.model_validate(
        _meta({"adapter": "gymnasium", "env_id": "PickCube-v1", "deps": {"docker_image": "x/y:1"}})
    )
    assert gym.is_native and gym.world.deps.docker_image == "x/y:1"
    # chamber/0.4 engine worlds keep their implicit world/scene.yaml (unchanged).
    engine = ChamberMeta.model_validate(_meta({}, engine="mujoco@3.2"))
    assert engine.world.scene.config == "world/scene.yaml" and not engine.is_native
    legacy = ChamberMeta.model_validate(_meta({"adapter": "pkg.mod:World"}, engine="mujoco@3.2"))
    assert legacy.world.scene.config == "world/scene.yaml" and not legacy.is_native
    with pytest.raises(ValidationError, match="engine is required"):
        ChamberMeta.model_validate(
            {"kind": "world", "verify": {"entry": "v.py"}, "world": {"scene": {}}}
        )
    with pytest.raises(ValidationError, match="needs a scene"):
        ChamberMeta.model_validate({"kind": "world", "verify": {"entry": "v.py"}, "world": {}})


def test_adapter_files_stay_inside_the_dataset_root(tmp_path: Path) -> None:
    suite = make_slider_suite(tmp_path)
    task = suite / "slide-a"
    assert dataset_root(task) == suite.resolve()
    assert adapter_file("../adapter.py:make_world", task) == (suite / "adapter.py").resolve()
    with pytest.raises(AdapterError, match="outside the dataset root"):
        adapter_file("../../evil.py:make", task)
    with pytest.raises(AdapterError, match="relative"):
        adapter_file("/tmp/evil.py:make", task)
    adapter = load_adapter("../adapter.py:make_world", task_dir=task, kwargs={"target": 0.75})
    assert adapter.target == 0.75
    assert is_native_adapter_task(task) and check_native_task(task) == []
    (suite / "adapter.py").unlink()
    assert "does not exist" in check_native_task(task)[0]


def test_lint_accepts_a_native_task_without_scene_or_engine(tmp_path: Path) -> None:
    suite = make_slider_suite(tmp_path)
    result = runner.invoke(app, ["lint", str(suite / "slide-a")])
    assert result.exit_code == 0, result.output


# --------------------------------------------------------------------------- handler


def test_frames_from_arrays_lists_and_png_bytes() -> None:
    np = pytest.importorskip("numpy")
    spec = importlib.util.spec_from_loader("suite_adapter", loader=None)
    module = importlib.util.module_from_spec(spec)
    exec(SUITE_ADAPTER, module.__dict__)
    png = module._png(100)
    h, w, data = png_rgb(png)
    assert (h, w) == (6, 8) and data[:3] == bytes([100, 0, 155])
    assert to_frame(png).shape == (6, 8, 3)
    chw = np.zeros((3, 5, 7), dtype=np.float32) + 0.5
    frame = to_frame(chw)
    assert frame.shape == (5, 7, 3) and frame.dtype == np.uint8 and int(frame[0, 0, 0]) == 127
    assert to_frame([[[1, 2, 3], [4, 5, 6]]]).shape == (1, 2, 3)


def test_dict_box_actions(
    fake_gym_path: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import gymnasium as gym

    space = types.SimpleNamespace(
        spaces={"left": gym.Box(-1, 1, (2,)), "right": gym.Box(-1, 1, (1,))}
    )
    env = types.SimpleNamespace(action_space=space, step=lambda action: action)
    monkeypatch.setattr(gym, "make", lambda *args, **kwargs: env)
    spaces = types.SimpleNamespace(
        Box=gym.Box,
        flatten_space=lambda s: gym.Box(-1, 1, (3,)),
        unflatten=lambda s, x: {"left": x[:2], "right": x[2:]},
    )
    monkeypatch.setitem(sys.modules, "gymnasium.spaces", spaces)
    adapter = load_adapter("gymnasium", task_dir=tmp_path, env_id="Pair-v0", env_kwargs={})
    assert adapter.action_space_info() == {"dim": 3, "low": -1.0, "high": 1.0}
    action = adapter.step([1, 0, -1])
    assert action["left"].tolist() == [1, 0] and action["right"].tolist() == [-1]
    with pytest.raises(ValueError):
        adapter.step([0])


def test_gymnasium_adapter_handler_in_process(fake_gym_path: Path, tmp_path: Path) -> None:
    handler = AdapterHandler(
        load_adapter("gymnasium", task_dir=tmp_path, env_id="Line-v0", env_kwargs={}),
        max_steps=6,
    )
    obs = handler.reset(3)
    assert obs["action_dim"] == 2 and (obs["action_low"], obs["action_high"]) == (-1.0, 1.0)
    assert obs["agentview"].shape == (16, 16, 3)  # render() of an array observation
    assert len(obs["proprio"]) == 2 and obs["step"] == 0
    res = handler.step_chunk([[1.0, 1.0], [1.0, 1.0]])
    assert res["steps"] == 2 and res["done"] and res["info"]["success"]
    assert handler.verify() == {
        "reward": 1.0,
        "success": True,
        "breakdown": {"return": pytest.approx(res["reward"]), "success": 1.0},
    }
    handler.reset(0)
    with pytest.raises(ValueError, match="2 values"):
        handler.step([1.0])


# --------------------------------------------------------------------------- warm pool


def test_native_local_paths_and_kit_lease(tmp_path: Path, monkeypatch) -> None:
    from chamber.rollout.launch import chamber_package_dir
    from chamber.runtime.gl import configure_worker_graphics, vulkan_gpu_index

    suite = make_slider_suite(tmp_path)
    with (suite / "dataset.toml").open("a") as f:
        f.write(
            '\n[runtime]\ngraphics = "kit"\n[runtime.prepend_path]\n'
            'PYTHONPATH = ["$BUNDLE/python", "$MISSING/lib"]\n'
        )
    monkeypatch.setenv("PYTHONPATH", "/planner")
    direct = native_worker_launch(suite / "slide-a", sandbox="local")
    assert direct.env["PYTHONPATH"].split(os.pathsep)[-1] == "/planner"
    spec = WorkerSpec.from_task(suite / "slide-a", sandbox="local")
    make = subprocess_worker_factory(base_env={"BUNDLE": "/bundle", "PYTHONPATH": "/base"})
    lease = GpuLease("a", "b", "world", (5,), 1)
    env = make(spec, lease, "worker").env
    source = str(chamber_package_dir().parent)
    assert env["PYTHONPATH"].split(os.pathsep) == ["/bundle/python", source, "/base"]
    assert env["CHAMBER_GPU_INDEX"] == env["CUDA_VISIBLE_DEVICES"] == "5"
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    overlay = {"PYTHONPATH": "/extra:/base:", "CUDA_VISIBLE_DEVICES": "0"}
    spec = WorkerSpec.from_task(suite / "slide-a", sandbox="local", env=overlay)
    env = make(spec, lease, "worker").env
    assert env["PYTHONPATH"].split(os.pathsep) == ["/bundle/python", source, "/extra", "/base"]
    assert env["CUDA_VISIBLE_DEVICES"] == "0" and vulkan_gpu_index(env) == 5
    assert env["PYTHONUNBUFFERED"] == "1"
    mask = {"CUDA_VISIBLE_DEVICES": "6,2"}
    configure_worker_graphics("kit", mask)
    assert mask["CHAMBER_GPU_INDEX"] == "6"
    assert vulkan_gpu_index({"CUDA_VISIBLE_DEVICES": "GPU-uuid"}) is None


def test_installed_native_worker_in_isolated_python(tmp_path: Path, monkeypatch) -> None:
    from chamber.rollout import launch

    package = tmp_path / "site-packages" / "chamber"
    package.parent.mkdir()
    package.symlink_to(launch.chamber_package_dir(), target_is_directory=True)
    monkeypatch.setattr(launch, "chamber_package_dir", lambda: package)
    task = write_native_task(tmp_path, "spawn", 'adapter = "adapter.py:World"')
    (task / "child.py").write_text(
        "from importlib.util import find_spec\n"
        "def check_isolation():\n"
        "    assert find_spec('chamber') is None\n"
    )
    (task / "adapter.py").write_text(
        """
import multiprocessing
from child import check_isolation

class World:
    def reset(self, seed, options=None):
        child = multiprocessing.get_context("spawn").Process(target=check_isolation)
        child.start()
        child.join(10)
        return {"state": {"exitcode": child.exitcode}}

    def step(self, action):
        pass
"""
    )
    python = tmp_path / "world-python"
    python.symlink_to(sys.executable)
    worker = native_worker_launch(task, sandbox="local", python=python)
    command = [worker.command[0], "-I", "-S", *worker.command[1:]]
    result = subprocess.run(
        [*command, "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--config" in result.stdout
    log = tmp_path / "spawn.log"

    async def run() -> None:
        world = SubprocessWorldWorker("spawn", command, cwd=tmp_path, log_path=log)
        await world.start()
        try:
            obs = await world.reset(0)
            assert obs["state"]["exitcode"] == 0, log.read_text()
        finally:
            await world.close()

    asyncio.run(run())
    assert "ModuleNotFoundError" not in log.read_text()


@pytest.mark.parametrize(("fast_exit", "expected_code"), [(False, 73), (True, 0)])
def test_native_worker_fast_exit(tmp_path: Path, fast_exit: bool, expected_code: int) -> None:
    task = write_native_task(tmp_path, "exit", 'adapter = "adapter.py:World"')
    (task / "adapter.py").write_text(
        """
import atexit
import os
import sys

atexit.register(os._exit, 73)

class World:
    def reset(self, seed, options=None):
        pass

    def step(self, action):
        pass

    def close(self):
        print("closed", end="")
        print(" logged", file=sys.stderr, end="")
"""
        + ("\nWorld.fast_exit = True\n" if fast_exit else "")
    )
    launch = native_worker_launch(task, sandbox="local", python=sys.executable)
    log = tmp_path / "exit.log"

    async def run() -> None:
        world = SubprocessWorldWorker("exit", launch.command, log_path=log)
        await world.start()
        try:
            assert await world.call({"op": "close"}) == {}  # Consumed a positive ack.
            assert world._proc is not None
            assert await asyncio.wait_for(world._proc.wait(), 10) == expected_code
        finally:
            await world.close()
        assert world._log is None

    asyncio.run(run())
    if fast_exit:
        assert log.read_text().endswith("closed logged")


@pytest.mark.parametrize("tool", [False, True])
@pytest.mark.parametrize(
    "count,error", [(0, InvalidActionError), (2, InvalidActionError), (0, ValueError)]
)
def test_command_failures_only_retry_explicit_preflight_errors(tool, count, error):
    class World:
        def tool_capabilities(self):
            return ["move"]

        def commands(self, action):
            yield from range(count)
            raise error("rejected")

        def step(self, action):
            return {}, 0, False, False, {}

        def execute_command(self, name, args, limit):
            for tick in self.commands(args):
                yield self.step(tick)

    handler = AdapterHandler(World(), max_steps=10)
    handler.agent_session = tool
    action = {"_chamber_tool": "move", "arguments": {}} if tool else {}
    with pytest.raises(WorkerCallError, match="rejected") as failed:
        handler.step(action)
    retry = count == 0 and error is InvalidActionError
    assert failed.value.applied_steps == handler.steps == count
    assert failed.value.error_kind == ("invalid_action" if retry else "env_unstable")
    assert failed.value.retryable == retry
    assert world_broken(failed.value) != retry


@pytest.mark.parametrize("name", ["move_eef", "wait_steps"])
@pytest.mark.parametrize("stop", [True, False])
def test_aggregate_tool_receives_session_stop_policy(name, stop):
    class Aggregate:
        def reset(self, seed, options):
            self.ticks = 0
            return {}

        def tool_capabilities(self):
            return [name]

        def execute_command(self, tool, args, limit, *, stop_on_success=False):
            for _ in range(limit):
                self.ticks += 1
                if self.ticks == 1 and stop_on_success:
                    break
            yield {}, 0, False, False, {"applied_steps": self.ticks, "success": self.ticks == 1}

        def grade(self):
            return {"success": False, "native_scores": {"E2E": int(self.ticks == 1)}}

    worker = AdapterHandler(Aggregate(), max_steps=20)
    worker.reset(0, {"_chamber_agent_session": True, "_chamber_stop_on_success": stop})
    result = worker.step({"_chamber_tool": name, "arguments": {"steps": 20}})
    assert result["applied_steps"] == (1 if stop else 20)
    assert result["done"] and result["terminated"] is stop
    verdict = worker.verify()
    # Stopping early does not overrule the adapter's negative final predicate.
    assert not verdict["success"] and verdict["reward"] == verdict["breakdown"]["success"] == 0
    assert verdict["native_scores"]["E2E"] == int(stop)


@pytest.mark.parametrize("before,applied", [(0, 0), (0, 2), (2, 0)])
def test_ik_rejection_preserves_step_info_across_render_and_empty_commands(before, applied):
    class Dynamic:
        def reset(self, seed, options):
            return {}

        def tool_capabilities(self):
            return ["move_eef"]

        def execute_command(self, name, args, limit):
            if not args:
                return
            if before:
                yield {}, 0, False, False, {"applied_steps": before}
            info = {
                "applied_steps": applied,
                "ik_rejected": True,
                "elapsed_sim_time_s": 0.25,
            }
            yield {}, 0, False, False, info
            pytest.fail("a rejected command must not execute more ticks")

        def render_snapshot(self):
            return {"images": {"head": [[[12, 34, 56]]]}, "info": {"success": False}}

    worker = AdapterHandler(Dynamic(), max_steps=10)
    initial = worker.reset(0, {"_chamber_agent_session": True})
    action = {"_chamber_tool": "move_eef", "arguments": {"target": 1}}
    result = worker.step(action)
    assert not result["done"] and result["applied_steps"] == worker.steps == before + applied
    assert result["info"]["ik_rejected"] is True and result["info"]["elapsed_sim_time_s"] == 0.25
    assert result["observation"]["snapshot_id"] > initial["snapshot_id"]
    assert result["observation"]["head"].tobytes() == bytes([12, 34, 56])
    # An empty iterator must never reuse the previous rejection.
    with pytest.raises(InvalidActionError, match="command produced no motion"):
        worker.step({**action, "arguments": {}})


@pytest.mark.parametrize("rejected,count", [(False, 0), (True, -1), (True, False), (True, 4)])
def test_ik_rejection_does_not_relax_other_step_count_checks(rejected, count):
    class World:
        def tool_capabilities(self):
            return ["move_eef"]

        def execute_command(self, name, args, limit):
            yield {}, 0, False, False, {"applied_steps": count, "ik_rejected": rejected}

    worker = AdapterHandler(World(), max_steps=3)
    worker.agent_session = True
    with pytest.raises(WorkerCallError, match="invalid applied_steps") as failed:
        worker.step({"_chamber_tool": "move_eef", "arguments": {}})
    assert failed.value.error_kind == "env_unstable" and worker.steps == 0


@pytest.mark.parametrize("path", ["step", "tool", "chunk", "commands"])
@pytest.mark.parametrize("blind", [False, True])
def test_online_terminal_counts_no_new_action_and_never_resubmits(path, blind):
    class Online:
        def reset(self, seed, options):
            self.finished = False
            return {}

        def tool_capabilities(self):
            return ["wait_steps"]

        def step(self, action):
            assert not self.finished, "episode already finished"
            self.finished = True
            return {"proprio": [42]}, 1, True, {"executed_actions": 0, "success": True}

        def execute_command(self, name, args, limit):
            yield self.step(None)
            pytest.fail("tool iterator resumed after SDK terminal")

    world = Online()
    if path == "chunk":

        def chunk(actions, *, stop_on_success):
            obs, reward, done, info = world.step(None)
            return dict(observation=obs, done=done, reward=reward, info=info, applied_steps=0)

        world.step_chunk = chunk
    if path == "commands":
        world.commands = lambda action: [action, action]
    worker = AdapterHandler(world, max_steps=3)
    options = {"_chamber_agent_session": True, "_chamber_stop_on_success": not blind}
    action = {"_chamber_tool": "wait_steps", "arguments": {"steps": 1}} if path == "tool" else [0]
    for seed in [0, 1]:
        worker.reset(seed, options)
        result = worker.step(action)
        assert world.finished and result["done"] is not blind
        assert result["applied_steps"] == worker.steps == 0
        assert result["observation"]["step"] == result["steps"] == int(blind)
        if blind:
            later = worker.step(action)
            assert not later["done"] and later["observation"]["step"] == 2
            last = worker.step_chunk([[0], [0]])
            assert last["done"] and last["end_reason"] == "max_steps"
            assert last["steps"] == 1 and last["observation"]["step"] == 3
            assert last["observation"]["proprio"].tolist() == [42]
            assert worker.steps == last["applied_steps"] == later["applied_steps"] == 0
        assert worker.verify()["success"]


def test_adapter_validity_veto_survives_later_steps_but_resets_between_episodes():
    adapter = types.SimpleNamespace(
        reset=lambda seed, options: {},
        step=lambda action: ({}, 0, False, {"valid": bool(action[0])}),
        grade=lambda: {"success": True},
    )
    handler = AdapterHandler(adapter, max_steps=2)
    handler.reset(0)
    handler.step([0])
    handler.step([1])
    result = handler.verify()
    assert not result["reward_valid"] and not result["trainable"] and result["error_kind"]
    handler.reset(1)
    assert handler.verify()["success"]
    adapter.grade = lambda: None
    assert not handler.verify()["reward_valid"]


def test_blind_batch_stops_dispatching_a_finished_lane():
    class Pair:
        calls = 0

        def reset_batch(self, seeds, options):
            return [{}, {}]

        def step_batch(self, actions):
            if self.calls:
                assert actions[0] is None
            self.calls += 1
            return [
                ({"proprio": [self.calls]}, 1, True, {"success": True, "executed_actions": 0}),
                ({}, 0, False, {}),
            ]

        def verify_batch(self):
            return [True, False]

    handler = AdapterHandler(Pair(), max_steps=3, num_envs=2)
    handler.reset_batch([0, 1], {"_chamber_agent_session": True})
    for tick in range(1, 4):
        frozen, active = handler.step_batch([[0], [0]])
        assert frozen["observation"]["proprio"].tolist() == [1]
        assert frozen["applied_steps"] == 0 and active["applied_steps"] == 1
        assert frozen["steps"] == active["steps"] == 1
        assert frozen["done"] == active["done"] == (tick == 3)
    assert handler.verify_batch()[0]["success"]


def test_zero_count_without_terminal_is_invalid():
    world = types.SimpleNamespace(step=lambda action: ({}, 0, False, {"applied_steps": 0}))
    with pytest.raises(WorkerCallError, match="invalid applied_steps"):
        AdapterHandler(world, max_steps=2).step([0])


def test_zero_tick_receipts_are_per_action_and_keep_success():
    class World:
        fresh = False

        def commands(self, count):
            return range(count)

        def step(self, action):
            info = {"success": True, "receipt": {"tick": 1}}
            return {"info": info}, 0, False, False, info

        def render_snapshot(self):
            return {"info": {"receipt": {"tick": 0}}} if self.fresh else {}

    worker = AdapterHandler(World(), max_steps=10)
    assert worker.step(1)["info"]["receipt"] == {"tick": 1}
    assert worker.step(0)["info"] == {"success": True}
    result = worker.step_chunk([1, 0])
    assert result["info"] == {"success": True} and result["applied_steps"] == 1
    worker.adapter.fresh = True
    result = worker.step(0)
    assert result["applied_steps"] == 0
    assert result["info"] == {"success": True, "receipt": {"tick": 0}}


@pytest.mark.parametrize("key", ["allowed_init_range", "allowed_seed_range"])
def test_trusted_overrides_preserve_task_bounds(tmp_path, key):
    task = write_native_task(
        tmp_path,
        "bounded",
        f'adapter = "adapter.py:World"\nadapter_kwargs = {{ {key} = [2, 7], name = "base" }}',
    )
    spec = WorkerSpec.from_task(
        task,
        adapter="local.world:TestWorld",
        adapter_kwargs={key: [3, 4], "depth": False},
        max_steps=2500,
    )
    config = json.loads(spec.command[spec.command.index("--config") + 1])
    assert config["adapter"] == "local.world:TestWorld" and config["max_steps"] == 2500
    assert config["adapter_kwargs"] == {key: [3, 4], "depth": False, "name": "base"}
    assert spec.options[key] == [3, 4]
    assert WorkerSpec.from_task(task).options[key] == [2, 7]
    narrow = WorkerSpec.from_task(task, options={key: (4, 4)})
    config = json.loads(narrow.command[narrow.command.index("--config") + 1])
    assert narrow.options[key] == config["adapter_kwargs"][key] == [4, 4]
    for bad in (None, [1, 5], [4, 8], [4, 3], [True, 5], [2], "2,4"):
        with pytest.raises(ValueError, match=key):
            WorkerSpec.from_task(task, adapter_kwargs={key: bad})
    with pytest.raises(ValueError, match=key):
        WorkerSpec.from_task(task, adapter_kwargs={key: [3, 4]}, options={key: [2, 7]})
    for ref in ("../escape.py:World", "/tmp/escape.py:World", "../escape:World"):
        with pytest.raises(AdapterError):
            WorkerSpec.from_task(task, adapter=ref)
    dotted = write_native_task(tmp_path, "untrusted", 'adapter = "local.world:TestWorld"')
    with pytest.raises(AdapterError, match="trusted"):
        WorkerSpec.from_task(dotted)


@pytest.mark.parametrize("key", ["adapter", "adapter_kwargs"])
def test_adapter_overrides_cannot_enter_reset_options(key):
    with pytest.raises(ValueError, match="local launch"):
        AdapterHandler(object(), max_steps=1).reset(0, {key: {}})
    with pytest.raises(ValueError, match="local launch"):
        _ = RolloutRequest("task", 0, reset_options={key: {}}).physical_options


@pytest.mark.parametrize("limit,terminal", [(3, False), (5, True)])
def test_structured_commands_over_worker_pipe(tmp_path, limit, terminal):
    task = write_native_task(tmp_path, "commands", 'adapter = "world.py:World"', max_steps=limit)
    (task / "world.py").write_text("""
import numpy as np

class World:
    def action_space_info(self):
        return {"description": "repeat a delta"}

    def reset(self, seed, options):
        self.x = self.reads = 0
        return {"proprio": [self.x]}

    def commands(self, action):
        for _ in range(action["count"]):
            yield [action["delta"]]

    def step(self, tick, render=True):
        assert not render
        self.x += tick[0]
        receipt = {"motion": {"to": {"position": [self.x]}}}
        return {"proprio": [self.x]}, 0.25, self.x == 4, False, {"receipt": receipt, "private": {}}

    def render(self):
        self.reads += 1
        return np.full((8, 8, 3), self.reads, np.uint8)
""")

    async def run():
        spec = WorkerSpec.from_task(task, sandbox="local")
        pool = WarmWorldPool(spec, subprocess_worker_factory(), GpuPool([]))
        async with pool, pool.lease_session(RolloutRequest(task, 0)) as env:
            assert env.initial_observation["action_dim"] is None
            command = {"count": 2, "delta": 1}
            first = await env.step(command)
            assert first.applied_steps == 2 and not first.done
            result = await env.step_chunk([command, command])
            assert result.terminated == terminal and result.truncated != terminal
            end = 4 if terminal else limit
            assert result.applied_steps == end - 2
            assert result.reward == (end - 2) * 0.25
            assert result.info["receipt"] == {"motion": {"to": {"position": [end]}}}
            assert "private" not in result.info
            assert result.observation["step"] == end
            assert (result.observation["agentview"] == 3).all()

    asyncio.run(run())


def test_gymnasium_task_full_warm_pool_rollout(fake_gym_path: Path, tmp_path: Path) -> None:
    task = gym_task(tmp_path / "tasks")
    launch = load_task_launch(task)
    assert (launch.external, launch.kind, launch.max_steps) == ("native", "world", 6)
    spec = WorkerSpec.from_task(task, sandbox="local")
    assert spec.command[1:3] == ("-m", "chamber.rollout.adapters.worker")
    assert spec.warm_reset and spec.sandbox == "local" and spec.gpus == 0

    async def main() -> tuple[list[Any], Any]:
        pool = WarmWorldPool(
            spec, subprocess_worker_factory(log_dir=tmp_path / "logs"), GpuPool([]), size=1
        )
        out = []
        try:
            for seed in (0, 1):
                slot = await pool.acquire()
                try:
                    obs = await slot.worker.reset(seed)
                    step = await slot.worker.step_chunk([[1.0, 1.0], [1.0, 1.0]])
                    verdict = await slot.worker.verify()
                    out.append((obs, step, verdict, slot.worker.capabilities))
                finally:
                    await pool.release(slot)
        finally:
            await pool.close()
        return out, pool

    episodes, pool = asyncio.run(main())
    for obs, step, verdict, caps in episodes:
        assert obs["agentview"].shape == (16, 16, 3) and obs["action_dim"] == 2
        assert step.steps == 2 and step.done and step.info["success"]
        assert verdict.success and verdict.reward == 1.0
        assert caps.warm_reset and caps.extra["adapter"] == "gymnasium"
    assert pool.counters.boots == 1 and pool.counters.restarts == 0  # warm reuse


def test_docker_and_bwrap_launches_are_pure(fake_gym_path: Path, tmp_path: Path) -> None:
    task = gym_task(tmp_path / "tasks")
    with pytest.raises(ValueError, match="docker_image"):
        native_worker_launch(task, sandbox="docker")
    text = (task / "task.toml").read_text()
    (task / "task.toml").write_text(
        text + '\n[metadata.chamber.world.deps]\ndocker_image = "org/bench:1"\n'
    )
    launch = native_worker_launch(task, sandbox="docker", unshare_net=True, gpus=1)
    argv = list(launch.command)
    assert argv[:3] == ["docker", "run", "-i"] and "org/bench:1" in argv
    assert argv[argv.index("--network") : argv.index("--network") + 2] == ["--network", "none"]
    assert "device={gpu}" in argv and f"{task.resolve()}:{task.resolve()}:ro" in argv
    assert launch.sandbox == "docker"


# --------------------------------------------------------------------------- chamber run


def test_shared_file_adapter_suite_chamber_run_rl_and_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    suite = make_slider_suite(tmp_path / "hub")
    monkeypatch.setenv("CHAMBER_DATASETS_DIR", str(suite.parent))
    jobs = tmp_path / "jobs"
    rl = runner.invoke(
        app,
        ["run", "-d", "slider-suite@1.0", "--mode", "rl", "-k", "2", "-o", str(jobs),
         "--job-name", "rl"],
    )  # fmt: skip
    assert rl.exit_code == 0, rl.output
    stats = json.loads((jobs / "rl" / "stats.json").read_text())["stats"]
    assert (stats["episodes"], stats["failed_episodes"]) == (4, 0)
    assert stats["worker_restarts"] == 0
    atif = sorted((jobs / "rl" / "trajectories").glob("*.atif.json"))
    assert len(atif) == 4
    doc = json.loads(atif[0].read_text())
    assert doc["schema_version"] == "ATIF-v1.6" and doc["steps"]

    ev = runner.invoke(
        app,
        ["run", "-d", "slider-suite", "--mode", "eval", "-k", "1", "-o", str(jobs),
         "--job-name", "ev", "--env", "local"],
    )  # fmt: skip
    assert ev.exit_code == 0, ev.output
    ev_stats = json.loads((jobs / "ev" / "stats.json").read_text())["stats"]
    assert ev_stats["mode"] == "eval" and ev_stats["episodes"] == 2
    assert ev_stats["extra"]["rollout"]["worlds"]["lifecycle"] == "cold_sandbox"


def test_native_task_through_the_mini_swe_agent_session_bridge(tmp_path: Path) -> None:
    """What a mini-swe-agent episode does on a warm native world (state/render/step/submit)."""
    suite = make_slider_suite(tmp_path / "hub")
    task = suite / "slide-a"
    spec = WorkerSpec.from_task(task, sandbox="local")
    (tmp_path / "ws").mkdir()
    path = install_client(tmp_path / "ws")
    loaded = importlib.util.spec_from_file_location("chamber_session_native", path)
    client = importlib.util.module_from_spec(loaded)
    loaded.loader.exec_module(client)

    def agent(url: str, token: str) -> dict[str, Any]:
        s = client.connect(url, token)
        out = {"initial": s.state()}
        with contextlib.redirect_stdout(io.StringIO()):
            out["images"] = s.render(inline=True)
        out["stepped"] = s.step([1.0])
        out["submit"] = s.save_trajectory([[1.0], [1.0]])
        return out

    async def main() -> tuple[dict[str, Any], Any, Any]:
        pool = WarmWorldPool(spec, subprocess_worker_factory(), GpuPool([]), size=1)
        try:
            slot = await pool.acquire()
            try:
                obs = await slot.worker.reset(0)
                bridge = WarmWorldBridge(
                    slot.worker, seed=0, observation=obs, workspace=tmp_path / "ws"
                )
                async with bridge:
                    out = await asyncio.to_thread(agent, bridge.url, bridge.token)
                await bridge.ensure_submitted_state()
                verdict = await slot.worker.verify()
            finally:
                await pool.release(slot)
        finally:
            await pool.close()
        return out, verdict, pool

    out, verdict, pool = asyncio.run(main())
    initial = out["initial"]
    assert initial["instruction"] == "slide x to 0.5" and initial["action_dim"] == 1
    assert initial["cameras"] == ["agentview"] and initial["step"] == 0
    assert len(out["images"]) == 1
    assert out["stepped"]["step"] == 1 and out["submit"]["submitted_steps"] == 2
    assert verdict.success and verdict.breakdown["distance"] == pytest.approx(0.0)
    assert pool.counters.restarts == 0


def test_native_eval_preserves_rollout_config_and_explicit_flags_win(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chamber.cli import rollout as rollout_cli

    suite = make_slider_suite(tmp_path / "hub")
    captured: list[Any] = []

    def fake_run(cfg: Any, sources: Any, *, world_mode: str = "rl") -> dict[str, Any]:
        captured.append((cfg, world_mode))
        return {"stats": {"episodes": 0}}

    monkeypatch.setattr(rollout_cli, "run_rollout_job", fake_run)
    task = suite / "slide-a"
    r1 = runner.invoke(app, ["run", "-p", str(task), "--env", "local", "--gpu-ids", "5"])
    assert r1.exit_code == 0, r1.output
    cfg, mode = captured[-1]
    assert (mode, cfg.sim_gpus, cfg.workers, cfg.episodes) == ("eval", "5", "auto", 1)

    cfg_path = tmp_path / "eval.json"
    settings = {
        "sim_gpus": "6",
        "workers": "3",
        "max_turns": 3,
        "seed": 7,
        "gpu_vram_gb": 24,
        "gpus": 2,
        "keep_images": True,
        "export_atif": False,
        "export_verl": True,
        "export_lerobot": True,
        "stop_on_success": True,
        "chunk": 4,
        "vram_per_env_gb": 1.5,
        "target_vram_util": 0.7,
        "policy": "local-vlm",
        "policy_model": "file-model",
        "policy_url": "http://file",
        "world_python": "/file/python",
        "sandbox": "docker",
        "episodes": 5,
        "out": "file-output",
    }
    cfg_path.write_text(json.dumps(settings))
    args = ["run", "-p", str(task), "--mode", "eval", "-c", str(cfg_path)]
    r2 = runner.invoke(app, args)
    assert r2.exit_code == 0, r2.output
    cfg = captured[-1][0]
    assert {key: getattr(cfg, key) for key in settings} == settings

    flags = [
        "--gpu-ids", "5", "-n", "1", "-k", "1", "--env", "local",
        "-a", "openai-vlm", "-m", "cli-model", "--policy-url", "http://cli",
        "--world-python", "/cli/python", "-o", str(tmp_path), "--job-name", "cli",
    ]  # fmt: skip
    r3 = runner.invoke(app, args + flags)
    assert r3.exit_code == 0, r3.output
    cfg = captured[-1][0]
    assert (cfg.sim_gpus, cfg.workers, cfg.episodes, cfg.sandbox) == ("5", "1", 1, "local")
    assert (cfg.policy, cfg.policy_model) == ("openai-vlm", "cli-model")
    assert cfg.policy_url == "http://cli"
    assert cfg.world_python == "/cli/python" and cfg.out == str(tmp_path / "cli")
    assert cfg.keep_images and cfg.export_verl and cfg.gpu_vram_gb == 24


def test_native_worker_reset_timeout_and_env_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = make_slider_suite(tmp_path / "hub") / "slide-a"
    monkeypatch.delenv("CHAMBER_RESET_TIMEOUT_S", raising=False)
    assert WorkerSpec.from_task(task, sandbox="local").reset_timeout_s == 300.0
    monkeypatch.setenv("CHAMBER_RESET_TIMEOUT_S", "600")
    assert WorkerSpec.from_task(task, sandbox="local").reset_timeout_s == 600.0
    spec = WorkerSpec.from_task(task, sandbox="local", reset_timeout_s=240.0)
    assert spec.reset_timeout_s == 240.0
