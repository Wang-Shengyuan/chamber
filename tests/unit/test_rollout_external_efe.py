"""Upstream EFE task dirs in `chamber run --mode rl` (`chamber.rollout.external_efe`).

Fake EFE task dirs in the upstream layout (`schema_version = "1.3"`, `[metadata]
task_type = "trajectory"`, `environment/Dockerfile`, `tests/test.sh` + frozen instance).
The packaged worker (`chamber.rollout.workers.efe`) is driven through a real
`WarmWorldPool` on a stand-in `mw_tool` (EFE's tooling API), locally instead of in
`docker run`, so no Docker, image or simulator is needed.
"""

import asyncio
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chamber.cli.main import app
from chamber.gpu.pool import GpuPool
from chamber.rollout import external_efe
from chamber.rollout.external_efe import (
    WORKER_MODULE,
    dockerfile_image,
    efe_image,
    efe_image_tag,
    efe_kind,
    ensure_efe_image,
    is_external_efe_task,
)
from chamber.rollout.protocol import RolloutRequest
from chamber.rollout.task_env import load_task_launch
from chamber.rollout.warm_pool import WarmWorldPool, WorkerSpec, subprocess_worker_factory

REPO = Path(__file__).resolve().parents[2]
IMAGE = "ghcr.io/mll-lab-nu/efe:metaworld-0.1.0"
runner = CliRunner()

EFE_TOML = """\
schema_version = "1.3"

[task]
name = "{name}"
description = "Assemble the nut onto the peg."

[metadata]
{task_type}simulator = "metaworldplus"
max_steps = 5

[environment]
cpus = 2
memory_mb = 5120
gpus = 0

[verifier]
timeout_sec = 120.0
"""


def efe_task(
    root: Path,
    *,
    name: str = "metaworldplus/assembly-i00-privileged",
    task_type: bool = True,
    instance: str = "instance.npz",
) -> Path:
    task = root / name.rsplit("/", 1)[-1]
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "solution").mkdir()
    text = EFE_TOML.format(name=name, task_type='task_type = "trajectory"\n' if task_type else "")
    (task / "task.toml").write_text(text)
    (task / "instruction.md").write_text("Assemble the nut onto the peg.")
    (task / "environment" / "Dockerfile").write_text(
        f"ARG X=1\nFROM --platform=linux/amd64 {IMAGE}\nRUN true\n"
    )
    (task / "tests" / "test.sh").write_text("#!/bin/sh\npython /tests/grade.py\n")
    (task / "tests" / instance).write_bytes(b"frozen")
    return task


def test_detects_upstream_efe_tasks_and_never_a_chamber_task(tmp_path: Path) -> None:
    assert is_external_efe_task(efe_task(tmp_path / "a"))
    named = efe_task(tmp_path / "b", name="embodied-first-exam/reach", task_type=False)
    assert is_external_efe_task(named)
    assert not is_external_efe_task(efe_task(tmp_path / "c", task_type=False))
    assert not is_external_efe_task(REPO / "benchmarks" / "metaworld" / "reach")
    assert not is_external_efe_task(tmp_path / "missing")


def test_kind_from_the_frozen_instance_and_image_from_the_dockerfile(tmp_path: Path) -> None:
    assert efe_kind(efe_task(tmp_path / "mw")) == "mw"
    assert efe_kind(efe_task(tmp_path / "lmx", instance="instance.json")) == "lmx"
    with pytest.raises(ValueError, match="no frozen EFE instance"):
        efe_kind(efe_task(tmp_path / "none", instance="other.bin"))
    assert dockerfile_image(efe_task(tmp_path / "img") / "environment" / "Dockerfile") == IMAGE


def test_efe_task_lowers_to_a_world_launch_with_a_packaged_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = efe_task(tmp_path)
    launch = load_task_launch(task)
    assert launch.kind == "world" and launch.external == "efe"
    assert launch.engine_id == "efe-metaworldplus" and launch.max_steps == 5
    assert launch.reward_keys == ("success",) and launch.gpus == 0 and launch.vram_gb == 0.0
    assert launch.instruction == "Assemble the nut onto the peg."
    cmd = list(launch.worker_command)
    assert cmd[:3] == ["docker", "run", "-i"] and "--network" in cmd
    assert cmd[cmd.index("--network") + 1] == "none"
    assert cmd[cmd.index("--memory") + 1] == "5120m" and cmd[cmd.index("--cpus") + 1] == "2"
    assert f"{task.resolve() / 'tests'}:/tests:ro" in cmd
    assert any(a.endswith(":/chamber/py/chamber:ro") for a in cmd)
    tag = efe_image_tag(task)  # the task's own environment/ image, never the bare FROM
    assert tag.startswith("chamber-efe-assembly-i00-privileged:") and IMAGE not in cmd
    assert cmd[cmd.index(tag) :] == [
        tag, "python", "-m", WORKER_MODULE, "--kind", "mw", "--tests", "/tests",
    ]  # fmt: skip
    assert "scripts" not in " ".join(cmd)
    spec = WorkerSpec.from_task(task)
    assert spec.command == launch.worker_command and spec.engine == "efe-metaworldplus"
    assert spec.gpus == 0 and spec.sandbox == "docker" and spec.warm_reset
    monkeypatch.setenv("CHAMBER_EFE_IMAGE", "efe-bench/mw-verifier")
    assert "efe-bench/mw-verifier" in load_task_launch(task).worker_command


def test_chamber_run_mode_rl_print_config_plans_an_efe_task(tmp_path: Path) -> None:
    task = efe_task(tmp_path)
    out = runner.invoke(app, ["run", "-p", str(task), "--mode", "rl", "--print-config"])
    assert out.exit_code == 0, out.output
    row = json.loads(out.output)["plan"]["tasks"][0]
    assert row["external"] == "efe" and row["kind"] == "world"
    assert row["image"] == efe_image_tag(task)
    assert row["engine"] == "efe-metaworldplus" and row["max_steps"] == 5
    assert WORKER_MODULE in row["command"]


def test_print_config_with_dash_a_mini_swe_agent_on_an_efe_task_boots_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = efe_task(tmp_path / "tasks")
    monkeypatch.chdir(tmp_path)
    out = runner.invoke(app, [
        "run", "-p", str(task), "--mode", "rl", "-a", "mini-swe-agent", "--calibrate-vram",
        "--policy-url", "http://127.0.0.1:18080/v1", "-m", "Qwen/Qwen3.5-2B", "-k", "16",
        "--print-config",
    ])  # fmt: skip
    assert out.exit_code == 0, out.output
    payload = json.loads(out.output)
    config = payload["config"]
    assert (config["policy"], config["policy_model"], config["episodes"]) == (
        "mini-swe-agent", "Qwen/Qwen3.5-2B", 16,
    )  # fmt: skip
    assert config["calibrate_vram"] is True
    (row,) = payload["plan"]["tasks"]
    assert row["external"] == "efe" and row["kind"] == "world"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["tasks"]  # no jobs/, nothing booted


def test_the_worker_module_imports_without_the_efe_tooling() -> None:
    out = subprocess.run(
        [sys.executable, "-m", WORKER_MODULE, "--help"],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(REPO / "src"), "PATH": "/usr/bin:/bin"},
    )
    assert out.returncode == 0, out.stderr
    assert "--kind" in out.stdout


def test_the_adapter_and_worker_import_no_harbor_skyrl_numpy_or_torch() -> None:
    code = (
        "import sys, chamber.rollout.external_efe, chamber.rollout.workers.efe\n"
        "from chamber.rollout import is_external_efe_task, load_task_launch, run_build_episode\n"
        "roots = ('harbor', 'skyrl', 'skycap', 'numpy', 'torch')\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in roots]\n"
        "assert not bad, bad\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO)
    assert out.returncode == 0, out.stderr


FAKE_MW_TOOL = '''
"""A stand-in for EFE's `mw_tool` (the API `chamber.rollout.workers.efe` uses)."""
import hashlib
import numpy as np

N = 4
MAX_STEPS = 5
ACTION_NAMES = ("dx", "dy", "dz", "grip")


def integration(env):
    return np.concatenate([env.data.qpos, env.data.qvel])


class _Data:
    def __init__(self):
        self.qpos = np.zeros(3)
        self.qvel = np.zeros(3)
        self.mocap_pos = np.zeros((1, 3))


class _Env:
    def __init__(self):
        self.tcp_center = np.zeros(3)
        self.data = _Data()


class Session:
    def __init__(self, path):
        assert str(path).endswith("instance.npz"), path
        self.inst = {"text": "push right"}
        self.instance_sha = "sha-frozen"
        self.env = _Env()
        self.reset()

    def reset(self):
        self.actions, self.reward = [], 0.0
        self.env.tcp_center[:] = 0.0
        self.info = {"success": False}
        return {"reward": 0.0}

    def step(self, action):
        self.actions.append(list(action))
        self.env.tcp_center += np.asarray(action[:3], dtype=float) * 0.1
        self.reward = float(self.env.tcp_center[0])
        self.info = {"success": self.reward >= 0.2 - 1e-9}
        return {"reward": self.reward, "success": self.info["success"]}

    def state_sha(self):
        return hashlib.sha256(self.env.tcp_center.tobytes()).hexdigest()

    def render(self, camera, size):
        return np.zeros((size[1], size[0], 3), dtype=np.uint8)

    def proprio(self):
        return self.env.tcp_center.copy()

    def close(self):
        pass
'''


def test_the_packaged_worker_serves_a_warm_efe_world_through_the_pool(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    task = efe_task(tmp_path / "tasks")
    tool = tmp_path / "tool"
    tool.mkdir()
    (tool / "mw_tool.py").write_text(textwrap.dedent(FAKE_MW_TOOL))
    launch = load_task_launch(task)
    kind = launch.worker_command[launch.worker_command.index("--kind") + 1]
    # The launch's own worker argv, run here instead of inside `docker run`.
    local = (sys.executable, "-m", WORKER_MODULE, "--kind", kind, "--tests", str(task / "tests"))
    local += ("--width", "32", "--height", "24")
    spec = WorkerSpec.from_task(
        task, command=local, env={"PYTHONPATH": f"{REPO / 'src'}:{tool}", "LP_NUM_THREADS": "0"}
    )

    async def main() -> tuple[list[float], bool, bool, int]:
        pool = WarmWorldPool(spec, subprocess_worker_factory(), GpuPool([]), size=1)
        try:
            successes, rewards = [], []
            for seed in (0, 0):  # Two episodes on one warm worker.
                slot = await pool.acquire(RolloutRequest(task_dir=str(task), seed=seed))
                try:
                    obs = await slot.worker.reset(seed, {})
                    assert obs["instruction"] == "push right" and obs["action_dim"] == 4
                    assert getattr(obs["front"], "shape", None) == (24, 32, 3)
                    for _ in range(2):
                        res = await slot.worker.step([1.0, 0.0, 0.0, 0.0])
                    verdict = await slot.worker.verify()
                    rewards.append(verdict.reward)
                    successes.append(bool(res.info["success"]) and verdict.success)
                finally:
                    await pool.release(slot)
            return rewards, all(successes), True, pool.summary()["boots"]
        finally:
            await pool.close()

    rewards, ok, _, boots = asyncio.run(main())
    assert rewards == [1.0, 1.0] and ok and boots == 1


def test_worker_pythonpath_keeps_the_task_images_tooling_dir(tmp_path):
    from chamber.rollout.external_efe import dockerfile_pythonpath, worker_command

    df = tmp_path / "Dockerfile"
    df.write_text("FROM base\nCOPY mw_tool.py /opt/tools/mw_tool.py\nENV PYTHONPATH=/opt/tools\n")
    assert dockerfile_pythonpath(df) == "/opt/tools"
    assert dockerfile_pythonpath(tmp_path / "missing") is None
    argv = worker_command(tmp_path, kind="mw", image="img", pythonpath="/opt/tools")
    assert "PYTHONPATH=/chamber/py:/opt/tools" in argv
    assert "PYTHONPATH=/chamber/py" in worker_command(tmp_path, kind="mw", image="img")


def test_bridge_floats_decode_numpy_free_wire_arrays():
    import struct

    from chamber.rollout.session_bridge import _floats

    raw = struct.pack("<3f", 0.5, -1.0, 2.0)
    assert _floats({"dtype": "float32", "shape": [3], "data": raw}) == [0.5, -1.0, 2.0]
    assert _floats([1, 2]) == [1.0, 2.0]
    with pytest.raises(ValueError):
        _floats({"dtype": "complex64", "shape": [1], "data": b"\0" * 8})


# --------------------------------------------------------------------------- task image build


class FakeDocker:
    """Records `docker ...` argv; `images` is what `docker image inspect` finds."""

    def __init__(self, images: set[str] | None = None, build_exit: int = 0) -> None:
        self.calls: list[list[str]] = []
        self.images = set(images or ())
        self.build_exit = build_exit

    def __call__(self, argv) -> int:
        argv = list(argv)
        self.calls.append(argv)
        sub = argv[argv.index("docker") + 1 :]
        if sub[:2] == ["image", "inspect"]:
            return 0 if sub[2] in self.images else 1
        if sub[0] == "build":
            if self.build_exit == 0:
                self.images.add(sub[sub.index("-t") + 1])
            return self.build_exit
        raise AssertionError(argv)


@pytest.fixture
def no_image_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CHAMBER_EFE_IMAGE", raising=False)
    monkeypatch.delenv("CHAMBER_EFE_DOCKER", raising=False)


def test_image_tag_is_a_deterministic_hash_of_the_environment_dir(tmp_path, no_image_env):
    a = efe_task(tmp_path / "a")
    b = efe_task(tmp_path / "b")
    tag = efe_image_tag(a)
    assert tag == efe_image_tag(a) == efe_image_tag(b)  # same content, same tag
    repo, digest = tag.split(":")
    assert repo == "chamber-efe-assembly-i00-privileged" and len(digest) == 12
    (b / "environment" / "mw_tool.py").write_text("print('tool')\n")
    assert efe_image_tag(b) != tag  # any build-context change gets a new tag
    assert efe_image(a) == (tag, True)


def test_env_var_override_wins_and_never_builds(tmp_path, monkeypatch, no_image_env):
    task = efe_task(tmp_path)
    monkeypatch.setenv("CHAMBER_EFE_IMAGE", "efe-bench/mw-verifier")
    docker = FakeDocker()
    assert ensure_efe_image(task, runner=docker) == "efe-bench/mw-verifier"
    assert docker.calls == []
    assert "efe-bench/mw-verifier" in load_task_launch(task).worker_command


def test_cached_image_is_reused_without_a_build(tmp_path, no_image_env):
    task = efe_task(tmp_path)
    tag = efe_image_tag(task)
    docker = FakeDocker(images={tag})
    logs: list[str] = []
    assert ensure_efe_image(task, runner=docker, log=logs.append) == tag
    assert docker.calls == [["docker", "image", "inspect", tag]] and logs == []


def test_cache_miss_builds_the_environment_dir_under_the_tag(tmp_path, no_image_env):
    task = efe_task(tmp_path)
    tag = efe_image_tag(task)
    docker = FakeDocker()
    logs: list[str] = []
    assert ensure_efe_image(task, runner=docker, docker="sudo docker", log=logs.append) == tag
    assert docker.calls == [
        ["sudo", "docker", "image", "inspect", tag],
        ["sudo", "docker", "build", "-t", tag, str((task / "environment").resolve())],
    ]
    assert logs and tag in logs[0]
    docker.calls.clear()
    assert ensure_efe_image(task, runner=docker) == tag  # second run: a cache hit
    assert docker.calls == [["docker", "image", "inspect", tag]]
    with pytest.raises(RuntimeError, match="docker build"):
        ensure_efe_image(efe_task(tmp_path / "x", name="other/x"), runner=FakeDocker(build_exit=2))


def test_no_dockerfile_falls_back_to_docker_image_or_fails(tmp_path, no_image_env):
    task = efe_task(tmp_path)
    (task / "environment" / "Dockerfile").unlink()
    with pytest.raises(ValueError, match="no EFE image"):
        load_task_launch(task)
    toml = task / "task.toml"
    toml.write_text(toml.read_text().replace("gpus = 0", f'gpus = 0\ndocker_image = "{IMAGE}"'))
    docker = FakeDocker()
    assert ensure_efe_image(task, runner=docker) == IMAGE and docker.calls == []
    cmd = list(load_task_launch(task).worker_command)
    assert cmd[cmd.index(IMAGE) + 1 : cmd.index(IMAGE) + 3] == ["python", "-m"]


def test_rollout_builds_the_efe_image_before_booting_workers(tmp_path, monkeypatch, no_image_env):
    from chamber.cli import rollout as rollout_cli

    task = efe_task(tmp_path)
    seen: list[str] = []
    monkeypatch.setattr(external_efe, "ensure_efe_image", lambda t, **kw: seen.append(str(t)))

    async def fake_world_rollout(worlds, opts):
        assert seen == [str(task)]  # built before the warm pool starts
        return {"stats": None, "out": str(opts["out"])}

    monkeypatch.setattr(rollout_cli, "run_world_rollout", fake_world_rollout)
    payload = asyncio.run(rollout_cli.run_rollout([task], {"out": tmp_path / "out"}))
    assert payload["out"] == str(tmp_path / "out") and seen == [str(task)]
