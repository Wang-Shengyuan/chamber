"""Live `BwrapEnvironment` tests: real bubblewrap sandboxes (Linux only).

Skipped unless `bwrap` can create a user namespace here. On 5090b:
`CHAMBER_BWRAP_ROOT=/mnt/workspace/chamber/trials CHAMBER_TEST_ROOT=... uv run pytest -m bwrap`.
"""

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

import pytest
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.config import NetworkMode, NetworkPolicy, TaskConfig
from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from chamber.environments.bwrap import BwrapEnvironment
from chamber.environments.bwrap.procs import pids_with_uid

IMPORT_PATH = "chamber.environments.bwrap:BwrapEnvironment"


def _bwrap_works() -> bool:
    if not sys.platform.startswith("linux") or shutil.which("bwrap") is None:
        return False
    probe = ["bwrap", "--unshare-user", "--ro-bind", "/", "/", "--unshare-net", "true"]
    return subprocess.run(probe, capture_output=True).returncode == 0


pytestmark = [
    pytest.mark.bwrap,
    pytest.mark.skipif(not _bwrap_works(), reason="needs a working bubblewrap (Linux)"),
]


@pytest.fixture
def trial_root() -> Path:
    base = Path(os.environ.get("CHAMBER_TEST_ROOT") or tempfile.gettempdir())
    root = base / f"pytest-{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True)
    root.chmod(0o755)
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _make(task: Path, root: Path, env_dir: Path | None = None, **kw: Any) -> BwrapEnvironment:
    config = TaskConfig.model_validate_toml((task / "task.toml").read_text())
    paths = TrialPaths(root / "trial")
    paths.mkdir()
    paths.chmod_dir()
    kw.setdefault("sandbox_root", str(root / "sbx"))
    env = EnvironmentFactory.create_environment_from_config(
        config=TrialEnvironmentConfig(import_path=IMPORT_PATH, kwargs=kw),
        environment_dir=env_dir or task / "environment",
        environment_name=task.name,
        session_id=f"{task.name}__live__env",
        trial_paths=paths,
        task_env_config=config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
    )
    assert isinstance(env, BwrapEnvironment)
    return env


async def _sh(env: BwrapEnvironment, cmd: str, **kw: Any) -> str:
    result = await env.exec(cmd, **kw)
    assert result.return_code == 0, (cmd, result.stdout, result.stderr)
    return result.stdout or ""


def test_agent_sandbox_lifecycle(example_task: Path, trial_root: Path, tmp_path: Path) -> None:
    env = _make(example_task, trial_root)

    async def scenario() -> None:
        await env.start(force_build=False)
        try:
            # The world is up before start() returns, on the sandbox's own loopback.
            out = await _sh(
                env,
                "python3 -c 'from chamber.runtime.client import WorldClient as W; "
                'c = W(); print(c.health()["status"], c.spec().world_id)\'',
            )
            assert out.split() == ["ok", "dummy/grid-reach"]
            assert (await _sh(env, "echo $CHAMBER_WORLD_PORT $CHAMBER_DEV_ONLY")).split() == [
                "8765",
                "1",
            ]
            # State persists across exec calls; the rootfs is read-only.
            await _sh(env, "echo hello > /app/state && mkdir -p /tmp/x")
            assert await _sh(env, "cat /app/state") == "hello\n"
            ro = await env.exec("touch /usr/chamber-ro-test")
            assert ro.return_code != 0
            # No internet: only loopback exists.
            net = await env.exec(
                "python3 -c 'import socket; socket.create_connection((\"1.1.1.1\", 80), 3)'"
            )
            assert net.return_code != 0
            # Uploads/downloads round-trip through /xfer and /ctl/outbox.
            src = tmp_path / "up"
            (src / "sub").mkdir(parents=True)
            (src / "sub" / "a.txt").write_text("A")
            # No /solution exists until an OracleAgent-style upload creates it.
            assert (await env.exec("test -e /solution")).return_code != 0
            await env.upload_dir(src, "/solution")
            assert await _sh(env, "cat /solution/sub/a.txt") == "A"
            await env.download_dir("/solution", tmp_path / "down")
            assert (tmp_path / "down" / "sub" / "a.txt").read_text() == "A"
            await env.download_file("/app/state", tmp_path / "state.txt")
            assert (tmp_path / "state.txt").read_text() == "hello\n"
            # A backgrounded process survives across execs until stop().
            await _sh(env, "nohup sleep 600 >/dev/null 2>&1 & echo $! > /tmp/bg.pid")
            if env.sandbox_uid is not None:
                # Dedicated uid: host root processes are out of reach.
                kill = await env.exec("kill -0 1")
                assert kill.return_code != 0
                assert len(pids_with_uid(env.sandbox_uid)) >= 3
            await _sh(
                env,
                "python3 -c 'from chamber.runtime.client import WorldClient as W; "
                'W().act("move", {"direction": "right"}); W().finish()\'',
            )
        finally:
            uid = env.sandbox_uid
            await env.stop(delete=True)
        artifacts = env.trial_paths.host_artifact_path("main", "/logs/artifacts")
        record = json.loads((artifacts / "episode_record.json").read_text())
        assert record["finished"] is True and record["total_steps"] == 1
        assert list((artifacts / "keyframes").glob("*.png"))
        stamp = json.loads((env.trial_paths.trial_dir / "chamber-bwrap-agent.json").read_text())
        assert stamp["dev_only"] is True and stamp["survivors"] == []
        assert stamp["world"]["address"] == "127.0.0.1:8765"
        if uid is not None:
            assert pids_with_uid(uid) == []
            assert artifacts.stat().st_uid == os.getuid()  # Ownership handed back.

    asyncio.run(scenario())
    leftovers = [p.name for p in (trial_root / "sbx").iterdir() if p.name != ".uid-locks"]
    assert leftovers == []  # The sandbox dir is deleted on stop(delete=True).


def test_verifier_sandbox_bakes_tests_dir(example_task: Path, trial_root: Path) -> None:
    env = _make(example_task, trial_root, env_dir=example_task / "tests")

    async def scenario() -> str:
        await env.start(force_build=False)
        try:
            await _sh(env, "bash /tests/test.sh")
            return await _sh(env, "cat /logs/verifier/reward.json")
        finally:
            await env.stop(delete=True)

    assert json.loads(asyncio.run(scenario())) == {"success": 0.0, "progress": 0.0}


@pytest.mark.skipif(
    not os.environ.get("CHAMBER_TEST_GPU") or not Path("/dev/nvidiactl").exists(),
    reason="set CHAMBER_TEST_GPU=<host index> on a GPU host",
)
def test_hard_gpu_pinning(example_task: Path, trial_root: Path) -> None:
    gpu = int(os.environ["CHAMBER_TEST_GPU"])
    env = _make(example_task, trial_root, env_dir=example_task / "tests", pinned_gpu_ids=[gpu])
    env.task_env_config.gpus = 1

    async def scenario() -> str:
        await env.start(force_build=False)
        try:
            return await _sh(env, "nvidia-smi -L; echo CVD=$CUDA_VISIBLE_DEVICES")
        finally:
            await env.stop(delete=True)

    out = asyncio.run(scenario())
    lines = [line for line in out.splitlines() if line.startswith("GPU ")]
    assert len(lines) == 1 and lines[0].startswith("GPU 0:")
    assert "CVD=0" in out
