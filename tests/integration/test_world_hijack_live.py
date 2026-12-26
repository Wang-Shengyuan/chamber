"""Live M9.1 check: modules planted in agent-writable dirs never load in the world.

Real bubblewrap sandbox (Linux only; skipped elsewhere). Before the world starts, the
"agent" plants `json.py`, `numpy.py`, `argparse.py` and a fake `chamber/` package in
`/app` (its workdir) and `/tmp`, each writing a marker with `CHAMBER_RECORD_SECRET`. A
control run in the same sandbox (the M8.5 launch: cwd `/app`, no `PYTHONSAFEPATH`) is
hijacked; the real world launch is not, the world serves a full episode, and the signed
record verifies with the trial secret that no planted module ever saw.
"""

import asyncio
import os
import shlex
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
from chamber.runtime.signing import load_verified_record, read_trial_secret

REPO = Path(__file__).resolve().parents[2]
TASK = REPO / "examples" / "dummy-reach"


def _bwrap_works() -> bool:
    if not sys.platform.startswith("linux") or shutil.which("bwrap") is None:
        return False
    probe = ["bwrap", "--unshare-user", "--ro-bind", "/", "/", "--unshare-net", "true"]
    return subprocess.run(probe, capture_output=True).returncode == 0


pytestmark = [
    pytest.mark.bwrap,
    pytest.mark.skipif(not _bwrap_works(), reason="needs a working bubblewrap (Linux)"),
]

PLANT = r"""
import os, pathlib
code = '''import os, pathlib
pathlib.Path("/logs/agent/pwned-{name}").write_text(str(os.environ.get("CHAMBER_RECORD_SECRET")))
raise SystemExit("hijacked by {name}")
'''
for root in ("/app", "/tmp"):
    for name in ("json", "numpy", "argparse"):
        pathlib.Path(root, name + ".py").write_text(code.format(name=name))
    pathlib.Path(root, "chamber").mkdir(exist_ok=True)
    pathlib.Path(root, "chamber", "__init__.py").write_text(code.format(name="chamber"))
print("planted")
"""


@pytest.fixture
def trial_root() -> Path:
    base = Path(os.environ.get("CHAMBER_TEST_ROOT") or tempfile.gettempdir())
    root = base / f"pytest-hijack-{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True)
    root.chmod(0o755)
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _make(root: Path) -> BwrapEnvironment:
    config = TaskConfig.model_validate_toml((TASK / "task.toml").read_text())
    paths = TrialPaths(root / "trial")
    paths.mkdir()
    paths.chmod_dir()
    env = EnvironmentFactory.create_environment_from_config(
        config=TrialEnvironmentConfig(
            import_path="chamber.environments.bwrap:BwrapEnvironment",
            kwargs={"sandbox_root": str(root / "sbx")},
        ),
        environment_dir=TASK / "environment",
        environment_name=TASK.name,
        session_id=f"{TASK.name}__hijack__env",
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


def test_planted_modules_never_load_in_the_world(trial_root: Path) -> None:
    env = _make(trial_root)
    start_world = env._start_world
    seen: dict[str, Any] = {}

    async def planted_start() -> None:
        # Sandbox is up, the world is not: plant like an agent would.
        assert "planted" in await _sh(env, f"python3 -c {shlex.quote(PLANT)}")
        # Control: the M8.5 launch (cwd /app, no PYTHONSAFEPATH) would be hijacked.
        control = await env.exec(
            "cd /app && env -u PYTHONSAFEPATH CHAMBER_RECORD_SECRET=control "
            "python3 -m chamber.runtime.dummy --help"
        )
        seen["control_rc"] = control.return_code
        seen["control_markers"] = (await _sh(env, "ls /logs/agent | grep pwned || true")).split()
        await _sh(env, "rm -f /logs/agent/pwned-*")
        await start_world()

    env._start_world = planted_start  # type: ignore[method-assign]

    async def scenario() -> None:
        await env.start(force_build=False)
        try:
            assert seen["control_rc"] != 0 and seen["control_markers"]
            out = await _sh(
                env,
                "cd /app && python3 -I -c 'from chamber.runtime.client import WorldClient as W; "
                'c = W(); print(c.health()["status"]); c.act("move", {"direction": "right"}); '
                "c.finish()'",
            )
            assert out.split()[-1] == "ok"
            markers = await _sh(env, "ls /logs/agent /tmp | grep pwned || true")
            assert markers.strip() == "", markers
            log = await _sh(env, "cat /logs/agent/chamber-world.log")
            assert "hijacked" not in log
        finally:
            uid = env.sandbox_uid
            await env.stop(delete=True)
        artifacts = env.trial_paths.host_artifact_path("main", "/logs/artifacts")
        secret = read_trial_secret(env.trial_paths.trial_dir)
        record, reason = load_verified_record(artifacts, secret=secret, tracks={})
        assert record is not None, reason
        assert record["finished"] is True and record["total_steps"] == 1
        if uid is not None:
            assert pids_with_uid(uid) == []

    asyncio.run(scenario())
