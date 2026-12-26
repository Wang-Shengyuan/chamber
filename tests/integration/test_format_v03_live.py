"""Live chamber/0.3 trials under real bubblewrap (Linux only, CPU only).

* `examples/custom-box-push`: the task-local `world/world.py:BoxPushWorld` entry is imported
  from the read-only `/chamber/task/world` mount by the world process (`PYTHONSAFEPATH=1`,
  nothing added to `sys.path`); oracle -> 1.0, nop -> 0.0.
* `examples/dummy-reach`: the `kit:dummy/DummyWorld` entry through `world_main`; oracle -> 1.0.

On 5090b:

    source /mnt/workspace/chamber/env.sh
    pytest -s tests/integration/test_format_v03_live.py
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
from harbor.models.trial.paths import TrialPaths

from chamber.cli import main as cli
from chamber.environments.bwrap.procs import pids_with_uid
from chamber.runtime.signing import load_verified_record, read_trial_secret

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "examples"


def _bwrap_works() -> bool:
    if not sys.platform.startswith("linux") or shutil.which("bwrap") is None:
        return False
    probe = ["bwrap", "--unshare-user", "--ro-bind", "/", "/", "--unshare-net", "true"]
    return subprocess.run(probe, capture_output=True).returncode == 0


pytestmark = [
    pytest.mark.bwrap,
    pytest.mark.skipif(not _bwrap_works(), reason="needs a working bubblewrap (Linux)"),
]


@pytest.fixture(scope="module")
def live_root() -> Path:
    base = Path(os.environ.get("CHAMBER_TEST_ROOT") or tempfile.gettempdir())
    root = base / f"v03-live-{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True)
    root.chmod(0o755)
    os.environ["HARBOR_TELEMETRY"] = "0"
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _run(root: Path, task: str, agent: str, name: str) -> tuple[dict[str, Any], Path]:
    sandbox_root = root / "sbx"
    config = cli.build_job_config(
        [EXAMPLES / task], agent=agent, env="bwrap", jobs_dir=root / "jobs", job_name=name,
        env_kwargs={"sandbox_root": str(sandbox_root)},
    )  # fmt: skip
    job, result = asyncio.run(cli._run_job(config, []))
    [row] = cli.summarize(result)
    [trial] = sorted(p for p in Path(job.job_dir).iterdir() if p.is_dir())
    for stamp_file in trial.glob("chamber-bwrap-*.json"):
        stamp = json.loads(stamp_file.read_text())
        assert stamp["survivors"] == [], stamp
        if stamp.get("isolated_uid") is not None:
            assert pids_with_uid(stamp["isolated_uid"]) == []
    assert [p.name for p in sandbox_root.iterdir() if p.name != ".uid-locks"] == []
    return row, trial


def _record(trial: Path) -> dict[str, Any] | None:
    art = TrialPaths(trial).host_artifact_path("main", "/logs/artifacts")
    record, reason = load_verified_record(art, secret=read_trial_secret(trial))
    assert record is None or reason == "ok", reason
    return record


@pytest.mark.parametrize(("agent", "expected"), [("oracle", 1.0), ("nop", 0.0)])
def test_task_local_world_py_entry(live_root: Path, agent: str, expected: float) -> None:
    row, trial = _run(live_root, "custom-box-push", agent, f"box-{agent}")
    assert row["exception"] is None and row["rewards"] == {"success": expected}, row
    record = _record(trial)
    if agent == "oracle":
        assert record is not None and record["world_id"] == "custom/box-push"
        assert record["track"] == "oracle" and record["used_tools"] == ["step_chunk"]
        assert record["metrics"]["final_distance"] <= record["metrics"]["goal_tol"]
        log = (trial / "agent" / "chamber-world.log").read_text()
        assert "adapter=world/world.py:BoxPushWorld" in log
    else:
        assert record is None
    print("V03_LIVE " + json.dumps({"task": "custom-box-push", "agent": agent, **row}))


def test_kit_entry_runs_dummy_reach(live_root: Path) -> None:
    row, trial = _run(live_root, "dummy-reach", "oracle", "dummy-kit-oracle")
    assert row["exception"] is None and row["rewards"] == {"success": 1.0, "progress": 1.0}
    log = (trial / "agent" / "chamber-world.log").read_text()
    assert "adapter=kit:dummy/DummyWorld" in log
    print("V03_LIVE " + json.dumps({"task": "dummy-reach", "agent": "oracle", **row}))
