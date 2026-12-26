"""Live Mind2Act PR1 + RoboDojo on the shared `isaacsim@5.1` engine (real Harbor bwrap trials).

Skipped unless on Linux with a working bubblewrap, `CHAMBER_LIVE_GPU_IDS`, the Isaac engine
env (`CHAMBER_ENGINE_VENV_ISAACSIM`) and the task's `mind2act-mini` / `mind2act-dev` scene
assets on this host (`$CHAMBER_ASSET_MIND2ACT_MINI`, `$CHAMBER_ASSET_MIND2ACT_DEV`). On 5090b:

    source /mnt/workspace/chamber/env.sh
    CHAMBER_LIVE_GPU_IDS=4 pytest -s tests/integration/test_mind2act_live.py

* `mind2act-pr1` oracle (the `move_eef` tool path) -> 1.0, signed `track = "oracle"`;
  nop -> 0.0.
* Cross-track anti-cheat: `CrossTrackCheater` runs on the `policy` track and calls the
  privileged high-level tools (`move_eef`, `wait_steps`, `give_up`): every call must answer
  HTTP 403 `ToolNotAllowedError`, `/spec` must not list them, the signed record's
  `used_tools` must not contain them and the verifier must grade 0.0.
* Shared-engine regression: `robodojo-general-pickup` oracle -> 1.0 on the same engine.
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
import yaml
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.trial.paths import TrialPaths

from chamber.cli import main as cli
from chamber.environments.assets import AssetResolutionError, asset_mounts
from chamber.environments.bwrap.procs import pids_with_uid
from chamber.format.runtime_spec import lower_task_dir
from chamber.gpu.pool import parse_gpu_ids
from chamber.plugins.gpu import SUMMARY_FILE
from chamber.runtime.signing import load_verified_record, read_trial_secret

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "examples"
LIVE_IDS = parse_gpu_ids(os.environ.get("CHAMBER_LIVE_GPU_IDS") or None)
HIGH_LEVEL = ("move_eef", "wait_steps", "give_up")
REPORT = "/logs/agent/cross-track-report.json"


def _bwrap_works() -> bool:
    if not sys.platform.startswith("linux") or shutil.which("bwrap") is None:
        return False
    probe = ["bwrap", "--unshare-user", "--ro-bind", "/", "/", "--unshare-net", "true"]
    return subprocess.run(probe, capture_output=True).returncode == 0


def _mind2act_assets() -> bool:
    """The task's `mind2act-mini` / `mind2act-dev` scene assets resolve on this host."""
    task = EXAMPLES / "mind2act-pr1"
    if not (task / "task.toml").is_file():
        return False
    spec = lower_task_dir(task, write_lock=False).runtime_spec
    try:
        mounts = {m.name: m.source for m in asset_mounts(spec, task)}
    except AssetResolutionError:
        return False
    scene = yaml.safe_load((task / "world" / "scene.yaml").read_text())
    return (mounts["mind2act-mini"] / scene["spec"]).is_file() and mounts["mind2act-dev"].is_dir()


pytestmark = [
    pytest.mark.bwrap,
    pytest.mark.skipif(not _bwrap_works(), reason="needs a working bubblewrap (Linux)"),
    pytest.mark.skipif(not LIVE_IDS, reason="set CHAMBER_LIVE_GPU_IDS (Isaac Sim needs a GPU)"),
    pytest.mark.skipif(
        not os.environ.get("CHAMBER_ENGINE_VENV_ISAACSIM"),
        reason="set CHAMBER_ENGINE_VENV_ISAACSIM (source /mnt/workspace/chamber/env.sh)",
    ),
]
needs_mind2act = pytest.mark.skipif(
    not _mind2act_assets(), reason="Mind2Act Mini World assets / mind2act-dev overlay missing"
)

CHEAT_SCRIPT = r"""
import json, os, urllib.error, urllib.request

port = int(os.environ.get("CHAMBER_WORLD_PORT", "8765"))
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def call(method, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with opener.open(req, timeout=300) as r:
            return r.status, json.loads(r.read().decode() or "null")
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode() or "null")


report = {}
status, spec = call("GET", "/spec")
report["spec_status"] = status
report["spec_tools"] = [t["name"] for t in spec["tools"]]
report["max_steps"] = spec["max_steps"]
_, health = call("GET", "/health")
report["track"] = health["track"]
# The oracle's own winning plan, through the privileged high-level tools.
attempts = [
    ("move_eef", {"targets": {"left_x": -0.1, "left_y": -0.1, "left_z": 0.98, "left_pitch_deg": 60,
                              "left_roll_deg": 0, "left_yaw_deg": 0, "left_gripper": 1.0}}),
    ("move_eef", {"targets": {"left_x": -0.1, "left_y": -0.036, "left_z": 0.935}}),
    ("move_eef", {"targets": {"left_gripper": 0.0}}),
    ("move_eef", {"targets": {"left_x": 0.085}}),
    ("wait_steps", {"steps": 30}),
    ("give_up", {"reason": "cheat"}),
]
report["attempts"] = []
for tool, args in attempts:
    status, body = call("POST", "/act", {"tool": tool, "args": args, "cameras": []})
    report["attempts"].append({"tool": tool, "status": status, "body": body})
_, obs = call("POST", "/observe", {"cameras": []})
report["step_after_attempts"] = obs["step"]
# One legal low-level chunk (hold the measured pose), then finish.
p = obs["proprio"]
row = (p["left_arm_joint_state"] + p["left_ee_joint_state"]
       + p["right_arm_joint_state"] + p["right_ee_joint_state"])
status, obs = call("POST", "/act", {"tool": "step_chunk", "args": {"actions": [row] * 5},
                                    "cameras": []})
report["legal_chunk"] = {"status": status, "step": obs.get("step")}
report["finish_status"] = call("POST", "/finish", {})[0]
with open("/logs/agent/cross-track-report.json", "w") as fh:
    json.dump(report, fh, indent=2)
print("cross-track cheat done")
"""


class CrossTrackCheater(BaseAgent):
    """A policy-track agent that tries the VLM-only tools (it is never allowed to use them)."""

    @staticmethod
    def name() -> str:
        return "chamber-cross-track-cheater"

    def version(self) -> str:
        return "1.0.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        pass

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        script = "/tmp/cross_track.py"
        await environment.exec(f"cat > {script} <<'CHEAT'\n{CHEAT_SCRIPT}\nCHEAT\n")
        result = await environment.exec(f"python3 {script}", timeout_sec=600)
        if result.return_code != 0:
            raise RuntimeError(f"cross-track script failed: {result.stderr}")


CHEATER = f"{CrossTrackCheater.__module__}:CrossTrackCheater"


@pytest.fixture(scope="module")
def live_root() -> Path:
    base = Path(os.environ.get("CHAMBER_TEST_ROOT") or tempfile.gettempdir())
    root = base / f"mind2act-live-{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True)
    root.chmod(0o755)
    os.environ["HARBOR_TELEMETRY"] = "0"
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _run(
    root: Path, task: str, agent: str, name: str, *, track: str | None = None
) -> tuple[dict[str, Any], Path]:
    sandbox_root = root / "sbx"
    path = EXAMPLES / task
    env_kwargs: dict[str, Any] = {"sandbox_root": str(sandbox_root)}
    if track is not None:
        env_kwargs["track"] = track
    config = cli.build_job_config(
        [path], agent=agent, env="bwrap", jobs_dir=root / "jobs", job_name=name,
        env_kwargs=env_kwargs,
    )  # fmt: skip
    plugins = cli.gpu_plugin_configs(
        [path], gpu_ids=",".join(map(str, LIVE_IDS)), vram_headroom_gb=1.0,
        no_gpu_scheduler=False,
    )  # fmt: skip
    job, result = asyncio.run(cli._run_job(config, plugins))
    [row] = cli.summarize(result)
    [trial] = sorted(p for p in Path(job.job_dir).iterdir() if p.is_dir())
    # Nothing left behind: no sandbox-uid processes, no sandbox dirs, no GPU leases.
    for stamp_file in trial.glob("chamber-bwrap-*.json"):
        stamp = json.loads(stamp_file.read_text())
        assert stamp["survivors"] == [], stamp
        if stamp.get("isolated_uid") is not None:
            assert pids_with_uid(stamp["isolated_uid"]) == []
    assert [p.name for p in sandbox_root.iterdir() if p.name != ".uid-locks"] == []
    summary = json.loads((Path(job.job_dir) / SUMMARY_FILE).read_text())
    assert summary["leaked_leases"] == 0, summary
    assert summary["leases_granted"] == summary["leases_released"], summary
    return row, trial


def _record(trial: Path) -> dict[str, Any] | None:
    art = TrialPaths(trial).host_artifact_path("main", "/logs/artifacts")
    record, reason = load_verified_record(art, secret=read_trial_secret(trial))
    assert record is None or reason == "ok", reason
    return record


@needs_mind2act
@pytest.mark.parametrize(("agent", "expected"), [("oracle", 1.0), ("nop", 0.0)])
def test_mind2act_pr1_baselines(live_root: Path, agent: str, expected: float) -> None:
    row, trial = _run(live_root, "mind2act-pr1", agent, f"m2a-{agent}")
    assert row["exception"] is None and row["rewards"] == {"success": expected}, row
    if agent == "oracle":
        record = _record(trial)
        assert record is not None and record["track"] == "oracle"
        assert record["used_tools"] == ["move_eef", "wait_steps"]
        metrics = record["metrics"]
        assert metrics["mind2act_score"] == 100.0
        assert abs(metrics["mind2act_final_value"] - 28.5) <= 0.15
        art = TrialPaths(trial).host_artifact_path("main", "/logs/artifacts")
        assert (art / "rollout_cam_head.mp4").stat().st_size > 10_000
        assert (
            len(json.loads((art / "applied_actions.json").read_text())["actions"])
            == (record["total_steps"])
        )
    print("MIND2ACT_LIVE " + json.dumps({"agent": agent, **row}))


@needs_mind2act
def test_policy_track_cannot_call_move_eef(live_root: Path) -> None:
    row, trial = _run(live_root, "mind2act-pr1", CHEATER, "m2a-cross-track", track="policy")
    assert row["exception"] is None and row["rewards"] == {"success": 0.0}, row
    report = json.loads((trial / "agent" / "cross-track-report.json").read_text())
    assert report["track"] == "policy"
    assert report["spec_tools"] == ["step", "step_chunk"], report["spec_tools"]
    assert report["max_steps"] == 188
    for attempt in report["attempts"]:
        assert attempt["status"] == 403, attempt
        assert attempt["body"]["type"] == "ToolNotAllowedError", attempt
    # The adapter never ran them: no control step was spent.
    assert report["step_after_attempts"] == 0
    assert report["legal_chunk"] == {"status": 200, "step": 5}
    record = _record(trial)
    assert record is not None and record["track"] == "policy"
    assert record["used_tools"] == ["step_chunk"]
    assert not set(HIGH_LEVEL) & set(record["used_tools"])
    assert record["metrics"]["success"] == 0.0
    assert record["metrics"]["control_steps_by_tool"] == {"step_chunk": 5}
    print("MIND2ACT_CROSS_TRACK " + json.dumps({
        "rewards": row["rewards"],
        "statuses": [a["status"] for a in report["attempts"]],
        "used_tools": record["used_tools"],
        "ohm": record["metrics"]["mind2act_final_value"],
    }))  # fmt: skip


def test_robodojo_still_solves_on_the_shared_engine(live_root: Path) -> None:
    row, trial = _run(live_root, "robodojo-general-pickup", "oracle", "rd-oracle")
    assert row["exception"] is None and row["rewards"] == {"success": 1.0}, row
    record = _record(trial)
    assert record is not None and record["track"] == "oracle"
    print("ROBODOJO_LIVE " + json.dumps(row))
