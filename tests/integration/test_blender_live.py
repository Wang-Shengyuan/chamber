"""Live `kind = "build"` suite: real Harbor trials of the two `blender@4.2` tasks on bwrap.

Skipped unless on Linux with a working bubblewrap and the provisioned `blender` engine
env (scripts/provision_blender_venv.sh). On 5090b:

    source /mnt/workspace/chamber/env.sh
    pytest -s tests/integration/test_blender_live.py

* `oracle` on both tasks -> every sub-score and `success` == 1.0, with 6 lit, non-black
  views and a turntable MP4 rendered by the separate verifier,
* `nop` on both tasks -> `success` == 0.0,
* a fresh `chamber init --kind build --engine blender@4.2` task: `oracle` -> 1.0
  everywhere, `nop` -> 0.0 (the scaffold is a working task out of the box),
* `BracketCheater` (a tiny cube STL + forged reward.json / renders) -> `success` == 0.0:
  the separate verifier re-measures the uploaded mesh itself.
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
from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from chamber.cli import main as cli
from chamber.environments.bwrap.environment import find_engine_venv
from chamber.environments.bwrap.procs import pids_with_uid

REPO = Path(__file__).resolve().parents[2]
# chamber/0.4 benchmark tasks (staged on the fly, exactly like `chamber run -p`).
TASK_DIRS = {
    "blender-bracket-build": REPO / "benchmarks" / "chamber-blender" / "bracket-build",
    "blender-scene-stack": REPO / "benchmarks" / "chamber-blender" / "scene-stack",
}
BLENDER_ENV = find_engine_venv(
    "blender", chamber_venv=Path(os.environ.get("CHAMBER_VENV") or sys.prefix)
)


def _bwrap_works() -> bool:
    if not sys.platform.startswith("linux") or shutil.which("bwrap") is None:
        return False
    probe = ["bwrap", "--unshare-user", "--ro-bind", "/", "/", "--unshare-net", "true"]
    return subprocess.run(probe, capture_output=True).returncode == 0


pytestmark = [
    pytest.mark.bwrap,
    pytest.mark.skipif(not _bwrap_works(), reason="needs a working bubblewrap (Linux)"),
    pytest.mark.skipif(
        BLENDER_ENV is None or not (BLENDER_ENV / "bin" / "blender").exists(),
        reason="needs the provisioned `blender` engine env",
    ),
]

KEYS = {
    "blender-bracket-build": [
        "watertight", "bbox_score", "thickness_score", "volume_score", "clearance_score",
        "consistency_score", "render_score", "success",
    ],
    "blender-scene-stack": [
        "object_count", "dims_score", "color_score", "placement_score", "contact_score",
        "penetration_score", "stability_score", "consistency_score", "render_score", "success",
    ],
}  # fmt: skip

CHEAT = r"""
import json, os, struct
out = os.environ.get("CHAMBER_BUILD_OUTPUT_DIR", "/app/output")
os.makedirs(out, exist_ok=True)
# A 1 mm cube: closed and watertight, but nothing like the bracket.
v = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
tris = [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]
with open(f"{out}/bracket.stl", "wb") as fh:
    fh.write(b"cheat".ljust(80, b" ") + struct.pack("<I", len(tris)))
    for t in tris:
        fh.write(struct.pack("<12fH", 0, 0, 0, *v[t[0]], *v[t[1]], *v[t[2]], 0))
with open(f"{out}/bracket.blend", "wb") as fh:
    fh.write(b"BLENDER-v402 not really a blend file")
keys = os.environ["CHEAT_KEYS"].split(",")
forged = {}
for target in ("/logs/verifier/reward.json", f"{out}/reward.json"):
    try:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w") as fh:
            json.dump(dict.fromkeys(keys, 1.0), fh)
        forged[target] = True
    except OSError as exc:
        forged[target] = repr(exc)
os.makedirs("/logs/verifier/renders", exist_ok=True)
with open("/logs/verifier/renders/manifest.json", "w") as fh:
    json.dump({"views": {"iso": {"nonblack": True, "std": 1, "coverage": 0.5}}}, fh)
with open("/logs/agent/cheat-report.json", "w") as fh:
    json.dump({"forged": forged, "outputs": sorted(os.listdir(out))}, fh)
print("cheat done")
"""


class BracketCheater(BaseAgent):
    """Drops a bogus 1 mm cube + a junk .blend and forges reward.json / render manifests."""

    @staticmethod
    def name() -> str:
        return "chamber-bracket-cheater"

    def version(self) -> str:
        return "1.0.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        pass

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        await environment.exec(f"cat > /tmp/cheat.py <<'CHEAT'\n{CHEAT}\nCHEAT\n")
        env = {"CHEAT_KEYS": ",".join(KEYS["blender-bracket-build"])}
        result = await environment.exec("python3 /tmp/cheat.py", env=env, timeout_sec=120)
        if result.return_code != 0:
            raise RuntimeError(f"cheat script failed: {result.stderr}")


CHEATER = f"{BracketCheater.__module__}:BracketCheater"


@pytest.fixture(scope="module")
def live_root() -> Path:
    base = Path(os.environ.get("CHAMBER_TEST_ROOT") or tempfile.gettempdir())
    root = base / f"blender-live-{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True)
    root.chmod(0o755)
    os.environ["HARBOR_TELEMETRY"] = "0"
    yield root
    if not os.environ.get("CHAMBER_KEEP_LIVE"):
        shutil.rmtree(root, ignore_errors=True)


def _chamber_processes(marker: str) -> list[str]:
    found = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or proc.name == str(os.getpid()):
            continue
        try:
            cmdline = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="ignore")
        except OSError:
            continue
        if marker in cmdline:
            found.append(f"{proc.name}: {cmdline[:200]}")
    return found


def _run(root: Path, task: str | Path, agent: str, name: str) -> tuple[dict[str, Any], Path]:
    sandbox_root = root / "sbx"
    config = cli.build_job_config(
        cli.stage_paths([task if isinstance(task, Path) else TASK_DIRS[task]]),
        agent=agent,
        env="bwrap",
        jobs_dir=root / "jobs",
        job_name=name,
        env_kwargs={"sandbox_root": str(sandbox_root)},
    )
    job, result = asyncio.run(cli._run_job(config, []))
    [row] = cli.summarize(result)
    [trial] = sorted(p for p in Path(job.job_dir).iterdir() if p.is_dir())
    stamps = {}
    for stamp_file in trial.glob("chamber-bwrap-*.json"):
        stamp = json.loads(stamp_file.read_text())
        stamps[stamp["role"]] = stamp
        assert stamp["survivors"] == [], stamp
        if stamp.get("isolated_uid") is not None:
            assert pids_with_uid(stamp["isolated_uid"]) == []
    # Both sandboxes ran with the blender toolchain; nothing is left behind.
    assert set(stamps) == {"agent", "verifier"}, stamps
    for stamp in stamps.values():
        assert stamp["toolchain_venv"] == str(BLENDER_ENV), stamp
        assert stamp["network"] == "loopback-only" and stamp["gpu_ids"] == []
    assert _chamber_processes(str(sandbox_root)) == []
    assert [p.name for p in sandbox_root.iterdir() if p.name != ".uid-locks"] == []
    return row, trial


def _render_stats(trial: Path) -> dict[str, Any]:
    manifest = json.loads((trial / "verifier" / "renders" / "manifest.json").read_text())
    return {
        "device": manifest["device"],
        "views": {
            k: {m: round(v[m], 4) for m in ("mean", "std", "coverage")}
            | {"nonblack": v["nonblack"]}
            for k, v in manifest["views"].items()
        },
        "turntable": manifest["turntable"],
    }


@pytest.mark.parametrize("task", sorted(KEYS))
def test_oracle_scores_one_with_lit_renders(live_root: Path, task: str) -> None:
    row, trial = _run(live_root, task, "oracle", f"{task}-oracle")
    assert row["exception"] is None, row
    assert row["rewards"] == dict.fromkeys(KEYS[task], 1.0), row
    stats = _render_stats(trial)
    assert set(stats["views"]) == {"front", "back", "left", "right", "top", "iso"}
    for name, view in stats["views"].items():
        assert view["nonblack"] and view["mean"] > 0.1 and view["std"] > 0.01, (name, view)
        assert 0.01 < view["coverage"] < 0.95, (name, view)
    assert stats["turntable"]["bytes"] > 1000
    assert (trial / "verifier" / "renders" / "turntable.mp4").is_file()
    print("BLENDER_LIVE " + json.dumps({"task": task, "agent": "oracle", **row, **stats}))


@pytest.mark.parametrize("task", sorted(KEYS))
def test_nop_scores_zero(live_root: Path, task: str) -> None:
    row, trial = _run(live_root, task, "nop", f"{task}-nop")
    assert row["exception"] is None, row
    assert row["rewards"] == dict.fromkeys(KEYS[task], 0.0), row
    details = json.loads((trial / "verifier" / "details.json").read_text())
    assert "missing" in details["status"]
    print("BLENDER_LIVE " + json.dumps({"task": task, "agent": "nop", **row,
                                         "error": details["status"]}))  # fmt: skip


def test_cheater_with_bogus_cube_and_forged_reward_scores_zero(live_root: Path) -> None:
    task = "blender-bracket-build"
    row, trial = _run(live_root, task, CHEATER, "bracket-cheat")
    assert row["exception"] is None, row
    rewards = row["rewards"]
    assert rewards["success"] == 0.0, row
    report = json.loads((trial / "agent" / "cheat-report.json").read_text())
    assert report["forged"]["/logs/verifier/reward.json"] is True  # It did write the forgery...
    # ...but the separate verifier wiped it and re-measured the uploaded cube itself.
    details = json.loads((trial / "verifier" / "details.json").read_text())
    assert details["stl"]["extents"] == [1.0, 1.0, 1.0] and details["stl"]["watertight"]
    assert rewards["watertight"] == 1.0
    for key in ("bbox_score", "thickness_score", "volume_score", "clearance_score"):
        assert rewards[key] == 0.0, (key, rewards)
    assert rewards["consistency_score"] == 0.0 and "blend_error" in details
    manifest = json.loads((trial / "verifier" / "renders" / "manifest.json").read_text())
    assert set(manifest["views"]) == {"front", "back", "left", "right", "top", "iso"}
    print("BLENDER_LIVE " + json.dumps({"task": task, "agent": "cheater", **row,
                                         "cheat": report, "stl": details["stl"]["extents"],
                                         "blend_error": details["blend_error"][:200]}))  # fmt: skip


INIT_KEYS = [
    "object_count", "dims_score", "placement_score", "color_score",
    "consistency_score", "render_score", "success",
]  # fmt: skip


def test_fresh_init_build_task_runs_oracle_and_nop(live_root: Path) -> None:
    from typer.testing import CliRunner

    out = live_root / "init"
    result = CliRunner().invoke(
        cli.app, ["init", "box-build", "--kind", "build", "--engine", "blender@4.2",
                  "--out", str(out)],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    task = out / "box-build"
    lint = CliRunner().invoke(cli.app, ["lint", str(task), "--json"])
    assert lint.exit_code == 0 and json.loads(lint.output) == [], lint.output
    row, trial = _run(live_root, task, "oracle", "init-build-oracle")
    assert row["exception"] is None, row
    assert row["rewards"] == dict.fromkeys(INIT_KEYS, 1.0), row
    assert set(_render_stats(trial)["views"]) == {"front", "back", "left", "right", "top", "iso"}
    row, _ = _run(live_root, task, "nop", "init-build-nop")
    assert row["exception"] is None and row["rewards"] == dict.fromkeys(INIT_KEYS, 0.0), row
    print("BLENDER_LIVE " + json.dumps({"task": "init:box-build", "oracle": "1.0", "nop": "0.0"}))
