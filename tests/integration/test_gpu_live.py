"""Live multi-GPU admission control: a real Harbor job of GPU-pinned bwrap trials.

Skipped unless on Linux with a working bubblewrap and `CHAMBER_LIVE_GPU_IDS`
set to two (or more) host GPU indices. On 5090b:

    source /mnt/workspace/chamber/env.sh
    CHAMBER_LIVE_GPU_IDS=0,7 pytest tests/integration/test_gpu_live.py

Four trials of a 1-GPU x 4 GB task run with `n_concurrent=4` on a 2-GPU pool
capped at 6 GB per card, so only one trial fits per GPU: `GpuSlotPlugin` must
admit two at a time. Each trial's oracle first records what the sandbox sees
(`nvidia-smi -L`, `CUDA_VISIBLE_DEVICES`, `CHAMBER_HOST_GPU`) and holds its GPU
for a few seconds, then solves the task.
"""

import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import uuid
from pathlib import Path

import pytest
import tomli_w

from chamber.cli import main as cli
from chamber.environments.bwrap.procs import pids_with_uid
from chamber.format.build import build_task_dir
from chamber.gpu.pool import parse_gpu_ids, parse_nvidia_smi
from chamber.plugins.gpu import SUMMARY_FILE, TRIAL_LEASE_FILE

LIVE_IDS = parse_gpu_ids(os.environ.get("CHAMBER_LIVE_GPU_IDS") or None)
VRAM_PER_TRIAL_GB = 4.0
CAP_PER_GPU_GB = 6.0  # < 2 x 4 GB: one trial per GPU.
HOLD_S = 4
N_TRIALS = 4

PROBE = f"""\
python3 - <<'PROBE'
import json, os, subprocess, time
start = time.time()
smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
time.sleep({HOLD_S})
json.dump({{
    "start": start,
    "end": time.time(),
    "smi_rc": smi.returncode,
    "smi": smi.stdout,
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    "host_gpu": os.environ.get("CHAMBER_HOST_GPU"),
    "host_gpu_uuids": os.environ.get("CHAMBER_HOST_GPU_UUIDS"),
}}, open("/logs/agent/gpu-probe.json", "w"))
PROBE
"""


def _bwrap_works() -> bool:
    if not sys.platform.startswith("linux") or shutil.which("bwrap") is None:
        return False
    probe = ["bwrap", "--unshare-user", "--ro-bind", "/", "/", "--unshare-net", "true"]
    return subprocess.run(probe, capture_output=True).returncode == 0


pytestmark = [
    pytest.mark.bwrap,
    pytest.mark.skipif(
        LIVE_IDS is None or len(LIVE_IDS) < 2 or not _bwrap_works(),
        reason="set CHAMBER_LIVE_GPU_IDS=<a>,<b> on a Linux GPU host with bubblewrap",
    ),
]


@pytest.fixture
def live_root() -> Path:
    base = Path(os.environ.get("CHAMBER_TEST_ROOT") or tempfile.gettempdir())
    root = base / f"gpu-live-{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True)
    root.chmod(0o755)
    yield root
    shutil.rmtree(root, ignore_errors=True)


def _gpu_task(root: Path, example_task: Path) -> Path:
    task = root / "gpu-reach"
    shutil.copytree(example_task, task)
    data = tomllib.loads((task / "task.toml").read_text())
    data["metadata"]["chamber"]["resources"].update(gpus=1, vram_gb=VRAM_PER_TRIAL_GB)
    (task / "task.toml").write_text(tomli_w.dumps(data))
    build_task_dir(task)
    solve = task / "solution" / "solve.sh"
    lines = solve.read_text().splitlines(keepends=True)
    at = next(i for i, line in enumerate(lines) if line.startswith("exec python3"))
    solve.write_text("".join(lines[:at]) + PROBE + "".join(lines[at:]))
    for path in [root, *root.rglob("*")]:
        path.chmod(path.stat().st_mode | 0o755 if path.is_dir() else path.stat().st_mode | 0o644)
    return task


def _host_uuids() -> dict[int, str]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.total,memory.used",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    return {index: gpu_uuid for index, gpu_uuid, _t, _u in parse_nvidia_smi(out)}


def _max_overlap(intervals: list[tuple[float, float, str]]) -> tuple[int, list[set[str]]]:
    events = sorted([(s, 1, n) for s, _e, n in intervals] + [(e, -1, n) for _s, e, n in intervals])
    active: set[str] = set()
    peak, groups = 0, []
    for _t, delta, name in events:
        if delta < 0:
            active.discard(name)
            continue
        active.add(name)
        groups.append(set(active))
        peak = max(peak, len(active))
    return peak, groups


def _chamber_processes(marker: str) -> list[str]:
    found = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            cmdline = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="ignore")
        except OSError:
            continue
        if marker in cmdline and str(os.getpid()) != proc.name:
            found.append(f"{proc.name}: {cmdline[:200]}")
    return found


def test_four_trials_on_two_gpus_admit_two_at_a_time(example_task: Path, live_root: Path):
    os.environ["HARBOR_TELEMETRY"] = "0"
    gpu_ids = LIVE_IDS[:2]
    task = _gpu_task(live_root, example_task)
    sandbox_root = live_root / "sbx"
    config = cli.build_job_config(
        [task],
        agent="oracle",
        env="bwrap",
        jobs_dir=live_root / "jobs",
        job_name="gpu-live",
        n_concurrent=N_TRIALS,
        n_attempts=N_TRIALS,
        env_kwargs={"sandbox_root": str(sandbox_root)},
    )
    [plugin] = cli.gpu_plugin_configs(
        [task], gpu_ids=",".join(map(str, gpu_ids)), vram_headroom_gb=1.0, no_gpu_scheduler=False
    )
    plugin.kwargs["max_vram_per_gpu_gb"] = CAP_PER_GPU_GB
    job, result = asyncio.run(cli._run_job(config, [plugin]))

    rows = cli.summarize(result)
    report: dict[str, object] = {"rows": rows}
    assert len(rows) == N_TRIALS
    assert all(row["exception"] is None for row in rows), rows
    assert all(row["rewards"] == {"success": 1.0, "progress": 1.0} for row in rows), rows

    summary = json.loads((Path(job.job_dir) / SUMMARY_FILE).read_text())
    report["scheduler"] = {k: v for k, v in summary.items() if k != "trials"}
    assert summary["leases_granted"] == N_TRIALS
    assert summary["leases_released"] == N_TRIALS
    assert summary["leaked_leases"] == 0
    assert summary["peak_concurrent_trials"] == 2
    assert summary["peak_gpus_in_use"] == 2
    assert summary["waited"] == 2

    host_uuids = _host_uuids()
    intervals, probes, uids = [], {}, []
    for trial_dir in sorted(p for p in Path(job.job_dir).iterdir() if p.is_dir()):
        probe = json.loads((trial_dir / "agent" / "gpu-probe.json").read_text())
        lease = json.loads((trial_dir / TRIAL_LEASE_FILE).read_text())
        stamp = json.loads((trial_dir / "chamber-bwrap-agent.json").read_text())
        [host_gpu] = lease[0]["gpu_indices"]
        visible = [line for line in probe["smi"].splitlines() if line.startswith("GPU ")]
        # Hard pin: the sandbox sees exactly its one leased GPU, as device 0.
        assert probe["smi_rc"] == 0 and len(visible) == 1, probe
        assert visible[0].startswith("GPU 0:") and host_uuids[host_gpu] in visible[0], probe
        assert probe["cuda_visible_devices"] == "0"
        assert probe["host_gpu"] == str(host_gpu)
        assert probe["host_gpu_uuids"] == host_uuids[host_gpu]
        assert stamp["gpu_ids"] == [host_gpu] and stamp["gpu_lease"]["owned_by"] == "plugin"
        assert stamp["survivors"] == []
        uids.append(stamp["isolated_uid"])
        intervals.append((probe["start"], probe["end"], trial_dir.name))
        probes[trial_dir.name] = {"host_gpu": host_gpu, "uuid": host_uuids[host_gpu],
                                  "visible": visible[0], "wait_s": lease[0]["wait_s"]}  # fmt: skip
    report["trials"] = probes
    assert len(intervals) == N_TRIALS
    peak, groups = _max_overlap(intervals)
    report["max_simultaneous_probes"] = peak
    assert peak == 2, intervals
    for group in groups:
        uuids = [probes[name]["uuid"] for name in group]
        assert len(uuids) == len(set(uuids)), (group, probes)  # Concurrent pair: distinct GPUs.
    assert {p["uuid"] for p in probes.values()} == {host_uuids[i] for i in gpu_ids}

    # Nothing left behind: no sandbox-uid processes, no bwrap holders, no sandbox dirs.
    for uid in uids:
        if uid is not None:
            assert pids_with_uid(uid) == []
    assert _chamber_processes(str(sandbox_root)) == []
    leftovers = [p.name for p in sandbox_root.iterdir() if p.name != ".uid-locks"]
    assert leftovers == []
    print("GPU_LIVE_REPORT " + json.dumps(report, default=str))
