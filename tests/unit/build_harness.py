"""Run a chamber/0.4 build task's oracle and verifier without a sandbox (test helper).

`stage` compiles the task (`chamber.format.stage.compile_task`) into a temp dir; `solve`
runs `solution/solve.sh` with the build env vars pointed at temp dirs (the stand-in agent
sandbox); `verify` runs `python -m chamber.runtime.verify_runner` with the staged verifier
env (`tests/test.sh`'s exports), every sandbox path mapped onto the staged bundle / temp
dirs (the stand-in separate verifier). No bwrap / Docker needed; byte-code is never written.
"""

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from chamber.format.build import load_runtime_spec, verify_env
from chamber.format.stage import compile_task

REPO = Path(__file__).resolve().parents[2]
BENCHMARKS = REPO / "benchmarks"
NO_PYC = {"PYTHONDONTWRITEBYTECODE": "1"}


@dataclass
class Trial:
    staged: Path
    out: Path
    logs: Path
    assets: Path

    @property
    def reward_path(self) -> Path:
        return self.logs / "reward.json"

    def details(self) -> dict:
        return json.loads((self.logs / "details.json").read_text())


def stage(task: Path, tmp_path: Path) -> Trial:
    staged = tmp_path / "staged" / task.name
    compile_task(task, staged)
    logs = tmp_path / "trial" / "verifier"  # Harbor's <trial>/verifier (the judge reads it).
    trial = Trial(staged, tmp_path / "out", logs, tmp_path / "verify-assets")
    trial.out.mkdir(parents=True, exist_ok=True)
    trial.logs.mkdir(parents=True, exist_ok=True)
    spec, _ = load_runtime_spec(staged)
    for asset in spec.verifier_assets:
        dest = trial.assets / asset.name / asset.version
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.symlink_to(staged / str(asset.host_path))
    return trial


def _map(trial: Trial, value: str) -> str:
    return (
        value.replace("/tests", str(trial.staged / "tests"))
        .replace("/app/output", str(trial.out))
        .replace("/app/input", str(trial.staged / "input"))
        .replace("/logs/verifier", str(trial.logs))
        .replace("/opt/chamber/verify-assets", str(trial.assets))
        .replace("/chamber/task/world", str(trial.staged / "world"))
    )


def agent_env(trial: Trial, extra: dict[str, str] | None = None) -> dict[str, str]:
    path = f"{Path(sys.executable).parent}:{os.environ.get('PATH', '')}"
    return {
        **os.environ,
        **NO_PYC,
        "PATH": path,
        "CHAMBER_BUILD_OUTPUT_DIR": str(trial.out),
        "CHAMBER_OUTPUT_DIR": str(trial.out),
        "CHAMBER_INPUT_DIR": str(trial.staged / "input"),
        "CHAMBER_TASK_WORLD_DIR": str(trial.staged / "world"),
        **(extra or {}),
    }


def solve(trial: Trial, extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(trial.staged / "solution" / "solve.sh")],
        env=agent_env(trial, extra),
        capture_output=True,
        text=True,
        timeout=600,
        check=True,
    )


def verifier_env(trial: Trial, extra: dict[str, str] | None = None) -> dict[str, str]:
    spec, _ = load_runtime_spec(trial.staged)
    env = {k: _map(trial, v) for k, v in verify_env(spec).items()}
    return {**os.environ, **NO_PYC, **env, **(extra or {})}


def verify(
    trial: Trial, extra: dict[str, str] | None = None, python: str | None = None
) -> dict[str, float]:
    """Run the generic verifier runner; returns `reward.json`."""
    trial.reward_path.unlink(missing_ok=True)
    subprocess.run(
        [python or sys.executable, "-m", "chamber.runtime.verify_runner"],
        env=verifier_env(trial, extra),
        capture_output=True,
        text=True,
        timeout=600,
        check=True,
    )
    return json.loads(trial.reward_path.read_text())


def oracle_reward(task: Path, tmp_path: Path) -> tuple[Trial, dict[str, float]]:
    trial = stage(task, tmp_path)
    solve(trial)
    return trial, verify(trial)


__all__ = [
    "BENCHMARKS",
    "Trial",
    "agent_env",
    "oracle_reward",
    "solve",
    "stage",
    "verifier_env",
    "verify",
]
