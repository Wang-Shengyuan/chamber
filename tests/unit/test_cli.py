"""`chamber` CLI: init / build / lint / run (Harbor mocked) / view / engines,
plus a local, Harbor-free oracle/nop episode against a real DummyWorld.

The Harbor-aligned surface (datasets, tasks, export, rollout, `-d/-p/-t` selection and
on-demand staging) is covered in `test_cli_v04.py`."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from chamber import __version__
from chamber.cli import main as cli
from chamber.cli.main import app, build_job_config

runner = CliRunner()


def _invoke(*args: str):
    return runner.invoke(app, list(args), catch_exceptions=False)


def _tree(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }


def test_version_and_help() -> None:
    assert _invoke("--version").output.strip() == __version__
    out = _invoke().output
    for cmd in ("init", "build", "lint", "run", "view", "engines", "datasets", "tasks", "export"):
        assert cmd in out
    assert "pack " not in out  # `chamber pack` is removed (chamber.trajectories stays a library).


GENERATED = ("environment", "tests", ".chamber")


def _write_v03(task: Path, name: str = "t") -> Path:
    """The chamber/0.3 DummyWorld task (what `examples/dummy-reach` is built from)."""
    from chamber.authoring.templates import task_files

    for rel, (content, mode) in task_files(name, "dummy@0.1").items():
        path = task / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        path.chmod(mode)
    return task


def test_init_scaffolds_a_v04_task_with_no_generated_files(tmp_path: Path) -> None:
    result = _invoke("init", "my-task", "--out", str(tmp_path))
    assert result.exit_code == 0, result.output
    task = tmp_path / "my-task"
    files = sorted(p.relative_to(task).as_posix() for p in task.rglob("*") if p.is_file())
    assert files == [
        "instruction.md",
        "solution/solve.sh",
        "task.toml",
        "verify/checks.py",
        "world/scene.yaml",
    ]
    assert not any((task / name).exists() for name in GENERATED)
    assert os.access(task / "solution/solve.sh", os.X_OK)
    text = (task / "task.toml").read_text()
    assert 'format = "chamber/0.4"' in text and 'name = "chamber/my-task"' in text
    assert "engine_lock" not in text and "network_mode" not in text
    checks = (task / "verify/checks.py").read_text()
    assert "def verify(ctx)" in checks and "hmac" not in checks
    # `tasks init` is the same scaffold.
    assert _invoke("tasks", "init", "other", "--out", str(tmp_path)).exit_code == 0
    assert _tree(tmp_path / "other").keys() == _tree(task).keys()


def test_v03_templates_match_committed_example(tmp_path: Path, example_task: Path) -> None:
    from chamber.format.build import build_task_dir

    task = _write_v03(tmp_path / "dummy-reach", "dummy-reach")
    build_task_dir(task)
    assert _tree(task) == _tree(example_task)


def test_init_refuses_bad_input(tmp_path: Path) -> None:
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken" / "x").write_text("x")
    assert _invoke("init", "taken", "--out", str(tmp_path)).exit_code == 1
    assert _invoke("init", "b", "--kind", "scene", "--out", str(tmp_path)).exit_code == 1
    # Engine/kind mismatches are refused: blender is build-only, mujoco world-only.
    bad = _invoke("init", "b", "--engine", "blender@4.2", "--out", str(tmp_path))
    assert bad.exit_code == 1 and "not 'world'" in bad.output
    bad = _invoke("init", "b", "--kind", "build", "--engine", "mujoco@3.2", "--out", str(tmp_path))
    assert bad.exit_code == 1 and "not 'build'" in bad.output
    result = _invoke("init", "c", "--engine", "nope@1", "--out", str(tmp_path))
    assert result.exit_code == 1 and "Unknown engine" in result.output


def test_build_reports_up_to_date_for_v03_and_refuses_v04(tmp_path: Path) -> None:
    _write_v03(tmp_path / "t")
    first = _invoke("build", str(tmp_path / "t"))
    assert "updated" in first.output and "wrote task.toml (engine_lock)" in first.output
    second = _invoke("build", str(tmp_path / "t"))
    assert "up to date" in second.output
    assert re.search(r"engine_lock = sha256:[0-9a-f]{64}", second.output)
    _invoke("init", "n", "--out", str(tmp_path))
    refused = runner.invoke(app, ["build", str(tmp_path / "n")])
    assert refused.exit_code == 1 and "never built in place" in refused.output
    assert not any((tmp_path / "n" / name).exists() for name in GENERATED)


@pytest.mark.compose_cli
def test_lint_clean_and_dirty(tmp_path: Path, example_task: Path) -> None:
    ok = _invoke("lint", str(example_task))
    assert ok.exit_code == 0, ok.output
    assert "0 finding(s)" in ok.output
    _write_v03(tmp_path / "t")
    _invoke("build", str(tmp_path / "t"))
    (tmp_path / "t" / "tests" / "test.sh").write_text("#!/bin/bash\nexit 0\n")
    bad = _invoke("lint", str(tmp_path / "t"), "--json")
    assert bad.exit_code == 1
    rules = {f["rule"] for f in json.loads(bad.output)}
    assert rules == {"chamber/build-fresh"}


@pytest.mark.parametrize(
    ("kind", "engine"),
    [("world", "dummy@0.1"), ("world", None), ("build", "blender@4.2"), ("build", None)],
)
def test_init_then_tasks_check_is_clean_for_both_kinds(
    tmp_path: Path, kind: str, engine: str | None
) -> None:
    """A fresh chamber/0.4 `init` of either kind passes `chamber tasks check` (its staged
    Harbor bundle included) with 0 findings, and the source stays free of generated files."""
    from chamber.format.stage import stage_task

    args = ["tasks", "init", "fresh", "--kind", kind, "--out", str(tmp_path)]
    result = _invoke(*args, *(["--engine", engine] if engine else []))
    assert result.exit_code == 0, result.output
    task = tmp_path / "fresh"
    lint = _invoke("tasks", "check", str(task), "--json")
    assert lint.exit_code == 0, lint.output
    assert json.loads(lint.output) == []
    assert "0 finding(s)" in _invoke("lint", str(task)).output
    assert not any((task / name).exists() for name in GENERATED)
    staged = stage_task(task, tmp_path / "stage")
    spec = json.loads((staged / ".chamber/runtime_spec.json").read_text())["runtime_spec"]
    text = (staged / "task.toml").read_text()
    assert f'kind = "{kind}"' in text and "engine_lock = " in text
    assert spec["spec_version"] == "chamber.runtime/0.4"
    assert spec["verifier_environment_mode"] == "separate"
    assert spec["agent_network_mode"] == spec["verifier_network_mode"] == "no-network"
    if kind == "build":
        assert 'engine = "blender@4.2"' in text and '"/app/output/"' in text
        assert spec["build"]["deliverables"] == ["box.blend", "box.stl"]
        assert spec.get("world") is None
        assert spec["resources"]["agent"] == {
            "cpus": 4,
            "gpus": 0,
            "memory_mb": 8192,
            "vram_gb": 0.0,
        }
        # A single `main` service: no world sidecar for 3D coding tasks.
        assert "\n  world:" not in (staged / "environment/docker-compose.yaml").read_text()
    else:
        assert 'engine = "dummy@0.1"' in text and spec["world"] is not None
        assert (staged / "tests/world/scene.yaml").is_file()
    assert "chamber.runtime.verify_runner" in (staged / "tests/test.sh").read_text()


def test_init_build_checks_and_solution_compile(tmp_path: Path) -> None:
    from chamber.format.stage import stage_task

    assert _invoke("init", "b3d", "--kind", "build", "--out", str(tmp_path)).exit_code == 0
    task = tmp_path / "b3d"
    compile(task.joinpath("verify/checks.py").read_text(), "checks.py", "exec")
    solve = task.joinpath("solution/solve.sh").read_text()
    script = solve.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
    compile(script, "build_box.py", "exec")
    assert subprocess.run(["bash", "-n", str(task / "solution/solve.sh")]).returncode == 0
    # The verifier copy under the staged tests/ is what Harbor runs.
    staged = stage_task(task, tmp_path / "stage")
    assert (staged / "tests/verify/checks.py").read_text() == (
        task / "verify/checks.py"
    ).read_text()


def test_lint_without_compose_cli_is_a_clear_error(
    tmp_path: Path, example_task: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))  # No docker binary at all.
    result = _invoke("lint", str(example_task))
    assert result.exit_code == 1
    assert "chamber/lint-error" in result.output and "Compose plugin" in result.output


def test_engines() -> None:
    listing = _invoke("engines").output
    assert "dummy@0.1" in listing and "kinds=world,build" in listing
    assert "dummy@0.1" in _invoke("engines", "list").output
    shown = json.loads(_invoke("engines", "show", "dummy@0.1").output)
    assert shown["world_command"] == ["python", "-m", "chamber.runtime.dummy"]
    assert _invoke("engines", "show", "nope@1").exit_code == 1


def test_build_job_config(example_task: Path, tmp_path: Path) -> None:
    config = build_job_config(
        [example_task],
        agent="oracle",
        env="bwrap",
        jobs_dir=tmp_path / "jobs",
        job_name="j1",
        n_concurrent=3,
        env_kwargs={"seed": 2},
    )
    assert config.quiet is True
    assert config.job_name == "j1" and config.n_concurrent_trials == 3
    assert config.environment.import_path == "chamber.environments.bwrap:BwrapEnvironment"
    assert config.environment.kwargs == {"seed": 2, "track": "oracle"}
    assert config.agents[0].name == "oracle"
    assert config.tasks[0].path == example_task.resolve()
    docker = build_job_config([example_task], agent="my.mod:Agent", env="docker")
    assert docker.agents[0].import_path == "my.mod:Agent"
    assert docker.environment.import_path == "chamber.environments.docker:ChamberDockerEnvironment"


class _FakeResult:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.trial_results = rows


def test_run_calls_harbor_programmatically(
    example_task: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    async def fake_run_job(config, plugin_configs=()):
        seen["config"] = config
        seen["telemetry"] = os.environ.get("HARBOR_TELEMETRY")
        job = type("J", (), {"job_dir": tmp_path / "jobs" / "j"})()
        return job, _FakeResult([])

    monkeypatch.setattr(cli, "_run_job", fake_run_job)
    monkeypatch.setattr(cli, "summarize", lambda result: [{"trial": "t", "exception": None}])
    monkeypatch.delenv("HARBOR_TELEMETRY", raising=False)
    result = _invoke(
        "run", str(example_task), "--agent", "nop", "--env", "bwrap",
        "--jobs-dir", str(tmp_path / "jobs"), "--ek", "seed=1", "--ek", "keep_sandbox=true",
        "--skip-lint",
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert seen["telemetry"] == "0"
    config = seen["config"]
    assert config.agents[0].name == "nop"
    assert config.environment.kwargs == {"seed": 1, "keep_sandbox": True, "track": "coding"}
    assert '"trial": "t"' in result.output


def test_run_fails_when_a_trial_errors(
    example_task: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fake_run_job(config, plugin_configs=()):
        return type("J", (), {"job_dir": tmp_path})(), _FakeResult([])

    monkeypatch.setattr(cli, "_run_job", fake_run_job)
    monkeypatch.setattr(cli, "summarize", lambda r: [{"trial": "t", "exception": "Boom: x"}])
    assert _invoke("run", str(example_task), "--skip-lint").exit_code == 1


def test_run_lint_gate_blocks_stale_tasks(tmp_path: Path) -> None:
    _write_v03(tmp_path / "t")
    result = _invoke("run", str(tmp_path / "t"))
    assert result.exit_code == 1


def test_view_delegates_to_harbor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(cli.subprocess, "call", lambda argv: calls.append(argv) or 0)
    assert _invoke("view", str(tmp_path), "--port", "9000").exit_code == 0
    assert calls[0][0].endswith("harbor")
    assert calls[0][1:] == ["view", str(tmp_path), "--port", "9000", "--host", "127.0.0.1"]


# --------------------------------------------------------------------------- local episode


CLI_TEST_SECRET = "cli-test-record-secret"


def _solve_python(example_task: Path) -> str:
    text = (example_task / "solution" / "solve.sh").read_text()
    return text.split("<<'PY'\n", 1)[1].rsplit("\nPY\n", 1)[0]


@pytest.fixture
def world(tmp_path: Path):
    artifacts = tmp_path / "artifacts"
    env = {
        **os.environ,
        "CHAMBER_SEED": "3",
        "CHAMBER_ARTIFACTS_DIR": str(artifacts),
        "CHAMBER_RECORD_SECRET": CLI_TEST_SECRET,  # The world signs its record.
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "chamber.runtime.dummy", "--port", "0"],
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    )
    line = proc.stdout.readline()
    port = int(line.strip().split("port=")[1])
    yield port, artifacts
    proc.terminate()
    proc.wait(timeout=10)


def _grade(example_task: Path, artifacts: Path, tmp_path: Path) -> dict:
    reward = tmp_path / "reward.json"
    env = {
        **os.environ,
        "CHAMBER_ARTIFACTS_DIR": str(artifacts),
        "CHAMBER_REWARD_PATH": str(reward),
        "CHAMBER_RECORD_SECRET": CLI_TEST_SECRET,
    }
    subprocess.run(
        [sys.executable, str(example_task / "verify" / "checks.py")], env=env, check=True
    )
    return json.loads(reward.read_text())


def test_oracle_solution_reaches_goal_from_pixels(world, example_task: Path, tmp_path: Path):
    port, artifacts = world
    env = {**os.environ, "CHAMBER_WORLD_PORT": str(port)}
    proc = subprocess.run(
        [sys.executable, "-c", _solve_python(example_task)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    record = json.loads((artifacts / "episode_record.json").read_text())
    assert record["metrics"]["reached_goal"] is True
    assert list((artifacts / "keyframes").glob("*.png"))
    assert (artifacts / "episode_record.sig").read_text().startswith("hmac-sha256:")
    assert _grade(example_task, artifacts, tmp_path) == {"success": 1.0, "progress": 1.0}


def test_nop_scores_zero(world, example_task: Path, tmp_path: Path):
    _port, artifacts = world
    assert _grade(example_task, artifacts, tmp_path) == {"success": 0.0, "progress": 0.0}


def test_ackcs_run_flags_default_to_auto_gpus_and_shared_cache(
    example_task: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(cli, "_run_ackcs", lambda ctx, paths, **kw: seen.update(kw))
    assert runner.invoke(app, ["run", str(example_task), "--env", "blsc-ackcs"]).exit_code == 0
    assert seen["config_kwargs"]["gpus"] is None  # auto-select from the tasks' VRAM
    assert seen["config_kwargs"]["shared_cache"] is True
    argv = ["run", str(example_task), "--env", "blsc-ackcs", "--ackcs-gpus", "0.5"]
    assert runner.invoke(app, [*argv, "--no-ackcs-shared-cache"]).exit_code == 0
    assert seen["config_kwargs"]["gpus"] == 0.5
    assert seen["config_kwargs"]["shared_cache"] is False
    out = runner.invoke(app, ["run", str(example_task), "--no-ackcs-shared-cache"])
    flat = " ".join(out.output.replace("│", " ").split())
    assert out.exit_code != 0 and "--ackcs-shared-cache need --env blsc-ackcs" in flat


def test_cloud_ackcs_image_commands_are_registered() -> None:
    out = _invoke("cloud", "ackcs", "--help").output
    for command in ("custom-images", "snapshot", "delete-image"):
        assert command in out
    assert "--yes" in _invoke("cloud", "ackcs", "delete-image", "--help").output
    snap = " ".join(_invoke("cloud", "ackcs", "snapshot", "--help").output.split())
    assert "--wait" in snap and "--no-wait" in snap and "--timeout" in snap


def test_generate_and_validate_scene_commands_are_registered(example_task: Path) -> None:
    gen_help = _invoke("generate", "--help").output
    for sub in ("mutate", "from-assets", "validate"):
        assert sub in gen_help
    res = _invoke("validate-scene", str(example_task), "--json")
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["passed"] is True
    assert payload["task_name"] == "chamber/dummy-reach"
