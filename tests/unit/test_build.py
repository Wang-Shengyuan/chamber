"""`chamber.format.build`: rendering Harbor files from the `RuntimeSpec`."""

import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from chamber.authoring.templates import task_files
from chamber.format.build import (
    AGENT_DOCKERFILE,
    BUILD_FRESH,
    BUILD_RULES,
    COMPOSE_FILE,
    RUNTIME_SPEC_PATH,
    TEST_SCRIPT,
    VERIFIER_DOCKERFILE,
    build_task_dir,
    load_runtime_spec,
    world_env,
)
from chamber.format.lint import lint_chamber_task
from chamber.format.runtime_spec import compute_engine_lock, lower_task_dir
from chamber.runtime.signing import write_signed_record

RENDERED = {AGENT_DOCKERFILE, COMPOSE_FILE, VERIFIER_DOCKERFILE, TEST_SCRIPT, RUNTIME_SPEC_PATH}


def _scaffold(root: Path, name: str = "reach") -> Path:
    task = root / name
    for rel, (content, mode) in task_files(name, "dummy@0.1").items():
        path = task / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        path.chmod(mode)
    return task


@pytest.fixture
def built(tmp_path: Path) -> Path:
    task = _scaffold(tmp_path)
    build_task_dir(task)
    return task


def test_build_writes_lock_and_every_rendered_file(tmp_path: Path) -> None:
    task = _scaffold(tmp_path)
    result = build_task_dir(task)
    assert result.lower.written
    assert RENDERED | {"tests/verify/checks.py"} == set(result.written)
    lock = tomllib.loads((task / "task.toml").read_text())["metadata"]["chamber"]["engine_lock"]
    assert lock == result.engine_lock == compute_engine_lock(result.runtime_spec)
    assert os.access(task / TEST_SCRIPT, os.X_OK)


def test_build_is_deterministic_and_idempotent(built: Path, tmp_path: Path) -> None:
    before = {p: (built / p).read_bytes() for p in RENDERED}
    again = build_task_dir(built)
    assert not again.changed
    assert {p: (built / p).read_bytes() for p in RENDERED} == before
    other = _scaffold(tmp_path / "second")
    build_task_dir(other)
    assert all((other / p).read_bytes() == before[p] for p in RENDERED)


def test_check_mode_writes_nothing(tmp_path: Path) -> None:
    task = _scaffold(tmp_path)
    toml_before = (task / "task.toml").read_text()
    result = build_task_dir(task, check=True)
    assert "task.toml" in result.stale and AGENT_DOCKERFILE in result.stale
    assert (task / "task.toml").read_text() == toml_before
    assert not (task / AGENT_DOCKERFILE).exists()


def test_compose_world_shares_main_network_and_volumes(built: Path) -> None:
    compose = (built / COMPOSE_FILE).read_text()
    assert 'network_mode: "service:main"' in compose
    assert "volumes_from:\n      - main" in compose
    assert 'command: ["python", "-m", "chamber.runtime.dummy"]' in compose
    assert 'CHAMBER_ARTIFACTS_DIR: "/logs/artifacts"' in compose
    assert 'CHAMBER_SEED: "3"' in compose
    assert "127.0.0.1:8765/health" in compose
    # task.toml never names a non-main service.
    assert "world" not in json.dumps(
        tomllib.loads((built / "task.toml").read_text()).get("artifacts", [])
    )


def test_agent_image_has_client_but_no_tests(built: Path) -> None:
    dockerfile = (built / AGENT_DOCKERFILE).read_text()
    assert "pip install --no-cache-dir chamber-framework==" in dockerfile
    assert 'CHAMBER_WORLD_PORT="8765"' in dockerfile
    assert "tests" not in dockerfile.replace("# ", "")
    verifier = (built / VERIFIER_DOCKERFILE).read_text()
    assert "COPY . /tests/" in verifier
    assert (built / "tests/verify/checks.py").read_text() == (
        built / "verify/checks.py"
    ).read_text()


def test_runtime_spec_snapshot_round_trips(built: Path) -> None:
    data = json.loads((built / RUNTIME_SPEC_PATH).read_text())
    spec, lock = load_runtime_spec(built)
    assert data["engine_lock"] == lock == compute_engine_lock(spec)
    assert spec == lower_task_dir(built, write_lock=False).runtime_spec


def test_stale_snapshot_is_ignored(built: Path) -> None:
    path = built / RUNTIME_SPEC_PATH
    data = json.loads(path.read_text())
    data["runtime_spec"]["agent_network_mode"] = "public"
    path.write_text(json.dumps(data))
    spec, _ = load_runtime_spec(built)
    assert spec.agent_network_mode == "no-network"


def test_world_env(built: Path) -> None:
    spec, _ = load_runtime_spec(built)
    env = world_env(spec)
    assert env["CHAMBER_WORLD_PORT"] == "8765"
    assert env["CHAMBER_SEED"] == "3"
    assert env["CHAMBER_ARTIFACTS_DIR"] == "/logs/artifacts"
    assert env["CHAMBER_MAX_STEPS"] == "50"
    assert env["CHAMBER_BLIND"] == "1"
    assert world_env(spec, seed=1)["CHAMBER_SEED"] == "1"


@pytest.mark.compose_cli
def test_built_task_lints_clean(built: Path) -> None:
    assert lint_chamber_task(built) == []
    assert lint_chamber_task(built, extra_rules=BUILD_RULES) == []


@pytest.mark.compose_cli
def test_harbor_allows_dot_chamber_dir(built: Path) -> None:
    assert (built / RUNTIME_SPEC_PATH).is_file()
    assert lint_chamber_task(built, selected_rules={"invalid-task-files"}) == []


@pytest.mark.compose_cli
def test_harbor_compose_lint_really_runs(built: Path) -> None:
    compose = built / COMPOSE_FILE
    compose.write_text(
        compose.read_text().replace("  world:\n", "  world:\n    privileged: true\n")
    )
    rules = {str(f.rule) for f in lint_chamber_task(built, extra_rules=BUILD_RULES)}
    assert "compose-privileged" in rules and BUILD_FRESH in rules


def _fresh_findings(task: Path) -> list[str]:
    return [
        f.message
        for f in lint_chamber_task(task, selected_rules={BUILD_FRESH}, extra_rules=BUILD_RULES)
    ]


def test_build_fresh_detects_edits_and_orphans(built: Path) -> None:
    assert _fresh_findings(built) == []
    (built / TEST_SCRIPT).write_text("#!/bin/bash\necho hacked\n")
    (built / "verify/checks.py").write_text("print('changed')\n")
    (built / "tests/verify/old.py").write_text("x = 1\n")
    messages = " ".join(_fresh_findings(built))
    assert TEST_SCRIPT in messages
    assert "tests/verify/checks.py" in messages
    assert "tests/verify/old.py" in messages
    result = build_task_dir(built)
    assert "tests/verify/old.py" in result.removed
    assert _fresh_findings(built) == []


def test_build_fresh_detects_lost_exec_bit(built: Path) -> None:
    (built / TEST_SCRIPT).chmod(0o644)
    assert any(TEST_SCRIPT in m for m in _fresh_findings(built))


def test_build_kind_task_has_no_world_sidecar(make_task, build_data) -> None:
    task = make_task(build_data)
    result = build_task_dir(task)
    compose = (task / COMPOSE_FILE).read_text()
    # A single `main` service with world/ read-only: no world sidecar for build tasks.
    assert "  world:" not in compose and "main:" in compose
    assert '"../world:/chamber/task/world:ro"' in compose
    assert "tests/verify/grade.py" in result.written
    assert "tests/world/scene.yaml" in result.written


def test_build_kind_task_without_world_inputs_has_no_compose(make_task, build_data) -> None:
    build_data["metadata"]["chamber"]["build"].pop("scene")
    task = make_task(build_data)
    result = build_task_dir(task)
    assert COMPOSE_FILE not in {f.path for f in result.files}
    assert not (task / COMPOSE_FILE).exists()
    assert not (task / "tests" / "world").exists()


def _run_checks(tmp_path: Path, record: dict | None) -> dict:
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    secret = "build-test-secret"
    if record is not None:
        write_signed_record(artifacts, json.dumps(record).encode(), secret)
    reward = tmp_path / "verifier" / "reward.json"
    env = {
        **os.environ,
        "CHAMBER_ARTIFACTS_DIR": str(artifacts),
        "CHAMBER_REWARD_PATH": str(reward),
        "CHAMBER_RECORD_SECRET": secret,
    }
    checks = tmp_path / "checks.py"
    checks.write_text(task_files("x", "dummy@0.1")["verify/checks.py"][0])
    subprocess.run([sys.executable, str(checks)], env=env, check=True, capture_output=True)
    return json.loads(reward.read_text())


def test_checks_success(tmp_path: Path) -> None:
    record = {
        "finished": True,
        "total_steps": 4,
        "metrics": {"reached_goal": True, "progress": 1.0},
        "frames_saved": ["keyframes/step_0000.png"],
    }
    assert _run_checks(tmp_path, record) == {"success": 1.0, "progress": 1.0}


def test_checks_missing_record_scores_zero(tmp_path: Path) -> None:
    assert _run_checks(tmp_path, None) == {"success": 0.0, "progress": 0.0}


def test_test_sh_falls_back_to_zero_reward(built: Path, tmp_path: Path) -> None:
    if shutil.which("bash") is None:  # pragma: no cover
        pytest.skip("bash missing")
    script = (built / TEST_SCRIPT).read_text().replace("/tests/verify/checks.py", "/nonexistent.py")
    reward = tmp_path / "reward.json"
    env = {**os.environ, "CHAMBER_REWARD_PATH": str(reward)}
    script = script.replace('export CHAMBER_REWARD_PATH="/logs/verifier/reward.json"\n', "")
    proc = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 0
    assert json.loads(reward.read_text()) == {"success": 0.0, "progress": 0.0}


@pytest.mark.compose_cli
def test_committed_example_is_built_and_clean(example_task: Path) -> None:
    assert build_task_dir(example_task, check=True).stale == ()
    assert lint_chamber_task(example_task, extra_rules=BUILD_RULES) == []
