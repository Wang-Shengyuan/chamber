"""On-demand staging of chamber/0.4 tasks (`chamber.format.stage`), chamber/0.4 lint
(`chamber/v04-source` + the staged bundle), and a native 0.4 DummyWorld task end to end:
world -> signed record -> `chamber.runtime.verify_runner`."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from chamber.authoring.templates import task_files_v04
from chamber.format.build import BUILD_RULES, load_runtime_spec, verify_env
from chamber.format.lint import V04_SOURCE, lint_chamber_task
from chamber.format.runtime_spec import lower_task_dir, resolve_engine_profile
from chamber.format.stage import (
    CACHE_DIR_ENV,
    StageError,
    export_task,
    is_v04_task,
    runnable_task_dir,
    source_digest,
    stage,
    stage_task,
)

REPO = Path(__file__).resolve().parents[2]
BENCHMARKS = REPO / "benchmarks"
GENERATED = ("environment", "tests", ".chamber")
SECRET = "stage-test-record-secret"


def _snapshot(root: Path) -> dict[str, tuple[bytes, int]]:
    return {
        p.relative_to(root).as_posix(): (p.read_bytes(), p.stat().st_mode)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _world_task(root: Path, name: str = "reach") -> Path:
    task = root / name
    for rel, (content, mode) in task_files_v04(name, "dummy@0.1").items():
        path = task / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        path.chmod(mode)
    return task


# --------------------------------------------------------------------------- staging


@pytest.mark.parametrize(
    "task", sorted(BENCHMARKS.glob("*/*/task.toml")), ids=lambda p: p.parent.name
)
def test_staging_never_touches_the_source(task: Path, tmp_path: Path) -> None:
    source = task.parent
    before = _snapshot(source)
    staged = stage_task(source, tmp_path)
    assert _snapshot(source) == before
    assert staged.parent.parent == tmp_path and staged.name == source.name
    engine = resolve_engine_profile(lower_task_dir(source, write_lock=False).meta.engine)
    assert staged.parent.name == source_digest(source, engine)[:20]
    for name in ("environment/Dockerfile", "tests/Dockerfile", "tests/test.sh"):
        assert (staged / name).is_file(), name
    spec, lock = load_runtime_spec(staged)
    assert lock == lower_task_dir(source, write_lock=False).engine_lock
    text = (staged / "task.toml").read_text()
    assert f'engine_lock = "{lock}"' in text and 'environment_mode = "separate"' in text
    assert text.count('network_mode = "no-network"') == 3
    assert spec.verifier_environment_mode == "separate"


def test_stage_is_cached_by_content_and_restaged_on_edit(tmp_path: Path) -> None:
    task = _world_task(tmp_path / "src")
    first = stage(task, tmp_path / "cache")
    again = stage(task, tmp_path / "cache")
    assert again.cached and again.path == first.path and again.engine_lock == first.engine_lock
    (task / "instruction.md").write_text("Reach the goal, quickly.\n")
    edited = stage(task, tmp_path / "cache")
    assert not edited.cached and edited.path != first.path
    assert (edited.path / "instruction.md").read_text() == "Reach the goal, quickly.\n"
    assert edited.engine_lock == first.engine_lock  # The instruction is not in the lock.
    (task / "task.toml").write_text(
        (task / "task.toml").read_text().replace("max_steps = 50", "max_steps = 60")
    )
    assert stage(task, tmp_path / "cache").engine_lock != first.engine_lock
    assert not any((task / name).exists() for name in GENERATED)


def test_stage_root_from_env_and_default(tmp_path: Path, monkeypatch) -> None:
    task = _world_task(tmp_path / "src")
    monkeypatch.setenv(CACHE_DIR_ENV, str(tmp_path / "cache"))
    staged = stage_task(task)
    assert staged.is_relative_to(tmp_path / "cache" / "staged")
    assert runnable_task_dir(task) == staged
    v03 = REPO / "examples" / "dummy-reach"
    assert not is_v04_task(v03) and runnable_task_dir(v03) == v03


def test_stage_refuses_generated_dirs_and_old_formats(tmp_path: Path) -> None:
    task = _world_task(tmp_path / "src")
    (task / "tests").mkdir()
    with pytest.raises(StageError, match="generated dir"):
        stage_task(task, tmp_path / "cache")
    with pytest.raises(StageError, match="not a chamber/0.4 task"):
        stage_task(REPO / "examples" / "dummy-reach", tmp_path / "cache")


def test_export_writes_standalone_bundles(tmp_path: Path) -> None:
    task = BENCHMARKS / "sculta" / "mcp-gear"
    out = export_task(task, tmp_path / "export")
    assert out == tmp_path / "export" / "mcp-gear"
    assert (out / ".chamber/runtime_spec.json").is_file() and not (
        out / ".chamber/staged.json"
    ).exists()
    assert (out / "tests/verify/checks.py").read_text() == (task / "verify/checks.py").read_text()
    with pytest.raises(FileExistsError):
        export_task(task, tmp_path / "export")
    v03 = export_task(REPO / "examples" / "dummy-reach", tmp_path / "export")
    assert (v03 / "tests/test.sh").read_bytes() == (
        REPO / "examples/dummy-reach/tests/test.sh"
    ).read_bytes()


# --------------------------------------------------------------------------- lint


def _rules(findings) -> list[str]:
    return sorted({str(f.rule) for f in findings})


def test_v04_source_rule_flags_boilerplate_generated_dirs_and_bad_scenes(tmp_path: Path) -> None:
    task = _world_task(tmp_path)
    assert lint_chamber_task(task, extra_rules=BUILD_RULES) == []
    (task / "verify" / "checks.py").write_text(
        "import hmac\n\n\ndef verify(ctx):\n    REWARD_PATH.write_text('{}')\n    return {}\n"
    )
    (task / "world" / "scene.yaml").write_text("grid_size: 5\nsuccess: {hovering: [agent]}\n")
    (task / ".chamber").mkdir()
    toml = (task / "task.toml").read_text()
    lock = 'engine = "dummy@0.1"\nengine_lock = "sha256:' + "0" * 64 + '"'
    (task / "task.toml").write_text(toml.replace('engine = "dummy@0.1"', lock))
    findings = [f for f in lint_chamber_task(task, extra_rules=BUILD_RULES) if f.rule == V04_SOURCE]
    messages = "\n".join(f.message for f in findings)
    assert "boilerplate" in messages and ".chamber/ is generated" in messages
    assert "engine_lock is computed when the task is staged" in messages
    assert "invalid triggers / stages / success" in messages
    assert {f.line for f in findings if "boilerplate" in f.message} == {1, 5}
    assert all(f.path.startswith(str(task)) for f in findings)


def test_v04_lint_reports_staged_findings_against_the_source(tmp_path: Path) -> None:
    task = _world_task(tmp_path)
    (task / "verify" / "checks.py").write_text("x = 1\n")
    text = (task / "task.toml").read_text().replace('"dummy@0.1"', '"dummy@9"')
    (task / "task.toml").write_text(text)
    findings = lint_chamber_task(task, extra_rules=BUILD_RULES)
    assert _rules(findings) == [V04_SOURCE]
    assert any("define `def verify(ctx)" in f.message for f in findings)
    assert any("cannot stage" in f.message and "dummy@9" in f.message for f in findings)


def test_v04_build_task_needs_a_grader(tmp_path: Path) -> None:
    shutil.copytree(BENCHMARKS / "sculta" / "mcp-gear", tmp_path / "gear")
    (tmp_path / "gear" / "verify" / "checks.py").unlink()
    findings = lint_chamber_task(tmp_path / "gear", extra_rules=BUILD_RULES)
    assert any("needs a verify(ctx) grader" in f.message for f in findings)


# --------------------------------------------------------------------------- world e2e


def test_native_v04_world_task_end_to_end(tmp_path: Path) -> None:
    """Stage the scaffolded chamber/0.4 DummyWorld task, run its world with the staged
    world env, drive it with the oracle, then grade the signed record with the runner."""
    task = _world_task(tmp_path / "src")
    staged = stage_task(task, tmp_path / "cache")
    spec, _ = load_runtime_spec(staged)
    world_env = spec.process("world").env
    config = json.loads(world_env["CHAMBER_WORLD_CONFIG"])
    config["scene_config"] = config["scene_config"].replace(
        "/chamber/task/world", str(staged / "world")
    )
    artifacts = tmp_path / "artifacts"
    env = {
        **os.environ,
        "CHAMBER_WORLD_CONFIG": json.dumps(config),
        "CHAMBER_TASK_WORLD_DIR": str(staged / "world"),
        "CHAMBER_ENGINE": spec.engine_id,
        "CHAMBER_SEED": "0",
        "CHAMBER_MAX_STEPS": str(spec.world.max_steps),
        "CHAMBER_ARTIFACTS_DIR": str(artifacts),
        "CHAMBER_RECORD_SECRET": SECRET,
        "PYTHONSAFEPATH": "1",
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "chamber.runtime.dummy", "--port", "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        cwd="/",
    )
    try:
        line = proc.stdout.readline()
        assert "port=" in line, proc.stderr.read() if proc.poll() is not None else line
        port = line.strip().split("port=")[1]
        path = f"{Path(sys.executable).parent}:{os.environ['PATH']}"
        run = subprocess.run(
            ["bash", str(staged / "solution" / "solve.sh")],
            env={**os.environ, "CHAMBER_WORLD_PORT": port, "PATH": path},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert run.returncode == 0, run.stderr
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    verifier = tmp_path / "verifier"
    venv = {
        k: v.replace("/tests", str(staged / "tests")).replace("/logs/verifier", str(verifier))
        for k, v in verify_env(spec).items()
    }
    grade_env = {
        **os.environ,
        **venv,
        "CHAMBER_ARTIFACTS_DIR": str(artifacts),
        "CHAMBER_RECORD_SECRET": SECRET,
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    subprocess.run(
        [sys.executable, "-m", "chamber.runtime.verify_runner"], env=grade_env, check=True,
        capture_output=True, timeout=60,
    )  # fmt: skip
    assert json.loads((verifier / "reward.json").read_text()) == {"success": 1.0, "progress": 1.0}
    # Without the trial secret the same record is rejected.
    grade_env["CHAMBER_RECORD_SECRET"] = "someone-else"
    subprocess.run(
        [sys.executable, "-m", "chamber.runtime.verify_runner"], env=grade_env, check=True,
        capture_output=True, timeout=60,
    )  # fmt: skip
    assert json.loads((verifier / "reward.json").read_text()) == {"success": 0.0, "progress": 0.0}
