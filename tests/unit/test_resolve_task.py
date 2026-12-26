"""Resolution snapshots are shared within one operation, never across edits."""

import json
from collections import Counter
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chamber.cli.main import app
from chamber.format import schema as old_schema
from chamber.format.lint import lint_chamber_task
from chamber.format.runtime_spec import lower_task_dir
from chamber.format.stage import stage_task
from chamber.rollout.task_env import load_task_launch
from chamber.rollout.warm_pool import WorkerSpec
from chamber.spec import (
    AdapterWorld,
    BuildTask,
    EngineWorld,
    ExternalEFE,
    packs,
    resolve_task,
    schema,
)
from chamber.spec.compat import packs as compat_packs


@pytest.fixture
def reads(monkeypatch):
    counts = Counter()
    read = Path.open

    def count(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if "r" in mode:
            counts[path.resolve()] += 1
        return read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", count)
    return counts


@pytest.fixture
def suite(tmp_path):
    (tmp_path / "dataset.toml").write_text(
        """[dataset]
name = "demo"
[runtime]
graphics = "egl"
[defaults.chamber]
format = "chamber/0.4"
kind = "world"
[defaults.chamber.world]
adapter = "./adapter.py:make"
max_steps = 7
deps = {docker_image = "demo:1"}
"""
    )
    (tmp_path / "adapter.py").write_text("raise AssertionError('host imported the adapter')")
    for name in ("a", "b"):
        task = tmp_path / name
        task.mkdir()
        body = 'schema_version = "1.4"\n[task]\nname = "demo/' + name + '"\n'
        if name == "a":
            body += "[metadata.chamber.world]\nmax_steps = 3\n"
        (task / "task.toml").write_text(body)
    return tmp_path


@pytest.mark.parametrize("mode", ["eval", "rl"])
def test_cli_reads_each_source_and_shared_manifest_once(suite, reads, mode):
    result = CliRunner().invoke(
        app,
        [
            "run",
            str(suite),
            "-t",
            "demo/*",
            "--mode",
            mode,
            # Pin the declared image backend for this read-count test. Auto would
            # provision a real OCI rootfs on hosts without a Docker daemon.
            "--sandbox",
            "docker",
            "--gpu-vram-gb",
            "32",
            "--print-config",
        ],
    )
    assert result.exit_code == 0, result.output
    rows = json.loads(result.output)["plan"]["tasks"]
    assert [row["max_steps"] for row in rows] == [3, 7]
    assert all(row["graphics"] == "egl" for row in rows)
    assert reads[suite / "dataset.toml"] == 1
    assert [reads[suite / name / "task.toml"] for name in ("a", "b")] == [1, 1]


def test_snapshot_survives_staging_but_next_call_sees_edits(suite, reads):
    path = suite / "a"
    task = resolve_task(path)
    assert isinstance(task, AdapterWorld)
    assert resolve_task(task) is task
    assert WorkerSpec.from_task(task, sandbox="docker").sandbox == "docker"
    staged = stage_task(task, suite / "cache")
    assert (staged / "adapter.py").is_file()
    assert load_task_launch(task).world_config["adapter"] == "../adapter.py:make"
    assert reads[path / "task.toml"] == reads[suite / "dataset.toml"] == 1
    (path / "task.toml").write_text('schema_version = "1.4"\n')
    assert load_task_launch(path).max_steps == 7
    assert load_task_launch(task).max_steps == 3


def test_native_lint_uses_same_resolution(suite, reads):
    path = suite / "a"
    assert lint_chamber_task(path) == []
    assert reads[path / "task.toml"] == reads[suite / "dataset.toml"] == 1


def test_upstream_priority_and_explicit_chamber_table(suite, reads):
    path = suite / "a"
    source = path / "task.toml"
    body = """schema_version = "1.3"
[metadata]
task_type = "trajectory"
simulator = "test"
chamber_worker_kind = "mw"
[environment]
docker_image = "demo:1"
"""
    source.write_text(body)
    task = resolve_task(path)
    assert isinstance(task, ExternalEFE)
    assert load_task_launch(task).external == "efe"
    assert WorkerSpec.from_task(task).graphics == "egl"
    assert reads[source] == 1
    source.write_text(body + "[metadata.chamber]\n")
    assert isinstance(resolve_task(path), AdapterWorld)


def test_legacy_imports_and_lock(example_task, make_task, world_data, build_data):
    assert old_schema is schema and packs is compat_packs
    build = resolve_task(make_task(build_data))
    assert isinstance(build, BuildTask) and build.kind == "build"
    world_data["metadata"]["chamber"].pop("format")
    old = resolve_task(make_task(world_data))
    assert isinstance(old, EngineWorld) and old.meta.format == schema.FORMAT_V01
    v03 = resolve_task(example_task)
    assert isinstance(v03, EngineWorld) and v03.meta.format == schema.FORMAT_V03
    assert lower_task_dir(v03, write_lock=False).lock_fresh


@pytest.mark.parametrize("flags", [[], ["--print-config"]])
def test_mixed_eval_rejected_before_planning_or_running(suite, example_task, flags):
    result = CliRunner().invoke(app, ["run", str(suite / "a"), str(example_task), *flags])
    assert result.exit_code != 0
    assert "cannot share a --mode eval job" in result.output
