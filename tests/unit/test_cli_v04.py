"""The Harbor-aligned CLI and benchmark datasets: `chamber.datasets`, `chamber run -d/-p/-t
-a/-m/-e/-n/-k/-o` (Harbor mocked, chamber/0.4 staged on the fly), `datasets list|show`,
`tasks check`, `export`, `rollout`, `engines list`."""

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from chamber.cli import main as cli
from chamber.cli.main import app
from chamber.datasets import DATASETS_DIR_ENV, DatasetError, DatasetRegistry, load_dataset

REPO = Path(__file__).resolve().parents[2]
BENCHMARKS = REPO / "benchmarks"
BUILD_SUITES = {
    "3dcodebench": ["upstream-armchair"],
    "4dcodebench": ["upstream-bowling"],
    "blendergym": ["upstream-lighting11"],
    "bob": ["rattle-scene"],
    "cadquery": ["flange-mount"],
    "chamber-blender": ["bracket-build", "scene-stack"],
    "sculta": ["mcp-gear"],
}
WORLD_SUITES = {
    "genesis": ["deformable-push"],
    "libero-spatial": ["spatial-0", "spatial-1"],
    "maniskill3": ["pick-cube", "push-cube"],
    "metaworld": ["button-press", "reach"],
    "mind2act": ["pr1"],
    "mjwarp": ["g1-balance"],
    "motrixsim": ["quadruped-walk"],
    "newton": ["cable-route"],
    "robocasa": ["microwave-thawing", "prepare-coffee"],
    "robodojo": ["general-pickup"],
    "robotwin": ["bimanual-handover"],
}
SUITES = {**BUILD_SUITES, **WORLD_SUITES}
runner = CliRunner()


def _invoke(*args: str):
    return runner.invoke(app, list(args), catch_exceptions=False)


def _suite(root: Path, name: str, tasks: list[str], *, extra: str = "") -> Path:
    suite = root / name
    for task in tasks:
        (suite / task).mkdir(parents=True)
        (suite / task / "task.toml").write_text(f'[task]\nname = "{name}/{task}"\n')
    (suite / "dataset.toml").write_text(
        f'[dataset]\nname = "{name}"\nversion = "2.0"\nkind = "world"\n{extra}'
    )
    return suite


# --------------------------------------------------------------------------- datasets


def test_registry_discovers_every_benchmark_suite() -> None:
    registry = DatasetRegistry([BENCHMARKS])
    assert len(SUITES) == 18 and sum(map(len, SUITES.values())) == 23
    assert registry.names() == sorted(SUITES)
    for name, tasks in SUITES.items():
        config = registry.resolve(name)
        assert [d.name for d in config.all_task_dirs()] == tasks
        kind, agent = ("build", "build") if name in BUILD_SUITES else ("world", "policy")
        assert config.kind == kind and config.primary_metric == "success"
        assert config.default_agent == agent and config.engines
    assert registry.resolve("sculta@1.0").ref == "sculta@1.0"


def test_task_globs_order_filters_and_errors(tmp_path: Path) -> None:
    _suite(tmp_path, "suite", ["b-push", "a-pick", "c-pick"], extra='tasks = ["c-*", "*"]\n')
    registry = DatasetRegistry([tmp_path])
    config = registry.resolve("suite")
    assert [d.name for d in config.all_task_dirs()] == ["c-pick", "a-pick", "b-push"]
    assert [d.name for d in config.task_dirs(["*pick"])] == ["c-pick", "a-pick"]
    assert [d.name for d in config.task_dirs(["suite/b-*"])] == ["b-push"]  # [task].name
    with pytest.raises(DatasetError, match="version 2.0, not 1.0"):
        registry.resolve("suite@1.0")
    with pytest.raises(DatasetError, match="unknown dataset 'nope'"):
        registry.resolve("nope")
    with pytest.raises(DatasetError, match="no task matching"):
        registry.task_dirs("suite", ["zzz*"])
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "dataset.toml").write_text('[dataset]\nname = "Bad Name"\n')
    with pytest.raises(DatasetError):
        load_dataset(bad / "dataset.toml")


def test_datasets_dir_env_comes_first(tmp_path: Path, monkeypatch) -> None:
    _suite(tmp_path, "sculta", ["mine"])
    monkeypatch.setenv(DATASETS_DIR_ENV, str(tmp_path))
    registry = DatasetRegistry()
    assert registry.resolve("sculta").dir == tmp_path / "sculta"  # Shadows benchmarks/sculta.
    assert "3dcodebench" in registry.names()


def test_datasets_list_and_show() -> None:
    listing = _invoke("datasets", "list").output.splitlines()
    assert [line.split("\t")[0] for line in listing] == [f"{n}@1.0" for n in sorted(SUITES)]
    kinds = {line.split("\t")[0][: -len("@1.0")]: line.split("\t")[1] for line in listing}
    assert kinds == {n: "kind=build" if n in BUILD_SUITES else "kind=world" for n in SUITES}
    rows = json.loads(_invoke("datasets", "list", "--json").output)
    assert {r["name"]: r["n_tasks"] for r in rows} == {k: len(v) for k, v in SUITES.items()}
    shown = json.loads(_invoke("datasets", "show", "chamber-blender").output)
    assert [Path(p).name for p in shown["task_dirs"]] == ["bracket-build", "scene-stack"]
    assert _invoke("datasets", "show", "nope").exit_code == 1


def test_engines_list_shows_all_thirteen_builtin_engines() -> None:
    lines = _invoke("engines", "list", "--sources").output.splitlines()
    assert len(lines) == 13
    assert all("/chamber/engines/manifests/" in line for line in lines)


# --------------------------------------------------------------------------- tasks / export


def test_tasks_check_accepts_datasets_globs_and_suite_paths() -> None:
    suites = [str(BENCHMARKS / s / "dataset.toml") for s in ("bob", "sculta")]
    tasks = [str(BENCHMARKS / "bob" / "rattle-scene")]
    result = _invoke("tasks", "check", *suites, *tasks)  # `chamber tasks check benchmarks/*/*`
    assert result.exit_code == 0, result.output
    assert "0 finding(s) in 2 task(s)" in result.output
    result = _invoke("lint", "-d", "cadquery", "--json")
    assert result.exit_code == 0 and json.loads(result.output) == []
    assert _invoke("tasks", "check", "-d", "sculta", "-t", "nothing*").exit_code == 1


def test_export_materializes_harbor_bundles(tmp_path: Path) -> None:
    result = _invoke("export", "-d", "chamber-blender", "-t", "*stack", "--harbor", "--out",
                     str(tmp_path))  # fmt: skip
    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in tmp_path.iterdir()) == ["scene-stack"]
    bundle = tmp_path / "scene-stack"
    assert (bundle / "tests/test.sh").is_file() and (bundle / "environment/Dockerfile").is_file()
    assert not (BENCHMARKS / "chamber-blender" / "scene-stack" / "tests").exists()
    assert _invoke("export", "-p", str(BENCHMARKS / "bob" / "rattle-scene"), "--out",
                   str(tmp_path)).exit_code == 0  # fmt: skip
    assert (tmp_path / "rattle-scene" / ".chamber/runtime_spec.json").is_file()


def test_rollout_plans_a_dataset(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CHAMBER_CACHE_DIR", str(tmp_path))
    plan = json.loads(_invoke("rollout", "-d", "cadquery", "--gpu-vram-gb", "24").output)
    (row,) = plan["tasks"]
    assert row["engine"] == "cadquery@2.4" and row["paradigm"] == "artifact_build"
    assert row["worker"] == {"gpus": 0, "vram_gb": 0.0}
    assert Path(row["staged"]).is_relative_to(tmp_path / "staged")
    assert row["engine_lock"].startswith("sha256:")


# --------------------------------------------------------------------------- run


class _FakeResult:
    trial_results: list = []


@pytest.fixture
def fake_harbor(tmp_path: Path, monkeypatch) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    async def fake_run_job(config, plugin_configs=()):
        seen["config"] = config
        seen["plugins"] = plugin_configs
        return type("J", (), {"job_dir": tmp_path / "jobs" / "j"})(), _FakeResult()

    monkeypatch.setattr(cli, "_run_job", fake_run_job)
    monkeypatch.setattr(cli, "summarize", lambda result: [])
    monkeypatch.setenv("CHAMBER_CACHE_DIR", str(tmp_path / "cache"))
    return seen


def test_run_dataset_with_harbor_short_flags(fake_harbor, tmp_path: Path) -> None:
    result = _invoke(
        "run", "-d", "chamber-blender", "-t", "*bracket*", "-a", "nop", "-m", "gpt-x",
        "-e", "docker", "-n", "3", "-k", "2", "-o", str(tmp_path / "jobs"), "--skip-lint",
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    config = fake_harbor["config"]
    (task,) = config.tasks
    staged = Path(task.path)
    assert staged.name == "bracket-build" and staged.is_relative_to(tmp_path / "cache" / "staged")
    assert (staged / "tests/test.sh").is_file()
    assert not (BENCHMARKS / "chamber-blender" / "bracket-build" / "tests").exists()
    assert config.agents[0].name == "nop" and config.agents[0].model_name == "gpt-x"
    assert config.environment.import_path.endswith("ChamberDockerEnvironment")
    assert (config.n_concurrent_trials, config.n_samples) == (3, 2)
    assert Path(config.jobs_dir) == tmp_path / "jobs"


def test_run_defaults_to_the_dataset_agent_and_lints_sources(fake_harbor) -> None:
    result = _invoke("run", "-d", "sculta", "--env", "bwrap")
    assert result.exit_code == 0, result.output
    config = fake_harbor["config"]
    assert config.agents[0].import_path == "chamber.agents.build_agent:ChamberBuildAgent"
    assert config.environment.kwargs["track"] == "coding"


def test_run_paths_mix_and_validation(fake_harbor, tmp_path: Path) -> None:
    v03 = REPO / "examples" / "dummy-reach"
    gear = BENCHMARKS / "sculta" / "mcp-gear"
    result = _invoke("run", str(v03), "-p", str(gear), "-p", str(v03), "--skip-lint")
    assert result.exit_code == 0, result.output
    paths = [Path(t.path) for t in fake_harbor["config"].tasks]
    assert paths[0] == v03.resolve()  # chamber/0.3 runs as committed.
    assert paths[1].name == "mcp-gear" and paths[1] != gear.resolve()  # 0.4 is staged.
    assert len(paths) == 2 and fake_harbor["config"].agents[0].name == "oracle"
    assert runner.invoke(app, ["run"]).exit_code == 1
    assert runner.invoke(app, ["run", "-p", str(tmp_path)]).exit_code == 1
    assert runner.invoke(app, ["run", "-d", "nope"]).exit_code == 1


def test_cloud_runs_get_staged_paths_and_the_resolved_agent(monkeypatch, tmp_path: Path) -> None:
    seen: dict[str, Any] = {}

    def fake_ackcs(ctx, paths, **kw):
        seen["paths"], seen["extra"] = paths, kw["extra_args"]
        seen["remote"] = cli.remote_run_args(ctx)

    monkeypatch.setattr(cli, "_run_ackcs", fake_ackcs)
    monkeypatch.setenv("CHAMBER_CACHE_DIR", str(tmp_path))
    result = runner.invoke(app, ["run", "-d", "bob", "-e", "blsc-ackcs", "-k", "3"])
    assert result.exit_code == 0, result.output
    assert [p.name for p in seen["paths"]] == ["rattle-scene"]
    assert seen["paths"][0].is_relative_to(tmp_path / "staged")
    assert seen["extra"] == ["--agent", "build"]
    assert "-d" not in seen["remote"] and "--dataset" not in seen["remote"]
    assert seen["remote"] == ["--n-attempts", "3"]


def test_pack_cli_is_removed() -> None:
    result = runner.invoke(app, ["pack", "export", "x", "--out", "y"])
    assert result.exit_code != 0
    from chamber.trajectories import collector  # The library stays for chamber/0.3 worlds.

    assert callable(collector.export_pack)


def test_run_config_file_drives_an_eval_job(fake_harbor, tmp_path: Path) -> None:
    """`chamber run -c job.yaml` (mode: eval, the default) is the same Harbor job."""
    job = tmp_path / "job.yaml"
    job.write_text(
        "dataset: [chamber-blender]\ntask_name: ['*bracket*']\nagent: nop\nmodel: gpt-x\n"
        f"env: docker\nn_concurrent: 3\nn_attempts: 2\njobs_dir: {tmp_path / 'jobs'}\n"
    )
    result = _invoke("run", "-c", str(job), "-n", "4", "--skip-lint")
    assert result.exit_code == 0, result.output
    config = fake_harbor["config"]
    assert [Path(t.path).name for t in config.tasks] == ["bracket-build"]
    assert config.agents[0].name == "nop" and config.agents[0].model_name == "gpt-x"
    assert config.environment.import_path.endswith("ChamberDockerEnvironment")
    assert (config.n_concurrent_trials, config.n_samples) == (4, 2)  # The flag wins.
    assert Path(config.jobs_dir) == tmp_path / "jobs"
