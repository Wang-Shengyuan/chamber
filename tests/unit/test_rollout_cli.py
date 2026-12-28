"""`chamber rollout`: the plan (unchanged without run flags) and live `--run` on real tasks."""

import json
import os
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chamber.cli.main import app

REPO = Path(__file__).resolve().parents[2]
PUSH = REPO / "benchmarks" / "maniskill3" / "push-cube"
PICK = REPO / "benchmarks" / "maniskill3" / "pick-cube"
runner = CliRunner()
LIVE = ["--physics", "reference", "--sandbox", "local", "--max-turns", "3"]


@pytest.fixture(autouse=True)
def _host_python(monkeypatch) -> None:
    """Workers run on this interpreter, whatever engine venvs the host configures."""
    for key in list(os.environ):
        if key.startswith("CHAMBER_ENGINE_VENV_"):
            monkeypatch.delenv(key)


def _invoke(*args: str):
    return runner.invoke(app, [str(a) for a in args])


@pytest.mark.parametrize("agent", ["random", "vlm-tools"])
def test_boot_circuit_keeps_checkpoint_complete_and_resumable(tmp_path, monkeypatch, agent):
    from chamber.rollout.harnesses.vlm_tools import ChatTools, ToolCall, ToolTurnResponse
    from chamber.scoring import read_records
    from tests.unit.test_native_adapter import write_native_task
    from tests.unit.test_scoring import dataset, invoke
    from tests.unit.test_vlm_tools import _tool_suite

    async def finish(self, **kwargs):
        return ToolTurnResponse([ToolCall("end", "finish", {})])

    monkeypatch.setattr(ChatTools, "turn", finish)
    monkeypatch.delenv("ROBODOJO_EXTS", raising=False)
    suite = _tool_suite(tmp_path)
    adapter = suite / "adapter.py"
    other = dataset(tmp_path, "different-suite")
    (other / "adapter.py").write_text(adapter.read_text())
    adapter.write_text(
        'import os\nif not os.getenv("ROBODOJO_EXTS"):\n'
        '    raise RuntimeError("missing simulator extension")\n' + adapter.read_text()
    )
    tasks = [suite / "slide-a", suite / "slide-b"]
    for i in range(4):
        tasks.append(write_native_task(suite, f"extra-{i}", 'adapter = "../adapter.py:make_world"'))
    out = tmp_path / "run"
    args = (
        "run", "--env", "local", "--workers", "1", "--out", out,
        "-a", agent, "--policy-url", "http://localhost/v1",
        *[arg for path in [*tasks, other / "slide-a"] for arg in ("-p", path)],
    )  # fmt: skip
    result = invoke(*args)
    pool = (
        result["world"]["pool"]
        if agent == "vlm-tools"
        else result["stats"]["extra"]["rollout"]["worlds"]
    )
    assert pool["boots"] == 1 and pool["boot_failures"] == 3
    journal = out / "episodes.jsonl"
    rows = list(read_records(journal))
    assert len(rows) == result["coverage"]["planned"] == len(tasks) + 1
    assert result["coverage"]["missing"] == 0 and result["coverage"]["completed"] == 1
    errors = [r for r in rows if r["status"] == "error"]
    assert {Path(r["task_path"]) for r in errors} == set(tasks)
    assert all(r["error_type"] == "WorkerCrashedError" and r["reward"] == 0 for r in errors)
    assert all("RuntimeError: missing simulator extension" in r["error"] for r in errors)
    assert sum("no hello from" in r["error"] for r in errors) == 3
    assert sum("boot skipped" in r["error"] for r in errors) == 3
    monkeypatch.setenv("ROBODOJO_EXTS", "available")
    resumed = invoke(*args, "--resume", "-f", "WorkerCrashedError")
    retries = list(read_records(journal))[len(rows) :]
    assert len(retries) == len(tasks) and all(r["attempt_index"] == 1 for r in retries)
    assert resumed["coverage"]["completed"] == len(rows)


def test_plan_mode_is_unchanged_without_run_flags(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CHAMBER_CACHE_DIR", str(tmp_path))
    result = _invoke("rollout", "-p", PUSH, "--gpu-vram-gb", "24", "--gpus", "2")
    assert result.exit_code == 0, result.output
    (row,) = json.loads(result.output)["tasks"]
    assert set(row) == {
        "task", "staged", "engine", "engine_lock", "kind", "paradigm", "parallelism",
        "max_envs", "warm_reset", "worker", "workers_per_gpu",
    }  # fmt: skip
    assert row["worker"] == {"gpus": 1, "vram_gb": 4.0} and row["workers_per_gpu"] == {
        "0": 4,
        "1": 4,
    }
    # --plan-only wins over run flags.
    planned = _invoke("rollout", "-p", PUSH, "--plan-only", "--episodes", "3")
    assert planned.exit_code == 0 and "tasks" in json.loads(planned.output)


def test_run_executes_episodes_on_warm_workers_and_exports_verl(tmp_path: Path) -> None:
    out = tmp_path / "run"
    result = _invoke("rollout", "-p", PUSH, "--run", "--episodes", "4", "--workers", "2",
                     "--export-verl", "--out", out, *LIVE)  # fmt: skip
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    stats = payload["stats"]
    assert (stats["episodes"], stats["failed_episodes"], stats["sim_steps"]) == (4, 0, 12)
    assert (stats["worker_boots"], stats["worker_restarts"]) == (2, 0)
    worlds = stats["extra"]["rollout"]["worlds"]
    assert worlds["reuses"] == 2 and worlds["lifecycle"] == "warm_reset"
    assert "vram" in stats and stats["mode"] == "rl"
    assert json.loads((out / "stats.json").read_text())["stats"] == stats
    rows = (out / "verl.jsonl").read_text().splitlines()
    assert len(rows) == 4 and json.loads(rows[0])["num_turns"] == 3
    assert sorted(p.name for p in (out / "workers").iterdir()) == [
        "push-cube-w1.log",
        "push-cube-w2.log",
    ]


def test_single_sample_rl_runs_official_metric(tmp_path: Path) -> None:
    from tests.unit.test_scoring import dataset

    task = dataset(tmp_path) / "slide-a"
    out = tmp_path / "run"
    job = _job_yaml(tmp_path, f"out: {out}\nsandbox: local\ngroups: 1\ngroup_size: 1\n")
    result = _invoke("run", "--mode", "rl", "-p", task, "-c", job)
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["stats"]["mode"] == "rl"
    assert payload["official_score"]["total"] == 1
    assert json.loads((out / "metric.json").read_text()) == payload["official_score"]


def test_run_grpo_groups_with_auto_packed_workers(tmp_path: Path) -> None:
    out = tmp_path / "grpo"
    result = _invoke("rollout", "-p", PUSH, "--groups", "2", "--group-size", "3",
                     "--gpu-vram-gb", "12", "--gpus", "1", "--policy-reserved-gb", "1.2",
                     "--max-staleness", "2", "--export-verl", "--out", out, *LIVE)  # fmt: skip
    assert result.exit_code == 0, result.output
    stats = json.loads(result.output)["stats"]
    assert stats["episodes"] == 6 and stats["failed_episodes"] == 0
    decision = stats["extra"]["rollout"]["worlds"]["decision"]
    # 0.85 * 12 - 1.2 = 9 GB -> two 4.5 GB workers (4 GB + 0.5 GB headroom).
    assert decision["total_workers"] == 2 and decision["workers_per_gpu"] == {"0": 2}
    assert stats["extra"]["rollout"]["staleness"]["max_staleness"] == 2
    rows = [json.loads(r) for r in (out / "verl.jsonl").read_text().splitlines()]
    assert len(rows) == 6 and all("advantage" in r for r in rows)


def test_run_serves_a_multitask_mixture(tmp_path: Path) -> None:
    out = tmp_path / "mix"
    result = _invoke("rollout", "-p", PUSH, "-p", PICK, "--run", "--episodes", "2",
                     "--workers", "1", "--mode", "eval", "--out", out, *LIVE)  # fmt: skip
    assert result.exit_code == 0, result.output
    stats = json.loads(result.output)["stats"]
    assert stats["episodes"] == 4 and stats["failed_episodes"] == 0 and stats["mode"] == "eval"
    worlds = stats["extra"]["rollout"]["worlds"]
    assert worlds["tasks"] == 2 and worlds["boots"] == 4  # eval: a fresh world per episode
    assert {Path(k).name for k in worlds["per_task"]} == {"push-cube", "pick-cube"}


def test_run_rejects_bad_options(tmp_path: Path) -> None:
    bad = _invoke("rollout", "-p", PUSH, "--run", "--mode", "train", "--out", tmp_path)
    assert bad.exit_code != 0 and "--mode" in bad.output
    bad = _invoke("rollout", "-p", PUSH, "--run", "--workers", "many", "--out", tmp_path)
    assert bad.exit_code != 0 and "--workers" in bad.output


def test_grpo_recipe_trains_with_hot_reloads_and_no_restarts() -> None:
    import subprocess
    import sys

    script = REPO / "examples" / "rl_grpo" / "train_grpo.py"
    assert len(script.read_text().splitlines()) < 80
    proc = subprocess.run(
        [sys.executable, str(script), str(PUSH), "--steps", "2", "--max-turns", "3",
         "--physics", "reference"],
        capture_output=True, text=True, timeout=300, cwd=REPO,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    assert "step 1:" in proc.stdout and "'worker_restarts': 0" in proc.stdout


def test_run_multitask_auto_workers_on_a_cpu_only_host(tmp_path: Path, monkeypatch) -> None:
    """P0-3: `--run taskA taskB` with auto-packed workers on a host without GPUs."""
    from chamber.cli import rollout as cli_rollout
    from chamber.gpu.pool import GpuPool
    from chamber.rollout import warm_pool

    monkeypatch.setattr(cli_rollout, "_gpu_pool", lambda *a: GpuPool([]))
    monkeypatch.setattr(warm_pool, "default_cpu_workers", lambda: 2)
    out = tmp_path / "cpu"
    result = _invoke("rollout", PUSH, PICK, "--run", "--episodes", "1", "--out", out, *LIVE)
    assert result.exit_code == 0, result.output
    stats = json.loads(result.output)["stats"]
    assert stats["episodes"] == 2 and stats["failed_episodes"] == 0
    worlds = stats["extra"]["rollout"]["worlds"]
    assert worlds["tasks"] == 2 and worlds["size"] == 2  # 2 CPU workers split over 2 tasks
    for task in worlds["per_task"].values():
        assert task["vram_per_worker_gb"] == 0.0 and task["decision"]["total_workers"] == 1


def test_max_turns_defaults_to_the_task_step_budget() -> None:
    """P1-7: no `--max-turns` covers the task's whole `max_steps`, not 10 turns."""
    import inspect

    from chamber.cli.rollout import default_max_turns, rollout_cmd
    from chamber.rollout.task_env import load_task_launch

    assert inspect.signature(rollout_cmd).parameters["max_turns"].default is None
    steps = load_task_launch(PUSH).max_steps
    assert default_max_turns(PUSH) == steps and steps > 10
    assert default_max_turns(PUSH, chunk=8) == -(-steps // 8)


# --------------------------------------------------------------------------- chamber run --mode rl


def _job_yaml(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "job.yaml"
    path.write_text(body)
    return path


def test_all_episodes_and_tag_stats(tmp_path: Path) -> None:
    from chamber.cli.rollout import _episode_requests, _harness_summary
    from chamber.cli.run_config import RolloutJobConfig
    from chamber.rollout.skyrl_adapter import SkycapEpisode
    from tests.unit.test_native_adapter import make_slider_suite

    suite = make_slider_suite(tmp_path)
    a, b = suite / "slide-a", suite / "slide-b"
    with (suite / "dataset.toml").open("a") as f:
        f.write(
            '\n[defaults.chamber.episode_space]\nkind = "finite"\ncount = 2\n'
            "allow_diagnostic_out_of_range = true\n"
        )
    for task, fields in (
        (a, 'tags = ["a", "both"]'),
        (b, 'tags = ["b", "both"]\nepisode_space = { kind = "finite", count = 1 }'),
    ):
        path = task / "task.toml"
        path.write_text(path.read_text().replace("max_steps", fields + "\nmax_steps"))
    out = tmp_path / "eval"
    job = _job_yaml(tmp_path, f"out: {out}\nseed: 8\nworkers: 1\nsandbox: local\n")
    result = _invoke("run", "-c", job, "-p", a, "-p", b, "--all-episodes")
    assert result.exit_code == 0, result.output
    assert json.loads((out / "metric.json").read_text())["status"] == "diagnostic_only"
    stats = json.loads((out / "stats.json").read_text())["stats"]
    assert sorted((Path(r["task"]).name, r["seed"]) for r in stats["episodes_detail"]) == [
        ("slide-a", 8),
        ("slide-a", 9),
        ("slide-b", 8),
    ]
    assert {k: v["episodes"] for k, v in stats["by_tag"].items()} == {"a": 2, "b": 1, "both": 3}
    opts = RolloutJobConfig(all_episodes=True, seed=8).rollout_opts(out)
    requests = _episode_requests([str(a), str(b)], opts)
    assert [r.seed for r in requests] == [8, 9, 8]
    results = [
        dict(request=r, episode=SkycapEpisode(success=i == 1, reward=i / 2), error=None)
        for i, r in enumerate(requests[:2])
    ]
    results.append(dict(request=requests[2], episode=None, error="failed"))
    summary = _harness_summary(results, 1)
    tags = summary["by_tag"]
    assert tags["a"]["episodes"] == 2 and tags["a"]["reward_mean"] == 0.25
    assert tags["b"]["failed_count"] == 1 and tags["b"]["completed"] == 0
    assert tags["both"]["success_rate"] == pytest.approx(1 / 3)
    assert tags["both"]["completed_success_rate"] == 0.5
    assert tags["both"]["reward_mean"] == pytest.approx(0.5 / 3)
    assert summary["tag_macro_success_rate"] == pytest.approx((0.5 + 0 + 1 / 3) / 3)


@pytest.mark.parametrize("space", ["", 'episode_space = { kind = "unbounded" }'])
def test_all_episodes_rejects_nonfinite_before_launch(tmp_path: Path, space: str) -> None:
    from tests.unit.test_native_adapter import make_slider_suite

    suite = make_slider_suite(tmp_path)
    task = suite / "slide-b"
    path = task / "task.toml"
    path.write_text(path.read_text().replace("max_steps", space + "\nmax_steps"))
    args = ("rollout", "-p", task, "--all-episodes", "--out", tmp_path / "run")
    result = _invoke(*args)
    assert result.exit_code != 0 and "finite episode_space" in result.output
    assert "slide-b" in result.output and not (tmp_path / "run").exists()
    for flag in ("--episodes", "--groups"):
        result = _invoke(*args, flag, "2")
        assert result.exit_code != 0 and "cannot be combined" in result.output


def test_run_print_config_resolves_files_and_flags_without_booting(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("CHAMBER_CACHE_DIR", str(tmp_path / "cache"))
    job = _job_yaml(tmp_path, f"mode: rl\npaths: [{PUSH}]\nepisodes: 4\ngpu-vram-gb: 24\n"
                              "gpus: 2\nexport_verl: true\n")  # fmt: skip
    override = tmp_path / "override.json"
    override.write_text(json.dumps({"episodes": 6, "policy": "openai-vlm"}))
    result = _invoke("run", "-c", job, "-c", override, "-m", "qwen-vl", "--print-config")
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    config = payload["config"]
    assert (config["mode"], config["episodes"], config["policy"]) == ("rl", 6, "openai-vlm")
    assert config["policy_model"] == "qwen-vl" and config["model"] is None  # -m: the policy
    assert config["export_atif"] is True and config["export_verl"] is True
    (row,) = payload["plan"]["tasks"]
    assert row["workers_per_gpu"] == {"0": 4, "1": 4} and row["worker"]["vram_gb"] == 4.0
    assert not (tmp_path / "jobs").exists()  # Nothing booted, nothing written.
    # Without tasks there is no plan, and eval stays the default mode.
    bare = json.loads(_invoke("run", "--print-config").output)
    assert bare["config"]["mode"] == "eval" and bare["plan"] is None


@pytest.mark.parametrize("runtime", ["responses", "responses-sync"])
def test_request_timeout_precedence(tmp_path, monkeypatch, runtime):
    from chamber.cli import rollout

    async def capture(tasks, opts):
        cfg = rollout._harness_cfg(opts)
        return {"request": cfg.request_timeout_s, "episode": cfg.episode_timeout_s}

    monkeypatch.setattr(rollout, "run_rollout", capture)
    base = f"mode: rl\npolicy: vlm-tools\nharness_runtime: {runtime}\nepisode_timeout_s: 2500\n"
    job = _job_yaml(tmp_path, base)
    args = ("run", "-c", job, "-p", PUSH)
    assert json.loads(_invoke(*args).output) == {"request": 2500, "episode": 2500}
    job.write_text(base + "request_timeout_s: 1200\n")
    assert json.loads(_invoke(*args).output) == {"request": 1200, "episode": 2500}
    result = _invoke(*args, "--request-timeout", "1800")
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {"request": 1800, "episode": 2500}


@pytest.mark.parametrize("entry", ["eval", "rl", "rollout"])
def test_episode_limits_across_selected_datasets(tmp_path, monkeypatch, entry):
    from chamber.cli import rollout
    from tests.unit.test_native_adapter import make_slider_suite

    async def capture(tasks, opts):
        cfg = rollout._harness_cfg(opts)
        return [cfg.episode_timeout_s, cfg.request_timeout_s, cfg.max_turns, cfg.max_idle_turns]

    monkeypatch.setattr(rollout, "run_rollout", capture)
    tasks = []
    for name, timeout in (("plain", None), ("slow", 2400.5), ("fast", 120)):
        suite = make_slider_suite(tmp_path, name)
        if timeout is not None:
            with (suite / "dataset.toml").open("a") as stream:
                stream.write(f"\n[runtime]\nepisode_timeout_s = {timeout}\n")
        tasks.append(suite / "slide-a")
    command = ("rollout", "--run") if entry == "rollout" else ("run", "--mode", entry)
    args = (*command, "-a", "vlm-tools", "--harness-runtime", "responses", "--sandbox", "local")

    def limits(*flags):
        result = _invoke(*args, *flags)
        assert result.exit_code == 0, result.output
        return json.loads(result.output)

    assert limits(tasks[0]) == [900, 900, 128, None]
    # The 900-second fallback is not a floor, even with an undeclared task in the mix.
    assert limits(tasks[0], tasks[2]) == [120, 120, 128, None]
    assert limits(*tasks) == [2400.5, 2400.5, 128, None]
    assert sorted(limits(*tasks, "--shard", f"{i}/3")[0] for i in range(3)) == [120, 900, 2400.5]
    flags = ("--episode-timeout-s", "900", "--max-turns", "8", "--max-idle-turns", "3")
    assert limits(*tasks, *flags) == [900, 900, 8, 3]
    if entry != "rollout":
        config = limits(*tasks, "--print-config")
        assert config["config"]["episode_timeout_s"] == 2400.5
        assert not any(key.startswith("_") for key in config["config"])
        assert [t["episode_timeout_s"] for t in config["plan"]["tasks"]] == [None, 2400.5, 120]
        job = _job_yaml(tmp_path, "episode-timeout-s: 900\nmax_idle_turns: 4\n")
        overlay = tmp_path / "override.json"
        overlay.write_text('{"max_turns": 12}')
        files = ("-c", job, "-c", overlay)
        assert limits(*tasks, *files) == [900, 900, 12, 4]
        flags = ("--episode-timeout-s", "4.5", "--max-turns", "5", "--max-idle-turns", "2")
        assert limits(*tasks, *files, *flags) == [4.5, 4.5, 5, 2]


def test_checkpoint_uses_effective_timeout_across_yaml_and_cli(tmp_path):
    from tests.unit.test_native_adapter import make_slider_suite

    suite = make_slider_suite(tmp_path)
    with (suite / "dataset.toml").open("a") as stream:
        stream.write("\n[runtime]\nepisode_timeout_s = 1800\n")
    out = tmp_path / "run"
    args = ("run", "--mode", "rl", "--sandbox", "local", suite / "slide-a", "--out", out)
    job = _job_yaml(tmp_path, "episode_timeout_s: 900\n")
    result = _invoke(*args, "-c", job)
    assert result.exit_code == 0, result.output
    manifest = out / "manifest.json"
    plan = json.loads(manifest.read_text())
    assert plan["settings"]["episode_timeout_s"] == 900
    # A pre-existing manifest may contain a YAML integer. Do not rewrite it on resume.
    plan["settings"]["episode_timeout_s"] = 900
    original = json.dumps(plan)
    manifest.write_text(original)
    result = _invoke(*args, "--resume", "--episode-timeout-s", "900")
    assert result.exit_code == 0, result.output
    changed = _invoke(*args, "--resume")
    assert changed.exit_code != 0 and "settings.episode_timeout_s" in changed.output
    assert manifest.read_text() == original


@pytest.mark.parametrize("flag", ["--max-turns", "--max-idle-turns", "--episode-timeout-s"])
@pytest.mark.parametrize("invalid", ["0", "-1", "nan", "inf"])
def test_invalid_episode_limits(flag, invalid):
    result = _invoke("run", "--mode", "rl", "-a", "vlm-tools", flag, invalid, "--print-config")
    assert result.exit_code != 0 and flag in result.output


def test_invalid_episode_timeout_fails_before_launch(tmp_path):
    from tests.unit.test_native_adapter import make_slider_suite

    bad = _invoke("run", "--episode-timeout-s", "nan")
    assert bad.exit_code != 0 and "episode_timeout_s" in bad.output
    suite = make_slider_suite(tmp_path)
    with (suite / "dataset.toml").open("a") as stream:
        stream.write("\n[runtime]\nepisode_timeout_s = -1\n")
    out = tmp_path / "run"
    bad = _invoke("run", "--mode", "rl", suite / "slide-a", "--out", out)
    assert bad.exit_code != 0 and "runtime.episode_timeout_s" in bad.output
    assert not out.exists()


@pytest.mark.parametrize("entry", ["max_turns: 1.5", "max_turns: true", "episode_timeout_s: true"])
def test_invalid_episode_limits_in_job_files(tmp_path, entry):
    bad = _invoke("run", "-c", _job_yaml(tmp_path, entry), "--print-config")
    assert bad.exit_code != 0 and entry.split(":")[0].replace("_", "-") in bad.output


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_invalid_request_timeout(value):
    result = _invoke("run", "--request-timeout", value, "--print-config")
    assert result.exit_code != 0 and "request_timeout_s" in result.output


def test_run_config_errors_fail_cleanly(tmp_path: Path) -> None:
    bad = _invoke("run", "-c", _job_yaml(tmp_path, "mode: rl\nepisodez: 3\n"), "--print-config")
    assert bad.exit_code != 0 and "episodez" in bad.output
    bad = _invoke("run", "--mode", "train", "-p", PUSH, "--print-config")
    assert bad.exit_code != 0 and "--mode" in bad.output
    bad = _invoke("run", "-c", tmp_path / "missing.yaml")
    # Rich wraps long tmp_path strings inside an 80-column panel under TERM=dumb / xdist.
    assert bad.exit_code != 0 and "missing.yaml" in re.sub(r"[│\s]+", "", bad.output)


def test_run_mode_rl_writes_atif_v16_trajectories(tmp_path: Path) -> None:
    from harbor.models.trajectories import Trajectory

    job = _job_yaml(
        tmp_path,
        "physics: reference\nsandbox: local\nmax_turns: 3\nworkers: 1\n"
        "keep_images: true\nexport_verl: true\nexport_lerobot: true\n",
    )
    result = _invoke("run", "--mode", "rl", "-p", PUSH, "-c", job, "-k", "2",
                     "-o", tmp_path / "jobs", "--job-name", "rl")  # fmt: skip
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    out = tmp_path / "jobs" / "rl"
    assert payload["out"] == str(out) and payload["stats"]["mode"] == "rl"
    assert payload["stats"]["episodes"] == 2 and payload["stats"]["failed_episodes"] == 0
    assert payload["atif"] == {"dir": str(out / "trajectories"), "files": 2}
    files = sorted((out / "trajectories").glob("*.atif.json"))
    assert len(files) == 2
    for path in files:
        model = Trajectory.model_validate(json.loads(path.read_text()))
        assert model.schema_version == "ATIF-v1.6"
        assert [s.source for s in model.steps] == ["user", "agent"] * 3
        images = [p for p in model.steps[0].message if p.type == "image"]
        assert images and (path.parent / images[0].source.path).is_file()
        assert model.steps[1].tool_calls[0].function_name == "act"
        assert "success" in model.final_metrics.extra
    assert len((out / "verl.jsonl").read_text().splitlines()) == 2
    lerobot = payload["lerobot"]
    assert lerobot["episodes"] == 2 and lerobot["frames"] >= 6 and lerobot["cameras"]
    assert (out / "lerobot" / "meta" / "info.json").is_file()


def test_rollout_alias_is_hidden_from_help() -> None:
    result = _invoke("--help")
    commands = result.output.split("Commands")[-1].split()
    assert result.exit_code == 0 and "rollout" not in commands
    assert "serve-rollout" in commands
    assert "--mode" in _invoke("run", "--help").output


def test_run_mode_rl_calibrate_vram_replans_from_a_real_probe_worker(
    tmp_path: Path, monkeypatch
) -> None:
    """`--calibrate-vram`: the probe's measured 6 GB (not push-cube's declared 4 GB) sizes it."""
    from chamber.rollout import single_pool

    readings = iter([2.0, 8.0])  # GPU 0 before / after the probe's first reset
    monkeypatch.setattr(single_pool, "default_vram_reader", lambda gpu: next(readings))
    job = _job_yaml(tmp_path, "physics: reference\nsandbox: local\nmax_turns: 2\n"
                              "gpu_vram_gb: 24\ntarget_vram_util: 0.4\n")  # fmt: skip
    result = _invoke("run", "--mode", "rl", "-p", PUSH, "-c", job, "-k", "2", "--calibrate-vram",
                     "--jobs-dir", tmp_path / "jobs", "--job-name", "cal")  # fmt: skip
    assert result.exit_code == 0, result.output
    worlds = json.loads(result.output)["stats"]["extra"]["rollout"]["worlds"]
    assert worlds["vram_calibration"] == {
        "enabled": True,
        "static_vram_gb": 4.0,
        "measured_vram_gb": 6.0,
        "planned_workers_before": 2,  # 9.6 // 4.5
        "planned_workers_after": 1,  # 9.6 // 6.5
        "probe_gpu": 0,
        "before_gb": 2.0,
        "after_gb": 8.0,
        "min_probe_vram_gb": 0.25,
    }
    assert (worlds["size"], worlds["boots"], worlds["reuses"], worlds["restarts"]) == (1, 1, 1, 0)


def test_open_rua_codex_opt_in(tmp_path: Path) -> None:
    from chamber.cli.rollout import _harness_cfg
    from chamber.cli.run_config import load_run_config

    job = _job_yaml(tmp_path, "mode: rl\nagent: open-rua\ncodex_multi_agent: true\n")
    cfg = _harness_cfg(load_run_config([job]).rollout_opts(tmp_path))
    assert cfg.harness == "open-rua" and cfg.codex_multi_agent is True


def test_calibrate_vram_and_agent_mini_swe_agent_config_keys(tmp_path: Path) -> None:
    from chamber.cli.run_config import load_run_config

    cfg = load_run_config([_job_yaml(tmp_path, "mode: rl\nagent: mini-swe-agent\n"
                                               "calibrate-vram: true\n")])  # fmt: skip
    opts = cfg.rollout_opts(tmp_path)
    assert opts["policy"] == "mini-swe-agent" and opts["calibrate_vram"] is True
    bad = _invoke("run", "-p", PUSH, "--calibrate-vram", "--skip-lint")
    assert bad.exit_code != 0 and "--mode rl" in bad.output
