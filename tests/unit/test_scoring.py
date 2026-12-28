"""Checkpoint and scoring contracts, using local fake worlds and stdlib metrics."""

import asyncio
import json
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from chamber import __version__
from chamber.cli import rollout, run_config
from chamber.cli.checkpoint import SETTINGS, Checkpoint
from chamber.cli.main import app
from chamber.cli.rollout import _harness_summary
from chamber.cli.run_config import RolloutJobConfig
from chamber.rollout.adapters.worker import AdapterHandler
from chamber.rollout.episode import EpisodeConfig, EpisodeResult, apply_verdict
from chamber.rollout.protocol import RolloutRequest, RolloutTrajectory, VerifyResult
from chamber.scoring import read_records, score_runs
from chamber.spec.dataset import DatasetError, load_dataset
from tests.unit.test_native_adapter import make_slider_suite

METRIC = """
import argparse, json, sys
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("-i", type=Path, required=True)
p.add_argument("-o", type=Path, required=True)
args = p.parse_args()
rows = [json.loads(line) for line in args.i.read_text().splitlines()]
args.o.write_text(json.dumps({"python":sys.executable,"wins":sum(r["success"] for r in rows),
    "total":len(rows)}))
"""


def invoke(*args):
    result = CliRunner().invoke(app, [str(arg) for arg in args])
    assert result.exit_code == 0, (result.output, result.exception)
    return json.loads(result.output)


def dataset(root, name="slider-suite"):
    suite = make_slider_suite(root, name)
    with (suite / "dataset.toml").open("a") as stream:
        stream.write('metric_script = "metric.py"\n')
    (suite / "metric.py").write_text(METRIC)
    return suite


def test_harness_denominator_and_checkpoint_before_next_episode(tmp_path):
    suite = make_slider_suite(tmp_path)
    a, b = [RolloutRequest(suite / "slide-a", i) for i in range(2)]
    ep = EpisodeResult(reset_info={"scene_seed": 7, "layout": 3, "layout_index": 0})
    native = {"nested": [{"points": 5}]}
    apply_verdict(ep, VerifyResult(1, True, {"raw_score": 0.4}, native), EpisodeConfig())
    journal = Checkpoint({"out": tmp_path}, [a, b])
    assert not journal.path.read_bytes()
    journal.record(a, ep, None, 0.25)
    (first,) = read_records(journal.path)
    assert first["actual_seed"] == 7 and first["layout"] == 3
    assert first["scene_seed"] == 7 and first["layout_index"] == 0
    assert first["raw_score"] == 0.4 and first["native_scores"] == native
    interrupted = score_runs([tmp_path])
    assert interrupted["success_rate"] == 0.5 and interrupted["coverage"]["missing"] == 1
    journal.record(b, None, "crash", 0.1)
    summary = _harness_summary(
        [dict(request=a, episode=ep, error=None), dict(request=b, episode=None, error="crash")], 1
    )
    assert summary["success_rate"] == summary["reward_mean"] == 0.5
    assert summary["completed_success_rate"] == 1
    assert summary["total_episodes"] == 2
    assert summary["completed"] == summary["failed_count"] == 1


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_breakdown_is_invalid_before_and_after_dense_selection(bad):
    with pytest.raises(ValueError, match="progress"):
        AdapterHandler(object(), max_steps=1)._grade({"success": False, "progress": bad})
    for key in ("progress", None):
        ep = EpisodeResult()
        verdict = SimpleNamespace(success=True, reward=1, breakdown={"progress": bad})
        apply_verdict(ep, verdict, EpisodeConfig(dense_reward_key=key))
        assert not ep.reward_valid and not ep.trainable and ep.error_kind
        assert not ep.success and ep.reward == 0
        json.dumps(ep.breakdown, allow_nan=False)


def test_invalid_native_grade_is_recorded_as_error_with_full_official_denominator(tmp_path):
    suite = dataset(tmp_path)
    win, invalid, missing = [RolloutRequest(suite / "slide-a", i) for i in range(3)]
    journal = Checkpoint({"out": tmp_path}, [win, invalid, missing])
    journal.record(win, EpisodeResult(success=True, reward=1), None, 1)
    ep = EpisodeResult()
    apply_verdict(ep, VerifyResult(0, False, native_scores={"valid": False}), EpisodeConfig())
    journal.record(invalid, ep, None, 1)
    _, row = read_records(journal.path)
    assert row["status"] == "error" and row["error_kind"]
    assert not row["reward_valid"] and not row["trainable"]
    report = score_runs([tmp_path], suite)
    assert report["success_rate"] == pytest.approx(1 / 3)
    assert report["completed_success_rate"] == 1 and report["official_score"]["total"] == 3


def _stub_rollout_episodes(monkeypatch, wins, completed):
    """Keep the real runners, checkpoint and scoring. Stub only workers and episode outcomes."""
    from chamber.rollout import harness
    from chamber.rollout.scheduler import AsyncRolloutPool
    from tests.unit.test_rollout_pool import make_pool

    sessions = {}

    async def policy_episode(self, slot, traj, queued_at, fresh):
        seed = traj.request.seed
        if seed >= completed:
            # A late error invalidates even a provisional win and its partial reward.
            traj.error = "interrupted"
            traj.success = True
            traj.episode_reward = 0.75 if seed == completed else 0.0
        else:
            traj.success = seed < wins
            traj.episode_reward = 1.0 if traj.success else 0.1
        return traj

    async def harness_episode(worker, request, **kwargs):
        index = request.metadata["group_index"]
        if index >= completed:
            sessions[index] = request.session_id
            raise RuntimeError(f"worker failed: {index}")
        return EpisodeResult(success=index < wins, reward=1.0 if index < wins else 0.1)

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CHAMBER_POLICY_API_KEY", raising=False)
    monkeypatch.setattr(rollout, "_world_pool", lambda *_: make_pool(size=1))
    monkeypatch.setattr(AsyncRolloutPool, "_episode", policy_episode)
    monkeypatch.setattr(rollout, "run_agent_episode", harness_episode)
    monkeypatch.setattr(harness, "run_build_episode", harness_episode)
    return sessions


@pytest.mark.parametrize(
    "section,policy",
    [
        ("stats", "random"),
        ("world", "mini-swe-agent"),
        ("world", "vlm-tools"),
        ("build", "mini-swe-agent"),
    ],
)
@pytest.mark.parametrize("wins,losses,errors", [(6, 2, 2), (6, 4, 0), (0, 0, 10), (0, 10, 0)])
def test_rollout_counts_match_offline_score(
    tmp_path, monkeypatch, section, policy, wins, losses, errors
):
    suite = make_slider_suite(tmp_path)
    task = suite / "slide-a"
    if section == "build":
        from tests.unit.test_rollout_build_tasks import PNG, TASK_TOML

        (task / "task.toml").write_text(TASK_TOML)
        (task / "input" / "views").mkdir(parents=True)
        (task / "input" / "spec.json").write_text("{}")
        (task / "input" / "views" / "front.png").write_bytes(PNG)
    with (suite / "dataset.toml").open("a") as stream:
        stream.write('\n[defaults.chamber]\ntags = ["a", "both", "a"]\n')
    completed = wins + losses
    total = completed + errors
    sessions = _stub_rollout_episodes(monkeypatch, wins, completed)
    out = tmp_path / "run"
    config = RolloutJobConfig(
        policy=policy,
        policy_url="http://example.invalid",
        harness_bin=sys.executable,
        export_atif=False,
        sandbox="local",
        episodes=total if section == "stats" else None,
        groups=None if section == "stats" else 1,
        group_size=total,
    )
    asyncio.run(rollout.run_rollout([task], config.rollout_opts(out, world_mode="eval")))
    runtime = json.loads((out / "stats.json").read_text())[section]
    offline = score_runs([out], suite)

    reward_mean = (wins + 0.1 * losses) / total
    expected = {
        "total_episodes": total,
        "completed": completed,
        "failed_count": errors,
        "failed_episodes": errors,
        "successful_episodes": wins,
        "success_rate": wins / total,
        "completed_success_rate": wins / completed if completed else 0.0,
        "reward_mean": reward_mean,
        "mean_reward": reward_mean,
    }
    for summary in (runtime, offline):
        assert {key: summary[key] for key in expected} == expected
    expected_tags = {tag: {"episodes": total, **expected} for tag in ("a", "both")}
    assert runtime["by_tag"] == offline["by_tag"] == expected_tags
    assert runtime["tag_macro_success_rate"] == wins / total

    details = runtime["episodes_detail"]
    assert sum(row["status"] == "ok" for row in details) == completed
    if section == "stats":
        assert runtime["episodes"] == completed and len(details) == total
        for row in details:
            assert row["success"] is (row["seed"] < wins)
            if row["seed"] >= completed:
                assert row["status"] == "error" and row["reward"] == 0.0
            if errors and row["seed"] == completed:
                assert row["raw_reward"] == 0.75
            else:
                assert "raw_reward" not in row
    else:
        assert runtime["episodes"] == total and len(details) == completed
        failed = runtime["failed"]
        assert len(failed) == len(sessions) == errors
        assert len(set(sessions.values())) == errors
        assert {row["group_index"]: row["session_id"] for row in failed} == sessions
        journal = {row["group_index"]: row for row in read_records(out / "episodes.jsonl")}
        for row in failed:
            assert row["task"] == str(task) and row["seed"] == 0 and row["status"] == "error"
            index = row["group_index"]
            message = f"worker failed: {index}"
            assert row["error"] == journal[index]["error"] == f"RuntimeError: {message}"
            assert row["error_info"] == {"type": "RuntimeError", "message": message}


def test_harness_does_not_count_a_partial_result_after_error(tmp_path):
    task = make_slider_suite(tmp_path) / "slide-a"
    path = task / "task.toml"
    path.write_text(path.read_text().replace("max_steps", 'tags = ["a"]\nmax_steps'))
    req = RolloutRequest(task, 0)
    row = dict(request=req, episode=EpisodeResult(success=True, reward=1), error="interrupted")
    summary = _harness_summary([row], 1)
    assert summary["successful_episodes"] == summary["completed"] == 0
    assert summary["failed_count"] == 1 and not summary["episodes_detail"]
    tag = summary["by_tag"]["a"]
    assert tag["episodes"] == tag["total_episodes"] == tag["failed_count"] == 1
    assert tag["completed"] == tag["successful_episodes"] == 0
    assert tag["success_rate"] == tag["completed_success_rate"] == tag["reward_mean"] == 0.0
    (failed,) = summary["failed"]
    assert failed["session_id"] == req.session_id and failed["group_index"] is None
    assert failed["status"] == "error" and failed["error"] == "interrupted"


@pytest.mark.parametrize(
    "flag", [{"official_score_available": False}, {"status": "diagnostic_only"}]
)
def test_rollout_keeps_explicit_metric_diagnostics(tmp_path, monkeypatch, flag):
    suite = dataset(tmp_path)
    diagnostic = {**flag, "reason": "missing POLICY_BUDGET_WEIGHTED", "partial": 0.5}
    (suite / "metric.py").write_text(
        METRIC.split("args.o.write_text")[0] + f"args.o.write_text(json.dumps({diagnostic!r}))"
    )
    _stub_rollout_episodes(monkeypatch, wins=1, completed=1)
    out = tmp_path / "run"
    result = invoke("run", "-p", suite / "slide-a", "--env", "local", "--out", out)
    assert result["stats"]["success_rate"] == 1
    assert json.loads((out / "metric.json").read_text()) == diagnostic
    for data in (result, json.loads((out / "summary.json").read_text()), score_runs([out], suite)):
        assert data["official_score"] == diagnostic
        assert data["official_score_available"] is False
        assert any(diagnostic["reason"] in warning for warning in data["warnings"])
        assert data["coverage"]["completed"] == 1


def test_rollout_fails_on_metric_integrity_error(tmp_path, monkeypatch):
    suite = dataset(tmp_path)
    (suite / "metric.py").write_text('raise ValueError("physical layout collision")\n')
    _stub_rollout_episodes(monkeypatch, wins=1, completed=1)
    out = tmp_path / "run"
    result = CliRunner().invoke(
        app, ["run", "-p", str(suite / "slide-a"), "--env", "local", "--out", str(out)]
    )
    assert result.exit_code != 0 and "physical layout collision" in result.output
    assert list(read_records(out / "episodes.jsonl"))[0]["success"]
    with pytest.raises(ValueError, match="physical layout collision"):
        score_runs([out], suite)


def test_mixed_run_scores_each_trusted_dataset_and_filters_override(tmp_path, monkeypatch):
    first, second = [dataset(tmp_path, name) for name in ("first", "second")]
    (second / "metric.py").write_text(METRIC.replace('"wins"', '"second_wins"'))
    _stub_rollout_episodes(monkeypatch, wins=1, completed=1)
    out = tmp_path / "run"
    report = invoke(
        "run", "-p", first / "slide-a", "-p", second / "slide-a", "--env", "local", "--out", out
    )
    assert report["official_score_available"] is True
    results = report["official_score"]["by_dataset"]
    assert results["first@1.0"]["wins"] == results["second@1.0"]["second_wins"] == 1
    assert all(result["total"] == 1 for result in results.values())
    plan = json.loads((out / "manifest.json").read_text())
    assert {item["dataset"] for item in plan["episodes"]} == set(results)
    assert {Path(item["task_path"]).parent for item in plan["episodes"]} == {first, second}

    monkeypatch.setenv("CHAMBER_DATASETS_DIR", str(tmp_path))
    assert invoke("score", out, "--json")["official_score"] == report["official_score"]
    (second / "metric.py").write_text('raise ValueError("second metric failed")')
    with pytest.raises(ValueError, match="second metric failed"):
        score_runs([out])
    only = invoke("score", out, "--dataset", first, "--json")
    assert only["total_episodes"] == only["coverage"]["planned"] == 1
    assert only["official_score"] == results["first@1.0"]
    with pytest.raises(ValueError, match="does not match"):
        score_runs([out], dataset(tmp_path, "unrelated"))


def test_dataset_identity_separates_same_task_keys_and_missing_episodes(tmp_path, monkeypatch):
    monkeypatch.setenv("CHAMBER_DATASETS_DIR", str(tmp_path))
    plans = []
    for name in ("first", "second"):
        dataset(tmp_path, name)
        plans.append(dict(task_id="shared", seed=0, dataset=f"{name}@1.0", dataset_commit=name))
    (tmp_path / "manifest.json").write_text(json.dumps({"episodes": plans}))
    (tmp_path / "episodes.jsonl").write_text(json.dumps(dict(plans[0], success=True)))
    report = score_runs([tmp_path])
    assert report["coverage"]["missing"] == 1 and report["coverage"]["unique_tasks"] == 2
    assert report["success_rate"] == 0.5
    results = report["official_score"]["by_dataset"]
    assert results["first@1.0"]["wins"] == 1
    assert results["second@1.0"]["wins"] == 0 and results["second@1.0"]["total"] == 1


def test_grouped_plan_skips_single_trial_metric_but_single_samples_do_not(tmp_path, monkeypatch):
    suite = dataset(tmp_path)
    (suite / "metric.py").write_text('raise ValueError("single trial metric ran")')
    _stub_rollout_episodes(monkeypatch, wins=1, completed=1)
    task = suite / "slide-a"
    out = tmp_path / "run"
    cfg = RolloutJobConfig(groups=1, group_size=2, sandbox="local", export_atif=False)
    result = asyncio.run(rollout.run_rollout([task], cfg.rollout_opts(out, world_mode="eval")))
    assert result["stats"]["total_episodes"] == 2
    for report in (result, score_runs([out], suite), json.loads((out / "stats.json").read_text())):
        assert report["official_score_available"] is False
        assert report["official_score"] == {
            "status": "diagnostic_only",
            "reason": "grouped rollout (multiple group_index samples per seed)",
        }
    single = tmp_path / "single"
    single.mkdir()
    rows = [
        dict(task_id="hub/slide-a", seed=i, group_index=0, init_state_idx=0, success=True)
        for i in range(2)
    ]
    (single / "episodes.jsonl").write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="single trial metric ran"):
        score_runs([single], suite)


def test_resumed_scoring_failure_archives_previous_reports(tmp_path, monkeypatch):
    suite = dataset(tmp_path)
    (suite / "metric.py").write_text(
        METRIC.replace(
            "args.o.write_text",
            'if rows[0]["success"]: raise ValueError("bad state")\nargs.o.write_text',
        )
    )
    _stub_rollout_episodes(monkeypatch, wins=0, completed=1)
    out = tmp_path / "run"
    args = ["run", "-p", str(suite / "slide-a"), "--env", "local", "--out", str(out)]
    invoke(*args)
    previous = {
        name: (out / name).read_bytes() for name in ("summary.json", "metric.json", "stats.json")
    }
    journal = out / "episodes.jsonl"
    row = next(iter(read_records(journal)))
    journal.write_text(json.dumps(dict(row, status="error", error_type="CancelledError")) + "\n")
    _stub_rollout_episodes(monkeypatch, wins=1, completed=1)
    result = CliRunner().invoke(app, [*args, "--resume"])
    assert result.exit_code != 0 and "bad state" in result.output
    assert len(list(read_records(journal))) == 2
    (snapshot,) = (out / "stale_reports").iterdir()
    for name, data in previous.items():
        assert not (out / name).exists()
        assert (snapshot / name).read_bytes() == data


def test_run_and_resume_real_worker(tmp_path):
    suite = dataset(tmp_path)
    out = tmp_path / "eval"
    adapter = suite / "adapter.py"
    with adapter.open("a") as stream:
        stream.write("""
class GradedSlider(Slider):
    def reset(self, seed, options=None):
        self.seed = seed
        return super().reset(seed, options)

    def grade(self):
        from pathlib import Path
        if self.seed == 1 and not (Path(__file__).parent.parent / "worker-ready").exists():
            raise RuntimeError("intentional grade failure")
        return {"success":True, "reward":0.2, "raw_score":37.5,
                "native_scores":{"STEPS":[{"name":"pick", "points":12, "valid":False}],
                                 "budget_evidence":{"source":"SDK", "remaining":None},
                                 "weighted_scoring_metric":"POLICY_BUDGET_WEIGHTED"}}

def make_world(**kwargs):
    return GradedSlider(**kwargs)
""")
    args = (
        "run",
        "--mode",
        "eval",
        "-p",
        suite / "slide-a",
        "--env",
        "local",
        "--out",
        out,
        "-k",
        "2",
    )
    invoke(*args)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["dataset"] == "slider-suite@1.0"
    assert [i["seed"] for i in manifest["episodes"]] == [0, 1]
    path = out / "episodes.jsonl"
    rows = sorted(read_records(path), key=lambda r: r["seed"])
    ok, failed = rows
    assert ok["status"] == "ok" and ok["reward"] == 1 and ok["raw_score"] == 37.5
    assert ok["native_scores"] == {
        "STEPS": [{"name": "pick", "points": 12, "valid": False}],
        "budget_evidence": {"source": "SDK", "remaining": None},
        "weighted_scoring_metric": "POLICY_BUDGET_WEIGHTED",
    }
    assert failed["status"] == "error" and not failed["success"] and failed["reward"] == 0
    assert failed["error_type"] == "RuntimeError" and failed["error_kind"] == "env_unstable"
    assert ok["attempt_index"] == failed["attempt_index"] == 0
    assert "intentional grade failure" in failed["error"]
    stats = json.loads((out / "stats.json").read_text())["stats"]
    assert stats["total_episodes"] == 2
    assert stats["episodes"] == stats["completed"] == stats["successful_episodes"] == 1
    assert stats["failed_count"] == 1
    assert stats["success_rate"] == 0.5 and stats["completed_success_rate"] == 1
    assert {r["seed"]: r["status"] for r in stats["episodes_detail"]} == {0: "ok", 1: "error"}
    summary = json.loads((out / "summary.json").read_text())
    assert summary["successful_episodes"] == 1
    assert summary["official_score"] == json.loads((out / "metric.json").read_text())
    assert summary["success_rate"] == 0.5 and summary["official_score"]["total"] == 2
    (tmp_path / "worker-ready").touch()
    before = path.read_bytes()
    invoke(*args, "--resume")
    assert path.read_bytes() == before
    invoke(*args, "--resume", "--filter-error-type", "RuntimeError")
    assert path.read_bytes().startswith(before)
    retried = list(read_records(path))
    assert len(retried) == 3 and retried[-1]["seed"] == 1
    assert retried[-1]["attempt_index"] == 1 and retried[-1]["error_type"] is None
    assert retried[-1]["native_scores"] == ok["native_scores"]
    final = json.loads((out / "summary.json").read_text())
    assert final["successful_episodes"] == 2
    assert final["coverage"]["duplicates"] == 1
    assert final["official_score"] == {"python": sys.executable, "wins": 2, "total": 2}
    assert final["success_rate"] == 1
    invoke(*args, "--resume")
    assert len(list(read_records(path))) == 3
    assert CliRunner().invoke(app, [*map(str, args[:-1]), "3", "--resume"]).exit_code != 0


def test_resume_preserves_independent_group_samples(tmp_path):
    task = make_slider_suite(tmp_path) / "slide-a"
    out = tmp_path / "group"
    args = (
        "rollout",
        task,
        "--out",
        out,
        "--groups",
        "1",
        "--group-size",
        "3",
        "--workers",
        "1",
        "--sandbox",
        "local",
    )
    invoke(*args)
    path = out / "episodes.jsonl"
    rows = list(read_records(path))
    assert len(rows) == 3
    rows[1].update(status="error", error_type="CancelledError")
    path.write_text("\n".join(json.dumps(r) for r in rows))
    result = invoke(*args, "--resume")
    assert result["coverage"]["completed"] == 3
    updated = list(read_records(path))
    assert len(updated) == 4 and updated[-1]["group_index"] == rows[1]["group_index"]


def test_dataset_inference_from_local_registry(tmp_path, monkeypatch):
    suite = dataset(tmp_path)
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps([{"name": suite.name, "path": suite.name, "version": "1.0"}]))
    monkeypatch.setenv("CHAMBER_REGISTRY", str(registry))
    row = {
        "dataset": "slider-suite@1.0",
        "task_id": "t",
        "seed": 0,
        "status": "ok",
        "success": True,
    }
    (tmp_path / "episodes.jsonl").write_text(json.dumps(row))
    assert invoke("score", tmp_path, "--json")["official_score"]["wins"] == 1


def test_cached_dataset_scoring_is_offline(tmp_path, monkeypatch):
    from chamber.registry import DEFAULT_REGISTRY, MARKER_FILE, HubClient, _registry_cache_path

    monkeypatch.setenv("CHAMBER_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("CHAMBER_REGISTRY", DEFAULT_REGISTRY)
    catalog = _registry_cache_path(DEFAULT_REGISTRY, tmp_path)
    catalog.parent.mkdir()
    catalog.write_text(
        json.dumps(
            [
                {
                    "name": "slider-suite",
                    "version": "1.0",
                    "path": "slider-suite",
                    "git_url": "https://example.invalid/dataset",
                }
            ]
        )
    )
    hub = HubClient.from_env(offline=True)
    checkout = hub.cache_path(hub.entry("slider-suite"))
    dataset(checkout)
    (checkout / MARKER_FILE).write_text("{}")
    (tmp_path / "episodes.jsonl").write_text(
        json.dumps({"task_id": "t", "seed": 0, "success": True})
    )
    report = invoke("score", tmp_path, "--dataset", "slider-suite", "--json")
    assert report["official_score"]["wins"] == 1


def test_finite_episode_plan_coverage(tmp_path):
    suite = dataset(tmp_path)
    with (suite / "dataset.toml").open("a") as stream:
        stream.write('\n[defaults.chamber.episode_space]\nkind = "finite"\ncount = 2\n')
    with (suite / "slide-b/task.toml").open("a") as stream:
        stream.write("\n[metadata.chamber.episode_space]\ncount = 1\n")
    a, b = suite / "slide-a", suite / "slide-b"
    smoke = RolloutRequest(a, 0)
    first = Checkpoint({"out": tmp_path}, [smoke])
    first.record(smoke, EpisodeResult(success=True), None, 1)
    report = score_runs([tmp_path], suite)
    assert report["official_score"]["wins"] == report["official_score"]["total"] == 1
    assert report["coverage"]["episode_space"] == {
        "status": "partial",
        "planned": 1,
        "declared": 3,
        "incomplete_tasks": {
            "hub/slide-a": {"planned": 1, "declared": 2},
            "hub/slide-b": {"planned": 0, "declared": 1},
        },
    }
    assert any("Partial episode coverage" in warning for warning in report["warnings"])

    other = tmp_path / "other"
    other.mkdir()
    rest = [RolloutRequest(a, 1), RolloutRequest(b, 0)]
    second = Checkpoint({"out": other}, rest)
    pending = score_runs([tmp_path, other], suite)
    assert pending["coverage"]["episode_space"]["status"] == "full"
    assert pending["coverage"]["missing"] == 2
    assert pending["success_rate"] == pytest.approx(1 / 3)
    for req in rest:
        second.record(req, EpisodeResult(success=True), None, 1)
    report = score_runs([tmp_path, other], suite)
    assert report["coverage"]["episode_space"] == {
        "status": "full",
        "planned": 3,
        "declared": 3,
        "incomplete_tasks": {},
    }
    assert not report["warnings"]


@pytest.mark.parametrize("scope", ['official_tasks = ["hub/slide-a"]', 'official_tags = ["main"]'])
def test_official_scope_and_catalog_coverage(tmp_path, scope):
    suite = make_slider_suite(tmp_path)
    with (suite / "dataset.toml").open("a") as stream:
        stream.write(f'\n{scope}\n[defaults.chamber.episode_space]\nkind="finite"\ncount=2\n')
    path = suite / "slide-a/task.toml"
    path.write_text(path.read_text().replace("max_steps", 'tags = ["main"]\nmax_steps'))
    rows = [dict(task_id="hub/slide-a", seed=i, success=True) for i in range(2)]
    (tmp_path / "episodes.jsonl").write_text("\n".join(map(json.dumps, rows)))
    report = score_runs([tmp_path], suite)
    space = report["coverage"]["episode_space"]
    assert space["status"] == "full" and space["planned"] == space["declared"] == 2
    assert not report["warnings"]
    assert space["full_catalog"] == {
        "status": "partial",
        "planned": 2,
        "declared": 4,
        "incomplete_tasks": {"hub/slide-b": {"planned": 0, "declared": 2}},
    }


@pytest.mark.parametrize("wrap", [False, True])
def test_only_seed_fallback_can_wrap(tmp_path, wrap):
    suite = dataset(tmp_path)
    with (suite / "slide-a/task.toml").open("a") as stream:
        stream.write('\n[metadata.chamber.episode_space]\nkind="finite"\ncount=50\n')
        if wrap:
            stream.write("wrap_seed=true\n")
    journal = tmp_path / "episodes.jsonl"
    row = dict(task_id="hub/slide-a", seed=50, success=True)
    journal.write_text(json.dumps(dict(row, layout=0)))
    assert score_runs([tmp_path], suite)["coverage"]["episode_space"]["planned"] == 1
    journal.write_text(json.dumps(dict(row, init_state_idx=50)))
    with pytest.raises(ValueError, match="out-of-range init_state_idx=50"):
        score_runs([tmp_path], suite)
    journal.write_text(json.dumps(row) + "\n" + json.dumps(dict(row, seed=0)))
    if wrap:
        space = score_runs([tmp_path], suite)["coverage"]["episode_space"]
        assert space["planned"] == space["duplicate_initial_states"] == 1
    else:
        with pytest.raises(ValueError, match="out-of-range seed=50"):
            score_runs([tmp_path], suite)


def test_repeated_initial_states_do_not_fill_finite_space(tmp_path):
    suite = make_slider_suite(tmp_path)
    with (suite / "slide-a/task.toml").open("a") as stream:
        stream.write('\n[metadata.chamber.episode_space]\nkind = "finite"\ncount = 2\n')
    rows = [
        dict(task_id="hub/slide-a", seed=seed, group_index=i, init_state_idx=0, success=True)
        for i, seed in enumerate([0, 0, 2])
    ]
    (tmp_path / "episodes.jsonl").write_text("\n".join(map(json.dumps, rows)))
    report = score_runs([tmp_path], suite)
    assert report["coverage"]["planned"] == 3
    assert report["coverage"]["episode_space"]["planned"] == 1
    assert report["coverage"]["episode_space"]["status"] == "partial"


def test_finite_coverage_uses_checkpointed_state_not_distinct_seeds(tmp_path):
    suite = dataset(tmp_path)
    task = suite / "slide-a"
    with (task / "task.toml").open("a") as stream:
        stream.write('\n[metadata.chamber.episode_space]\nkind="finite"\ncount=50\n')
    requests = [RolloutRequest(task, seed) for seed in range(50)]
    checkpoint = Checkpoint({"out": tmp_path}, requests)
    for req in requests:
        ep = EpisodeResult(reset_info={"init_state_idx": 0, "trial_index": req.seed})
        checkpoint.record(req, ep, None, 1)
    last = list(read_records(checkpoint.path))[-1]
    assert last["init_state_idx"] == 0 and last["trial_index"] == 49
    report = score_runs([tmp_path], suite)
    space = report["coverage"]["episode_space"]
    assert space["status"] == "partial" and space["planned"] == 1
    assert space["duplicate_initial_states"] == 49
    assert any("49 duplicate initial states" in warning for warning in report["warnings"])


@pytest.mark.parametrize("metric", [False, True])
def test_diagnostic_seed_range_does_not_dilute_official_score(tmp_path, metric):
    suite = dataset(tmp_path) if metric else make_slider_suite(tmp_path)
    with (suite / "slide-a/task.toml").open("a") as stream:
        stream.write(
            '\n[metadata.chamber.episode_space]\nkind="finite"\ncount=50\n'
            "allow_diagnostic_out_of_range=true\n"
        )
    journal = tmp_path / "episodes.jsonl"
    rows = [dict(task_id="hub/slide-a", seed=i, success=False) for i in range(50, 100)]
    journal.write_text("\n".join(map(json.dumps, rows)))
    report = score_runs([tmp_path], suite)
    space = report["coverage"]["episode_space"]
    assert space["status"] == "partial" and space["planned"] == 0
    assert space["diagnostic_episodes"] == 50 and report["official_score_available"] is False
    assert any("out-of-range" in warning for warning in report["warnings"])
    rows.append(dict(task_id="hub/slide-a", seed=0, success=True))
    journal.write_text("\n".join(map(json.dumps, rows)))
    report = score_runs([tmp_path], suite)
    assert report["success_rate"] == 1 / 51
    assert report["official_score"]["total" if metric else "total_episodes"] == 1
    assert report["official_score"]["wins" if metric else "success_rate"] == 1


@pytest.mark.parametrize("field", ["init_state_idx", "layout_index", "trial_index"])
@pytest.mark.parametrize("value", [False, -1, "2", 50])
def test_nested_reset_identity_is_strictly_range_checked(tmp_path, field, value):
    suite = make_slider_suite(tmp_path)
    with (suite / "slide-a/task.toml").open("a") as stream:
        stream.write('\n[metadata.chamber.episode_space]\nkind="finite"\ncount=50\n')
    row = dict(task_id="hub/slide-a", seed=0, success=True, reset_info={field: value})
    (tmp_path / "episodes.jsonl").write_text(json.dumps(row))
    with pytest.raises(ValueError, match=field):
        score_runs([tmp_path], suite)


@pytest.mark.parametrize(
    "field",
    [
        "init_state_idx",
        "layout",
        "layout_index",
        "trial_index",
        "actual_seed",
        "scene_seed",
        "split",
    ],
)
def test_conflicting_reset_evidence_precedes_diagnostic_filter(tmp_path, field):
    suite = dataset(tmp_path)
    with (suite / "dataset.toml").open("a") as stream:
        stream.write(
            '\n[defaults.chamber.episode_space]\nkind="finite"\ncount=1\n'
            "allow_diagnostic_out_of_range=true\n"
        )
    row = dict(task_id="hub/slide-a", seed=50, success=True, reset_info={field: 51})
    row[field] = 50
    (tmp_path / "episodes.jsonl").write_text(json.dumps(row))
    with pytest.raises(ValueError, match=f"{field}.*conflicts"):
        score_runs([tmp_path], suite)


@pytest.mark.parametrize(
    "info",
    [
        {"requested_seed": 50},
        {"requested_seed": False},
        {"requested_seed": "0"},
        {"seed": 50, "actual_seed": 0, "trial_index": 0},
        {"seed": 50, "actual_seed": 0},
    ],
)
def test_reset_seed_conflicts_are_rejected_before_overwrite(tmp_path, info):
    req = RolloutRequest(make_slider_suite(tmp_path) / "slide-a", 0)
    adapter = SimpleNamespace(reset=lambda seed, options: ({}, info))
    with pytest.raises(ValueError, match="reset_info"):
        AdapterHandler(adapter, max_steps=1).reset(req.seed)
    with pytest.raises(ValueError, match="reset_info"):
        RolloutTrajectory(req, reset_info=info)
    checkpoint = Checkpoint({"out": tmp_path}, [req])
    with pytest.raises(ValueError, match="reset_info"):
        checkpoint.record(req, EpisodeResult(reset_info=info), None, 1)
    assert not checkpoint.path.read_bytes()


def test_requested_seed_conflict_is_rejected_before_checkpoint_flattening(tmp_path):
    req = RolloutRequest(make_slider_suite(tmp_path) / "slide-a", 0)
    checkpoint = Checkpoint({"out": tmp_path}, [req])
    episode = EpisodeResult(reset_info={"requested_seed": 50})
    with pytest.raises(ValueError, match="requested_seed"):
        checkpoint.record(req, episode, None, 1)
    assert not checkpoint.path.read_bytes()
    row = dict(task_id="hub/slide-a", seed=0, reset_info=episode.reset_info, success=True)
    checkpoint.path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="requested_seed"):
        score_runs([tmp_path])


@pytest.mark.parametrize("evidence", [{"actual_seed": 0}, {"reset_info": {"actual_seed": 0}}])
def test_conflicting_actual_seed_rejected_before_range_filter(tmp_path, evidence):
    suite = dataset(tmp_path)
    with (suite / "slide-a/task.toml").open("a") as stream:
        stream.write(
            '\n[metadata.chamber.episode_space]\nkind="finite"\ncount=50\n'
            "allow_diagnostic_out_of_range=true\n"
        )
    row = dict(task_id="hub/slide-a", seed=50, success=True, **evidence)
    (tmp_path / "episodes.jsonl").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="conflicting seed=50 and actual_seed=0"):
        score_runs([tmp_path], suite)


def test_out_of_range_state_fails_run_and_offline_score(tmp_path, monkeypatch):
    suite = dataset(tmp_path)
    with (suite / "dataset.toml").open("a") as stream:
        stream.write('\n[defaults.chamber.episode_space]\nkind="finite"\ncount=50\n')
    out = tmp_path / "run"

    async def run(tasks, opts):
        episode = EpisodeResult(success=True, reset_info={"init_state_idx": 50})
        opts["checkpoint"].record(RolloutRequest(tasks[0], 0), episode, None, 1)
        return {"stats": {"completed": 1}}

    monkeypatch.setattr(rollout, "run_world_rollout", run)
    for args in (
        ["run", "-p", str(suite / "slide-a"), "--env", "local", "--out", str(out)],
        ["score", str(out), "--dataset", str(suite)],
    ):
        result = CliRunner().invoke(app, args)
        assert result.exit_code != 0 and "out-of-range init_state_idx=50" in result.output
        assert not (out / "summary.json").exists()


def test_official_fields_distinguish_diagnostic_plan_from_corruption(tmp_path):
    suite = dataset(tmp_path)
    with (suite / "dataset.toml").open("a") as stream:
        stream.write(
            '\n[defaults.chamber.episode_space]\nkind="finite"\ncount=1\n'
            'official_fields={split="pretrain", difficulty="easy"}\n'
            '[defaults.chamber.world.adapter_kwargs]\nsplit="target"\ndifficulty="easy"\n'
        )
    with (suite / "slide-b/task.toml").open("a") as stream:
        stream.write('\n[metadata.chamber.episode_space]\nofficial_fields={split="target"}\n')
    a, b = [RolloutRequest(suite / name, 0) for name in ("slide-a", "slide-b")]
    checkpoint = Checkpoint({"out": tmp_path}, [a, b])
    checkpoint.record(a, EpisodeResult(success=True, reset_info={"split": "target"}), None, 1)
    report = score_runs([tmp_path], suite)
    space = report["coverage"]["episode_space"]
    assert space["planned"] == space["diagnostic_episodes"] == 1
    assert set(space["incomplete_tasks"]) == {"hub/slide-a"}
    assert report["official_score"]["wins"] == 0 and report["official_score"]["total"] == 1
    with pytest.raises(ValueError, match="split.*conflicts"):
        checkpoint.record(a, EpisodeResult(reset_info={"split": "pretrain"}), None, 1)
    with pytest.raises(ValueError, match="difficulty.*conflicts"):
        checkpoint.record(b, EpisodeResult(reset_info={"difficulty": "hard"}), None, 1)

    row = dict(task_id="hub/slide-a", seed=0, split="target", success=True)
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "episodes.jsonl").write_text(json.dumps(row))
    report = score_runs([legacy], suite)
    assert report["official_score_available"] is False
    assert report["coverage"]["episode_space"]["planned"] == 0
    assert report["coverage"]["episode_space"]["diagnostic_episodes"] == 1


@pytest.mark.parametrize(
    "path",
    [
        ("plan", "adapter_kwargs"),
        ("adapter_kwargs",),
        ("metadata", "chamber", "world", "adapter_kwargs"),
        ("reset_info", "protocol_fields"),
    ],
)
def test_nested_protocol_fields_override_defaults_and_detect_conflicts(tmp_path, path):
    suite = dataset(tmp_path)
    with (suite / "dataset.toml").open("a") as stream:
        stream.write(
            '[defaults.chamber.world.adapter_kwargs]\nsplit="pretrain"\ndifficulty="easy"\n'
        )
    with (suite / "slide-a/task.toml").open("a") as stream:
        stream.write(
            '\n[metadata.chamber.episode_space]\nkind="finite"\ncount=50\n'
            'official_fields={split="pretrain", difficulty="easy"}\n'
        )
    evidence = dict(split="target", difficulty="easy")
    for key in reversed(path):
        evidence = {key: evidence}
    journal = tmp_path / "episodes.jsonl"
    row = dict(task_id="hub/slide-a", seed=0, success=True, **evidence)
    journal.write_text(json.dumps(row))
    report = score_runs([tmp_path], suite)
    assert report["official_score"]["status"] == "diagnostic_only"
    space = report["coverage"]["episode_space"]
    assert space["planned"] == 0 and space["declared"] == 50
    for key, value in (("split", "pretrain"), ("difficulty", "hard")):
        journal.write_text(json.dumps(dict(row, **{key: value})))
        with pytest.raises(ValueError, match=f"{key}.*conflicts"):
            score_runs([tmp_path], suite)


@pytest.mark.parametrize(
    "path", [(), ("reset_info",), ("protocol_fields",), ("plan", "adapter_kwargs")]
)
def test_trial_space_ignores_repeated_layouts_and_preserves_explicit_null(tmp_path, path):
    suite = dataset(tmp_path)
    with (suite / "dataset.toml").open("a") as stream:
        stream.write('\n[defaults.chamber.world.adapter_kwargs]\nsplit="pretrain"\n')
    with (suite / "slide-a/task.toml").open("a") as stream:
        stream.write(
            '\n[metadata.chamber.episode_space]\nkind="finite"\ncount=50\n'
            'state_field="trial_index"\nofficial_fields={split="pretrain"}\n'
        )
    journal = tmp_path / "episodes.jsonl"
    rows = [dict(task_id="hub/slide-a", seed=i, layout=i % 5, success=True) for i in range(50)]
    journal.write_text("\n".join(map(json.dumps, rows)))
    space = score_runs([tmp_path], suite)["coverage"]["episode_space"]
    assert space["planned"] == space["declared"] == 50

    evidence = {"split": None}
    for key in reversed(path):
        evidence = {key: evidence}
    journal.write_text("\n".join(json.dumps({**row, **evidence}) for row in rows))
    report = score_runs([tmp_path], suite)
    space = report["coverage"]["episode_space"]
    assert space["planned"] == 0 and space["diagnostic_episodes"] == space["declared"] == 50
    assert report["official_score"]["status"] == "diagnostic_only"


def test_target_only_plan_has_zero_leaderboard_coverage(tmp_path):
    from tests.unit.test_native_adapter import write_native_task

    suite = dataset(tmp_path)
    tasks = ["slide-a", "slide-b", *(f"slide-{n}" for n in range(48))]
    for task in tasks[2:]:
        write_native_task(suite, task, 'adapter = "../adapter.py:make_world"')
    with (suite / "dataset.toml").open("a") as stream:
        stream.write(
            '\n[defaults.chamber.episode_space]\nkind="finite"\ncount=50\n'
            'official_fields={split="pretrain"}\nallow_diagnostic_out_of_range=true\n'
            '[defaults.chamber.world.adapter_kwargs]\nsplit="pretrain"\n'
        )
    with (tmp_path / "episodes.jsonl").open("w") as journal:
        for task in tasks:
            for seed in range(50):
                row = dict(task_id=f"hub/{task}", seed=seed, success=True)
                row["plan"] = {"adapter_kwargs": {"split": "target"}}
                journal.write(json.dumps(row) + "\n")
    report = score_runs([tmp_path], suite)
    space = report["coverage"]["episode_space"]
    assert space["planned"] == 0 and space["declared"] == space["diagnostic_episodes"] == 2500
    assert report["official_score"]["status"] == "diagnostic_only"


def test_default_split_conflicts_with_reset_at_record_and_offline(tmp_path):
    suite = dataset(tmp_path)
    with (suite / "dataset.toml").open("a") as stream:
        stream.write(
            '\n[defaults.chamber.episode_space]\nkind="finite"\ncount=50\n'
            '[defaults.chamber.world.adapter_kwargs]\ndefault_split="pretrain"\n'
        )
    req = RolloutRequest(suite / "slide-a", 0)
    checkpoint = Checkpoint({"out": tmp_path}, [req])
    with pytest.raises(ValueError, match="split.*target.*conflicts.*pretrain"):
        checkpoint.record(req, EpisodeResult(reset_info={"split": "target"}), None, 1)
    checkpoint.record(req, EpisodeResult(reset_info={"split": "pretrain"}), None, 1)
    assert next(iter(read_records(checkpoint.path)))["split"] == "pretrain"
    manifest = tmp_path / "manifest.json"
    plan = json.loads(manifest.read_text())
    plan["episodes"][0].pop("split")
    manifest.write_text(json.dumps(plan))
    opts = {"out": tmp_path, "resume": True}
    assert not Checkpoint(opts, [req]).pending(req)
    checkpoint.path.write_text(checkpoint.path.read_text().replace("pretrain", "target"))
    with pytest.raises(ValueError, match="split.*target.*conflicts.*pretrain"):
        Checkpoint(opts, [req])
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    row = dict(task_id="hub/slide-a", seed=0, success=True, reset_info={"split": "target"})
    (legacy / "episodes.jsonl").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="split.*target.*conflicts.*pretrain"):
        score_runs([legacy], suite)


def test_ambiguous_finite_task_ids_warn_without_changing_score(tmp_path):
    suite = make_slider_suite(tmp_path)
    with (suite / "dataset.toml").open("a") as stream:
        stream.write('\n[defaults.chamber.episode_space]\nkind = "finite"\ncount = 1\n')
    path = suite / "slide-b/task.toml"
    path.write_text(path.read_text().replace("hub/slide-b", "hub/slide-a"))
    row = dict(task_id="hub/slide-a", seed=0, status="ok", success=True)
    (tmp_path / "episodes.jsonl").write_text(json.dumps(row))
    report = score_runs([tmp_path], suite)
    assert report["official_score"]["success_rate"] == 1
    assert "episode_space" not in report["coverage"]
    assert any("ambiguous finite task ID" in warning for warning in report["warnings"])


def test_score_merge_and_default(tmp_path, monkeypatch):
    suite = dataset(tmp_path)
    monkeypatch.setenv("CHAMBER_DATASETS_DIR", str(tmp_path))
    root = tmp_path / "one"
    other = tmp_path / "two"
    root.mkdir()
    other.mkdir()
    row = {
        "task_id": "example",
        "tags": ["shared"],
        "seed": 0,
        "status": "ok",
        "success": True,
        "reward": 1,
    }
    plan = [{"task_id": "example", "seed": i, "tags": ["shared"]} for i in range(3)]
    (root / "manifest.json").write_text(json.dumps({"episodes": plan}))
    (root / "episodes.jsonl").write_text(json.dumps(row) + "\n")
    (other / "episodes.jsonl").write_text(
        json.dumps(dict(row, seed=1)) + "\n" + json.dumps(dict(row, seed=1, status="error")) + "\n"
    )
    single = invoke("score", root, "--json")
    assert single["successful_episodes"] == single["by_tag"]["shared"]["successful_episodes"] == 1
    assert single["official_score"]["success_rate"] == pytest.approx(1 / 3)
    assert single["by_tag"]["shared"]["episodes"] == 3
    result = tmp_path / "merged.json"
    merged = invoke("score", root, other, "--dataset", suite, "--out", result, "--json")
    assert merged == json.loads(result.read_text())
    assert merged["official_score"] == {"python": sys.executable, "wins": 1, "total": 3}
    assert merged["coverage"] == dict(
        planned=3,
        completed=1,
        failed=1,
        missing=1,
        unique_tasks=1,
        episodes_per_task={"example": 3},
        duplicates=1,
    )
    assert len(merged["warnings"]) == 3
    assert invoke("score", root, other, "--dataset", "slider-suite@1.0", "--json") == merged


@pytest.mark.parametrize("value", ["../outside.py", "/absolute.py", "", "dir/../file.py"])
def test_script_must_be_relative(tmp_path, value):
    path = tmp_path / "dataset.toml"
    path.write_text(f'[dataset]\nname="sample"\nmetric_script="{value}"\n')
    with pytest.raises(DatasetError, match="metric_script"):
        load_dataset(path)


def test_symlink_escape(tmp_path):
    suite = make_slider_suite(tmp_path)
    with (suite / "dataset.toml").open("a") as stream:
        stream.write('metric_script="link.py"\n')
    (suite / "link.py").symlink_to(tmp_path / "other.py")
    (tmp_path / "other.py").write_text("raise AssertionError()")
    (tmp_path / "episodes.jsonl").touch()
    with pytest.raises(ValueError, match="outside dataset"):
        score_runs([tmp_path], suite)


def _slider(tmp_path):
    out = tmp_path / "run"
    task = make_slider_suite(tmp_path) / "slide-a"
    args = ("run", "--mode", "eval", "-p", task, "--env", "local", "-k", "2")
    return out, args


def test_new_run_does_not_overwrite_results(tmp_path):
    out, args = _slider(tmp_path)
    invoke(*args, "--out", out)
    before = (out / "episodes.jsonl").read_bytes(), (out / "manifest.json").read_bytes()
    result = CliRunner().invoke(app, [*map(str, args), "--out", str(out)])
    assert result.exit_code != 0 and "already has results" in result.output
    assert before == ((out / "episodes.jsonl").read_bytes(), (out / "manifest.json").read_bytes())


def test_resume_drops_only_a_truncated_last_record(tmp_path):
    out, args = _slider(tmp_path)
    invoke(*args, "--out", out)
    path = out / "episodes.jsonl"
    data = path.read_bytes()
    path.write_bytes(data[:-40])
    assert invoke(*args, "--out", out, "--resume")["coverage"]["completed"] == 2
    assert len(list(read_records(path))) == 2
    # A complete record that only lacks its newline is kept, not run again.
    complete = path.read_bytes()
    path.write_bytes(complete[:-1])
    invoke(*args, "--out", out, "--resume")
    assert path.read_bytes() == complete
    path.write_bytes(b"{broken\n" + data)
    assert CliRunner().invoke(app, [*map(str, args), "--out", str(out), "--resume"]).exit_code != 0


def test_resume_rejects_changed_settings(tmp_path):
    task = make_slider_suite(tmp_path) / "slide-a"
    requests = [RolloutRequest(task, 0)]
    opts = {"out": tmp_path, "max_turns": 10, "temperature": 0.0}
    Checkpoint(opts, requests)
    Checkpoint({**opts, "resume": True}, requests)
    with pytest.raises(ValueError, match="settings.max_turns"):
        Checkpoint({**opts, "max_turns": 1, "resume": True}, requests)
    # Manifests written before settings were recorded (v0.1.3 and earlier) can still be resumed.
    manifest = tmp_path / "manifest.json"
    plan = json.loads(manifest.read_text())
    plan["chamber_version"] = "0.1.3"
    del plan["settings"]
    manifest.write_text(json.dumps(plan))
    Checkpoint({**opts, "resume": True}, requests)


def test_resume_needs_a_run_to_continue(tmp_path, monkeypatch):
    _, args = _slider(tmp_path)
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, [*map(str, args), "--resume"])
    assert result.exit_code != 0 and "--job-name" in result.output
    assert not (tmp_path / "jobs").exists()


@pytest.fixture
def saved_run(tmp_path):
    task = make_slider_suite(tmp_path) / "slide-a"
    requests = [RolloutRequest(task, seed) for seed in range(2)]
    opts = {"out": tmp_path, "max_turns": 1, "codex_multi_agent": True, "policy_max_chunks": 4}
    journal = Checkpoint(opts, requests)
    journal.record(requests[0], EpisodeResult(success=True), None, 1)
    return dict(opts, resume=True), requests, tmp_path / "manifest.json", journal.path


@pytest.mark.parametrize(
    "change",
    [
        lambda plan: plan.clear(),
        lambda plan: plan.pop("model"),
        lambda plan: plan.pop("dataset_commit"),
        lambda plan: plan.update(episodes=[]),
        lambda plan: plan.update(episodes=[None]),
        lambda plan: plan.update(schema_version=True),
        lambda plan: plan.update(chamber_version="0.0.9"),
        lambda plan: plan.update(settings={}),
        lambda plan: plan["settings"].pop("temperature"),
        lambda plan: plan["settings"].update(extra=None),
        lambda plan: plan["settings"].update(max_turns=True),
        lambda plan: plan["settings"].update(codex_multi_agent=1),
        lambda plan: plan["episodes"][0].update(seed=False),
        lambda plan: plan["episodes"][0].pop("task_variant"),
        lambda plan: plan["episodes"][0].pop("tags"),
        lambda plan: plan.update(task_sources={}),
    ],
)
def test_resume_requires_the_entire_manifest(saved_run, change):
    opts, requests, manifest, journal = saved_run
    plan = json.loads(manifest.read_text())
    change(plan)
    manifest.write_text(json.dumps(plan))
    before = journal.read_bytes() + b'{"seed":'
    journal.write_bytes(before)
    with pytest.raises(ValueError, match="original manifest"):
        Checkpoint(opts, requests)
    assert journal.read_bytes() == before
    assert json.loads(manifest.read_text()) == plan


def test_legacy_resume_keeps_original_keys_and_manifest(saved_run):
    opts, requests, manifest, journal = saved_run
    plan = json.loads(manifest.read_text())
    plan.pop("settings")
    plan.pop("task_sources")
    plan["chamber_version"] = "0.1.0"
    for item in plan["episodes"]:
        item.pop("task_variant")
    manifest.write_text(json.dumps(plan))
    row = json.loads(journal.read_text())
    row.pop("task_variant")
    row.pop("dataset_commit")
    journal.write_text(json.dumps(row) + "\n")
    resumed = Checkpoint(opts, requests)
    assert not resumed.pending(requests[0]) and resumed.pending(requests[1])
    resumed.record(requests[1], EpisodeResult(success=True), None, 1)
    assert all("task_variant" not in item for item in read_records(journal))
    assert json.loads(manifest.read_text()) == plan
    assert score_runs([opts["out"]])["coverage"]["completed"] == 2


@pytest.mark.parametrize(
    "artifact",
    [
        "manifest.json",
        "manifest.json.tmp",
        "episodes.jsonl",
        "summary.json",
        "stats.json",
        "metric.json",
        "trajectories/session.atif.json",
        "workers/worker.log",
        "lerobot/meta/info.json",
        "lerobot-frames/episode/frame.png",
        "verl.jsonl",
        "verl.parquet",
    ],
)
def test_run_artifacts_block_reuse_and_orphaned_resume(tmp_path, artifact):
    task = make_slider_suite(tmp_path) / "slide-a"
    requests = [RolloutRequest(task, 0)]
    out = tmp_path / "run"
    path = out / artifact
    path.parent.mkdir(parents=True)
    original = b"" if artifact == "episodes.jsonl" else b"keep me"
    path.write_bytes(original)
    with pytest.raises(ValueError, match="already has results"):
        Checkpoint({"out": out}, requests)
    if artifact != "manifest.json":
        with pytest.raises(ValueError, match="manifest.json"):
            Checkpoint({"out": out, "resume": True}, requests)
    assert [p for p in out.rglob("*") if p.is_file()] == [path]
    assert path.read_bytes() == original


def test_empty_directory_allowed_but_empty_plan_refused(tmp_path):
    task = make_slider_suite(tmp_path) / "slide-a"
    out = tmp_path / "empty"
    out.mkdir()
    with pytest.raises(ValueError, match="empty episode plan"):
        Checkpoint({"out": out}, [])
    assert not list(out.iterdir())
    Checkpoint({"out": out}, [RolloutRequest(task, 0)])
    assert (out / "manifest.json").is_file() and (out / "episodes.jsonl").stat().st_size == 0


def test_concurrent_launch_cannot_replace_a_plan(tmp_path, monkeypatch):
    from chamber.cli import checkpoint

    task = make_slider_suite(tmp_path) / "slide-a"
    requests = [RolloutRequest(task, 0)]
    opts = {"out": tmp_path}
    select = checkpoint.unique_tasks

    def race(*args, **kwargs):
        monkeypatch.setattr(checkpoint, "unique_tasks", select)
        winner = Checkpoint(dict(opts, policy_model="first"), requests)
        winner.record(requests[0], EpisodeResult(success=True), None, 1)
        return select(*args, **kwargs)

    monkeypatch.setattr(checkpoint, "unique_tasks", race)
    with pytest.raises(ValueError, match="already has results"):
        Checkpoint(opts, requests)
    assert json.loads((tmp_path / "manifest.json").read_text())["model"] == "first"
    assert json.loads((tmp_path / "episodes.jsonl").read_text())["success"]
    assert not (tmp_path / "manifest.json.tmp").exists()


@pytest.mark.parametrize(
    "tail",
    [
        b"123",
        b"true",
        b"[]",
        b'"abc"',
        b"{}",
        b'{"seed":0}',
        b'{"task_id":"abc"}',
        b"{broken",
        b"\xff",
        b"{broken\n" + b'{"seed":',
        b"false\n" + b'{"seed":',
        b"\n" + b'{"seed":',
    ],
)
def test_rejected_journal_is_byte_identical(saved_run, tail):
    opts, requests, _, journal = saved_run
    before = journal.read_bytes() + tail
    journal.write_bytes(before)
    with pytest.raises(ValueError, match="invalid episode"):
        Checkpoint(opts, requests)
    assert journal.read_bytes() == before


@pytest.mark.parametrize(
    "change",
    [
        {"seed": False},
        {"seed": 12},
        {"task_variant": "different"},
        {"schema_version": True},
        {"requested_seed": 99},
        {"dataset_commit": "other"},
        {"model": "other"},
        {"tags": "not a list"},
        {"status": "unknown"},
        {"success": 1},
        {"reward": "invalid"},
    ],
)
@pytest.mark.parametrize("suffix", [b"", b'\n{"truncated":'])
def test_bad_episode_schema_or_unplanned_key_blocks_repair(saved_run, change, suffix):
    opts, requests, _, journal = saved_run
    row = json.loads(journal.read_text()) | change
    before = json.dumps(row).encode() + suffix
    journal.write_bytes(before)
    with pytest.raises(ValueError, match="invalid episode"):
        Checkpoint(opts, requests)
    assert journal.read_bytes() == before


@pytest.mark.parametrize(
    "tail",
    [b'{"seed":', b'{"x":"\xe4\xb8', b'{"x":"\\u4e2d', b'{"x":tru', b'{"x":1.2e-'],
)
def test_stream_repair_discards_only_an_incomplete_tail(saved_run, tail, monkeypatch):
    opts, requests, _, journal = saved_run
    complete = journal.read_bytes()
    journal.write_bytes(complete + tail)
    with monkeypatch.context() as patch:
        read_bytes = Path.read_bytes

        def guarded_read(path):
            assert path != journal, "resume must stream the journal"
            return read_bytes(path)

        patch.setattr(Path, "read_bytes", guarded_read)
        resumed = Checkpoint(opts, requests)
    assert journal.read_bytes() == complete
    assert not resumed.pending(requests[0]) and resumed.pending(requests[1])


def test_recorded_behavior_and_package_version(tmp_path):
    project = Path(__file__).resolve().parents[2] / "pyproject.toml"
    assert __version__ == tomllib.loads(project.read_text())["project"]["version"]
    assert {"codex_multi_agent", "harness_bin", "policy_max_chunks"} <= set(SETTINGS)
    task = make_slider_suite(tmp_path) / "slide-a"
    requests = [RolloutRequest(task, 0)]
    opts = {
        "out": tmp_path,
        "harness_bin": sys.executable,
        "codex_multi_agent": True,
        "policy_max_chunks": 5,
        "policy_model": "https://user:secret@example.org/model?token=secret",
        "policy_url": "https://user:secret@example.org/v1",
        "api_key_file": "/secret/key",
    }
    Checkpoint(opts, requests)
    text = (tmp_path / "manifest.json").read_text()
    assert "secret" not in text and "https://example.org/model" in text
    assert json.loads(text)["chamber_version"] == __version__
    opts.update(resume=True, workers="3", provider_concurrency=2, policy_url="http://localhost")
    Checkpoint(opts, requests)
    for key, value in (
        ("codex_multi_agent", False),
        ("harness_bin", "other"),
        ("policy_max_chunks", 6),
    ):
        with pytest.raises(ValueError, match=f"settings.{key}"):
            Checkpoint({**opts, key: value}, requests)


@pytest.mark.parametrize("mode", ["eval", "rl"])
def test_resume_validation_after_yaml_and_cli_merge(tmp_path, monkeypatch, mode):
    monkeypatch.chdir(tmp_path)
    task = make_slider_suite(tmp_path) / "slide-a"
    job = tmp_path / "job.yaml"
    base = f"mode: {mode}\npaths: [{task}]\nsandbox: local\nworkers: 1\n"
    job.write_text(base)
    args = ("run", "-c", job, "--policy-max-chunks", "3")
    out = tmp_path / "jobs" / "original"
    invoke(*args, "--out", out)
    assert json.loads((out / "manifest.json").read_text())["settings"]["policy_max_chunks"] == 3
    journal = out / "episodes.jsonl"
    initial = journal.read_bytes()
    job.write_text(base + "resume: true\n")
    for flag, value in (("--out", out), ("--job-name", "original")):
        assert invoke(*args, flag, value)["coverage"]["completed"] == 1
    job.write_text(base + f"out: {out}\n")
    assert invoke(*args, "--resume")["coverage"]["completed"] == 1
    assert journal.read_bytes() == initial and list(out.parent.iterdir()) == [out]


@pytest.mark.parametrize("command", [["run", "--mode", "rl"], ["run"], ["rollout"]])
def test_bare_resume_never_generates_a_directory(tmp_path, monkeypatch, command):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, [*command, "--resume"])
    assert result.exit_code != 0 and "--out" in result.output
    assert not (tmp_path / "jobs").exists() and not (tmp_path / "rollouts").exists()


@pytest.mark.parametrize("command", [["run", "--mode", "rl"], ["run"], ["rollout", "--run"]])
def test_same_second_shards_use_distinct_output_directories(tmp_path, monkeypatch, command):
    async def capture(tasks, opts):
        return {"name": opts["out"].name}

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_config, "time", SimpleNamespace(strftime=lambda _: "fixed"))
    monkeypatch.setattr(rollout, "run_rollout", capture)
    suite = make_slider_suite(tmp_path)
    args = [*command, "-p", suite / "slide-a", "-p", suite / "slide-b"]
    names = [invoke(*args, "--shard", shard)["name"] for shard in ("0/2", "1/2", "0/2")]
    assert len(set(names)) == 3
    assert names[0].startswith("fixed__shard-0-of-2__")
    assert names[1].startswith("fixed__shard-1-of-2__")


@pytest.mark.parametrize(
    "flag,artifact",
    [
        ("export_lerobot", "lerobot/meta/info.json"),
        ("export_lerobot", "lerobot-frames/ep/frame.png"),
        ("export_verl", "verl.jsonl"),
        ("export_verl", "verl.parquet"),
    ],
)
def test_partial_resume_protects_exports_and_no_pending_is_safe(
    tmp_path, monkeypatch, flag, artifact
):
    task = make_slider_suite(tmp_path) / "slide-a"
    opts = RolloutJobConfig(episodes=2, sandbox="local").rollout_opts(tmp_path)
    first, second = [RolloutRequest(task, i) for i in range(2)]
    checkpoint = Checkpoint(opts, [first, second])
    checkpoint.record(first, EpisodeResult(success=True), None, 1)
    checkpoint.record(second, None, asyncio.CancelledError(), 1)
    export = tmp_path / artifact
    export.parent.mkdir(parents=True, exist_ok=True)
    export.write_bytes(b"original dataset")
    opts.update(resume=True, **{flag: True})
    monkeypatch.setattr(rollout, "run_world_rollout", lambda *_: pytest.fail("started a worker"))
    before = checkpoint.path.read_bytes()
    checkpoint.path.write_bytes(before[:-1])
    with pytest.raises(ValueError, match=flag):
        asyncio.run(rollout.run_rollout([task], opts))
    assert checkpoint.path.read_bytes() == before[:-1]
    assert export.read_bytes() == b"original dataset"
    checkpoint.path.write_bytes(before)
    checkpoint.record(second, EpisodeResult(success=False), None, 1)
    result = asyncio.run(rollout.run_rollout([task], opts))
    assert result["coverage"]["completed"] == 2
    assert export.read_bytes() == b"original dataset"


def test_conflicting_trial_index_or_layout_fails_before_diagnostic_filtering(tmp_path):
    suite = make_slider_suite(tmp_path)
    (suite / "dataset.toml").write_text(
        '[dataset]\nname = "demo"\nversion = "1.0"\nkind = "world"\ntasks = ["slide-a"]\n'
        '[defaults.chamber.episode_space]\nkind = "finite"\ncount = 50\n'
        "allow_diagnostic_out_of_range = true\n"
    )
    ds = load_dataset(suite / "dataset.toml")
    run_a = tmp_path / "run_a"
    run_a.mkdir()
    (run_a / "episodes.jsonl").write_text(
        json.dumps(
            {
                "task_id": "slide-a",
                "seed": 0,
                "group_index": 0,
                "status": "ok",
                "success": True,
                "reward": 1.0,
                "trial_index": 50,
            }
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="conflicting trial_index=50 and seed=0"):
        score_runs([run_a], dataset=ds)
    run_b = tmp_path / "run_b"
    run_b.mkdir()
    (run_b / "episodes.jsonl").write_text(
        json.dumps(
            {
                "task_id": "slide-a",
                "seed": 0,
                "group_index": 0,
                "status": "ok",
                "success": True,
                "reward": 1.0,
                "init_state_idx": 0,
                "layout": 50,
            }
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="conflicting init_state_idx=0 and layout=50"):
        score_runs([run_b], dataset=ds)


@pytest.mark.parametrize(
    "reset_info",
    [
        {"seed": 50, "actual_seed": None},
        {"seed": 50, "scene_seed": None},
        {"seed": 50, "scene_seed": 0},
    ],
)
def test_checkpoint_preserves_seed_when_actual_or_scene_seed_is_null_or_zero(tmp_path, reset_info):
    suite = make_slider_suite(tmp_path)
    (suite / "dataset.toml").write_text(
        '[dataset]\nname = "demo"\nversion = "1.0"\nkind = "world"\ntasks = ["slide-a"]\n'
        '[defaults.chamber.episode_space]\nkind = "finite"\ncount = 50\n'
        'state_field = "trial_index"\nallow_diagnostic_out_of_range = true\n'
    )
    ds = load_dataset(suite / "dataset.toml")
    req = RolloutRequest(suite / "slide-a", 0)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    journal = Checkpoint({"out": run_dir}, [req])
    journal.record(req, EpisodeResult(success=True, reset_info=reset_info), None, 0.1)
    (row,) = read_records(journal.path)
    assert row["actual_seed"] == 50
    with pytest.raises(ValueError, match="conflicting seed=0 and actual_seed=50"):
        score_runs([run_dir], dataset=ds)


def test_mixed_valid_and_null_split_raises_conflict(tmp_path):
    suite = make_slider_suite(tmp_path)
    (suite / "dataset.toml").write_text(
        '[dataset]\nname = "demo"\nversion = "1.0"\nkind = "world"\ntasks = ["slide-a"]\n'
        '[defaults.chamber.episode_space]\nkind = "finite"\ncount = 50\n'
        'official_fields = { split = "pretrain" }\n'
    )
    ds = load_dataset(suite / "dataset.toml")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "episodes.jsonl").write_text(
        json.dumps(
            {
                "task_id": "slide-a",
                "seed": 0,
                "group_index": 0,
                "status": "ok",
                "success": True,
                "reward": 1.0,
                "split": "pretrain",
                "reset_info": {"split": None},
            }
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="conflicts with planned split 'pretrain'"):
        score_runs([run_dir], dataset=ds)
