"""Checkpoint and scoring contracts, using local fake worlds and stdlib metrics."""

import json
import sys

import pytest
from typer.testing import CliRunner

from chamber.cli.checkpoint import Checkpoint
from chamber.cli.main import app
from chamber.cli.rollout import _harness_summary
from chamber.rollout.episode import EpisodeConfig, EpisodeResult, apply_verdict
from chamber.rollout.protocol import RolloutRequest, VerifyResult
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


def dataset(root):
    suite = make_slider_suite(root)
    with (suite / "dataset.toml").open("a") as stream:
        stream.write('metric_script = "metric.py"\n')
    (suite / "metric.py").write_text(METRIC)
    return suite


def test_harness_denominator_and_checkpoint_before_next_episode(tmp_path):
    suite = make_slider_suite(tmp_path)
    a, b = [RolloutRequest(suite / "slide-a", i) for i in range(2)]
    ep = EpisodeResult(reset_info={"scene_seed": 7, "layout": 3})
    native = {"nested": [{"points": 5}]}
    apply_verdict(ep, VerifyResult(1, True, {"raw_score": 0.4}, native), EpisodeConfig())
    journal = Checkpoint({"out": tmp_path}, [a, b])
    assert not journal.path.read_bytes()
    journal.record(a, ep, None, 0.25)
    (first,) = read_records(journal.path)
    assert first["actual_seed"] == 7 and first["layout"] == 3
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
        if self.seed == 1:
            raise RuntimeError("intentional grade failure")
        return {"success":True, "reward":0.2, "raw_score":37.5,
                "native_scores":{"stages":[{"points": 12}]}}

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
    assert ok["native_scores"] == {"stages": [{"points": 12}]}
    assert failed["status"] == "error" and not failed["success"] and failed["reward"] == 0
    assert "intentional grade failure" in failed["error"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["official_score"] == json.loads((out / "metric.json").read_text())
    assert summary["success_rate"] == 0.5 and summary["official_score"]["total"] == 2
    adapter.write_text(adapter.read_text().replace("self.seed == 1", "False"))
    invoke(*args, "--resume")
    retried = list(read_records(path))
    assert len(retried) == 3 and retried[-1]["seed"] == 1
    final = json.loads((out / "summary.json").read_text())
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
    rows[1]["status"] = "error"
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
        json.dumps(dict(row, status="error")) + "\n" + json.dumps(dict(row, seed=1)) + "\n"
    )
    single = invoke("score", root, "--json")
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
