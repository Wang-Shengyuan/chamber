"""Local contract tests for content locks, selective retry and offline shard scoring."""

import asyncio
import json
import shutil
from collections import Counter
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chamber.cli.checkpoint import Checkpoint
from chamber.cli.main import app
from chamber.cli.run_config import RolloutJobConfig, RunConfigError
from chamber.cli.task_sources import unique_tasks
from chamber.rollout.episode import EpisodeConfig, EpisodeResult
from chamber.rollout.harnesses import run_agent_episode
from chamber.rollout.harnesses.vlm_tools import ProviderTimeoutError, ToolCall, ToolTurnResponse
from chamber.rollout.protocol import PolicyError, RolloutRequest
from chamber.rollout.scheduler import AsyncRolloutPool
from chamber.rollout.wire import WorkerCrashedError
from chamber.scoring import read_records, score_runs
from chamber.spec import digest
from chamber.spec.resolve import resolution_scope
from tests.unit.test_native_adapter import gym_task, make_slider_suite
from tests.unit.test_rollout_pool import FakePolicy, make_pool
from tests.unit.test_scoring import METRIC, dataset, invoke
from tests.unit.test_vlm_tools import Worker


def _checkpoint(out, tasks):
    out.mkdir()
    requests = [RolloutRequest(task, 0) for task in tasks]
    Checkpoint({"out": out}, requests)
    return json.loads((out / "manifest.json").read_text())["task_locks"]


@pytest.mark.parametrize(
    "file,changed",
    [
        ("slide-a/task.toml", "task_digest"),
        ("slide-a/instruction.md", "task_digest"),
        ("slide-a/world/scene.yaml", "task_digest"),
        ("slide-a/world/hooks.py", "task_digest"),
        ("slide-a/physics.json", "task_digest"),
        ("dataset.toml", "task_digest"),
        ("adapter.py", "task_digest"),
        ("adapter.py", "grader_digest"),
        ("slide-a/tests/test.sh", "grader_digest"),
        ("slide-a/verify/checks.py", "grader_digest"),
        ("metric.py", "grader_digest"),
        ("helpers/threshold.py", "grader_digest"),
    ],
)
def test_resume_refuses_changed_local_content_before_repair(tmp_path, file, changed):
    suite = dataset(tmp_path)
    (suite / "metric.py").write_text("from helpers import score\n" + METRIC)
    (suite / "helpers").mkdir()
    (suite / "helpers/__init__.py").write_text("from .threshold import score\n")
    path = suite / file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    task = suite / "slide-a"
    requests = [RolloutRequest(task, 0)]
    checkpoint = Checkpoint({"out": tmp_path}, requests)
    manifest = tmp_path / "manifest.json"
    before = manifest.read_bytes()
    checkpoint.path.write_bytes(b'{"interrupted":')
    with path.open("a") as stream:
        stream.write("\n# local edit\n")
    with pytest.raises(ValueError, match=f"hub/slide-a.*{changed}"):
        Checkpoint({"out": tmp_path, "resume": True}, requests)
    assert manifest.read_bytes() == before
    assert checkpoint.path.read_bytes() == b'{"interrupted":'


@pytest.fixture
def hash_counts(monkeypatch):
    counts = Counter()
    original = digest.file_sha256

    def track(path):
        counts[path.name] += 1
        return original(path)

    monkeypatch.setattr(digest, "file_sha256", track)
    return counts


def test_portable_locks_cache_shared_files_and_skip_assets(tmp_path, hash_counts):
    suite = dataset(tmp_path)
    (suite / "adapter.py").write_text("import shared\n")
    (suite / "shared.py").write_text("raise AssertionError('must not import')\n")
    with (suite / "slide-a/task.toml").open("a") as stream:
        stream.write('\n[metadata.chamber.verify]\nassets=[{name="model", path="world/data"}]\n')
    ignored = ("assets/mesh.json", "cache/generated.py", "scene.obj", "episode.mp4", "data/w.json")
    for name in ignored:
        path = suite / "slide-a/world" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    locks = _checkpoint(tmp_path / "a", [suite / "slide-a", suite / "slide-b"])
    assert hash_counts == {
        "adapter.py": 1,
        "shared.py": 1,
        "dataset.toml": 1,
        "metric.py": 1,
        "task.toml": 2,
    }
    copy = shutil.copytree(suite, tmp_path / "relocated")
    (copy / "slide-a/world/cache/generated.py").write_text("changed")
    moved = _checkpoint(tmp_path / "b", [copy / "slide-a", copy / "slide-b"])
    assert list(locks.values()) == list(moved.values())
    (copy / "shared.py").write_text("changed")
    with pytest.raises(ValueError, match="grader_digest.*task_digest"):
        Checkpoint(
            {"out": tmp_path / "b", "resume": True},
            [RolloutRequest(copy / name, 0) for name in ("slide-a", "slide-b")],
        )


@pytest.mark.parametrize(
    "task,module",
    [
        (None, "rollout/adapters/gymnasium.py"),
        ("examples/dummy-reach", "runtime/dummy.py"),
        ("benchmarks/maniskill3/push-cube", "engines/maniskill3/native.py"),
    ],
)
def test_bundled_adapter_edit_is_detected_without_import(tmp_path, monkeypatch, task, module):
    package = tmp_path / "package"
    monkeypatch.setattr("chamber.task_digest._PACKAGE", package)
    path = package / module
    path.parent.mkdir(parents=True)
    path.write_text("raise AssertionError('must not import')\n")
    task = Path(__file__).resolve().parents[2] / task if task else gym_task(tmp_path)
    req = RolloutRequest(task, 0)
    Checkpoint({"out": tmp_path}, [req])
    path.write_text("changed\n")
    with pytest.raises(ValueError, match="grader_digest.*task_digest"):
        Checkpoint({"out": tmp_path, "resume": True}, [req])


def test_raw_task_edit_is_detected_even_with_reused_selection(tmp_path):
    task = make_slider_suite(tmp_path) / "slide-a"
    opts = {"out": tmp_path, "selection": unique_tasks([task])}
    requests = [RolloutRequest(task, 0)]
    Checkpoint(opts, requests)
    with (task / "task.toml").open("a") as stream:
        stream.write("# same effective settings\n")
    with pytest.raises(ValueError, match="task_digest"):
        Checkpoint(dict(opts, resume=True), requests)


def test_legacy_plan_and_untyped_error_remain_selectable(tmp_path):
    suite = dataset(tmp_path)
    with (suite / "dataset.toml").open("a") as stream:
        stream.write('\n[defaults.chamber.world.adapter_kwargs]\nsplit="test"\n')
    req = RolloutRequest(suite / "slide-a", 0)
    checkpoint = Checkpoint({"out": tmp_path}, [req])
    path = tmp_path / "manifest.json"
    plan = json.loads(path.read_text())
    plan.pop("task_locks")
    plan["episodes"][0].pop("split")
    path.write_text(json.dumps(plan))
    row = dict(plan["episodes"][0], status="error", error="CancelledError: old diagnostic")
    checkpoint.path.write_text(json.dumps(row) + "\n")
    assert next(iter(read_records(checkpoint.path)))["error_type"] == "legacy_unknown"
    (suite / "metric.py").write_text("# cannot know the old metric\n")
    opts = {"out": tmp_path, "resume": True}
    assert not Checkpoint(opts, [req]).pending(req)
    resumed = Checkpoint(dict(opts, filter_error_types=["legacy_unknown"]), [req])
    assert resumed.pending(req)
    resumed.record(req, EpisodeResult(success=True), None, 0)
    assert list(read_records(checkpoint.path))[-1]["attempt_index"] == 1
    assert path.read_text() == json.dumps(plan)


def test_default_and_explicit_filters_use_latest_terminal_attempt(tmp_path):
    task = make_slider_suite(tmp_path) / "slide-a"
    requests = [RolloutRequest(task, i) for i in range(6)]
    journal = Checkpoint({"out": tmp_path}, requests)
    failures = (asyncio.CancelledError(), TimeoutError(), WorkerCrashedError(), PolicyError())
    for req, exc in zip(requests[:4], failures, strict=True):
        journal.record(req, None, exc, 1)
    journal.record(requests[4], EpisodeResult(success=False), None, 1)
    rows = list(read_records(journal.path))
    assert [r["error_type"] for r in rows] == [type(e).__name__ for e in failures] + [None]
    reasons = ["cancelled", "timeout", "error", "error", "complete"]
    assert [r["stop_reason"] for r in rows] == reasons
    assert all("error_kind" in r and r["attempt_index"] == 0 for r in rows)

    def pending(filters=None):
        resume = Checkpoint(
            {"out": tmp_path, "resume": True, "filter_error_types": filters}, requests
        )
        return [r.seed for r in requests if resume.pending(r)]

    assert pending() == [0, 5]
    assert pending([]) == [5]
    assert pending(["TimeoutError", "PolicyError"]) == [1, 3, 5]
    assert pending(["Error", "timeouterror"]) == [5]
    opts = {"out": tmp_path, "resume": True}
    Checkpoint(opts, requests).record(requests[0], None, TimeoutError(), 1)
    assert pending() == [5]
    retry = Checkpoint(dict(opts, filter_error_types=["TimeoutError"]), requests)
    retry.record(requests[0], EpisodeResult(success=True), None, 1)
    assert [r["attempt_index"] for r in read_records(journal.path) if r["seed"] == 0] == [0, 1, 2]
    assert pending(["TimeoutError"]) == [1, 5]
    report = score_runs([tmp_path])
    assert report["successful_episodes"] == 1 and report["coverage"]["duplicates"] == 2


def test_repeated_cli_filter_replaces_yaml_and_default(tmp_path):
    task = make_slider_suite(tmp_path) / "slide-a"
    out = tmp_path / "run"
    job = tmp_path / "job.yaml"
    base = f"mode: rl\npaths: [{task}]\nsandbox: local\nworkers: 1\nepisodes: 4\nout: {out}\n"
    job.write_text(base)
    args = ("run", "-c", job)
    invoke(*args)
    journal = out / "episodes.jsonl"
    rows = sorted(read_records(journal), key=lambda row: row["seed"])
    errors = ["CancelledError", "TimeoutError", "CallbackTimeoutError", "EnvUnstableError"]
    for row, error in zip(rows, errors, strict=True):
        row.update(status="error", error_type=error)
    journal.write_text("".join(json.dumps(r) + "\n" for r in rows))
    job.write_text(base + "resume: true\nfilter_error_types: [EnvUnstableError]\n")
    invoke(*args, "-f", "TimeoutError", "--filter-error-type", "CallbackTimeoutError")
    assert sorted(r["seed"] for r in list(read_records(journal))[4:]) == [1, 2]
    invoke(*args)
    assert [r["seed"] for r in list(read_records(journal))[6:]] == [3]
    job.write_text(base + "resume: true\n")
    invoke(*args)
    assert [r["seed"] for r in list(read_records(journal))[7:]] == [0]
    assert "filter_error_types" not in json.loads((out / "manifest.json").read_text())["settings"]
    with pytest.raises(RunConfigError, match="requires --resume"):
        RolloutJobConfig(filter_error_types=["PolicyError"]).validate()


def test_cancelled_inflight_episode_is_journaled_and_cancellation_propagates(tmp_path):
    req = RolloutRequest(make_slider_suite(tmp_path) / "slide-a", 0)
    checkpoint = Checkpoint({"out": tmp_path}, [req])

    async def run():
        active = asyncio.Event()

        async def block(*args):
            active.set()
            await asyncio.Future()

        async with AsyncRolloutPool(
            make_pool(size=1), FakePolicy(), on_episode=checkpoint.trajectory
        ) as rollout:
            rollout._episode = block
            task = asyncio.create_task(rollout.run([req]))
            await asyncio.wait_for(active.wait(), 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(run())
    (row,) = read_records(checkpoint.path)
    assert row["error_type"] == "CancelledError" and row["status"] == "error"
    assert Checkpoint({"out": tmp_path, "resume": True}, [req]).pending(req)


@pytest.mark.parametrize("after_motion", [False, True])
def test_provider_timeout_is_resumable(tmp_path, after_motion):
    worker = Worker()

    class Client:
        async def turn(self, **kwargs):
            if after_motion and not worker.handler.steps:
                return ToolTurnResponse(
                    [ToolCall("a", "wait_steps", {"steps": 1})], usage={"output_tokens": 12}
                )
            raise TimeoutError

    req = RolloutRequest(make_slider_suite(tmp_path) / "slide-a", 0)
    with pytest.raises(ProviderTimeoutError) as caught:
        asyncio.run(
            run_agent_episode(worker, req, client=Client(), cfg=EpisodeConfig(harness="vlm-tools"))
        )
    assert worker.handler.adapter.grades == 0
    opts = {"out": tmp_path, "policy": "vlm-tools"}
    checkpoint = Checkpoint(opts, [req])
    checkpoint.record(req, None, caught.value, 1)
    (row,) = read_records(checkpoint.path)
    assert row["status"] == "error" and row["error_kind"] == "ProviderTimeoutError"
    assert row["turns"] == row["sim_steps"] == int(after_motion)
    if after_motion:
        assert row["token_usage"] == {"output_tokens": 12}
    retry = dict(opts, resume=True, filter_error_types=["ProviderTimeoutError"])
    assert Checkpoint(retry, [req]).pending(req)


def test_episode_deadline_during_second_request_is_resumable(tmp_path):
    class Client:
        async def turn(self, **kwargs):
            if not worker.handler.steps:
                return ToolTurnResponse([ToolCall("a", "wait_steps", {"steps": 1})])
            await asyncio.Event().wait()

    req = RolloutRequest(make_slider_suite(tmp_path) / "slide-a", 0)
    worker = Worker()
    cfg = EpisodeConfig(harness="vlm-tools", episode_timeout_s=0.5)
    with pytest.raises(ProviderTimeoutError) as caught:
        asyncio.run(run_agent_episode(worker, req, client=Client(), cfg=cfg))
    opts = {"out": tmp_path, "policy": "vlm-tools"}
    checkpoint = Checkpoint(opts, [req])
    checkpoint.record(req, None, caught.value, 1)
    (row,) = read_records(checkpoint.path)
    assert worker.handler.adapter.grades == 0
    assert row["status"] == "error" and row["stop_reason"] == "timeout"
    assert row["turns"] == row["sim_steps"] == 1
    assert row["error_type"] == "ProviderTimeoutError"
    assert not Checkpoint(dict(opts, resume=True), [req]).pending(req)
    retry = dict(opts, resume=True, filter_error_types=["ProviderTimeoutError"])
    assert Checkpoint(retry, [req]).pending(req)


_OK = dict(task_id="sample", seed=0, success=True, status="ok", reward=1.0)


@pytest.mark.parametrize(
    "field,value",
    [
        ("success", "false"),
        ("success", 1),
        ("success", 0),
        ("success", None),
        ("seed", True),
        ("seed", 0.0),
        ("requested_seed", False),
        ("group_index", False),
        ("group_index", "1"),
        ("status", None),
        ("status", "unknown"),
        ("native_scores", []),
        ("attempt_index", True),
        ("attempt_index", -1),
    ]
    + [
        (field, value)
        for field in ("reward", "raw_score")
        for value in (True, "1", float("nan"), float("inf"), -float("inf"))
    ],
)
def test_invalid_scores_are_rejected_before_deduplication(tmp_path, field, value):
    journal = tmp_path / "episodes.jsonl"
    bad = {**_OK, field: value}
    journal.write_text("\n" + json.dumps(bad) + "\n" + json.dumps(_OK) + "\n")
    with pytest.raises(ValueError, match=rf"episodes.jsonl:2:.*{field}"):
        score_runs([tmp_path])


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nested_native_score_must_be_finite(tmp_path, value):
    bad = dict(_OK, native_scores={"STEPS": [{"name": "pick", "values": [None, value]}]})
    (tmp_path / "episodes.jsonl").write_text(json.dumps(bad) + "\n" + json.dumps(_OK))
    with pytest.raises(ValueError, match=r"native_scores.STEPS\[0\].values\[1\].*finite"):
        score_runs([tmp_path])


def test_only_legacy_journals_may_omit_status(tmp_path):
    row = dict(_OK)
    row.pop("status")
    path = tmp_path / "episodes.jsonl"
    path.write_text(json.dumps(row))
    assert score_runs([tmp_path])["success_rate"] == 1
    path.write_text(json.dumps(dict(row, schema_version=1)))
    with pytest.raises(ValueError, match="episodes.jsonl:1:.*status"):
        score_runs([tmp_path])
    path.write_text(json.dumps(row))
    (tmp_path / "manifest.json").write_text(json.dumps(dict(episodes=[row], schema_version=1)))
    with pytest.raises(ValueError, match="episodes.jsonl:1:.*status"):
        score_runs([tmp_path])


def _shard(path: Path, episodes, **identity):
    path.mkdir()
    (path / "manifest.json").write_text(json.dumps(dict(episodes=episodes, **identity)))
    return path


@pytest.mark.parametrize("reverse", [True, False])
def test_grouped_shard_cannot_suppress_other_dataset_metric(tmp_path, monkeypatch, reverse):
    monkeypatch.setenv("CHAMBER_DATASETS_DIR", str(tmp_path))
    libero = dataset(tmp_path, "libero")
    genie = dataset(tmp_path, "geniesim")
    (libero / "metric.py").write_text('raise AssertionError("grouped metric ran")')
    siblings = [dict(_OK, dataset="libero@1.0", group_index=i) for i in range(2)]
    single = dict(_OK, dataset="geniesim@1.0", group_index=0)
    grouped = _shard(tmp_path / "train", siblings, settings={"mode": "rl", "group_size": 2})
    evaluation = _shard(tmp_path / "eval", [single], settings={"mode": "eval", "group_size": 1})
    # A missing sibling still counts towards the planned group.
    (grouped / "episodes.jsonl").write_text(json.dumps(siblings[0]))
    (evaluation / "episodes.jsonl").write_text(json.dumps(single))
    runs = [evaluation, grouped] if reverse else [grouped, evaluation]
    report = score_runs(runs)
    results = report["official_score"]["by_dataset"]
    assert results["libero@1.0"]["status"] == "diagnostic_only"
    assert results["geniesim@1.0"]["wins"] == 1
    assert report["official_score_available"] is False

    (genie / "metric.py").write_text(
        METRIC.split("args.o.write_text")[0]
        + 'if any("POLICY_BUDGET_WEIGHTED" not in row.get("native_scores", {}) for row in rows):\n'
        + '    raise ValueError("missing Season II budget")\n'
    )
    with pytest.raises(ValueError, match="missing Season II budget"):
        score_runs(runs)


@pytest.mark.parametrize("reverse", [True, False])
def test_shard_cannot_supply_another_shards_result(tmp_path, reverse):
    a = _shard(tmp_path / "a", [dict(task_id="sample", seed=0)])
    b = _shard(tmp_path / "b", [dict(task_id="sample", seed=1)])
    (a / "episodes.jsonl").write_text(json.dumps(_OK))
    (b / "episodes.jsonl").write_text(json.dumps(dict(_OK, success=False)))
    with pytest.raises(ValueError, match="b/episodes.jsonl:1:.*outside.*plan"):
        score_runs([a, b] if reverse else [b, a])


@pytest.mark.parametrize(
    "field,first,second",
    [
        ("reasoning_effort", "low", "high"),
        ("reasoning_effort", None, "high"),
        ("harness_runtime", "responses", "chat"),
        ("settings", {"temperature": 0}, {"temperature": 1}),
        ("settings", {"stop_on_success": True}, {"stop_on_success": 1}),
    ],
)
def test_incompatible_experiments_cannot_merge(tmp_path, field, first, second):
    a = _shard(tmp_path / "a", [_OK], **{field: first})
    b = _shard(tmp_path / "b", [_OK], **{field: second})
    with pytest.raises(ValueError, match=f"different {field}"):
        score_runs([a, b])


@pytest.mark.parametrize(
    "change",
    [
        {"layout": 4},
        {"layout_index": 2},
        {"scene_seed": 0},
        {"attempt_index": 2},
        {"success": False},
        {"native_scores": {"valid": 1}},
        {"status": "error"},
    ],
)
def test_shard_conflict_is_order_independent_after_local_retries(tmp_path, change):
    row = dict(
        _OK,
        layout=3,
        layout_index=0,
        scene_seed=7,
        attempt_index=1,
        group_index=0,
        native_scores={"valid": True},
    )
    a, b = [_shard(tmp_path / name, [row]) for name in ("a", "b")]
    first = dict(row, status="error", attempt_index=0, success=False)
    (a / "episodes.jsonl").write_text(json.dumps(first) + "\n" + json.dumps(row))
    (b / "episodes.jsonl").write_text(json.dumps(row))
    assert score_runs([a, b])["success_rate"] == 1
    (b / "episodes.jsonl").write_text(json.dumps({**row, **change}))
    for dirs in ([a, b], [b, a]):
        with pytest.raises(ValueError, match="conflicting records.*across shards"):
            score_runs(dirs)


def test_distinct_task_variants_coexist_order_independently_across_shards(tmp_path):
    shards = []
    for variant in ("a", "b"):
        row = dict(_OK, task_variant=variant, success=variant == "a")
        shard = _shard(tmp_path / variant, [row])
        (shard / "episodes.jsonl").write_text(json.dumps(row))
        shards.append(shard)
    for order in (shards, list(reversed(shards))):
        summary = score_runs(order)
        assert summary["total_episodes"] == 2
        assert summary["success_rate"] == pytest.approx(0.5)


def test_overlapping_plans_cannot_change_metadata_of_missing_episodes(tmp_path):
    shards = [_shard(tmp_path / mode, [dict(_OK, mode=mode)]) for mode in ("one", "two")]
    with pytest.raises(ValueError, match="conflicting plans"):
        score_runs(shards)


def test_overlapping_shards_cannot_hide_a_local_edit(tmp_path):
    suite = dataset(tmp_path)
    task = suite / "slide-a"
    a, b = tmp_path / "a", tmp_path / "b"
    _checkpoint(a, [task])
    (task / "instruction.md").write_text("different task")
    _checkpoint(b, [task])
    with pytest.raises(ValueError, match="different task or grader digests"):
        score_runs([a, b], suite)


def test_empty_plan_skips_metric_and_rejects_any_record(tmp_path):
    suite = dataset(tmp_path)
    (suite / "metric.py").write_text("raise AssertionError('must not run')\n")
    empty = _shard(tmp_path / "empty", [])
    report = score_runs([empty], suite)
    assert report["coverage"]["planned"] == report["total_episodes"] == 0
    assert report["official_score"] == {"status": "no_data"}
    (empty / "episodes.jsonl").write_text(json.dumps(_OK))
    with pytest.raises(ValueError, match="outside.*plan"):
        score_runs([empty], suite)


@pytest.mark.parametrize(
    "script,diagnostic",
    [
        ("import time; time.sleep(10)", "timed out"),
        ("import sys; sys.exit(7)", "exit code 7"),
        ("pass", "missing metric output"),
        ("args.o.write_text('bad')", "invalid JSON"),
        ("args.o.write_text('[]')", "JSON object"),
        ("""args.o.write_text('{"sr":NaN}')""", "invalid JSON"),
    ],
)
def test_metric_failure_diagnostics(tmp_path, script, diagnostic):
    suite = dataset(tmp_path)
    (suite / "metric.py").write_text(METRIC.split("args.o.write_text")[0] + script)
    (tmp_path / "episodes.jsonl").write_text(json.dumps(_OK))
    timeout = 0.05 if "sleep" in script else 5
    with pytest.raises(ValueError, match=f"metric.py.*{diagnostic}"):
        score_runs([tmp_path], suite, metric_timeout_s=timeout)
    if "sleep" in script:
        result = CliRunner().invoke(
            app, ["score", str(tmp_path), "--dataset", str(suite), "--metric-timeout-s", "0.05"]
        )
        assert result.exit_code != 0 and "timed out" in result.output


def test_offline_metric_drift_warns_but_uses_trusted_local_script(tmp_path, hash_counts):
    suite = dataset(tmp_path)
    script = suite / "metric.py"
    helper = suite / "score_rules.py"
    helper.write_text("POINTS = 1\n")
    script.write_text("import score_rules\n" + METRIC)
    req = RolloutRequest(suite / "slide-a", 0)
    with resolution_scope():
        checkpoint = Checkpoint({"out": tmp_path}, [req])
        checkpoint.record(req, EpisodeResult(success=True), None, 1)
        assert not score_runs([tmp_path], suite)["warnings"]
        assert hash_counts["metric.py"] == hash_counts["score_rules.py"] == 1
        helper.write_text("POINTS = 2\n")
        assert "grader_digest" in score_runs([tmp_path], suite)["warnings"][0]
        assert hash_counts["metric.py"] == 1 and hash_counts["score_rules.py"] == 2
    helper.write_text("POINTS = 1\n")
    script.write_text(METRIC.replace('"wins"', '"local_wins"'))
    report = score_runs([tmp_path], suite)
    assert report["official_score"]["local_wins"] == 1
    assert any("metric.py" in w and "grader_digest" in w for w in report["warnings"])


def test_planned_groups_survive_reset_failure_and_missing_episode(tmp_path):
    suite = dataset(tmp_path)
    with (suite / "dataset.toml").open("a") as stream:
        stream.write(
            '\n[defaults.chamber.world.adapter_kwargs]\nconfig_name="demo_clean"\nmode="test"\n'
        )
    path = suite / "slide-a/task.toml"
    path.write_text(
        path.read_text().replace("target =", 'config_name = "demo_randomized", target =')
        + '\n[metadata]\nsplit="held-out"\n'
    )
    (suite / "metric.py").write_text(
        METRIC.split("args.o.write_text")[0] + """args.o.write_text(json.dumps({"rows":rows}))"""
    )
    hard = [RolloutRequest(path.parent, seed) for seed in range(3)]
    easy = RolloutRequest(suite / "slide-b", 1)
    checkpoint = Checkpoint({"out": tmp_path}, [*hard, easy])
    items = json.loads((tmp_path / "manifest.json").read_text())["episodes"]
    assert [r["config_name"] for r in items] == ["demo_randomized"] * 3 + ["demo_clean"]
    assert all(r["mode"] == "test" for r in items)
    for key in ("config_name", "split", "mode"):
        with pytest.raises(ValueError, match=f"{key}.*conflicts"):
            checkpoint.record(hard[0], EpisodeResult(reset_info={key: "different"}), None, 0)
    assert not checkpoint.path.read_bytes()
    checkpoint.record(hard[0], EpisodeResult(success=True), None, 1)
    checkpoint.record(hard[1], None, RuntimeError("reset failed"), 1)
    rows = list(read_records(checkpoint.path))
    assert all(row["config_name"] == "demo_randomized" for row in rows)
    # Older workers may have omitted grouping fields on an error.
    for field in ("config_name", "mode", "split"):
        rows[1].pop(field)
    checkpoint.path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    normalized = score_runs([tmp_path], suite)["official_score"]["rows"]
    assert [r["success"] for r in normalized] == [True, False, False, False]
    for row in normalized[:3]:
        assert row["config_name"] == "demo_randomized"
        assert row["mode"] == "test" and row["split"] == "held-out"
    assert normalized[-1]["config_name"] == "demo_clean"
    for key in ("config_name", "split", "mode"):
        rows[1]["reset_info"] = {key: "different"}
        checkpoint.path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with pytest.raises(ValueError, match=f"episodes.jsonl:2:.*{key}.*conflicts"):
            score_runs([tmp_path], suite)
