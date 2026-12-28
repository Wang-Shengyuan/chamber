"""`chamber pack`: collect job dirs and export LeRobot v3 + Harbor ATIF / JSONL datasets."""

import json
import shutil
from pathlib import Path

import pytest
from harbor.models.trajectories import Trajectory
from typer.testing import CliRunner

from chamber.authoring.templates import task_files
from chamber.runtime.dummy import DummyWorld
from chamber.runtime.server import WorldHTTPServer
from chamber.runtime.signing import claim_process_secret, ensure_trial_secret, reset_process_secret
from chamber.sdk.track import reset_session
from chamber.trajectories.atif import JSONL_NAME
from chamber.trajectories.cli import inspect_pack, pack_app
from chamber.trajectories.collector import (
    MANIFEST_NAME,
    check_integrity,
    collect,
    counts,
    export_pack,
    filter_episodes,
    find_trials,
)
from chamber.trajectories.lerobot_v3 import (
    DATA_PATH,
    EPISODES_PATH,
    TASKS_PATH,
    PqColumn,
    read_parquet,
    read_table,
    write_parquet,
)

TASK_NAME = "chamber/reach"


@pytest.fixture(autouse=True)
def _clean():
    reset_session()
    reset_process_secret()
    yield
    reset_session()
    reset_process_secret()


@pytest.fixture
def task_dir(tmp_path: Path) -> Path:
    task = tmp_path / "tasks" / "reach"
    for rel, (content, mode) in task_files("reach", "dummy@0.1").items():
        path = task / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        path.chmod(mode)
    return task


def _oracle(seed: int) -> list[dict]:
    gx, gy = DummyWorld.goal_for_seed(seed)
    return [{"tool": "move", "args": {"dx": 1}}] * gx + [{"tool": "move", "args": {"dy": 1}}] * gy


def make_trial(
    job: Path,
    name: str,
    task: Path,
    *,
    seed: int = 3,
    moves: list[dict] | None = None,
    finish: bool = True,
    record_steps: bool = True,
    reward: float | None = None,
    exception: str | None = None,
    run_world: bool = True,
) -> Path:
    """A Harbor-shaped trial dir: result.json, verifier/reward.json, artifacts/, secret."""
    trial = job / name
    trial.mkdir(parents=True)
    if run_world:
        secret = ensure_trial_secret(trial)
        claim_process_secret({"CHAMBER_RECORD_SECRET": secret})
        world = DummyWorld(seed=seed, artifacts_dir=trial / "artifacts", keyframes=4)
        server = WorldHTTPServer(world, port=0, default_seed=seed, record_steps=record_steps)
        try:
            for move in _oracle(seed) if moves is None else moves:
                server.dispatch("POST", "/act", move)
            if finish:
                server.dispatch("POST", "/finish", {})
        finally:
            server.server_close()
            reset_process_secret()
            reset_session()
    if reward is not None:
        (trial / "verifier").mkdir()
        rewards = {"success": reward, "progress": reward}
        (trial / "verifier" / "reward.json").write_text(json.dumps(rewards))
    result = {
        "trial_name": name,
        "task_name": TASK_NAME,
        "config": {"task": {"path": str(task)}},
        "agent_info": {"name": "oracle", "version": "1.0", "model_info": None},
        "verifier_result": {"rewards": {"success": reward}} if reward is not None else None,
        "exception_info": None
        if exception is None
        else {"exception_type": exception, "exception_message": "boom"},
    }
    (trial / "result.json").write_text(json.dumps(result))
    return trial


@pytest.fixture
def job(tmp_path: Path, task_dir: Path) -> Path:
    job = tmp_path / "jobs" / "run1"
    job.mkdir(parents=True)
    (job / "result.json").write_text(json.dumps({"id": "job", "n_total_trials": 5}))
    make_trial(job, "reach__ok", task_dir, reward=1.0)
    make_trial(job, "reach__miss", task_dir, moves=[{"tool": "hold"}] * 3, reward=0.0)
    # Agent timed out before finish(): graded 0, recording finalized at teardown.
    make_trial(
        job,
        "reach__timeout",
        task_dir,
        moves=[{"tool": "move", "args": {"dx": 1}}],
        finish=False,
        reward=0.0,
        exception="AgentTimeoutError",
    )
    make_trial(job, "reach__crash", task_dir, run_world=False, exception="EnvironmentStartError")
    # A plain (non-recording) run: only the signed record + keyframes.
    make_trial(job, "reach__keyframes", task_dir, seed=1, record_steps=False, reward=1.0)
    return job


# --------------------------------------------------------------------------- parquet codec


def test_parquet_codec_round_trips() -> None:
    cols = [
        PqColumn("i", "int64"),
        PqColumn("f", "float64"),
        PqColumn("b", "bool"),
        PqColumn("s", "string"),
        PqColumn("v", "float32", list_=True),
        PqColumn("img", fields=(("bytes", "binary"), ("path", "string"))),
    ]
    n = 40  # > 15 list entries in the footer, > 8 levels per bit-packed group.
    data = {
        "i": list(range(n)),
        "f": [i / 4 for i in range(n)],
        "b": [i % 3 == 0 for i in range(n)],
        "s": [f"t{i}é" for i in range(n)],
        "v": [[float(j) for j in range(i % 5)] for i in range(n)],
        "img": [{"bytes": bytes([i]) * i, "path": f"p{i}"} for i in range(n)],
    }
    path = Path(
        write_parquet(Path("/tmp") / "chamber_pq_test.parquet", cols, data, metadata={"k": "v"})
    )
    out, kv = read_parquet(path)
    assert out == data and kv == {"k": "v"}
    pq = pytest.importorskip("pyarrow.parquet")
    assert pq.read_table(path).to_pydict() == data


# --------------------------------------------------------------------------- collector


def test_collector_classifies_and_verifies(job: Path) -> None:
    assert len(find_trials(job)) == 5
    episodes = {e.trial_id: e for e in collect([job])}
    ok, miss, timeout = episodes["reach__ok"], episodes["reach__miss"], episodes["reach__timeout"]
    crash, kf = episodes["reach__crash"], episodes["reach__keyframes"]
    assert (ok.outcome, miss.outcome, timeout.outcome) == ("success", "failure", "failure")
    assert (crash.outcome, kf.outcome) == ("error", "success")
    assert counts(list(episodes.values())) == {"total": 5, "success": 2, "failure": 2, "error": 1}
    assert ok.record_verified is True and ok.trajectory_verified is True
    assert ok.reward_source == "verifier/reward.json" and ok.has_full_steps
    assert kf.record_verified is True and not kf.has_full_steps and kf.keyframes
    assert timeout.record is None and timeout.meta["outcome"] == "failure"
    assert "AgentTimeoutError" in timeout.exception
    assert ok.task_id == TASK_NAME and ok.engine == "dummy@0.1"
    assert ok.embodiment == "dummy_grid_agent" and "red square" in ok.instruction
    assert ok.action_space == "dummy.grid.delta/1"
    assert [e.trial_id for e in filter_episodes(list(episodes.values()), "failure")] == [
        "reach__miss",
        "reach__timeout",
    ]
    with pytest.raises(ValueError):
        filter_episodes([], "bogus")


def test_tampered_record_and_trajectory_are_flagged(job: Path) -> None:
    artifacts = job / "reach__ok" / "artifacts"
    record = artifacts / "episode_record.json"
    record.write_text(record.read_text().replace('"total_steps": ', '"total_steps": 1'))
    steps = artifacts / "trajectory" / "steps.jsonl"
    steps.write_text(steps.read_text() + "\n")
    ep = next(e for e in collect([job]) if e.trial_id == "reach__ok")
    assert ep.record_verified is False and "mismatch" in ep.record_reason
    assert ep.trajectory_verified is False


def test_invalid_harbor_rewards_cannot_enter_passing_export(tmp_path):
    job = tmp_path / "job"
    for name, status in {
        "clean": {"reward_valid": True},
        "infra": {"reward_valid": False, "exception_info": {"exception_type": "ApiError"}},
        "untrainable": {"trainable": False},
        "broken": {},
        "stale": {"verifier_result": None},
        "empty": {"verifier_result": {"rewards": {}}},
        "timeout": {"exception_info": {"exception_type": "VerifierTimeoutError"}},
        "step": {"step_results": [{"exception_info": {"policy": {"has_valid_reward": False}}}]},
        "nan": {},
        "missing": {},
    }.items():
        trial = job / name
        verifier = trial / "verifier"
        verifier.mkdir(parents=True)
        (trial / "result.json").write_text(json.dumps({"trial_name": name, **status}))
        if name != "missing":
            rewards = {"success": 1, "progress": float("nan") if name == "nan" else 1}
            (verifier / "reward.json").write_text(json.dumps(rewards))
        if name == "broken":
            (verifier / "details.json").write_text('{"reward_valid": false, "trainable": false}')
    episodes = {ep.trial_id: ep for ep in collect([job])}
    for name in ("infra", "broken", "stale", "empty", "timeout", "step", "nan", "missing"):
        ep = episodes[name]
        assert ep.outcome == "error" and not ep.success and ep.reward == 0
        assert not ep.reward_valid and not ep.trainable and ep.error_kind
    assert not episodes["untrainable"].trainable
    report = export_pack([job], tmp_path / "pack", formats=["jsonl"], outcome_filter="success")
    assert report["counts"]["collected"]["total"] == 10
    assert report["counts"]["exported"]["total"] == 1
    manifest = json.loads(Path(report["manifest"]).read_text())
    assert manifest["episodes"][0]["trial_id"] == "clean"


def test_raw_artifacts_dir_without_harbor_result(tmp_path: Path, task_dir: Path) -> None:
    raw = tmp_path / "raw"
    trial = make_trial(raw, "local", task_dir, reward=None)
    (trial / "result.json").unlink()
    (eps,) = [collect([raw], task_dirs=[tmp_path / "tasks"])]
    assert len(eps) == 1
    ep = eps[0]
    # Unverifiable without a secret next to it; outcome from the (unverified) record.
    assert ep.outcome == "success" and ep.record_verified is None
    assert ep.task_id == TASK_NAME


# --------------------------------------------------------------------------- export


def test_export_all_formats(job: Path, tmp_path: Path) -> None:
    out = tmp_path / "pack"
    report = export_pack([job], out, video="image", fps=10)
    assert report["counts"]["exported"] == {"total": 5, "success": 2, "failure": 2, "error": 1}

    # ---- LeRobot v3
    lr = out / "lerobot"
    info = json.loads((lr / "meta" / "info.json").read_text())
    assert info["codebase_version"] == "v3.0" and info["fps"] == 10
    assert info["robot_type"] == "dummy_grid_agent"
    assert info["data_path"] == DATA_PATH
    features = info["features"]
    assert features["action"]["names"] == ["move.dx", "move.dy"]
    assert features["observation.state"]["names"] == ["position.0", "position.1"]
    assert features["observation.images.top"]["dtype"] == "image"
    assert features["observation.images.top"]["shape"] == [80, 80, 3]
    # The record-only and the crashed trial have no per-step frames: skipped, listed.
    chamber = json.loads((lr / "meta" / "chamber.json").read_text())
    assert "chamber" not in info  # Kept out of info.json: LeRobot warns on unknown keys.
    skipped = {s["trial_id"] for s in chamber["skipped"]}
    assert skipped == {"reach__keyframes", "reach__crash"}
    assert info["total_episodes"] == 3
    assert chamber["outcomes"] == {"success": 1, "failure": 2, "error": 0}

    data = read_table(lr / DATA_PATH.format(chunk_index=0, file_index=0))
    n_ok = len(_oracle(3))
    assert info["total_frames"] == len(data["index"]) == 3 + n_ok + 1
    assert data["index"] == list(range(info["total_frames"]))
    episodes = read_table(lr / EPISODES_PATH)
    # Trials in sorted order: miss (3 holds), ok (oracle), timeout (1 move, no finish).
    assert episodes["chamber_trial_id"] == ["reach__miss", "reach__ok", "reach__timeout"]
    assert episodes["chamber_outcome"] == ["failure", "success", "failure"]
    assert episodes["length"] == [3, n_ok, 1]
    assert episodes["dataset_from_index"] == [0, 3, 3 + n_ok]
    assert episodes["dataset_to_index"] == [3, 3 + n_ok, 4 + n_ok]
    assert episodes["chamber_record_verified"] == ["true", "true", "unknown"]
    assert episodes["tasks"][0][0].startswith("Move the red square")
    assert data["episode_index"] == [0] * 3 + [1] * n_ok + [2]
    assert data["frame_index"][3 : 3 + n_ok] == list(range(n_ok))
    assert data["timestamp"][4] == pytest.approx(0.1)
    # Frame t: the observation before call t (start cell) with that call's action.
    assert data["chamber.tool"][:3] == ["hold"] * 3 and data["action"][0] == [0.0, 0.0]
    assert data["observation.state"][3] == [0.0, 0.0] and data["action"][3] == [1.0, 0.0]
    assert data["observation.state"][4] == [1.0, 0.0]
    ok_last = 3 + n_ok - 1
    assert data["next.done"][ok_last] is True and data["next.reward"][ok_last] == 1.0
    assert data["next.reward"][2] == 0.0 and data["next.done"][2] is True
    assert data["observation.images.top"][0]["bytes"].startswith(b"\x89PNG")
    tasks, kv = read_parquet(lr / TASKS_PATH)
    assert tasks["task_index"] == [0] and json.loads(kv["pandas"])["index_columns"] == ["task"]
    stats = json.loads((lr / "meta" / "stats.json").read_text())
    assert stats["action"]["max"] == [1.0, 1.0] and stats["action"]["count"] == [len(data["index"])]
    assert len(stats["observation.images.top"]["mean"]) == 3

    # ---- ATIF
    atif = out / "trajectories" / "reach__ok.atif.json"
    doc = json.loads(atif.read_text())
    traj = Trajectory.model_validate(doc)
    assert traj.steps[0].source == "user" and traj.steps[1].tool_calls[0].function_name == "move"
    assert traj.final_metrics.extra["reward"] == 1.0
    assert traj.final_metrics.extra["outcome"] == "success"
    assert traj.extra["chamber"]["engine"] == "dummy@0.1"
    assert traj.has_multimodal_content()
    image = traj.steps[0].message[1].source.path
    assert (atif.parent / image).is_file()
    timeout = json.loads((out / "trajectories" / "reach__timeout.atif.json").read_text())
    diag = timeout["extra"]["chamber"]["diagnostics"]
    assert "AgentTimeoutError" in diag["exception"]
    assert diag["end_reason"] == "world server stopped before finish()"
    # Record-only episodes still export (keyframes on the matching steps); crash has a stub.
    kf = Trajectory.model_validate_json(
        (out / "trajectories" / "reach__keyframes.atif.json").read_text()
    )
    assert kf.extra["chamber"]["source"] == "episode_record.json"
    assert kf.steps[1].extra["trusted_info"]["position"] == [0, 1]  # seed 1: goal below
    assert "reached_goal" not in json.dumps([s.observation.model_dump() for s in kf.steps[1:]])
    crash = Trajectory.model_validate_json(
        (out / "trajectories" / "reach__crash.atif.json").read_text()
    )
    assert crash.final_metrics.extra["outcome"] == "error" and len(crash.steps) == 1
    assert not crash.final_metrics.extra["reward_valid"]
    assert not crash.final_metrics.extra["trainable"]

    # ---- JSONL
    records = [json.loads(line) for line in (out / JSONL_NAME).read_text().splitlines()]
    assert [r["outcome"] for r in records] == ["error", "success", "failure", "success", "failure"]
    ok = next(r for r in records if r["id"] == "reach__ok")
    roles = [m["role"] for m in ok["messages"]]
    assert roles[0] == "user" and roles[1:4] == ["assistant", "tool", "user"]
    call = ok["messages"][1]["tool_calls"][0]
    assert call["function"]["name"] == "move" and json.loads(call["function"]["arguments"]) == {
        "dx": 1
    }
    assert ok["messages"][2]["tool_call_id"] == call["id"]
    assert ok["images"] and all((out / p).is_file() for p in ok["images"])
    assert ok["reward"] == 1.0 and ok["task_id"] == TASK_NAME
    assert ok["metadata"]["record_verified"] is True
    assert ok["metadata"]["reward_valid"] and ok["metadata"]["trainable"]

    # ---- manifest + integrity
    manifest = json.loads((out / MANIFEST_NAME).read_text())
    assert manifest["counts"]["collected"]["failure"] == 2
    assert manifest["tasks"][TASK_NAME]["engine"] == "dummy@0.1"
    assert "lerobot/meta/info.json" in manifest["files"]
    assert check_integrity(out) == (True, [])
    (out / JSONL_NAME).write_text("tampered\n")
    ok_flag, problems = check_integrity(out)
    assert not ok_flag and problems == [f"sha256 mismatch: {JSONL_NAME}"]


def test_failure_filter_mines_failures(job: Path, tmp_path: Path) -> None:
    out = tmp_path / "failures"
    report = export_pack(
        [job], out, outcome_filter="failure", formats=["jsonl", "lerobot-v3"], video="image"
    )
    assert report["counts"]["exported"] == {"total": 2, "success": 0, "failure": 2, "error": 0}
    records = [json.loads(line) for line in (out / JSONL_NAME).read_text().splitlines()]
    assert {r["outcome"] for r in records} == {"failure"} and len(records) == 2
    assert not (out / "trajectories").exists()
    info = json.loads((out / "lerobot" / "meta" / "info.json").read_text())
    assert info["total_episodes"] == 2


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg on PATH")
def test_mp4_videos(job: Path, tmp_path: Path) -> None:
    out = tmp_path / "video"
    export_pack([job], out, formats=["lerobot-v3"], video="mp4", fps=5)
    lr = out / "lerobot"
    info = json.loads((lr / "meta" / "info.json").read_text())
    feature = info["features"]["observation.images.top"]
    assert feature["dtype"] == "video" and feature["info"]["video.fps"] == 5
    video = lr / "videos" / "observation.images.top" / "chunk-000" / "file-000.mp4"
    assert video.is_file() and video.stat().st_size > 0
    episodes = read_table(lr / EPISODES_PATH)
    n_ok = len(_oracle(3))
    assert episodes["videos/observation.images.top/from_timestamp"][:3] == [
        0.0,
        3 / 5,
        (3 + n_ok) / 5,
    ]
    assert "observation.images.top" not in read_table(
        lr / DATA_PATH.format(chunk_index=0, file_index=0)
    )


# --------------------------------------------------------------------------- cli


def test_cli_export_and_inspect(job: Path, tmp_path: Path) -> None:
    runner = CliRunner()
    out = tmp_path / "cli-pack"
    res = runner.invoke(
        pack_app,
        [
            "export",
            str(job),
            "--out",
            str(out),
            "--format",
            "all",
            "--filter",
            "all",
            "--video",
            "image",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "2 success / 2 failure / 1 error" in res.output
    res = runner.invoke(pack_app, ["inspect", str(out)])
    assert res.exit_code == 0, res.output
    assert "integrity: ok" in res.output and "action_dim=2" in res.output
    summary = inspect_pack(out)
    assert summary["lerobot"]["cameras"] == ["top"] and summary["integrity_ok"]
    (out / "lerobot" / "meta" / "stats.json").write_text("{}")
    res = runner.invoke(pack_app, ["inspect", str(out)])
    assert res.exit_code == 1 and "sha256 mismatch" in res.output
    bad = runner.invoke(pack_app, ["export", str(job), "--out", str(out), "--format", "csv"])
    assert bad.exit_code != 0


def test_continuous_actions_expand_repeat_and_chunks(tmp_path: Path) -> None:
    from chamber.runtime.png import encode_png
    from chamber.trajectories.collector import Episode
    from chamber.trajectories.lerobot_v3 import export_lerobot_v3

    traj = tmp_path / "trajectory"
    (traj / "frames").mkdir(parents=True)
    png = encode_png(4, 2, bytes(24))
    for i in range(4):
        (traj / "frames" / f"step_{i:04d}_wrist.png").write_bytes(png)

    def call(i: int, tool: str, args: dict, action, world_step: int) -> dict:
        return {
            "step_index": i,
            "tool": tool,
            "args": args,
            "action": action,
            "executed": True,
            "allowed": True,
            "world_step": world_step,
            "proprio": {"qpos": [float(i), 0.0, 1.0]},
            "frame_paths": [f"frames/step_{i:04d}_wrist.png"],
        }

    steps = [
        call(1, "step", {"action": [1, 2], "repeat": 2}, [1.0, 2.0], 2),
        call(2, "step_chunk", {"actions": [[3, 4], [5, 6], [7, 8]]}, [[3, 4], [5, 6], [7, 8]], 5),
        call(3, "move_eef", {"x": 0.1}, None, 6),
        {"step_index": 4, "tool": "step", "args": {}, "executed": False, "allowed": False},
    ]
    meta = {
        "instruction": "pick the cube",
        "initial_observation": {
            "proprio": {"qpos": [0.0, 0.0, 1.0]},
            "frame_paths": ["frames/step_0000_wrist.png"],
        },
    }
    ep = Episode(
        trial_id="t1",
        trial_dir=tmp_path,
        job_dir=None,
        task_id="arm/pick",
        outcome="failure",
        success=False,
        reward=0.0,
        rewards={"success": 0.0},
        reward_source="verifier/reward.json",
        embodiment="franka",
        trajectory_dir=traj,
        steps=steps,
        meta=meta,
    )
    res = export_lerobot_v3([ep], tmp_path / "lr", fps=20, video="image")
    assert res.total_frames == 6 and res.cameras == ["wrist"]
    data = read_table(tmp_path / "lr" / DATA_PATH.format(chunk_index=0, file_index=0))
    assert data["action"] == [[1, 2], [1, 2], [3, 4], [5, 6], [7, 8], [0, 0]]
    assert data["chamber.action_is_pad"] == [False] * 5 + [True]
    assert data["chamber.tool"] == [
        "step",
        "step",
        "step_chunk",
        "step_chunk",
        "step_chunk",
        "move_eef",
    ]
    # Sub-steps reuse the observation captured before their call.
    assert [s[0] for s in data["observation.state"]] == [0, 0, 1, 1, 1, 2]
    info = json.loads((tmp_path / "lr" / "meta" / "info.json").read_text())
    assert info["robot_type"] == "franka" and info["features"]["action"]["shape"] == [2]
    assert info["features"]["observation.images.wrist"]["shape"] == [2, 4, 3]
