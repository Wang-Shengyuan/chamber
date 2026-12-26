"""Opt-in full-step trajectory recording in the world server (`chamber.runtime.recording`)."""

import json
from pathlib import Path

import pytest

from chamber.runtime.dummy import DummyWorld
from chamber.runtime.png import PNG_MAGIC
from chamber.runtime.recording import (
    META_NAME,
    STEPS_NAME,
    TRAJECTORY_SIG_NAME,
    action_vector,
    flatten_proprio,
    outcome_of,
    recording_enabled,
    verify_trajectory,
)
from chamber.runtime.server import WorldHTTPServer
from chamber.runtime.signing import claim_process_secret, reset_process_secret
from chamber.runtime.world import RECORD_STEPS_ENV, Action
from chamber.sdk.track import TrackPolicy, reset_session


@pytest.fixture(autouse=True)
def _clean_session():
    reset_session()
    reset_process_secret()
    yield
    reset_session()
    reset_process_secret()


def _server(tmp_path: Path, *, seed: int = 3, **kwargs) -> tuple[WorldHTTPServer, Path]:
    artifacts = tmp_path / "artifacts"
    world = DummyWorld(seed=seed, artifacts_dir=artifacts, max_steps=kwargs.pop("max_steps", 50))
    return WorldHTTPServer(world, port=0, default_seed=seed, **kwargs), artifacts


def _lines(artifacts: Path) -> list[dict]:
    text = (artifacts / "trajectory" / STEPS_NAME).read_text()
    return [json.loads(line) for line in text.splitlines()]


def _meta(artifacts: Path) -> dict:
    return json.loads((artifacts / "trajectory" / META_NAME).read_text())


def _oracle(world: DummyWorld) -> list[dict]:
    gx, gy = world.goal
    return [{"tool": "move", "args": {"dx": 1}}] * gx + [{"tool": "move", "args": {"dy": 1}}] * gy


def test_recording_is_off_by_default(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(RECORD_STEPS_ENV, raising=False)
    server, artifacts = _server(tmp_path)
    try:
        assert server.recorder is None
        assert server.dispatch("POST", "/act", {"tool": "move", "args": {"dx": 1}})[0] == 200
    finally:
        server.server_close()
    assert not (artifacts / "trajectory").exists()


def test_env_flag_enables_recording(monkeypatch) -> None:
    assert recording_enabled({RECORD_STEPS_ENV: "1"})
    assert recording_enabled({RECORD_STEPS_ENV: "true"})
    assert not recording_enabled({RECORD_STEPS_ENV: "0"}) and not recording_enabled({})


def test_success_episode_records_every_step_with_frames(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(RECORD_STEPS_ENV, "1")
    server, artifacts = _server(tmp_path)
    world = server.adapter
    moves = _oracle(world)
    try:
        for i, move in enumerate(moves, 1):
            status, _ = server.dispatch("POST", "/act", {**move, "cameras": []})
            assert status == 200
            # Flushed incrementally: the meta and the lines exist before finish().
            assert len(_lines(artifacts)) == i and _meta(artifacts)["n_steps"] == i
            assert _meta(artifacts)["outcome"] == "failure" and not _meta(artifacts)["finalized"]
        status, _ = server.dispatch("POST", "/finish", {})
        assert status == 200
    finally:
        server.server_close()

    lines = _lines(artifacts)
    assert [line["step_index"] for line in lines] == list(range(1, len(moves) + 1))
    first = lines[0]
    assert first["tool"] == "move" and first["args"] == {"dx": 1}
    assert first["allowed"] is True and first["executed"] is True and first["error"] is None
    assert first["world_step"] == 1 and first["sim_time_s"] == pytest.approx(0.1)
    assert first["proprio"] == {"position": [1, 0]}
    assert first["obs_summary"]["info"]["message"].startswith("moved to")
    # Frames are recorded even though the agent asked for no cameras.
    assert first["frame_paths"] == ["frames/step_0001_top.png"]
    for line in lines:
        png = artifacts / "trajectory" / line["frame_paths"][0]
        assert png.read_bytes().startswith(PNG_MAGIC)
    meta = _meta(artifacts)
    assert meta["initial_observation"]["frame_paths"] == ["frames/step_0000_top.png"]
    assert meta["initial_observation"]["proprio"] == {"position": [0, 0]}
    assert (
        meta
        | {
            "outcome": "success",
            "success": True,
            "finished": True,
            "finalized": True,
            "seed": 3,
            "track": "coding",
            "n_steps": len(moves),
            "world_id": "dummy/grid-reach",
        }
        == meta
    )
    assert meta["rewards"]["success"] == 1.0
    assert "Move the red square" in meta["instruction"]
    assert meta["cameras"][0]["name"] == "top"


def test_failure_episode_is_kept_when_finish_is_never_called(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(RECORD_STEPS_ENV, "1")
    server, artifacts = _server(tmp_path, max_steps=2)
    try:
        assert server.dispatch("POST", "/act", {"tool": "hold"})[0] == 200
        assert server.dispatch("POST", "/act", {"tool": "move", "args": {"dx": 1}})[0] == 200
        # Budget exhausted: logged as an executed=False call with the error.
        assert server.dispatch("POST", "/act", {"tool": "move", "args": {"dx": 1}})[0] == 409
        assert server.dispatch("POST", "/act", {"tool": "move", "args": {"bad": 1}})[0] == 409
    finally:
        server.server_close()  # Timeout / teardown: no finish().
    lines = _lines(artifacts)
    assert [line["tool"] for line in lines] == ["hold", "move", "move", "move"]
    assert lines[2]["executed"] is False
    assert lines[2]["error"]["type"] == "StepBudgetExceededError"
    meta = _meta(artifacts)
    assert meta["outcome"] == "failure" and meta["finalized"] is True
    assert meta["finished"] is False and meta["success"] is False
    assert meta["n_steps"] == 2 and meta["n_calls"] == 4
    assert meta["end_reason"] == "world server stopped before finish()"


def test_unsuccessful_finish_is_a_failure(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(RECORD_STEPS_ENV, "1")
    server, artifacts = _server(tmp_path)
    try:
        server.dispatch("POST", "/hold", {"seconds": 0.5})
        server.dispatch("POST", "/finish", {})
    finally:
        server.server_close()
    meta = _meta(artifacts)
    assert meta["outcome"] == "failure" and meta["finished"] is True
    assert meta["rewards"]["success"] == 0.0
    assert _lines(artifacts)[0]["tool"] == "hold"
    assert _lines(artifacts)[0]["hold_seconds"] == 0.5


def test_track_403_is_recorded_as_blocked(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(RECORD_STEPS_ENV, "1")
    server, artifacts = _server(tmp_path, track=TrackPolicy("policy", frozenset({"move"})))
    try:
        assert server.dispatch("POST", "/act", {"tool": "hold"})[0] == 403
        assert server.dispatch("POST", "/act", {"tool": "move", "args": {"dx": 1}})[0] == 200
    finally:
        server.server_close()
    blocked, ok = _lines(artifacts)
    assert blocked["allowed"] is False and blocked["executed"] is False
    assert blocked["error"]["type"] == "ToolNotAllowedError" and blocked["frame_paths"] == []
    assert ok["allowed"] is True and ok["world_step"] == 1
    meta = _meta(artifacts)
    assert meta["n_blocked"] == 1 and meta["track"] == "policy"


def test_adapter_crash_marks_the_episode_error(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(RECORD_STEPS_ENV, "1")
    server, artifacts = _server(tmp_path)

    def boom(_action):
        raise RuntimeError("simulator exploded")

    server.adapter.act = boom  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError):
            server.dispatch("POST", "/act", {"tool": "move", "args": {"dx": 1}})
    finally:
        server.server_close()
    meta = _meta(artifacts)
    assert meta["outcome"] == "error" and "simulator exploded" in meta["error"]
    assert _lines(artifacts)[0]["error"]["type"] == "RuntimeError"


def test_recording_failure_never_breaks_the_episode(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(RECORD_STEPS_ENV, "1")
    server, _ = _server(tmp_path)

    def broken(*_a, **_k):
        raise OSError("disk full")

    server.recorder.record = broken  # type: ignore[method-assign, union-attr]
    try:
        assert server.dispatch("POST", "/act", {"tool": "move", "args": {"dx": 1}})[0] == 200
        assert server.recorder is None
        assert server.dispatch("POST", "/finish", {})[0] == 200
    finally:
        server.server_close()


def test_planted_symlink_is_not_followed(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(RECORD_STEPS_ENV, "1")
    outside = tmp_path / "outside"
    outside.mkdir()
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "trajectory").symlink_to(outside, target_is_directory=True)
    server, _ = _server(tmp_path)
    try:
        server.dispatch("POST", "/act", {"tool": "move", "args": {"dx": 1}})
    finally:
        server.server_close()
    assert list(outside.iterdir()) == []
    assert (artifacts / "trajectory").is_dir() and not (artifacts / "trajectory").is_symlink()


def test_signed_trajectory_verifies_and_detects_edits(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(RECORD_STEPS_ENV, "1")
    claim_process_secret({"CHAMBER_RECORD_SECRET": "s3cret-trial-key"})
    server, artifacts = _server(tmp_path)
    try:
        server.dispatch("POST", "/act", {"tool": "move", "args": {"dx": 1}})
        server.dispatch("POST", "/finish", {})
    finally:
        server.server_close()
    traj = artifacts / "trajectory"
    assert (traj / TRAJECTORY_SIG_NAME).is_file()
    assert verify_trajectory(traj, "s3cret-trial-key") is True
    assert verify_trajectory(traj, "wrong") is False
    assert verify_trajectory(traj, None) is None
    steps = traj / STEPS_NAME
    steps.write_text(steps.read_text().replace('"dx": 1', '"dx": -1'))
    assert verify_trajectory(traj, "s3cret-trial-key") is False


def test_reset_is_logged(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(RECORD_STEPS_ENV, "1")
    server, artifacts = _server(tmp_path, reset_budget=1)
    try:
        server.dispatch("POST", "/act", {"tool": "hold"})
        assert server.dispatch("POST", "/reset", {"seed": 5})[0] == 200
    finally:
        server.server_close()
    lines = _lines(artifacts)
    assert lines[-1]["tool"] == "reset" and lines[-1]["args"] == {"seed": 5}
    assert _meta(artifacts)["seed"] == 5


def test_helpers() -> None:
    assert action_vector(Action(tool="step", args={"action": [1, 2.5], "repeat": 2})) == [1.0, 2.5]
    assert action_vector(Action(tool="step_chunk", args={"actions": [[1], [2]]})) == [[1.0], [2.0]]
    assert action_vector(Action(tool="move", args={"direction": "up"})) is None
    assert action_vector(Action(tool="step", args={"action": [True]})) is None
    values, names = flatten_proprio({"qpos": [[1, 2], [3]], "grip": 0.5, "label": "x"})
    assert values == [1.0, 2.0, 3.0, 0.5] and names == ["qpos.0", "qpos.1", "qpos.2", "grip"]
    assert outcome_of({"success": 1}) == "success" and outcome_of({"success": 0.5}) == "failure"
    assert outcome_of({}) == "failure" and outcome_of({"success": "x"}) == "failure"
