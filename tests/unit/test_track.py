"""World-side track enforcement: allowlist 403, step budget override, signed track/used_tools."""

import asyncio
import json
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from harbor.environments.base import ExecResult
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.config import NetworkMode, NetworkPolicy, TaskConfig
from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from chamber.authoring.templates import VERIFIED_RECORD_LOADER
from chamber.environments.docker import add_world_track
from chamber.runtime.client import WorldClient, WorldClientError
from chamber.runtime.dummy import DummyWorld
from chamber.runtime.server import WorldHTTPServer
from chamber.runtime.signing import (
    load_verified_record,
    reset_process_secret,
    track_violation,
)
from chamber.runtime.world import Action
from chamber.sdk.track import (
    TrackConfigError,
    TrackPolicy,
    current_session,
    effective_max_steps,
    reset_session,
)

SECRET = "track-test-secret"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("CHAMBER_TRACK", raising=False)
    monkeypatch.delenv("CHAMBER_TRACKS", raising=False)
    reset_process_secret()
    reset_session()
    yield
    reset_process_secret()
    reset_session()


def _serve(world: DummyWorld, track: TrackPolicy | None) -> Iterator[WorldClient]:
    server = WorldHTTPServer(world, port=0, track=track)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
    thread.start()
    try:
        yield WorldClient(server.port, timeout_s=10)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


@pytest.fixture
def world(tmp_path: Path, monkeypatch) -> DummyWorld:
    monkeypatch.setenv("CHAMBER_RECORD_SECRET", SECRET)
    return DummyWorld(seed=3, max_steps=20, artifacts_dir=tmp_path / "artifacts")


# --------------------------------------------------------------------------- policy


def test_track_policy_from_env():
    tracks = json.dumps({"policy": {"tools": ["move"], "max_steps": 7}, "vlm": {"tools": None}})
    env = {"CHAMBER_TRACK": "policy", "CHAMBER_TRACKS": tracks}
    policy = TrackPolicy.from_env(env)
    assert policy == TrackPolicy("policy", frozenset({"move"}), 7)
    assert policy.allows("move") and not policy.allows("hold")
    assert TrackPolicy.from_env({}) == TrackPolicy("coding", None, None)
    assert TrackPolicy.from_env({"CHAMBER_TRACK": "vlm", "CHAMBER_TRACKS": tracks}).tools is None
    assert effective_max_steps(50, env) == 7
    assert effective_max_steps(50, {"CHAMBER_TRACK": "coding", "CHAMBER_TRACKS": tracks}) == 50
    with pytest.raises(TrackConfigError):
        TrackPolicy.from_env({"CHAMBER_TRACK": "admin"})
    with pytest.raises(TrackConfigError):
        TrackPolicy.from_env({"CHAMBER_TRACKS": "{nope"})


def test_dummy_entrypoint_applies_track_max_steps(monkeypatch, tmp_path):
    import chamber.runtime.dummy as dummy

    seen = {}
    monkeypatch.setattr("chamber.runtime.server.serve", lambda w, **kw: seen.update(w=w))
    monkeypatch.setenv("CHAMBER_TRACK", "policy")
    monkeypatch.setenv("CHAMBER_TRACKS", json.dumps({"policy": {"max_steps": 9}}))
    monkeypatch.setenv("CHAMBER_MAX_STEPS", "50")
    dummy.main(["--port", "0", "--artifacts-dir", str(tmp_path)])
    assert seen["w"].max_steps == 9


# --------------------------------------------------------------------------- server


def test_disallowed_tool_is_403_and_never_executed(world):
    policy = TrackPolicy("policy", frozenset({"move"}))
    for client in _serve(world, policy):
        assert client.health()["track"] == "policy"
        assert [t.name for t in client.spec().tools] == ["move"]  # `hold` filtered out.
        with pytest.raises(WorldClientError) as exc:
            client.hold(0.5)
        assert exc.value.status == 403
        assert exc.value.payload["type"] == "ToolNotAllowedError"
        assert world.step == 0  # The adapter never ran.
        obs = client.act("move", {"direction": "right"})
        assert obs.step == 1
        client.finish()
    record, reason = load_verified_record(world.artifacts_dir, secret=SECRET)
    assert reason == "ok"
    assert record["track"] == "policy" and record["used_tools"] == ["move"]


def test_unrestricted_track_signs_sorted_used_tools(world):
    for client in _serve(world, TrackPolicy("coding")):
        client.act("move", {"direction": "down"})
        client.hold(0.2)
        client.act("move", {"direction": "right"})
        finish = client.finish()
    assert finish.model_dump().keys() >= {"world_id", "finished"}
    record, reason = load_verified_record(world.artifacts_dir, secret=SECRET)
    assert reason == "ok"
    assert record["track"] == "coding" and record["used_tools"] == ["hold", "move"]
    assert world.record.used_tools == ["hold", "move"]  # The in-memory record matches.


def test_track_defaults_from_environment(world, monkeypatch):
    monkeypatch.setenv("CHAMBER_TRACK", "vlm")
    monkeypatch.setenv("CHAMBER_TRACKS", json.dumps({"vlm": {"tools": ["hold"]}}))
    for client in _serve(world, None):
        with pytest.raises(WorldClientError) as exc:
            client.act("move", {"direction": "right"})
        assert exc.value.status == 403
        client.hold(0.1)
        client.finish()
    assert current_session().policy.track == "vlm"
    record, _ = load_verified_record(world.artifacts_dir, secret=SECRET)
    assert record["track"] == "vlm" and record["used_tools"] == ["hold"]


def test_act_cameras_filter(world):
    for client in _serve(world, None):
        obs = client.act_action(Action(tool="move", args={"direction": "right"}, cameras=[]))
        assert obs.images_png_b64 == {}
        obs = client.act("move", {"direction": "right"})
        assert set(obs.images_png_b64) == {"top"}
        with pytest.raises(WorldClientError) as exc:
            client._request("POST", "/act", {"tool": "move", "args": {}, "cameras": ["nope"]})
        assert exc.value.status == 400
        assert world.step == 2  # The bad camera request never reached the adapter.


# --------------------------------------------------------------------------- verifier


def test_track_violation_rules():
    record = {"track": "policy", "used_tools": ["step_chunk", "step"]}
    assert track_violation(record) is None
    assert "expected" in track_violation(record, expected_track="vlm")
    assert track_violation(record, expected_track={"policy", "vlm"}) is None
    assert "['step']" in track_violation(record, allowed_tools=["step_chunk"])
    tracks = {"policy": {"tools": ["step_chunk"]}, "coding": {"tools": None}}
    assert "not allowed on the 'policy' track" in track_violation(record, tracks=tracks)
    assert track_violation({**record, "track": "coding"}, tracks=tracks) is None
    assert "expected" in track_violation({}, expected_track="policy")  # v0.1 record: no track.


def _signed_record(tmp_path: Path, track: str, used: list[str]) -> Path:
    from chamber.runtime.signing import write_signed_record

    payload = json.dumps({"finished": True, "track": track, "used_tools": used}).encode()
    write_signed_record(tmp_path, payload, SECRET)
    return tmp_path


def test_load_verified_record_rejects_track_violations(tmp_path, monkeypatch):
    art = _signed_record(tmp_path, "policy", ["step", "step_chunk"])
    assert load_verified_record(art, secret=SECRET)[1] == "ok"
    record, reason = load_verified_record(art, secret=SECRET, expected_track="vlm")
    assert record is None and reason.startswith("track violation")
    monkeypatch.setenv("CHAMBER_TRACKS", json.dumps({"policy": {"tools": ["step_chunk"]}}))
    record, reason = load_verified_record(art, secret=SECRET)
    assert record is None and "not allowed on the 'policy' track" in reason


def test_stdlib_fallback_loader_matches(tmp_path, monkeypatch):
    """The copy in every example's verify/checks.py behaves like the shared one."""
    import builtins

    real_import = builtins.__import__

    def no_chamber(name, *args, **kwargs):
        if name.startswith("chamber"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_chamber)
    scope: dict = {"os": __import__("os"), "json": json, "Path": Path}
    exec(VERIFIED_RECORD_LOADER, scope)  # noqa: S102 - our own template
    monkeypatch.setattr(builtins, "__import__", real_import)
    fallback = scope["load_verified_record"]
    assert fallback.__module__ != "chamber.runtime.signing"
    art = _signed_record(tmp_path, "policy", ["step", "step_chunk"])
    tracks = {"policy": {"tools": ["step_chunk"]}}
    for kwargs in (
        {},
        {"expected_track": "policy"},
        {"expected_track": "vlm"},
        {"allowed_tools": ["step", "step_chunk"]},
        {"allowed_tools": ["step_chunk"]},
        {"tracks": tracks},
    ):
        ours = fallback(art, secret=SECRET, **kwargs)
        shared = load_verified_record(art, secret=SECRET, **kwargs)
        assert (ours[0] is None) == (shared[0] is None), kwargs
    monkeypatch.setenv("CHAMBER_TRACKS", json.dumps(tracks))
    assert fallback(art, secret=SECRET)[0] is None


@pytest.mark.parametrize(
    "name",
    ["custom-box-push", "dummy-reach"],
)
def test_example_checks_carry_the_current_fallback(name):
    root = Path(__file__).resolve().parents[2] / "examples" / name
    for rel in ("verify/checks.py", "tests/verify/checks.py"):
        assert VERIFIED_RECORD_LOADER in (root / rel).read_text(), rel


# --------------------------------------------------------------------------- backends


def test_docker_world_track_only_on_world_service():
    compose = {"services": {"main": {"environment": {"CHAMBER_TRACK": "oracle"}}}}
    out = add_world_track(compose, "agent", "policy")
    assert out["services"]["world"]["environment"] == {"CHAMBER_TRACK": "policy"}
    assert "CHAMBER_TRACK" not in out["services"]["main"]["environment"]
    out = add_world_track({"services": {"world": {"environment": {}}}}, "verifier", "policy")
    assert out["services"]["world"]["environment"] == {}


def _bwrap_env(example_task: Path, tmp_path: Path, **kw):
    config = TaskConfig.model_validate_toml((example_task / "task.toml").read_text())
    paths = TrialPaths(tmp_path / "trial")
    paths.mkdir()
    return EnvironmentFactory.create_environment_from_config(
        config=TrialEnvironmentConfig(
            import_path="chamber.environments.bwrap:BwrapEnvironment", kwargs=kw
        ),
        environment_dir=example_task / "environment",
        environment_name="dummy-reach",
        session_id="dummy-reach__trk__env",
        trial_paths=paths,
        task_env_config=config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
    )


def test_bwrap_injects_track_only_into_world_launch(example_task, tmp_path, monkeypatch):
    env = _bwrap_env(example_task, tmp_path, track="policy")
    assert env.options.track == "policy"
    launches = []

    async def fake_exec(command, **kw):
        launches.append((command, kw))
        return ExecResult(stdout='{"status": "ok"}', stderr="", return_code=0)

    async def fake_public_exec(command, **kw):
        return ExecResult(stdout='{"status": "ok"}', stderr="", return_code=0)

    monkeypatch.setattr(env, "_exec", fake_exec)
    monkeypatch.setattr(env, "exec", fake_public_exec)
    env._stamp = {}
    asyncio.run(env._start_world())
    ((_, kw),) = launches
    assert kw["env"]["CHAMBER_TRACK"] == "policy" and kw["world_secret"]
    assert env._stamp["world"]["track"] == "policy"
    # Every other exec (agent code) never carries the world's track or secret.
    monkeypatch.setattr(env, "_merge_env", lambda e: dict(e or {}))
    assert "CHAMBER_TRACK" not in (env._exec_env({"CHAMBER_TRACK": "oracle", "X": "1"}) or {})
    assert env._exec_env({"CHAMBER_TRACK": "x"}, world_secret="s")["CHAMBER_TRACK"] == "x"
    assert _bwrap_env(example_task, tmp_path / "b").options.track == "coding"
