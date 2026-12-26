"""Unit tests for `DummyWorld`, the wire models, the PNG encoder and the server dispatch."""

import base64
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from chamber.runtime.dummy import DummyWorld
from chamber.runtime.png import PNG_MAGIC, decode_png_header, encode_png
from chamber.runtime.server import WorldHTTPServer
from chamber.runtime.world import (
    Action,
    InvalidActionError,
    ObserveRequest,
    StepBudgetExceededError,
    WorldAdapter,
    WorldFinishedError,
)


def oracle_moves(world: DummyWorld) -> list[Action]:
    gx, gy = world.goal
    moves = [Action(tool="move", args={"direction": "right"})] * gx
    return moves + [Action(tool="move", args={"dy": 1})] * gy


@pytest.fixture
def world(tmp_path: Path) -> DummyWorld:
    return DummyWorld(seed=3, artifacts_dir=tmp_path / "artifacts")


def test_protocol_conformance(world: DummyWorld) -> None:
    assert isinstance(world, WorldAdapter)
    spec = world.spec()
    assert spec.world_id == "dummy/grid-reach"
    assert {t.name for t in spec.tools} == {"move", "hold"}
    assert spec.cameras[0].name == "top" and spec.cameras[0].width == 80


def test_determinism_per_seed(tmp_path: Path) -> None:
    a = DummyWorld(seed=7, artifacts_dir=tmp_path / "a")
    b = DummyWorld(seed=7, artifacts_dir=tmp_path / "b")
    assert a.goal == b.goal
    assert a.observe().images_png_b64 == b.observe().images_png_b64
    for w in (a, b):
        w.act(Action(tool="move", args={"direction": "down"}))
    assert a.observe() == b.observe()
    goals = {DummyWorld.goal_for_seed(s) for s in range(30)}
    assert len(goals) > 1 and (0, 0) not in goals


def test_observe_does_not_advance_time(world: DummyWorld) -> None:
    world.act(Action(tool="move", args={"direction": "right"}))
    first = world.observe()
    for _ in range(5):
        obs = world.observe(ObserveRequest(cameras=["top"]))
        assert (obs.step, obs.sim_time_s) == (first.step, first.sim_time_s)
    assert world.observe(ObserveRequest(cameras=[])).images_png_b64 == {}


def test_act_and_hold_advance_time(world: DummyWorld) -> None:
    obs = world.act(Action(tool="move", args={"direction": "right"}))
    assert obs.step == 1 and obs.sim_time_s == pytest.approx(0.1)
    assert obs.proprio["position"] == [1, 0]
    obs = world.act(Action(tool="hold", hold_seconds=2.5))
    assert obs.step == 2 and obs.sim_time_s == pytest.approx(2.6)
    assert obs.proprio["position"] == [1, 0]
    obs = world.act(Action(tool="hold", args={"seconds": 1}))
    assert obs.sim_time_s == pytest.approx(3.6)


def test_moves_clamp_at_walls(world: DummyWorld) -> None:
    obs = world.act(Action(tool="move", args={"direction": "up"}))
    assert obs.proprio["position"] == [0, 0]
    obs = world.act(Action(tool="move", args={"dx": -1, "dy": -1}))
    assert obs.proprio["position"] == [0, 0]


@pytest.mark.parametrize(
    "action",
    [
        Action(tool="teleport"),
        Action(tool="move", args={"direction": "sideways"}),
        Action(tool="move", args={"dx": 2}),
        Action(tool="move", args={"direction": "up", "dx": 1}),
        Action(tool="move", args={"speed": 1}),
        Action(tool="hold", args={"seconds": "soon"}),
    ],
)
def test_invalid_actions_rejected_without_advancing(world: DummyWorld, action: Action) -> None:
    with pytest.raises(InvalidActionError):
        world.act(action)
    assert world.observe().step == 0


def test_action_model_is_strict() -> None:
    with pytest.raises(ValidationError):
        Action.model_validate({"tool": "move", "unknown": 1})
    with pytest.raises(ValidationError):
        Action(tool="hold", hold_seconds=-1)


def test_png_frames_are_valid(world: DummyWorld) -> None:
    png = base64.b64decode(world.observe().images_png_b64["top"])
    assert png.startswith(PNG_MAGIC)
    assert decode_png_header(png) == (80, 80, 3)
    before = png
    world.act(Action(tool="move", args={"direction": "right"}))
    assert base64.b64decode(world.observe().images_png_b64["top"]) != before


def test_png_encoder_roundtrip_and_errors() -> None:
    png = encode_png(2, 1, bytes([255, 0, 0, 0, 255, 0]))
    assert decode_png_header(png) == (2, 1, 3)
    with pytest.raises(ValueError):
        encode_png(2, 2, b"\x00")
    with pytest.raises(ValueError):
        decode_png_header(b"not a png")
    corrupted = bytearray(png)
    corrupted[20] ^= 0xFF
    with pytest.raises(ValueError):
        decode_png_header(bytes(corrupted))


def test_blind_mode_does_not_leak_success(world: DummyWorld) -> None:
    for action in oracle_moves(world):
        obs = world.act(action)
    for o in (obs, world.observe()):
        assert o.info.keys() == {"message"}
        assert "reached_goal" not in json.dumps(o.model_dump())
        assert not o.done


def test_non_blind_mode_exposes_info(tmp_path: Path) -> None:
    w = DummyWorld(seed=3, blind=False, artifacts_dir=tmp_path)
    assert w.spec().blind is False
    obs = w.observe()
    assert obs.info["reached_goal"] is False
    assert obs.info["goal"] == list(w.goal)


def test_finish_writes_record_and_keyframes(world: DummyWorld, tmp_path: Path) -> None:
    for action in oracle_moves(world):
        world.act(action)
    record = world.finish()
    out = tmp_path / "artifacts"
    on_disk = json.loads((out / "episode_record.json").read_text())
    assert on_disk == record.model_dump(mode="json")
    assert record.metrics["reached_goal"] is True
    assert record.metrics["final_distance"] == 0
    assert record.metrics["steps"] == record.total_steps == len(record.steps)
    assert record.metrics["success"] == 1.0 and record.metrics["progress"] == 1.0
    assert 1 <= len(record.frames_saved) <= 4
    for rel in record.frames_saved:
        assert decode_png_header((out / rel).read_bytes()) == (80, 80, 3)
    assert record.frames_saved[-1] == f"keyframes/step_{record.total_steps:04d}.png"
    # Idempotent; and the episode is closed for actions.
    assert world.finish() is record
    with pytest.raises(WorldFinishedError):
        world.act(Action(tool="hold"))
    assert world.observe().done


def test_nop_finish_is_failure(world: DummyWorld) -> None:
    record = world.finish()
    assert record.metrics["reached_goal"] is False
    assert record.metrics["success"] == 0.0
    assert record.total_steps == 0
    assert record.frames_saved == ["keyframes/step_0000.png"]


def test_step_budget(tmp_path: Path) -> None:
    w = DummyWorld(seed=0, max_steps=2, artifacts_dir=tmp_path)
    w.act(Action(tool="hold"))
    obs = w.act(Action(tool="hold"))
    assert obs.done
    with pytest.raises(StepBudgetExceededError):
        w.act(Action(tool="hold"))


def test_server_dispatch_blind_finish_and_reset_gate(tmp_path: Path) -> None:
    w = DummyWorld(seed=3, artifacts_dir=tmp_path)
    server = WorldHTTPServer(w, port=0)
    try:
        assert server.dispatch("POST", "/reset", {})[0] == 404
        assert server.dispatch("GET", "/act", None)[0] == 405
        assert server.dispatch("POST", "/act", {"tool": "move", "bogus": 1})[0] == 400
        assert server.dispatch("POST", "/observe", {"cameras": ["side"]})[0] == 400
        status, ack = server.dispatch("POST", "/finish", {})
        assert status == 200 and "metrics" not in ack and "steps" not in ack
        assert server.dispatch("POST", "/act", {"tool": "hold"})[0] == 409
    finally:
        server.server_close()


def test_server_reset_budget(tmp_path: Path) -> None:
    w = DummyWorld(seed=3, artifacts_dir=tmp_path)
    server = WorldHTTPServer(w, port=0, reset_budget=1)
    try:
        assert server.dispatch("POST", "/act", {"tool": "hold"})[1]["step"] == 1
        status, obs = server.dispatch("POST", "/reset", {"seed": 5})
        assert status == 200 and obs["step"] == 0 and w.seed == 5
        assert server.dispatch("POST", "/reset", {})[0] == 404
    finally:
        server.server_close()


def test_server_refuses_non_loopback(world: DummyWorld) -> None:
    with pytest.raises(ValueError):
        WorldHTTPServer(world, host="0.0.0.0", port=0)
