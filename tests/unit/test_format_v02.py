"""Chamber Format v0.2: convention IDs, per-track limits, lowering, lock and lint."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from chamber.format.build import build_task_dir, verify_env, world_env
from chamber.format.lint import ACTION_SPACE_VALID, lint_chamber_task
from chamber.format.runtime_spec import (
    RUNTIME_SPEC_V02,
    compute_engine_lock,
    lower_task_dir,
)
from chamber.format.schema import (
    FORMAT_V01,
    FORMAT_V02,
    FORMAT_V03,
    SUPPORTED_FORMATS,
    ChamberMeta,
)
from chamber.spec.conventions import ACTION_SPACES, PROPRIO_LAYOUTS, is_convention_id

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "examples"


def _meta(world_data) -> dict:
    return world_data["metadata"]["chamber"]


def _v02(world_data, **world) -> dict:
    meta = _meta(world_data)
    meta["format"] = FORMAT_V02
    meta["world"].update(world)
    return world_data


def test_both_formats_are_accepted(world_data):
    assert SUPPORTED_FORMATS == ("chamber/0.1", "chamber/0.2", "chamber/0.3", "chamber/0.4")
    v01 = ChamberMeta.model_validate(_meta(world_data))
    assert v01.format == FORMAT_V01
    assert v01.world.action_space is None and v01.world.tracks == {}
    data = _v02(
        world_data,
        action_space="dummy.grid.delta/1",
        proprio_layout="dummy.grid.position/1",
        tracks={"policy": {"tools": ["move"], "max_steps": 10}, "vlm": {}},
    )
    meta = ChamberMeta.model_validate(_meta(data))
    assert meta.format == FORMAT_V02
    assert meta.world.tracks["policy"].tools == ["move"]
    assert meta.world.tracks["policy"].max_steps == 10
    assert meta.world.tracks["vlm"].tools is None


def test_missing_format_reads_as_v01(world_data):
    del _meta(world_data)["format"]
    assert ChamberMeta.model_validate(_meta(world_data)).format == FORMAT_V01


@pytest.mark.parametrize(
    "world",
    [
        {"action_space": "dummy.grid.delta/1"},
        {"proprio_layout": "dummy.grid.position/1"},
        {"tracks": {"policy": {"tools": ["move"]}}},
    ],
)
def test_v02_fields_need_v02_format(world_data, world):
    _meta(world_data)["world"].update(world)
    with pytest.raises(ValidationError, match="require format = 'chamber/0.2'"):
        ChamberMeta.model_validate(_meta(world_data))


@pytest.mark.parametrize(
    "world",
    [
        {"action_space": "robosuite osc"},  # Not a convention id.
        {"action_space": "robosuite.osc_pose.delta"},  # No revision.
        {"proprio_layout": "Robosuite.Eef/1"},  # Upper case.
        {"tracks": {"cheater": {}}},  # Unknown track.
        {"tracks": {"policy": {"tools": ["move", "move"]}}},
        {"tracks": {"policy": {"tools": [""]}}},
        {"tracks": {"policy": {"max_steps": 0}}},
        {"tracks": {"policy": {"budget": 3}}},  # extra = "forbid".
        {"action_dim": 7},  # Dimensions never live in task.toml.
    ],
)
def test_invalid_v02_world_fields(world_data, world):
    with pytest.raises(ValidationError):
        ChamberMeta.model_validate(_meta(_v02(world_data, **world)))


def test_registered_conventions_are_well_formed():
    for registry in (ACTION_SPACES, PROPRIO_LAYOUTS):
        for cid, conv in registry.items():
            assert is_convention_id(cid) and conv.id == cid
    assert {c.tool for c in ACTION_SPACES.values()} == {"step_chunk", "move"}


def test_lowering_carries_v02_fields_and_locks_them(make_task, world_data):
    data = _v02(
        world_data,
        action_space="robosuite.osc_pose.delta/1",
        proprio_layout="robosuite.eef_pose_quat_grip/1",
        tracks={"policy": {"tools": ["step_chunk"], "max_steps": 120}},
    )
    result = lower_task_dir(make_task(data))
    spec = result.runtime_spec
    # chamber/0.2 tasks keep lowering to the chamber.runtime/0.2 IR (their locks are stable).
    assert spec.spec_version == RUNTIME_SPEC_V02 == "chamber.runtime/0.2"
    assert spec.format == FORMAT_V02
    assert spec.world.action_space == "robosuite.osc_pose.delta/1"
    assert spec.world.proprio_layout == "robosuite.eef_pose_quat_grip/1"
    assert spec.world.tracks["policy"].tools == ["step_chunk"]
    expected = {"policy": {"max_steps": 120, "tools": ["step_chunk"]}}
    assert json.loads(world_env(spec)["CHAMBER_TRACKS"]) == expected
    assert json.loads(verify_env(spec)["CHAMBER_TRACKS"]) == expected
    # The host injects the active track; it is never baked into the locked spec.
    assert "CHAMBER_TRACK" not in world_env(spec)
    assert "CHAMBER_TRACK" not in spec.process("main").env

    # Any change to a track's limits changes the lock.
    data2 = json.loads(json.dumps(data))
    _meta(data2)["world"]["tracks"]["policy"]["tools"] = ["step_chunk", "step"]
    lock2 = compute_engine_lock(lower_task_dir(make_task(data2), write_lock=False).runtime_spec)
    assert lock2 != result.engine_lock


def test_v01_task_lowers_without_tracks_env(make_task, world_data):
    spec = lower_task_dir(make_task(world_data)).runtime_spec
    assert spec.world.tracks == {} and spec.world.action_space is None
    assert "CHAMBER_TRACKS" not in world_env(spec)
    assert "CHAMBER_TRACKS" not in verify_env(spec)


def _locked(make_task, data) -> Path:
    task = make_task(data)
    lower_task_dir(task)
    return task


def _action_findings(task: Path) -> list[str]:
    return [f.message for f in lint_chamber_task(task) if str(f.rule) == ACTION_SPACE_VALID]


def test_lint_action_space_valid_clean(make_task, world_data):
    data = _v02(
        world_data,
        action_space="dummy.grid.delta/1",
        proprio_layout="dummy.grid.position/1",
        tracks={"policy": {"tools": ["move"]}},
    )
    task = _locked(make_task, data)
    assert lint_chamber_task(task) == []


@pytest.mark.parametrize(
    ("world", "needle"),
    [
        ({"action_space": "acme.arm.delta/9"}, "not a registered convention"),
        ({"proprio_layout": "acme.state/1"}, "not a registered convention"),
        ({"tracks": {"policy": {}}}, "needs metadata.chamber.world.action_space"),
        (
            {
                "action_space": "chamber.joint_pos.delta/1",
                "tracks": {"policy": {"tools": ["step"]}},
            },
            "lacks 'step_chunk'",
        ),
    ],
)
def test_lint_action_space_findings(make_task, world_data, world, needle):
    task = _locked(make_task, _v02(world_data, **world))
    messages = _action_findings(task)
    assert len(messages) == 1 and needle in messages[0], messages


@pytest.mark.parametrize(
    "name", sorted(p.name for p in EXAMPLES.iterdir() if (p / "task.toml").is_file())
)
def test_examples_are_fresh(name):
    task = EXAMPLES / name
    result = build_task_dir(task, check=True)
    assert not result.stale, result.stale
    assert result.lower.lock_fresh
    meta = result.lower.meta
    assert meta.format == FORMAT_V03  # Every shipped example is chamber/0.3.
    if meta.kind == "world":
        action_space = meta.world.effective_action_space()
        assert action_space in ACTION_SPACES
        assert meta.world.proprio_layout in PROPRIO_LAYOUTS
        tool = ACTION_SPACES[action_space].tool
        policy_tools = meta.world.control_tools("policy")
        # The policy track sends the convention's chunk tool, plus at most raw low-level
        # control (never a high-level tool such as Mind2Act's `move_eef`).
        assert tool in policy_tools and set(policy_tools) <= {tool, "step", "hold"}
