"""Post-step OSC feedback and the public motion contract."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from chamber.rollout.episode import EpisodeResult
from chamber.rollout.harnesses import vlm_tools
from chamber.rollout.harnesses.tool_motion import dual_poses, osc_steps
from chamber.rollout.protocol import StepResult
from chamber.rollout.session_bridge import _snapshot_metadata

Q = [1, 0, 0, 0]
TARGET = {"position": [0, 0, 0], "quaternion": Q}


def yaw(angle):
    return [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]


class World:
    """Script sensor changes independently of commands, including drift and contact."""

    def __init__(self, frame="world", feedback=()):
        self.frame = frame
        self.steps = 0
        self.feedback = iter(feedback)
        self.actions = []
        self.pose = [0, 0, 0, *Q]
        self.base = [0, 0, 0, *Q]
        self.fingers = [0.04, -0.04]
        self.sim_env = SimpleNamespace(robots=[SimpleNamespace(composite_controller=self)])

    def action_space_info(self):
        return dict(dim=12, frame=self.frame, scale=[0.05] * 3 + [0.5] * 3, low=-1, high=1)

    def create_action_vector(self, command):
        return np.r_[np.zeros(7), command["base"], 0, command["base_mode"]]

    def _observe(self, render):
        arm = dict(ee_pose=self.pose, gripper_position=self.fingers)
        return {"robot_state": {"arms": {"arm": arm}, "base_pose": self.base}}

    def step(self, action, render):
        assert not render
        self.actions.append(action)
        self.steps += 1
        vars(self).update(next(self.feedback, {}))
        return self._observe(False), 0, False, False, {"receipt": {"other": 42}, "success": False}

    def move(self, **goal):
        pytest.importorskip("scipy")
        return list(osc_steps(self, "move_eef", {"arms": {"arm": TARGET | goal}}, 80))


@pytest.mark.parametrize("frame", ["world", "base"])
def test_post_step_drift_and_hold(frame):
    world = World(frame, [dict(pose=[0.004, 0, 0, *Q]), dict(pose=[0.002, 0, 0, *Q])])
    world.base = [0, 0, 0, *yaw(np.pi / 2)]
    first, last = world.move()
    assert vlm_tools._reached(first[0], {"arm": TARGET}) is False
    assert vlm_tools._reached(last[0], {"arm": TARGET}) is True
    correction = [-0.08, 0] if frame == "world" else [0, 0.08]
    np.testing.assert_allclose(world.actions[1][:2], correction, atol=1e-10)
    assert len(list(osc_steps(world, "wait_steps", {"steps": 3}, 80))) == 3
    for action in world.actions[-3:]:
        np.testing.assert_allclose(action[:2], np.array(correction) / 2, atol=1e-10)


def test_orientation_and_gripper_use_post_step_measurement():
    world = World(
        feedback=[
            dict(pose=[0, 0, 0, *yaw(0.03)]),
            dict(pose=[0, 0, 0, -1, 0, 0, 0]),
            dict(fingers=[0.001, -0.001]),
        ]
    )
    assert len(world.move(gripper=1)) == 3
    assert world.actions[1][5] == pytest.approx(-0.06)
    assert world.actions[2][6] == 1
    world.fingers = [0.02, -0.02]
    assert 1 < len(world.move()) < 80  # Contact cannot block forever.


def test_contact_reanchors_hold_and_wait_respects_duration_and_budget():
    world = World()
    assert 1 < len(world.move(position=[0.2, 0, 0])) < 80
    assert len(list(osc_steps(world, "wait_steps", {"steps": 8}, 3))) == 3
    np.testing.assert_array_equal(world.actions[-1][:6], 0)
    world.pose = [0.05, 0, 0, *Q]
    assert len(list(osc_steps(world, "wait_steps", {"steps": 30}, 80))) == 30
    assert world.actions[-30][0] < 0
    np.testing.assert_array_equal(world.actions[-1][:6], 0)


@pytest.mark.parametrize("counter", ["steps", "_steps"])
def test_warm_reset_drops_world_target(counter):
    world = World()
    world.move()
    world.pose = [1, 0, 0, *Q]
    setattr(world, counter, 0)
    list(osc_steps(world, "wait_steps", {"steps": 1}, 80))
    np.testing.assert_array_equal(world.actions[-1][:6], 0)


def test_base_feedback_tracks_turn_then_translation_in_local_axes():
    turn = yaw(np.pi / 2)
    world = World("base", [dict(base=[0, 0, 0, *turn]), dict(base=[0, 0.049, 0, *turn])])
    world.tool_target = TARGET
    args = dict(dx=0, dy=0, dyaw=np.pi / 2)
    (result,) = osc_steps(world, "move_base", args, 80)
    assert result[-1]["receipt"]["base"]["reached"] is True
    assert world.tool_target is None
    (result,) = osc_steps(world, "move_base", dict(dx=0.05, dy=0, dyaw=0), 80)
    assert world.actions[-1][7] > 0.25  # Above the PandaOmron slide friction threshold.
    assert world.actions[-1][8] == pytest.approx(0)
    assert result[-1] == {
        "success": False,
        "receipt": {
            "other": 42,
            "base": dict(pos_err=pytest.approx(0.001), yaw_err=0, reached=True, stalled=False),
        },
    }


def test_base_stall_and_budget_cutoff_are_distinct():
    world = World("base", [dict(base=[0.01, 0, 0, *yaw(-0.1)])])
    results = list(osc_steps(world, "move_base", dict(dx=1, dy=0, dyaw=-0.2), 80))
    assert 1 < len(results) < 80
    assert results[0][-1]["receipt"]["base"]["stalled"] is False
    assert results[-1][-1]["receipt"]["base"] == dict(
        pos_err=pytest.approx(0.99), yaw_err=pytest.approx(0.1), reached=False, stalled=True
    )
    (result,) = osc_steps(world, "move_base", dict(dx=1, dy=0, dyaw=0), 1)
    assert result[-1]["receipt"]["base"]["stalled"] is False


def test_saturated_base_stops_despite_slow_contact_creep():
    feedback = (dict(base=[i * 0.0002, 0, 0, *Q]) for i in range(1, 81))
    world = World("base", feedback)
    results = list(osc_steps(world, "move_base", dict(dx=0.8, dy=0, dyaw=0), 80))
    assert len(results) < 20
    assert results[-1][-1]["receipt"]["base"]["stalled"] is True


def test_public_fingers_and_command_are_distinct():
    arm = dict(gripper_command=0.7, gripper_position=[0.01, -0.01], ee_pose=[0, 0, 0, *Q])
    obs = {"robot_state": {"arms": {"left": dict(arm, score=42)}, "hidden": True}}
    assert _snapshot_metadata(obs) == {"robot_state": {"arms": {"left": arm}}}
    poses = dual_poses({"left": arm, "right": {}}, {"right": dict(TARGET, gripper=1)})
    assert [gap for _, _, gap in poses] == [0.7, 0]


def test_instructions_qualify_each_arm():
    left = dict(tcp_description="  Wrist origin. ", tcp_offset=[0, 0, 0.12])
    right = dict(gripper={"description": "Measured finger pair and commanded opening."})
    text = vlm_tools._instructions(dict(left=left, right=right))
    assert "left TCP: Wrist origin." in text and "0.12" in text
    assert "right gripper: Measured finger pair and commanded opening." in text
    assert "raw sensor reading" not in text
    fallback = vlm_tools._instructions({"arm": dict(gripper={"description": "  "})})
    assert "gripper_position is a raw sensor reading." in fallback


def execute(receipt, name="move_eef"):
    arms = {"left": {}, "right": {}}
    obs = dict(
        robot_spec={"arms": arms},
        robot_state={"arms": {"left": {"ee_pose": [0, 0, 0, *Q]}}},
        tool_capabilities=["move_eef", "move_base", "wait_steps"],
    )
    args = {"arms": {"left": TARGET}} if name == "move_eef" else dict(dx=0.05, dy=0, dyaw=0)
    call = vlm_tools.ToolCall("1", name, args)
    result = StepResult(obs, info={"receipt": receipt}, applied_steps=3)
    worker = SimpleNamespace(step=AsyncMock(return_value=result))
    reply, _, _ = asyncio.run(
        vlm_tools._execute(call, vlm_tools.tool_set(obs), arms, obs, worker, EpisodeResult(), None)
    )
    json.dumps(reply, allow_nan=False)
    return reply


@pytest.mark.parametrize("status", ["ik_failed", "rrt_failed", "toppra_failed", "planning_failed"])
def test_requested_planning_failure_overrides_matching_pose(status):
    left = dict(requested=True, status=status)
    right = dict(requested=False, status="held")
    plans = dict(left=dict(left, hidden=True), right=right, unknown=right)
    assert execute(dict(planning=plans, secret=42)) == dict(
        applied_steps=3, reached=False, planning=dict(left=left, right=right)
    )


def test_public_motion_fields_only():
    plans = dict(
        left=dict(requested=True, status="success"), right=dict(requested=False, status="ik_failed")
    )
    receipt = dict(
        planning=plans,
        arm={"left": {"reached": True, "raw": object()}, "unknown": True},
        hand=dict(applied=False, status="pending", hidden=42, pos_err=float("nan")),
        base={"stalled": True},
    )
    assert execute(receipt) == dict(
        applied_steps=3,
        reached=True,
        planning=plans,
        arm={"left": {"reached": True}},
        hand=dict(applied=False, status="pending"),
    )
    base = dict(pos_err=0.05, yaw_err=0, reached=False, stalled=True)
    assert execute(dict(base=dict(base, score=42, applied=True)), "move_base") == dict(
        applied_steps=3, base=base
    )
    assert execute(dict(hand="held", arm=True)) == dict(
        applied_steps=3, reached=True, hand="held", arm=True
    )


def test_malformed_receipts_are_ignored():
    plans = dict(left=dict(requested=1, status="ik_failed"), right=dict(requested=True, status=[]))
    for receipt in (None, [], dict(planning=plans, arm=object(), hand="private", hidden=3)):
        assert execute(receipt) == dict(applied_steps=3, reached=True)
    base = dict(pos_err=float("inf"), yaw_err=-1, stalled=1, reached="false")
    assert execute(dict(base=base), "move_base") == dict(applied_steps=3)
