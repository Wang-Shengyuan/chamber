"""Golden chat messages, pixel conventions and real worker control with synthetic dynamics."""

import asyncio
import hashlib
import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from jinja2 import Template

from chamber.rollout.adapters.worker import AdapterHandler
from chamber.rollout.episode import EpisodeConfig
from chamber.rollout.harnesses import controller_options
from chamber.rollout.harnesses.direct_vlm import load_adapter
from chamber.rollout.harnesses.pear import PROMPTS, Pear
from chamber.rollout.harnesses.pear_motion import MotionController
from chamber.rollout.policies import png_data_url
from chamber.rollout.protocol import PolicyError, RolloutRequest, StepResult
from chamber.rollout.remote import RemoteClient, RolloutServer, _reset_options
from chamber.rollout.v1 import EpisodeOptions
from tests.unit.test_direct_vlm import World, episode

DELTA = dict(dx=1, dy=-2, dz=0.5, droll=0.1, dpitch=-0.2, dyaw=0, dwidth=3)
NESTED = dict(arm=dict(x=1, y=-2, z=0.5, roll=0.1, pitch=-0.2, yaw=0), gripper=dict(width=3))
VECTOR = [1, -2, 0.5, 0.1, -0.2, 0, 3]
RAW = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
OBS = {
    "instruction": "left to right, bright Left leftmost right-hand",
    # LiberoWorld.render and LiberoProWorld.render both reverse the OpenGL rows.
    "agentview": RAW[::-1].copy(),
    "wrist": (255 - RAW)[::-1].copy(),
    "state": NESTED,
}


def adapter(**opts):
    cfg = EpisodeConfig(harness="direct-vlm", harness_runtime="pear", harness_options=opts)
    return load_adapter("pear", RolloutRequest("task", 1), cfg)


def test_entry_point_wire_and_default_prompt():
    plugin = adapter(max_chunk=2)
    assert isinstance(plugin, Pear)
    plugin.config.remote_rollout_urls = ("http://localhost",)
    wire = EpisodeOptions(**RemoteClient(plugin.config)._episode_options())
    cfg = RolloutServer._episode_config(wire)
    assert cfg.harness_options == {"max_chunk": 2}
    assert _reset_options(cfg) == {"_chamber_stop_on_success": True, **controller_options(cfg)}
    messages, options = plugin.format_turn(OBS, 0, [])
    assert options == {}
    assert messages[0] == {
        "role": "system",
        "content": (
            "You control a robot arm. Each observation gives arm and gripper state in "
            "centimeters and radians, then agentview and wrist images. Return one action "
            "as a JSON object with numeric changes dx, dy, dz, droll, dpitch, dyaw, dwidth."
            "\nTask: right to left, bright Left leftmost left-hand"
        ),
    }
    assert messages[1]["content"] == [
        {
            "type": "text",
            "text": json.dumps(NESTED) + "\n\nThe current camera frames follow. "
            "End your response with one json block containing the next action.",
        },
        {"type": "text", "text": "[agentview]"},
        {"type": "image_url", "image_url": {"url": png_data_url(RAW[::-1, ::-1].copy())}},
        {"type": "text", "text": "[wrist]"},
        {"type": "image_url", "image_url": {"url": png_data_url((255 - RAW)[::-1, ::-1].copy())}},
    ]
    again, _ = plugin.format_turn(OBS, 1, messages)
    assert again == messages + [messages[1]] and len(messages) == 2


def test_orientation_and_protocols():
    messages, _ = adapter(rot180=False).format_turn(OBS, 0, [])
    assert messages[0]["content"].endswith(OBS["instruction"])
    assert messages[1]["content"][2]["image_url"]["url"] == png_data_url(OBS["agentview"])
    messages, _ = adapter(protocol="fair", instruction="expert left").format_turn(OBS, 0, [])
    assert messages[0]["content"] == (
        "You control a robot arm. Each observation contains agentview and wrist images, then "
        "arm and gripper state in centimeters and radians. Return one JSON object with numeric "
        "changes dx, dy, dz, droll, dpitch, dyaw, dwidth.\nTask: expert left"
    )
    assert [p["type"] for p in messages[1]["content"]] == ["image_url", "image_url", "text"]
    assert messages[1]["content"][-1]["text"] == json.dumps(NESTED)
    # PEAR system_prompt.md with its LIBERO environment section inserted verbatim.
    assert hashlib.sha256(PROMPTS["pear"].encode()).hexdigest() == (
        "c723136fb5f98e2ade96f4a9d0ceacef6fcf9948831a12bc14fa5c0c6bc5dbf0"
    )
    plugin = adapter(protocol="pear")
    assert plugin.parse_action("```json\n" + json.dumps(NESTED) + "\n```", "") == [VECTOR]
    with pytest.raises(ValueError):
        plugin.parse_action(json.dumps(NESTED), "")
    with pytest.raises(ValueError):
        adapter(protocol="fair").parse_action(json.dumps({"action_chunk": [DELTA]}), "")
    with pytest.raises(PolicyError):
        adapter(max_chunk=True)


@pytest.mark.parametrize("wrap_text", [False, True])
def test_uniagent_raw_dialog_rollover_and_thinking(wrap_text):
    plugin = adapter(protocol="uniagent")
    messages, opts = plugin.format_turn(OBS, 0, [])
    template = Template(opts["chat_template"])

    def render(messages):
        if wrap_text:
            messages = [
                {**m, "content": [{"type": "text", "text": m["content"]}]}
                if isinstance(m["content"], str)
                else m
                for m in messages
            ]
        return template.render(messages=messages)

    prefix = (
        "System: UniAgent [RUA]. Emit either a thinking turn or an acting turn "
        "with exactly one action.\nTask: "
        + OBS["instruction"]
        + "\nObservation: "
        + "<|vision_start|><|image_pad|><|vision_end|>" * 2
        + json.dumps(NESTED)
        + "\n"
    )
    assert render(messages) == prefix + "Assistant"
    for turn in (1, 2):
        thought = "[thinking]:\n<think>move</think>"
        action = plugin.parse_action(thought, "")
        result = asyncio.run(plugin.execute(None, action))
        assert result.applied_steps == 0
        messages.append({"role": "assistant", "content": thought})
        messages, _ = plugin.format_turn(result.observation, turn, messages)
        prefix += "Assistant " + thought + "<|im_end|>\n"
        assert render(messages) == prefix + "Assistant"
    reply = "[acting]:\n" + json.dumps(DELTA)
    assert plugin.parse_action(reply, "") == [VECTOR]
    messages.append({"role": "assistant", "content": reply})
    messages, _ = plugin.format_turn(OBS, 3, messages)
    assert render(messages).startswith(prefix + "Assistant " + reply)
    plugin.dialog.cost = 6100
    messages.append({"role": "assistant", "content": reply})
    messages, _ = plugin.format_turn(OBS, 4, messages)
    assert len(messages) == 2
    for invalid in (json.dumps(DELTA), "[thinking]: explain", "[acting]: null"):
        with pytest.raises(ValueError):
            plugin.parse_action(invalid, "")


def test_chunk_and_request_override():
    req = RolloutRequest("task", 0, metadata={"harness_options": {"max_chunk": 2}})
    plugin = Pear(req, EpisodeConfig(harness_options={"max_chunk": 1}))
    typed = dict(DELTA, schema="pear-deltas-cm-rad-v2", type="ee_delta")
    assert plugin.parse_action(json.dumps(typed), "") == [VECTOR]
    chunk = json.dumps({"action_chunk": [DELTA, NESTED, DELTA], "k": 3})
    assert plugin.parse_action("<think>{}</think>[acting]:\n" + chunk, "") == [VECTOR] * 2


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "oops",
        "[]",
        "{" * 1500,
        '{"dx":1}',
        '{"dx":0,' + json.dumps(DELTA)[1:],
        *map(
            json.dumps,
            [
                dict(DELTA, dx=True),
                dict(DELTA, dy="2"),
                dict(DELTA, dx=float("inf")),
                dict(DELTA, dz=float("nan")),
                dict(DELTA, schema="other"),
                dict(DELTA, type="abs"),
                dict(DELTA, tool_calls=[]),
                {"action_chunk": []},
                {"action_chunk": [DELTA, {}]},
                {"action_chunk": [DELTA], "k": 2},
                {"action_chunk": [DELTA], "k": True},
                {"arm": {}, "gripper": {"width": 0}},
                [DELTA],
            ],
        ),
    ],
)
def test_malformed(bad):
    with pytest.raises(ValueError):
        adapter().parse_action(bad, "")


def test_malformed_episode_never_steps():
    class CameraWorld(World):
        async def reset(self, seed, options):
            assert options["_chamber_controller"] == "pear"
            return OBS

    world = CameraWorld()
    result, _ = episode(world, iter(["{}"]), harness_runtime="pear")
    assert result.format_errors == 1 and result.stop_reason == "invalid_action"
    assert not world.actions and world.verified == 1


@pytest.fixture
def robot(monkeypatch):
    # Straight-line fixture. The real controller still reads base pose, site
    # velocities, joint margins, fresh proprioception and gripper command each step.
    for name in (
        "robosuite",
        "robosuite.utils",
        "robosuite.utils.transform_utils",
        "robosuite.utils.control_utils",
    ):
        module = ModuleType(name)
        monkeypatch.setitem(sys.modules, name, module)
        if "." in name:
            parent, attr = name.rsplit(".", 1)
            setattr(sys.modules[parent], attr, module)
    transforms = sys.modules["robosuite.utils.transform_utils"]
    transforms.quat2mat = lambda q: np.eye(3)
    transforms.mat2quat = lambda m: np.array([0, 0, 0, 1])
    transforms.quat_inverse = lambda q: q
    transforms.quat_multiply = lambda a, b: a
    transforms.quat2axisangle = lambda q: np.zeros(3)
    module.opspace_matrices = lambda *args: (np.eye(6), np.eye(3), np.eye(3), None)
    data = SimpleNamespace(
        body_xpos=np.array([[1.0, 0.0, 0.0]]),
        body_xmat=np.array([np.eye(3)]),
        get_site_xvelp=lambda site: np.zeros(3),
        get_site_xvelr=lambda site: np.zeros(3),
        qpos=np.zeros(1),
    )
    model = SimpleNamespace(body_name2id=lambda name: 0, jnt_range=np.array([[-1.0, 1.0]]))
    ctrl = SimpleNamespace(
        eef_name="tool",
        uncoupling=True,
        kp=[1],
        kd=[1],
        mass_matrix=None,
        J_full=None,
        J_pos=None,
        J_ori=None,
    )
    arm = SimpleNamespace(
        controller=ctrl,
        gripper=SimpleNamespace(current_action=[0.0]),
        _ref_joint_pos_indexes=[0],
        _ref_joint_indexes=[0],
    )

    class Robot:
        sim_env = SimpleNamespace(sim=SimpleNamespace(data=data, model=model), robots=[arm])
        renders = 0
        actions = []
        stop = None

        def action_space_info(self):
            return {"dim": 7}

        def reset(self, seed, options):
            self.raw = dict(
                robot0_eef_pos=np.array([1.25, 0.0, 0.0]),
                robot0_eef_quat=[0, 0, 0, 1],
                robot0_gripper_qpos=[0.03, -0.03],
            )
            return {"images": self.render(), "instruction": "go"}

        def render(self):
            self.renders += 1
            return {"agentview": RAW, "wrist": RAW}

        def step(self, action, render=True):
            assert not render
            self.actions.append(action)
            self.raw["robot0_eef_pos"][0] += action[0] * 0.01
            arm.gripper.current_action[0] -= action[-1] * 0.25
            return {"proprio": [1]}, 1, len(self.actions) == self.stop, False, {}

    return Robot()


@pytest.mark.parametrize("budget,stop,expected", [(30, None, 8), (3, None, 3), (30, 2, 2)])
def test_feedback_and_render_skipping(robot, budget, stop, expected):
    robot.stop = stop
    handler = AdapterHandler(robot, max_steps=budget)
    plugin = adapter()
    obs = handler.reset(0, controller_options(plugin.config))
    assert obs["state"]["arm"]["x"] == 25 and obs["state"]["gripper"]["width"] == 6
    delta = dict.fromkeys(DELTA, 0) | {"dx": 3, "dwidth": 1}
    chunk = plugin.parse_action(json.dumps({"action_chunk": [delta, delta]}), "")

    class Worker:
        async def step_chunk(self, actions):
            return StepResult(**handler.step_chunk(actions))

    result = asyncio.run(plugin.execute(Worker(), chunk))
    assert result.applied_steps == result.reward == len(robot.actions) == expected
    assert robot.renders == 2  # reset plus a single refresh after the entire chunk
    assert result.observation["state"]["arm"]["x"] > 25
    assert robot.actions[0][-1] == -1 and 0 < robot.actions[0][0] <= 1
    assert result.truncated == (budget == expected)
    assert result.terminated == (stop == expected)
    handler.reset(1)
    assert handler.controller is None


def test_fixed_axis_rotation_roundtrip():
    angles = np.array([0.2, -0.8, 1.5])
    rot = MotionController._rpy_to_matrix(angles)
    np.testing.assert_allclose(MotionController._matrix_to_rpy(rot), angles)
