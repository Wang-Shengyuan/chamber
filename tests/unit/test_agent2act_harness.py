import asyncio
import base64
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

from chamber.rollout.action_spec import ActionSpec
from chamber.rollout.harness import HarnessError
from chamber.rollout.harnesses import agent2act
from chamber.rollout.protocol import RolloutRequest
from chamber.rollout.skyrl_adapter import ChamberSkycapConfig


@pytest.fixture
def state():
    fields = {"left_arm": 2, "left_gripper": 1, "right_arm": 2, "right_gripper": 1, "head": 1}
    arms = {s: {"dof": 2, "gripper": {"dof": 1}} for s in ("left", "right")}
    spec = ActionSpec(
        dim=7,
        low=-4,
        high=4,
        control_mode="joint_abs",
        fields=[{"name": k, "size": n} for k, n in fields.items()],
    )
    return dict(
        **spec.metadata(),
        instruction="Move",
        snapshot_id=1,
        proprio=[1.0, 2.0, 0.0, 3.0, 4.0, 0.0, 1.0],
        robot_spec={"arms": arms, "model": "G2_omnipicker"},
        robot_state={
            "base_pose": [1, 0, 0, 1, 0, 0, 0],
            "frame": "world",
            "arms": {s: {"ee_pose": [2, 0, 0, 1, 0, 0, 0]} for s in arms},
        },
        depths={"head": np.array([[0.25]], dtype=np.float32)},
    )


def test_requires_two_real_arms(state, monkeypatch):
    monkeypatch.delenv("CHAMBER_AGENT2ACT_RECIPE", raising=False)
    agent2act._check(state)
    state["robot_spec"]["model"] = "other"
    with pytest.raises(HarnessError, match="RECIPE"):
        agent2act._check(state)
    del state["robot_spec"]["arms"]["right"]
    with pytest.raises(HarnessError, match="dual-arm"):
        agent2act._check(state)


def test_corobot_camera_and_pose(state):
    Image = pytest.importorskip("PIL.Image")
    data = io.BytesIO()
    Image.new("RGB", (1, 1)).save(data, "PNG")
    frame = {
        "snapshot_id": 1,
        "camera": "head",
        "data_url": "data:image/png;base64," + base64.b64encode(data.getvalue()).decode(),
    }
    session = SimpleNamespace(snapshot=lambda: state, render=lambda inline: [frame])
    call = agent2act._request(session, "test")["params"]
    assert call["states"]["end_pose"]["base_link"]["left_arm"] == {
        "position": [1.0, 0.0, 0.0],
        "orientation": [0.0, 0.0, 0.0, 1.0],
    }
    assert call["images"]["head"]["image_data"].startswith(b"\xff\xd8")
    assert call["images"]["head_depth"]["image_data"] == b"\xfa\x00"
    assert call["states"]["arm_joint_states"] == [1.0, 2.0, 3.0, 4.0]
    frame["snapshot_id"] = 2
    with pytest.raises(ValueError, match="snapshots"):
        agent2act._request(session, "test")


def test_corobot_actions(state):
    result = {
        "left_arm": {"kind": "JOINT_ABS", "values": [[2, 1]]},
        "left_effector": [[0.1]],
        "right_arm": {"kind": "JOINT_ABS", "values": [[4, 3]]},
        "right_effector": [[0.2]],
    }
    assert agent2act._actions(result, state) == [[2, 1, 0.1, 4, 3, 0.2, 1.0]]
    result["right_arm"]["kind"] = "DELTA"
    with pytest.raises(ValueError, match="JOINT_ABS"):
        agent2act._actions(result, state)


def test_agent_turn_uses_episode_route_and_trusted_verdict(state, monkeypatch, tmp_path):
    from chamber.rollout import transport

    class Worker:
        async def reset(self, seed, options):
            return state

        async def step(self, action):
            return SimpleNamespace(steps=1, done=True, observation=state)

        async def verify(self):
            return SimpleNamespace(success=False, reward=0.25, breakdown={"partial": 0.25})

    class Input:
        def write(self, data):
            assert b"test-secret" not in data

        async def drain(self):
            pass

    async def child(*args, **kwargs):
        assert "OPENAI_API_KEY" not in kwargs["env"]
        stream = asyncio.StreamReader()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AQ=="}}
                ],
            }
        ]
        stream.feed_data(json.dumps({"request": {"messages": messages}}).encode() + b"\n")
        stream.feed_eof()
        from chamber.rollout.chamber_session import connect

        env = kwargs["env"]

        def act():
            session = connect(env["CHAMBER_SESSION_URL"], env["CHAMBER_SESSION_TOKEN"])
            session.step([0.0] * 7)
            session.save_trajectory()

        await asyncio.to_thread(act)
        return SimpleNamespace(
            stdin=Input(), stdout=stream, returncode=0, wait=lambda: asyncio.sleep(0, result=0)
        )

    async def post(url, body, headers, timeout):
        assert url == "http://episode/v1/chat/completions"
        assert headers == {"Authorization": "Bearer test-secret"}
        assert body["cache_salt"] == "group" and body["model"] == "policy"
        assert body["messages"][0]["content"][0]["type"] == "image_url"
        return 200, {"choices": [{"message": {"role": "assistant", "content": "success"}}]}

    monkeypatch.setattr(agent2act, "_provision", lambda workspace: (tmp_path, "python"))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", child)
    monkeypatch.setattr(transport, "post_json", post)
    episode = asyncio.run(
        agent2act.run_agent2act_episode(
            Worker(),
            RolloutRequest("demo", 0),
            cfg=ChamberSkycapConfig(),
            base_url="http://episode/v1/",
            api_key="test-secret",
            model="policy",
            cache_salt="group",
        )
    )
    assert episode.turns == episode.sim_steps == 1
    assert episode.submitted and not episode.success and episode.reward == 0.25
