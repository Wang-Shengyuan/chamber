"""Offline exercise of the tool protocol through the real scalar worker handler."""

import asyncio
import json
import time
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import numpy as np
import pytest

from chamber.cli import rollout
from chamber.cli.checkpoint import Checkpoint
from chamber.cli.rollout import _harness_cfg
from chamber.cli.run_config import RolloutJobConfig
from chamber.rollout.adapters.worker import AdapterHandler
from chamber.rollout.episode import EpisodeConfig, count_images, world_broken
from chamber.rollout.geometry import calibrated_cameras, inspect_depth
from chamber.rollout.harnesses import run_agent_episode, vlm_tools
from chamber.rollout.harnesses.responses_client import ResponsesTools
from chamber.rollout.harnesses.vlm_tools import ToolCall, ToolTurnResponse, tool_set
from chamber.rollout.protocol import (
    PolicyError,
    RolloutRequest,
    StepResult,
    VerifyResult,
    WorkerCapabilities,
)
from chamber.rollout.scheduler import breaks_world
from chamber.rollout.session_bridge import agent_options
from chamber.rollout.wire import (
    InvalidActionError,
    SubprocessWorldWorker,
    WorkerCallError,
    WorkerCrashedError,
)
from chamber.scoring import read_records, score_runs
from tests.unit.test_native_adapter import make_slider_suite
from tests.unit.test_rollout_pool import make_pool
from tests.unit.test_scoring import dataset, invoke


def snapshot():
    pose = [[0, -1, 0, 3], [1, 0, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]]
    hidden = dict(object_poses="forbidden", raw_score=42, success=True)
    return dict(
        images={"head": np.zeros((4, 6, 3), np.uint8)},
        depths={"head": np.full((4, 6), 2, np.float32)},
        cameras_meta={
            "head": dict(
                width=6,
                height=4,
                axes="opencv",
                convention="cam_to_world",
                extrinsics=pose,
                intrinsics=[[4, 0, 2], [0, 2, 1], [0, 0, 1]],
                **hidden,
            )
        },
        robot_state=dict(
            frame="world", arms={"arm": {"ee_pose": [0, 0, 0, 1, 0, 0, 0], **hidden}}, **hidden
        ),
        instruction="move",
        info=dict(actual_seed=11, **hidden),
        state=hidden,
    )


@pytest.mark.parametrize("convention", ["cam_to_world", "world_to_cam"])
@pytest.mark.parametrize("axes", ["opencv", "opengl"])
def test_deproject(convention, axes):
    obs = snapshot()
    meta = obs["cameras_meta"]["head"]
    pose = np.array(meta["extrinsics"])
    if axes == "opengl":
        pose = pose @ np.diag([1, -1, -1, 1])
    if convention == "world_to_cam":
        pose = np.linalg.inv(pose)
    meta.update(axes=axes, convention=convention, extrinsics=pose)
    assert inspect_depth(obs, "head", 4, 2) == dict(
        valid=True, depth_m=2, world_xyz=[2, 2, 2], base_xyz=None, reason=None
    )
    obs["robot_state"]["base_pose"] = [1, 0, 1, 1, 0, 0, 1]
    np.testing.assert_allclose(inspect_depth(obs, "head", 4, 2)["base_xyz"], [2, -1, 1])


@pytest.mark.parametrize("bad", [np.nan, np.inf, 0, -1])
def test_invalid_depth_and_calibration(bad):
    obs = snapshot()
    obs["depths"]["head"][0, 0] = bad
    for camera, u, v in [("head", 0, 0), ("unknown", 1, 1), ("head", -1, 2), ("head", 2, 4)]:
        result = inspect_depth(obs, camera, u, v)
        assert not result["valid"] and result["reason"]
        assert result["world_xyz"] is result["base_xyz"] is result["depth_m"] is None
    obs["cameras_meta"]["head"]["convention"] = "ambiguous"
    assert not calibrated_cameras(obs)
    assert not inspect_depth(obs, "head", 1, 1)["valid"]


class World:
    def __init__(self):
        self.calls = []
        self.grades = 0

    def action_space_info(self):
        return dict(dim=1, low=-1, high=1, robot_spec={"arms": {"arm": {}}})

    def reset(self, seed, options):
        return snapshot()

    def step(self, action):
        raise AssertionError("unexpected raw dispatch")

    def tool_capabilities(self):
        return ["move_eef", "wait_steps"]

    def execute_command(self, name, args, limit):
        self.calls.append((name, args))
        for _ in range(min(limit, args.get("steps", 1))):
            yield snapshot(), 42, False, False, {"success": False, "raw_score": 42}

    def grade(self):
        self.grades += 1
        return dict(
            success=True, reward=1, raw_score=0.75, native_scores={"POLICY_BUDGET_WEIGHTED": 0.6}
        )


class Worker:
    def __init__(self):
        self.handler = AdapterHandler(World(), max_steps=8)

    async def reset(self, *args):
        return self.handler.reset(*args)

    async def step(self, action):
        return StepResult(**self.handler.step(action))

    async def verify(self):
        return VerifyResult(**self.handler.verify())


@pytest.mark.parametrize("end", ["finish", "give_up"])
def test_scripted_episode_and_checkpoint(tmp_path, end):
    worker = Worker()
    cfg = EpisodeConfig(harness="vlm-tools", max_history_images=1)
    req = RolloutRequest(make_slider_suite(tmp_path) / "slide-a", 7)
    move = ToolCall(
        "b", "move_eef", dict(position=[1, 2, 3], quaternion=[2, 0, 0, 0], gripper="close")
    )
    script = iter(
        [
            [ToolCall("a", "inspect_depth", dict(camera="head", pixels=[[4, 2], [0, 0]]))],
            [move, move],
            [move, ToolCall("c", "wait_steps", '{"steps":3}')],
            [ToolCall("d", end, {}), ToolCall("late", "wait_steps", {"steps": 4})],
        ]
    )

    class Client:
        async def turn(self, *, messages, tools, max_tokens):
            assert count_images(messages) == 1
            assert max_tokens == 16384
            assert {t["function"]["name"] for t in tools} == {
                "inspect_depth",
                "move_eef",
                "wait_steps",
                "finish",
                "give_up",
            }
            for hidden in ("object_poses", "forbidden", "raw_score", "success", "POLICY_BUDGET"):
                assert hidden not in json.dumps(messages)
            if messages[-1].get("tool_call_id") == "a":
                assert not worker.handler.steps and not worker.handler.adapter.calls
                assert json.loads(messages[-1]["content"])[0]["world_xyz"] == [2, 2, 2]
            return ToolTurnResponse(
                next(script), [{"type": "reasoning"}], "test", {"output_tokens": 5}
            )

    result = asyncio.run(run_agent_episode(worker, req, cfg=cfg, client=Client()))
    assert result.success and result.submitted and result.stop_reason == end
    assert result.sim_steps == 4 and result.turns == 4 and result.completion_tokens == 20
    assert worker.handler.adapter.grades == 1
    assert worker.handler.adapter.calls == [
        (
            "move_eef",
            {"arms": {"arm": dict(position=[1, 2, 3], quaternion=[1, 0, 0, 0], gripper=1)}},
        ),
        ("wait_steps", {"steps": 3}),
    ]
    assert count_images(result.messages) == 1
    assert len([m for m in result.messages if m["role"] == "assistant"]) == 4
    journal = Checkpoint({"out": tmp_path, "policy": "vlm-tools"}, [req])
    journal.record(req, result, None, 1)
    (row,) = read_records(journal.path)
    assert row["actual_seed"] == 11 and row["harness"] == "vlm-tools" and row["raw_score"] == 0.75
    assert row["native_scores"] == {"POLICY_BUDGET_WEIGHTED": 0.6}
    assert score_runs([tmp_path])["success_rate"] == 1


def test_capabilities_validation_and_budget():
    world = Worker().handler
    command = {"_chamber_tool": "wait_steps", "arguments": {"steps": 100}}
    world.reset(1)
    with pytest.raises(InvalidActionError):
        world.step(command)
    obs = world.reset(1, {"_chamber_agent_session": True})
    obs["depths"] = {}
    obs["tool_capabilities"] += ["set_hand", "move_base"]
    arms = obs["robot_spec"]["arms"] = dict.fromkeys(["left", "right"], {"gripper": {"dof": 20}})
    tools = tool_set(obs)
    assert "inspect_depth" not in tools and {"move_base", "set_hand"} <= tools.keys()
    for name, args in [
        ("wait_steps", {"steps": 101}),
        ("move_eef", {"arms": {}}),
        ("set_hand", {"arm": "right", "fingers": [0]}),
    ]:
        with pytest.raises(ValueError):
            vlm_tools._arguments(ToolCall("id", name, args), tools, arms)
    assert world.step(command)["applied_steps"] == 8 and world.terminal


def test_cli_config_and_overrides(tmp_path):
    def cfg(**kw):
        return _harness_cfg(RolloutJobConfig(agent="vlm-tools", **kw).rollout_opts(tmp_path))

    assert cfg().harness == "vlm-tools"
    assert cfg().max_turns == 128 and cfg().max_tokens == 16384
    assert cfg(max_history_images=2).max_history_images == 2
    assert cfg(max_turns=10).max_turns == 10 and cfg(max_tokens=256).max_tokens == 256
    assert EpisodeConfig().max_tokens == 256 and EpisodeConfig().max_turns == 10


@pytest.mark.parametrize("key", ["max_episode_tokens", "max_idle_turns"])
@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "2"])
def test_vlm_tool_limits_require_positive_integers(key, bad):
    with pytest.raises(ValueError, match=key):
        EpisodeConfig(harness="vlm-tools", **{key: bad})
    with pytest.raises(ValueError, match=key.replace("_", "-")):
        RolloutJobConfig(agent="vlm-tools", **{key: bad}).validate()


def test_idle_limit_requires_vlm_tools_and_is_locked_on_resume(tmp_path):
    with pytest.raises(ValueError, match="requires vlm-tools"):
        EpisodeConfig(max_idle_turns=2)
    with pytest.raises(ValueError, match="requires vlm-tools"):
        RolloutJobConfig(max_idle_turns=2).rollout_opts(tmp_path)
    opts = RolloutJobConfig(agent="vlm-tools", max_idle_turns=2).rollout_opts(tmp_path)
    assert _harness_cfg(opts).max_idle_turns == 2
    req = RolloutRequest(make_slider_suite(tmp_path) / "slide-a", 0)
    Checkpoint(opts, [req])
    assert json.loads((tmp_path / "manifest.json").read_text())["settings"]["max_idle_turns"] == 2
    for changed in (None, 3):
        with pytest.raises(ValueError, match="max_idle_turns"):
            Checkpoint(dict(opts, resume=True, max_idle_turns=changed), [req])


@pytest.mark.parametrize("runtime", ["chat", "responses-sync", "responses"])
def test_episode_token_budget_blocks_unaffordable_second_turn(tmp_path, runtime, monkeypatch):
    job = RolloutJobConfig(
        agent="vlm-tools", harness_runtime=runtime, max_episode_tokens=200, max_output_tokens=100
    )
    opts = job.validate().rollout_opts(tmp_path)
    cfg = _harness_cfg(opts)
    assert cfg.max_episode_tokens == 200
    req = RolloutRequest(make_slider_suite(tmp_path) / "slide-a", 0)
    Checkpoint(opts, [req])
    with pytest.raises(ValueError, match="max_episode_tokens"):
        Checkpoint(dict(opts, resume=True, max_episode_tokens=300), [req])
    # Model a small prompt. Even if the next estimate drops, retain the observed floor.
    estimates = iter([100, 10])
    monkeypatch.setattr(vlm_tools, "_estimate_input_tokens", lambda *_: next(estimates))
    client = AsyncMock()
    client.turn.side_effect = [
        ToolTurnResponse(
            [ToolCall("1", "wait_steps", {"steps": 1})],
            usage=dict(
                input_tokens=100, output_tokens=50, cached_input_tokens=70, reasoning_tokens=30
            ),
        ),
        ToolTurnResponse(
            [ToolCall("2", "wait_steps", {"steps": 1})],
            usage=dict(prompt_tokens=100, completion_tokens=50),
        ),
    ]
    result = asyncio.run(run_agent_episode(Worker(), req, cfg=cfg, client=client))
    assert result.turns == result.sim_steps == 1
    assert [c.kwargs["max_tokens"] for c in client.turn.await_args_list] == [100]
    assert result.token_usage["input_tokens"] + result.token_usage["output_tokens"] == 150
    assert result.stop_reason == "token_budget"


def test_reserve_full_prompt_before_first_request():
    client = AsyncMock()
    cfg = EpisodeConfig(harness="vlm-tools", max_episode_tokens=200)
    result = asyncio.run(
        run_agent_episode(Worker(), RolloutRequest("none", 0), cfg=cfg, client=client)
    )
    assert result.stop_reason == "token_budget" and result.turns == 0
    client.turn.assert_not_awaited()


def test_prompt_reserve_accounts_for_history_images_tools_and_reasoning():
    estimate = vlm_tools._estimate_input_tokens
    message = {"role": "user", "content": [{"type": "text", "text": "move"}]}
    plain = estimate([message], [], [])
    message["content"].append({"type": "image_url", "image_url": {"url": "data:image/png,..."}})
    visual = estimate([message], [], [])
    assert visual >= plain + vlm_tools.IMAGE_TOKEN_RESERVE
    tools = [{"function": {"name": "move_eef"}}]
    assert estimate([message], tools, []) > visual
    assert estimate([message], tools, ["opaque"]) > estimate([message], tools, [])
    assert estimate([message, {"role": "tool", "content": "done"}], [], []) > visual


@pytest.mark.parametrize("key", ["max_episode_tokens", "max_idle_turns"])
@pytest.mark.parametrize("limit", [None, 512])
def test_vlm_tool_limits_survive_remote_options(key, limit):
    from chamber.rollout.remote import RemoteClient, RolloutServer
    from chamber.rollout.v1 import EpisodeOptions

    cfg = EpisodeConfig(
        harness="vlm-tools", remote_rollout_urls=("http://offline",), **{key: limit}
    )
    options = RemoteClient(cfg)._episode_options()
    assert (key in options) == (limit is not None)
    assert getattr(RolloutServer._episode_config(EpisodeOptions(**options)), key) == limit


@pytest.mark.parametrize(
    "usage,expected,reason",
    [
        (dict(total_tokens=200), 200, "token_budget"),
        (dict(input_tokens=101, output_tokens=100), 201, "token_budget"),
        (dict(input_tokens=100, output_tokens=10, total_tokens=18000), 18000, "token_budget"),
        (
            dict(input_tokens=100, output_tokens=10, total_tokens=50),
            110,
            "token_usage_inconsistent",
        ),
    ],
)
def test_billed_token_cutoff_precedes_tool_execution(monkeypatch, usage, expected, reason):
    monkeypatch.setattr(vlm_tools, "_estimate_input_tokens", lambda *_: 100)
    client = AsyncMock()
    client.turn.return_value = ToolTurnResponse(
        [ToolCall("a", "wait_steps", {"steps": 1})], usage=usage
    )
    cfg = EpisodeConfig(harness="vlm-tools", max_episode_tokens=200)
    worker = Worker()
    result = asyncio.run(
        run_agent_episode(worker, RolloutRequest("none", 0), cfg=cfg, client=client)
    )
    assert client.turn.await_count == result.turns == 1
    assert client.turn.await_args.kwargs["max_tokens"] == 100
    assert result.stop_reason == reason and result.sim_steps == 0
    assert not worker.handler.adapter.calls
    if "total_tokens" in usage:
        assert result.token_usage["total_tokens"] == expected
    else:
        assert sum(result.token_usage.values()) == expected


@pytest.mark.parametrize(
    "usage,expected,reason",
    [
        (
            dict(input_tokens=None, prompt_tokens=18000, completion_tokens=10),
            dict(input_tokens=18000, output_tokens=10),
            "token_budget",
        ),
        (dict(input_tokens=100, prompt_tokens=18000), dict(input_tokens=18000), "token_budget"),
        (
            dict(input_tokens=100, prompt_tokens=101, output_tokens=10),
            dict(input_tokens=101, output_tokens=10),
            "token_usage_inconsistent",
        ),
        (
            dict(input_tokens=100, output_tokens=5, completion_tokens=10),
            dict(input_tokens=100, output_tokens=10),
            "token_usage_inconsistent",
        ),
    ],
)
def test_usage_aliases_are_metered_before_dispatch(usage, expected, reason):
    worker = Worker()
    client = AsyncMock()
    client.turn.return_value = ToolTurnResponse(
        [ToolCall("a", "wait_steps", {"steps": 1})], usage=usage
    )
    cfg = EpisodeConfig(harness="vlm-tools", max_episode_tokens=16000)
    result = asyncio.run(
        run_agent_episode(worker, RolloutRequest("none", 0), cfg=cfg, client=client)
    )
    assert client.turn.await_count == result.turns == 1
    assert result.stop_reason == reason and result.token_usage == expected
    assert result.sim_steps == 0 and not worker.handler.adapter.calls


def test_custom_worker_seed_conflict_precedes_model_request():
    worker = AsyncMock()
    worker.reset.return_value = {"info": {"requested_seed": 50}}
    client = AsyncMock()
    cfg = EpisodeConfig(harness="vlm-tools")
    with pytest.raises(ValueError, match="requested_seed"):
        asyncio.run(run_agent_episode(worker, RolloutRequest("none", 0), cfg=cfg, client=client))
    client.turn.assert_not_awaited()


@pytest.mark.parametrize("total_first", [True, False])
def test_mixed_receipts_charge_the_cumulative_budget(monkeypatch, total_first):
    monkeypatch.setattr(vlm_tools, "_estimate_input_tokens", lambda *_: 50)
    receipts = [dict(total_tokens=60), dict(input_tokens=59, output_tokens=11)]
    if not total_first:
        receipts.reverse()
    client = AsyncMock()
    client.turn.side_effect = [
        ToolTurnResponse([ToolCall(str(i), "wait_steps", {"steps": 1})], usage=receipt)
        for i, receipt in enumerate(receipts)
    ]
    cfg = EpisodeConfig(harness="vlm-tools", max_episode_tokens=130)
    result = asyncio.run(
        run_agent_episode(Worker(), RolloutRequest("none", 0), cfg=cfg, client=client)
    )
    assert result.turns == 2 and result.sim_steps == 1
    assert result.token_usage["total_tokens"] == 130 and result.stop_reason == "token_budget"


@pytest.mark.parametrize(
    "limit,receipts",
    [
        (16000, [{"input_tokens": 18000}]),
        (16000, [{"total_tokens": 18000}]),
        (16000, [{"output_tokens": 16000}]),
        (50000, [{"total_tokens": 20000}, {"input_tokens": 30000}]),
    ],
)
def test_partial_receipt_exhausts_budget_before_motion(limit, receipts):
    client = AsyncMock()
    client.turn.side_effect = [
        ToolTurnResponse([ToolCall(str(i), "wait_steps", {"steps": 1})], usage=usage)
        for i, usage in enumerate(receipts)
    ]
    cfg = EpisodeConfig(harness="vlm-tools", max_episode_tokens=limit)
    worker = Worker()
    result = asyncio.run(
        run_agent_episode(worker, RolloutRequest("none", 0), cfg=cfg, client=client)
    )
    assert result.stop_reason == "token_budget"
    assert result.turns == client.turn.await_count == len(receipts)
    assert result.sim_steps == len(worker.handler.adapter.calls) == len(receipts) - 1
    if len(receipts) == 2:
        assert result.token_usage == {"total_tokens": 50000, "input_tokens": 30000}


def test_unmetered_turn_stops_budgeted_run():
    client = AsyncMock()
    client.turn.return_value = ToolTurnResponse([ToolCall("a", "wait_steps", {"steps": 1})])
    cfg = EpisodeConfig(harness="vlm-tools", max_episode_tokens=16384)
    result = asyncio.run(
        run_agent_episode(Worker(), RolloutRequest("none", 0), cfg=cfg, client=client)
    )
    assert result.stop_reason == "token_usage_unavailable"
    assert client.turn.await_count == result.sim_steps == 1
    args = client.turn.await_args.kwargs
    reserve = vlm_tools._estimate_input_tokens(args["messages"], args["tools"], [])
    assert 0 < args["max_tokens"] == cfg.max_episode_tokens - reserve


@pytest.mark.parametrize("failure", ["timeout", "worker"])
def test_second_motion_failure_preserves_confirmed_progress(tmp_path, failure):
    worker = Worker()
    error = (
        TimeoutError("interrupted")
        if failure == "timeout"
        else WorkerCallError("IK failed after advancing physics", applied_steps=2)
    )

    async def step(action):
        if worker.handler.steps:
            raise error
        return await Worker.step(worker, action)

    worker.step = step
    client = AsyncMock()
    client.close.side_effect = RuntimeError("secondary cleanup failure")
    client.turn.side_effect = [
        ToolTurnResponse(
            [ToolCall(key, "wait_steps", {"steps": 3})],
            usage={"input_tokens": 100, "output_tokens": 50},
        )
        for key in ("a", "b")
    ]
    req = RolloutRequest(make_slider_suite(tmp_path) / "slide-a", 0)
    with pytest.raises(type(error)) as caught:
        asyncio.run(
            run_agent_episode(worker, req, cfg=EpisodeConfig(harness="vlm-tools"), client=client)
        )
    assert caught.value is error and not worker.handler.adapter.grades
    client.close.assert_awaited_once()
    checkpoint = Checkpoint({"out": tmp_path}, [req])
    checkpoint.record(req, None, error, 1)
    (row,) = read_records(checkpoint.path)
    assert row["status"] == "error" and row["turns"] == 2
    assert row["sim_steps"] == (3 if failure == "timeout" else 5)
    assert row["sim_steps_uncertain"] is True and row["actual_seed"] == 11
    assert row["token_usage"] == {"input_tokens": 200, "output_tokens": 100}


@pytest.mark.parametrize("other", [None, [0] * 7, [float("nan")] * 7])
@pytest.mark.parametrize("miss", [True, False])
def test_dual_reached_miss_takes_precedence_over_unknown(other, miss):
    target = dict(position=[0, 0, 0], quaternion=[1, 0, 0, 0])
    left = {"ee_pose": [0.01 if miss else 0, 0, 0, 1, 0, 0, 0]}
    arms = {"left": left, "right": {"ee_pose": other}}
    obs = {"robot_state": {"arms": arms}}
    for names in (["left", "right"], ["right", "left"]):
        assert vlm_tools._reached(obs, dict.fromkeys(names, target)) is (False if miss else None)
    arms["left"] = arms["right"] = {"ee_pose": [0, 0, 0, -1, 0, 0, 0]}
    assert vlm_tools._reached(obs, dict.fromkeys(arms, target)) is True


def test_chat_transport_and_malformed_retry(monkeypatch):
    calls = []

    async def post(url, body, headers, timeout):
        calls.append(body)
        assert url == "http://offline/v1/chat/completions" and body["tools"]
        name = "wait_steps" if len(calls) == 1 else "finish"
        args = '{"steps":-1}' if len(calls) == 1 else "{}"
        msg = dict(tool_calls=[dict(id=str(len(calls)), function=dict(name=name, arguments=args))])
        return 200, {"choices": [{"message": msg}], "usage": {"completion_tokens": 7}}

    monkeypatch.setattr(vlm_tools, "post_json", post)
    ep = asyncio.run(
        run_agent_episode(
            Worker(),
            RolloutRequest("task", 0),
            cfg=EpisodeConfig(harness="vlm-tools"),
            base_url="http://offline/v1",
            model="script",
        )
    )
    assert ep.rejected_actions == 1 and ep.sim_steps == 0 and ep.completion_tokens == 14


@pytest.mark.parametrize("status", [408, 504])
@pytest.mark.parametrize("outcome", ["success", "billed", "billed_sse", "exhausted"])
def test_chat_gateway_retries_only_unbilled_errors(monkeypatch, status, outcome):
    usage = {"completion_tokens": 7}
    error = {"error": {"usage": usage}}
    if outcome == "billed_sse":
        error = {"raw": f"data: {json.dumps(error)}\n\n"}
    first = (status, {"usage": {"total_tokens": 0}, "retry_after": 0})
    second = {
        "success": (200, {"choices": [{"message": {"content": "dummy"}}]}),
        "billed": (status, error),
        "billed_sse": (status, error),
        "exhausted": first,
    }[outcome]
    post = AsyncMock(side_effect=[first, second])
    monkeypatch.setattr(vlm_tools, "post_json", post)
    client = vlm_tools.ChatTools(
        "http://localhost/v1", None, "offline", 0, 5, max_retries=1 if outcome == "exhausted" else 3
    )
    turn = client.turn(messages=[], tools=[], max_tokens=20)
    if outcome == "success":
        reply = asyncio.run(turn)
        assert reply.text == "dummy" and reply.usage == {}
    else:
        with pytest.raises(vlm_tools.ProviderTimeoutError) as caught:
            asyncio.run(turn)
        assert caught.value.request_dispatched and caught.value.timeout_phase == "request"
        if outcome.startswith("billed"):
            assert caught.value.usage == {"output_tokens": 7}
    assert post.await_count == 2 and post.await_args_list[0] == post.await_args_list[1]


def _scripted(worker, *turns, **settings):
    client = AsyncMock()
    client.turn.side_effect = [ToolTurnResponse(calls, text="Thinking") for calls in turns]
    return asyncio.run(
        run_agent_episode(
            worker,
            RolloutRequest("task", 0),
            cfg=EpisodeConfig(harness="vlm-tools", **settings),
            client=client,
        )
    )


def test_chat_replay_uses_canonical_arguments_and_cached_reply():
    worker = Worker()
    args = {"position": [1, 2, 3], "quaternion": [1, 0, 0, 0]}
    first = ToolCall("motion", "move_eef", args)
    replay = ToolCall("motion", "move_eef", json.dumps(dict(reversed(args.items())), indent=2))
    episode = _scripted(worker, [first, replay], [replay, ToolCall("end", "finish", {})])
    replies = [m["content"] for m in episode.messages if m.get("tool_call_id") == "motion"]
    assert replies == [json.dumps({"applied_steps": 1, "reached": False})] * 2
    assert episode.sim_steps == 1 and len(worker.handler.adapter.calls) == 1


@pytest.mark.parametrize(("tick", "terminal"), [(1, True), (3, True), (3, False)])
@pytest.mark.parametrize("held", [False, True])
def test_transient_success_stops_motion_but_final_hold_decides_credit(tick, terminal, held):
    class Transient(World):
        def reset(self, seed, options):
            self.ticks = 0
            return super().reset(seed, options)

        def set_agent_session(self, enabled):
            self.suppress_native = enabled

        def execute_command(self, name, args, limit):
            for _ in range(limit):
                self.ticks += 1
                won = self.ticks == tick and not self.suppress_native
                obs = snapshot()
                obs["info"]["success"] = False
                yield obs, 0, won and terminal, False, {"success": won}

        def grade(self):
            # LIBERO checks every tick of a terminal hold after the tool stops.
            success = self.ticks >= tick and all([True, held, True])
            return {"success": success, "reward": float(success), "native_scores": {"detail": 0.5}}

    worker = Worker()
    world = Transient()
    worker.handler = AdapterHandler(world, max_steps=8)
    move = ToolCall("m", "move_eef", dict(position=[0, 0, 0], quaternion=[-1, 0, 0, 0]))
    result = _scripted(worker, [move, ToolCall("late", "wait_steps", {"steps": 1})])
    assert result.turns == 1 and result.stop_reason == "world_done"
    assert result.sim_steps == world.ticks == tick
    assert result.success is held and result.reward == result.breakdown["success"] == float(held)
    assert result.reward_valid and result.trainable
    assert result.native_scores == {"detail": 0.5}
    assert json.loads(result.messages[-1]["content"]) == {"applied_steps": tick, "reached": True}
    assert "success" not in json.dumps(result.messages)
    worker.handler.reset(1, agent_options())
    assert world.suppress_native and not worker.handler.verify()["success"]


def test_coding_agent_can_replay_past_a_native_success():
    worker = Worker().handler
    worker.reset(1, agent_options({"_chamber_stop_on_success": True}))
    worker.adapter.execute_command = lambda *args: iter(
        [(snapshot(), 0, won, False, {"success": won}) for won in (True, False)]
    )
    result = worker.step({"_chamber_tool": "wait_steps", "arguments": {"steps": 2}})
    assert result["applied_steps"] == 1 and result["steps"] == 2 and not result["done"]
    assert not worker.success_latched


@pytest.mark.parametrize("mode", ["text", "invalid", "replay"])
def test_idle_turns_are_bounded_and_motion_resets_the_counter(mode):
    limit = vlm_tools.MAX_IDLE_TURNS
    move = [ToolCall("m", "wait_steps", {"steps": 1})]
    idle = {
        "text": [],
        "invalid": [ToolCall("bad", "wait_steps", {"steps": -1})],
        "replay": move,
    }[mode]
    initial = [] if mode == "replay" else [idle] * (limit - 1)
    result = _scripted(Worker(), *initial, move, *([idle] * limit))
    assert result.turns == len(initial) + 1 + limit
    assert result.stop_reason == "no_progress" and result.sim_steps == 1


@pytest.mark.parametrize("configured,expected", [(None, 10), (1, 1), (12, 12)])
def test_depth_batch_guidance_and_idle_limit(configured, expected):
    worker = Worker()
    pixels = [[4, 2], [0, 0]] * 32
    batch = [ToolCall("batch", "inspect_depth", dict(camera="head", pixels=pixels))]
    probes = [
        [ToolCall(str(i), "inspect_depth", dict(camera="head", u=4, v=2))]
        for i in range(expected - 1)
    ]
    ep = _scripted(worker, batch, *probes, max_idle_turns=configured)
    prompt = ep.messages[0]["content"]
    assert "up to 64 [u, v] pixels in one inspect_depth call" in prompt
    assert "inspect_depth does not execute a control step" in prompt
    assert f"After {expected} consecutive turns without a control step" in prompt
    assert len(json.loads(next(m["content"] for m in ep.messages if m["role"] == "tool"))) == 64
    assert ep.stop_reason == "no_progress" and ep.turns == expected
    assert not worker.handler.adapter.calls and ep.sim_steps == ep.rejected_actions == 0


@pytest.mark.parametrize("applied,done", [(0, False), (2, False), (0, True), (2, True)])
def test_ik_rejection_refreshes_public_feedback_and_counts_motion(applied, done):
    worker = Worker()

    def execute(name, args, limit):
        obs = snapshot()
        obs["images"]["head"].fill(255)
        obs["robot_state"]["arms"]["arm"]["gripper_position"] = 0.25
        info = dict(applied_steps=applied, ik_rejected=True, elapsed_sim_time_s=0.3, raw_score=42)
        yield obs, 0, done, False, info

    worker.handler.adapter.execute_command = execute
    # Even a measured pose matching the target cannot override an explicit IK rejection.
    move = ToolCall("m", "move_eef", dict(position=[0, 0, 0], quaternion=[1, 0, 0, 0]))
    ep = _scripted(worker, [move], [ToolCall("end", "finish", {})])
    assert ep.rejected_actions == 1 and ep.sim_steps == worker.handler.steps == applied
    assert ep.stop_reason == ("world_done" if done else "finish")
    reply = next(m for m in ep.messages if m.get("tool_call_id") == "m")
    assert json.loads(reply["content"]) == {
        "applied_steps": applied,
        "ik_rejected": True,
        "reached": False,
        "error": "Motion rejected by IK. Check target and reachability.",
    }
    for hidden in ("success", "raw_score", "forbidden", "elapsed_sim_time_s"):
        assert hidden not in json.dumps(ep.messages)
    if not done:
        first, fresh = [m["content"] for m in ep.messages if isinstance(m["content"], list)]
        assert first[1]["image_url"] != fresh[1]["image_url"]
        state = json.loads(fresh[-1]["text"])
        assert state["arms"]["arm"]["gripper_position"] == 0.25
        assert state["remaining_steps"] == 8 - applied


def test_zero_step_ik_rejections_count_as_idle(monkeypatch):
    monkeypatch.setattr(vlm_tools, "MAX_IDLE_TURNS", 2)
    worker = Worker()
    worker.handler.adapter.execute_command = lambda *_: iter(
        [(snapshot(), 0, False, False, {"applied_steps": 0, "ik_rejected": True})]
    )
    turns = [[ToolCall(key, "wait_steps", {"steps": 1})] for key in ("a", "b")]
    ep = _scripted(worker, *turns)
    assert ep.turns == ep.rejected_actions == 2 and ep.sim_steps == 0
    assert ep.stop_reason == "no_progress" and "After 2 consecutive" in ep.messages[0]["content"]
    assert "reached" not in json.loads(ep.messages[-1]["content"])


@pytest.mark.parametrize("export", [True, False])
def test_public_feedback_and_usage_survive_flush_without_history(tmp_path, export):
    worker = Worker()
    worker.handler.adapter.action_space_info = lambda: {
        "robot_spec": {"arms": {"arm": {"tcp_offset": [0.12, 0, 0], "hidden": "forbidden"}}}
    }
    req = RolloutRequest(make_slider_suite(tmp_path) / "slide-a", 0)
    client = AsyncMock()
    client.turn.side_effect = [
        ToolTurnResponse(
            [ToolCall("m", "move_eef", dict(position=[1, 0, 0], quaternion=[1, 0, 0, 0]))],
            reasoning_items=["reasoning"],
            usage=dict(
                input_tokens=100,
                input_tokens_details={"cached_tokens": 60},
                output_tokens=20,
                output_tokens_details={"reasoning_tokens": 10},
            ),
        ),
        ToolTurnResponse(
            [ToolCall("f", "finish", {})],
            usage=dict(prompt_tokens=80, cache_read_tokens=40, completion_tokens=5),
        ),
    ]
    cfg = EpisodeConfig(harness="vlm-tools")
    ep = asyncio.run(run_agent_episode(worker, req, cfg=cfg, client=client))
    system = ep.messages[0]["content"]
    for field in ("world_xyz", "TCP", "0.12", "gripper_position", "closed fraction"):
        assert field in system
    assert not any(key in json.dumps(ep.messages) for key in ("forbidden", "success", "raw_score"))
    visuals = [m["content"] for m in ep.messages if isinstance(m["content"], list)]
    assert [json.loads(v[-1]["text"])["remaining_steps"] for v in visuals] == [8, 7]
    assert count_images(ep.messages) == 2 and ep.reasoning and ep.texts
    opts = dict(out=tmp_path, policy="vlm-tools", export_atif=export)
    opts["checkpoint"] = Checkpoint(opts, [req])
    result = rollout._record_result(opts, req, ep, None, time.monotonic())
    (row,) = read_records(opts["checkpoint"].path)
    assert row["token_usage"] == ep.metrics()["token_usage"]
    assert row["token_usage"] == {
        "input_tokens": 180,
        "cached_input_tokens": 100,
        "output_tokens": 25,
        "reasoning_tokens": 10,
    }
    assert not ep.messages and not ep.texts and not ep.reasoning and not ep.reset_info
    if export:
        doc = json.loads(Path(result["atif_path"]).read_text())
        assert doc["steps"][0]["message"] == system
        assert doc["final_metrics"]["extra"]["token_usage"] == row["token_usage"]


@pytest.mark.parametrize("cross_turn", [False, True])
@pytest.mark.parametrize(
    "conflict", [ToolCall("a", "wait_steps", {"steps": 2}), ToolCall("a", "finish", {"steps": 1})]
)
def test_conflicts_reject_whole_turn_before_it_moves(cross_turn, conflict):
    worker = Worker()
    original = ToolCall("a", "wait_steps", {"steps": 1})
    other = ToolCall("b", "wait_steps", {"steps": 4})
    turns = [[original], [other, conflict]] if cross_turn else [[other, original, conflict]]
    with pytest.raises(PolicyError, match="Conflicting reuse"):
        _scripted(worker, *turns)
    assert len(worker.handler.adapter.calls) == int(cross_turn)
    assert worker.handler.steps == int(cross_turn)


@pytest.mark.parametrize(
    ("error", "broken"),
    [
        (InvalidActionError("unreachable"), False),
        (WorkerCallError("zero", error_kind="invalid_action", applied_steps_by_env=[0, 0]), False),
        (WorkerCallError("unstable", error_kind="env_unstable"), True),
        (WorkerCallError("partial", error_kind="invalid_action", applied_steps=1), True),
        (WorkerCallError("lane", error_kind="invalid_action", applied_steps_by_env=[0, 1]), True),
        (WorkerCallError("unknown"), True),
        (WorkerCrashedError("desync"), True),
        (TimeoutError("interrupted motion"), True),
        (RuntimeError("unknown state"), True),
    ],
)
def test_cli_tool_worker_health_and_replacement(tmp_path, monkeypatch, error, broken):
    assert breaks_world(error) is world_broken(error) is broken
    used = []
    resets = []

    class MotionWorker(Worker):
        capabilities = WorkerCapabilities()
        boot_sec = 0.0

        def __init__(self, spec, lease, worker_id):
            super().__init__()
            self.worker_id = worker_id

        async def start(self):
            pass

        async def close(self):
            pass

        async def reset(self, seed, options):
            resets.append(options)
            return await super().reset(seed, options)

        async def step(self, action):
            used.append(self.worker_id)
            if len(used) == 1:
                raise error
            return await super().step(action)

    async def motion(self, **kwargs):
        return ToolTurnResponse([ToolCall("a", "wait_steps", {"steps": 1})])

    task = make_slider_suite(tmp_path) / "slide-a"
    pool = make_pool(size=1, factory=MotionWorker)
    release = AsyncMock(wraps=pool.release)
    monkeypatch.setattr(pool, "release", release)
    monkeypatch.setattr(rollout, "_world_pool", lambda *_: pool)
    monkeypatch.setattr(vlm_tools.ChatTools, "turn", motion)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CHAMBER_POLICY_API_KEY", raising=False)
    opts = RolloutJobConfig(
        agent="vlm-tools",
        policy_url="http://offline/v1",
        max_turns=1,
        export_atif=False,
        sandbox="local",
        eval_lifecycle="warm",
        episodes=2,
    ).rollout_opts(tmp_path, world_mode="eval")
    result = asyncio.run(rollout.run_world_harness_rollout([task], opts))
    assert [call.kwargs["broken"] for call in release.await_args_list] == [broken, False]
    assert result["failed_count"] == int(broken)
    assert result["pool"]["prefetched_resets"] == 1
    assert resets == [agent_options(stop_on_success=True)] * 2
    assert result["pool"]["restarts"] == int(broken)
    assert len(used) == 2 and (used[0] != used[1]) is broken


def _tool_suite(tmp_path):
    suite = dataset(tmp_path)
    with (suite / "adapter.py").open("a") as stream:
        stream.write("""
class ToolSlider(Slider):
    def action_space_info(self):
        return dict(super().action_space_info(), robot_spec={"arms":{"arm":{}}})

    def tool_capabilities(self):
        return ["move_eef","wait_steps"]

    def execute_command(self,name,args,limit):
        if name == "wait_steps":
            if args["steps"] == 1:
                return  # The adapter made no motion and rejects the request.
            raise RuntimeError("simulator failed")
        assert name == "move_eef"
        if args["arms"]["arm"]["position"][0] > 1:
            info = dict(applied_steps=0, ik_rejected=True, elapsed_sim_time_s=0.1, raw_score=42)
            yield {"proprio":[self.x]}, 0, False, False, info
            return
        self.x = args["arms"]["arm"]["position"][0]
        yield {"proprio":[self.x]}, 0, False, False, {}

def make_world(**kwargs):
    return ToolSlider(**kwargs)
""")
    return suite


def test_cli_warm_process_survives_rejection_but_not_unstable_motion(tmp_path, monkeypatch):
    suite = _tool_suite(tmp_path)
    commands = iter(
        [
            ToolCall("reject", "wait_steps", {"steps": 1}),
            ToolCall("end", "finish", {}),
            ToolCall("fail", "wait_steps", {"steps": 2}),
            ToolCall("move", "move_eef", {"position": [0.5, 0, 0], "quaternion": [1, 0, 0, 0]}),
            ToolCall("end", "finish", {}),
        ]
    )
    step = SubprocessWorldWorker.step
    pids = []

    async def capture(self, action):
        pids.append(self.pid)
        return await step(self, action)

    async def scripted(self, **kwargs):
        return ToolTurnResponse([next(commands)])

    monkeypatch.setattr(SubprocessWorldWorker, "step", capture)
    monkeypatch.setattr(vlm_tools.ChatTools, "turn", scripted)
    out = tmp_path / "warm"
    invoke(
        "run", "-p", suite / "slide-a", "--env", "local", "--eval-lifecycle", "warm",
        "--workers", "1", "-k", "3", "-a", "vlm-tools", "--policy-url", "http://offline/v1",
        "--out", out,
    )  # fmt: skip
    rows = list(read_records(out / "episodes.jsonl"))
    assert [row["status"] for row in rows] == ["ok", "error", "ok"]
    assert rows[0]["sim_steps"] == 0 and rows[1]["error_kind"] == "env_unstable"
    assert rows[2]["success"] and rows[2]["sim_steps"] == 1
    assert len(pids) == 3 and pids[0] == pids[1] != pids[2]


def test_cli_worker_and_official_metric(tmp_path, monkeypatch):
    suite = _tool_suite(tmp_path)
    with (suite / "dataset.toml").open("a") as stream:
        stream.write("\n[runtime]\nepisode_timeout_s = 1800\n")
    script = iter(
        [
            ToolCall("ik", "move_eef", {"position": [2, 0, 0], "quaternion": [1, 0, 0, 0]}),
            ToolCall("move", "move_eef", {"position": [0.5, 0, 0], "quaternion": [1, 0, 0, 0]}),
            ToolCall("end", "finish", {}),
        ]
    )

    async def scripted(self, **kwargs):
        replies = [m for m in kwargs["messages"] if m["role"] == "tool"]
        if len(replies) == 1:
            reply = json.loads(replies[0]["content"])
            assert reply["ik_rejected"] and not reply["reached"] and "raw_score" not in reply
        return ToolTurnResponse([next(script)])

    monkeypatch.setattr(vlm_tools.ChatTools, "turn", scripted)
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://offline/v1")
    out = tmp_path / "run"
    args = ("run", "-p", suite / "slide-a", "--env", "local", "-a", "vlm-tools", "--out", out)
    invoke(*args)
    (row,) = read_records(out / "episodes.jsonl")
    assert row["harness"] == "vlm-tools" and row["turns"] == 3 and row["success"]
    assert row["sim_steps"] == 1 and row["status"] == "ok"
    settings = json.loads((out / "manifest.json").read_text())["settings"]
    assert settings["episode_timeout_s"] == 1800 and "max_idle_turns" not in settings
    assert json.loads((out / "metric.json").read_text())["wins"] == 1
    invoke(*args, "--resume")
    assert len(list(read_records(out / "episodes.jsonl"))) == 1


def test_cli_responses_timeout_and_selective_resume(tmp_path, monkeypatch):
    suite = _tool_suite(tmp_path)
    requests = []

    async def request(self, body):
        requests.append(body)
        if len(requests) == 1:
            raise httpx.ReadTimeout("private detail")
        return dict(
            model=self.model,
            status="completed",
            output=[dict(type="function_call", name="finish", arguments="{}", call_id="f")],
        )

    monkeypatch.setattr(ResponsesTools, "_request", request)
    out = tmp_path / "run"
    args = (
        "run", "-p", suite / "slide-a", "--env", "local", "-a", "vlm-tools", "--out", out,
        "--policy-url", "http://offline/v1", "--harness-runtime", "responses-sync",
        "--max-output-tokens", "512",
        "--max-episode-tokens", "16384",
    )  # fmt: skip
    invoke(*args)
    (row,) = read_records(out / "episodes.jsonl")
    assert row["turns"] == row["sim_steps"] == 0 and row["status"] == "error"
    assert row["error_kind"] == row["error_type"] == "ProviderTimeoutError"
    assert row["stop_reason"] == "timeout" and "private detail" not in row["error"]
    invoke(*args, "--resume", "-f", "ProviderTimeoutError")
    _, retry = read_records(out / "episodes.jsonl")
    assert retry["status"] == "ok" and retry["attempt_index"] == 1
    assert [body["max_output_tokens"] for body in requests] == [512, 512]
