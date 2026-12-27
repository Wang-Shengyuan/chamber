"""Open-RUA boundary tests. SDK contract checks use the pinned optional install."""

import asyncio
import json
import os
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from chamber.rollout.harness import HarnessError, HarnessExitError, HarnessStart
from chamber.rollout.harnesses import open_rua as rua
from chamber.rollout.protocol import PolicyError, RolloutRequest, VerifyResult
from chamber.rollout.skyrl_adapter import ChamberSkycapConfig


@pytest.mark.parametrize(
    ("runtime", "backend"),
    [
        (None, "codex"),
        ("codex", "codex"),
        ("claude", "claude_code"),
        ("claude-code", "claude_code"),
        ("opencode", "opencode"),
    ],
)
def test_dispatch(runtime, backend):
    assert rua._runtime(runtime) == backend
    with pytest.raises(HarnessError):
        rua._runtime("unknown")


@pytest.mark.parametrize("enabled", [False, True])
def test_codex_session_config(tmp_path, enabled):
    cfg = ChamberSkycapConfig(codex_multi_agent=enabled)
    spawn = AsyncMock(side_effect=HarnessError("stop before launch"))
    with pytest.raises(HarnessError, match="stop before launch"):
        asyncio.run(
            rua._launch(
                Path(sys.executable),
                "codex",
                tmp_path,
                SimpleNamespace(env=dict),
                cfg,
                SimpleNamespace(),
                "http://policy",
                "model",
                asyncio.Event(),
                startup=SimpleNamespace(spawn=spawn),
            )
        )
    settings = json.loads(spawn.call_args.kwargs["env"]["CHAMBER_RUA_SETTINGS"])
    assert settings["codex_multi_agent"] is enabled
    rua._configure_codex(tmp_path, settings["codex_multi_agent"])
    config = tmp_path / ".codex/config.toml"
    if enabled:
        assert not config.exists()
    else:
        assert config.read_text() == "[features]\nmulti_agent = false\n"


def test_session_exit_distinguishes_accepted_budget_from_failures():
    record = dict(accepted=True, agent_stop_reason="max_turns", failure_category="max_turns")
    assert rua._session_exit_code(SimpleNamespace(record=record, exit_code=1)) == 0
    assert rua._session_exit_code(SimpleNamespace(record=record, exit_code=75)) == 75
    for failure in (
        dict(accepted=False),
        dict(error="failure"),
        dict(storage_errors={"log": "full"}),
        dict(failure_category="provider_transport"),
        dict(retryable=True),
    ):
        assert rua._session_exit_code(SimpleNamespace(record=record | failure, exit_code=1)) == 1


def test_install_once(monkeypatch, tmp_path):
    monkeypatch.setenv("CHAMBER_HARNESS_CACHE_DIR", str(tmp_path))
    commands = []

    def install(args, **kw):
        commands.append(args)
        if args[1] == "venv":
            python = args[-1] / "bin/python"
            python.parent.mkdir(parents=True)
            python.touch()
        if args[1] == "pip":
            binary = Path(args[4]).parent / "uni-robot-agent"
            binary.touch()
            scipy = binary.parents[1] / "lib/python3.12/site-packages/scipy/__init__.py"
            scipy.parent.mkdir(parents=True, exist_ok=True)
            scipy.touch()
        if args[0] == "npm":
            binary = Path(args[3]) / "node_modules/.bin/opencode"
            binary.parent.mkdir(parents=True)
            binary.touch()

    monkeypatch.setattr(rua.subprocess, "run", install)
    assert rua._install("codex") == rua._install("claude_code")
    assert rua._install("opencode") == rua._install("opencode")
    assert len(commands) == 3
    assert rua.REVISION in commands[1][5]
    assert commands[1][-1] == "scipy>=1.12"
    python = rua._install("codex")
    (python.parents[1] / "lib/python3.12/site-packages/scipy/__init__.py").unlink()
    assert rua._install("codex") == python
    assert commands[3][5:] == ["scipy>=1.12"]


@pytest.mark.parametrize("convention", ["cam_to_world", "world_to_cam"])
def test_calibration(convention):
    optical = np.array([[0, -1, 0, 2], [1, 0, 0, 3], [0, 0, 1, 4], [0, 0, 0, 1]])
    matrix = np.linalg.inv(optical) if convention == "world_to_cam" else optical
    meta = dict(axes="opencv", convention=convention, extrinsics=matrix.tolist())
    transform = rua._optical_to_world(meta)
    np.testing.assert_allclose(transform @ [1, 2, 3, 1], [0, 4, 7, 1])
    with pytest.raises(ValueError):
        rua._optical_to_world({**meta, "axes": "opengl"})


class World:
    def __init__(self, joint):
        fields = []
        arms, specs = {}, {}
        for name in ("left", "right") if joint else ("arm",):
            if joint:
                fields.extend(
                    [dict(name=name + "_gripper", size=1), dict(name=name + "_arm", size=3)]
                )
            else:
                fields.extend(
                    [
                        dict(name=k, size=n)
                        for k, n in (("rotation", 3), ("translation", 3), ("gripper", 1))
                    ]
                )
            specs[name] = dict(
                dof=3,
                tcp_frame="ee",
                tcp_offset=[0.1, 0, 0],
                gripper=dict(open=1, close=0) if joint else dict(open=-1, close=1),
            )
            arms[name] = dict(
                ee_pose=[0, 0, 0, 1, 0, 0, 0],
                joint_positions=[0] * 3,
                gripper_position=1 if joint else [0.02, -0.02],
            )
        self.data = dict(
            action_spec=dict(
                fields=fields,
                dim=8 if joint else 7,
                low=-1.0,
                high=1.0,
                scale=1.0 if joint else [0.5] * 3 + [0.05] * 3 + [1],
                control_mode="joint_abs" if joint else "pose_delta",
                frame="world",
                rotation_rep="axis_angle",
            ),
            robot_spec=dict(arms=specs),
            robot_state=dict(arms=arms, frame="world"),
            done=False,
        )
        self.rows = []

    def state(self):
        return self.data

    def step(self, row):
        self.rows.append(row)
        if len(row) == 8:
            for i, name in enumerate(("left", "right")):
                arm = self.data["robot_state"]["arms"][name]
                arm["joint_positions"] = row[4 * i + 1 : 4 * i + 4]
                arm["ee_pose"][:3] = arm["joint_positions"]
        return self.data


def target(x, opening=1, q=(1, 0, 0, 0)):
    return SimpleNamespace(pose=SimpleNamespace(position=[x, 0, 0], quaternion=q), gripper=opening)


def test_scaled_delta_rotated_tcp_and_grasp():
    pytest.importorskip("scipy")
    world = World(False)
    controller = rua._Controller(world)
    controller.advance({"arm": target(0.125)})
    np.testing.assert_allclose(world.rows[-1], [0, 0, 0, 0.5, 0, 0, -1])
    controller.advance({"arm": target(0, 0, (2**-0.5, 0, 0, 2**-0.5))})
    np.testing.assert_allclose(world.rows[-1], [0, 0, 1, 0, -1, 0, 1], atol=1e-10)


def test_bimanual_fd_ik_and_stationary_hold():
    pytest.importorskip("scipy")
    world = World(True)
    controller = rua._Controller(world)
    controller.advance({"left": target(0.1, 0), "right": target(0.1)})
    assert world.rows == [[0, 0, 0, 0, 1, 0, 0, 0]]
    controller.advance({"left": target(0.2, 0), "right": target(0.1)})
    assert len(world.rows) == 5
    assert all(r[4:] == [1, 0, 0, 0] for r in world.rows)
    assert world.rows[-1][1] == pytest.approx(0.1, abs=0.001)
    controller.advance({"left": target(0.2), "right": target(0.1)})
    assert len(world.rows) == 6
    assert world.rows[-1][0] == 1


def test_mobile_control_rotates_both_deltas_and_locks_base():
    pytest.importorskip("scipy")
    world = World(False)
    spec = world.data["action_spec"]
    spec.update(dim=12, frame="base", scale=spec["scale"] + [1] * 5)
    spec["fields"].extend(
        [dict(name="base", size=4, neutral=[0] * 4), dict(name="mode", size=1, neutral=-1)]
    )
    world.data["robot_state"].update(base_pose=[2, 1, 0, 2**-0.5, 0, 0, 2**-0.5], base=[1] * 4)
    del world.data["robot_spec"]["arms"]["arm"]["tcp_offset"]
    controller = rua._Controller(world)
    q = [np.cos(0.1), np.sin(0.1), 0, 0]
    controller.advance({"arm": target(0.025, q=q)})
    np.testing.assert_allclose(
        world.rows[-1], [0, -0.4, 0, 0, -0.5, 0, -1, 0, 0, 0, 0, -1], atol=1e-10
    )


@pytest.mark.parametrize("opened", [[1, -1, 0], 1.0])
def test_multi_joint_hands_and_uncommanded_axes(opened):
    world = World(True)
    spec = world.data["action_spec"]
    del spec["scale"]
    for name, field in zip(("left", "right"), spec["fields"][::2], strict=True):
        field["size"] = 3
        arm = world.data["robot_spec"]["arms"][name]
        del arm["tcp_frame"]
        arm["gripper"] = dict(open=opened, close=[0, 0, 0])
        world.data["robot_state"]["arms"][name]["gripper_position"] = (
            np.broadcast_to(opened, 3) / 2
        ).tolist()
    spec.update(dim=18, low=[-1] * 17 + [0.2])
    spec["fields"].extend(
        [
            dict(name="waist", size=2),
            dict(name="head", size=1),
            dict(name="chassis", size=2, neutral=0),
            dict(name="unused", size=1),
        ]
    )
    world.data["observation_spec"] = dict(proprio_fields=spec["fields"][:-1])
    world.data["proprio"] = [0] * 12 + [0.7, -0.4, -0.3, 0.2, 0.5]
    controller = rua._Controller(world)
    assert controller.grips == dict(left=0.5, right=0.5)
    controller.advance(
        {name: SimpleNamespace(gripper=0.25, joints=[0.1] * 3) for name in controller.arms}
    )
    hand = (np.broadcast_to(opened, 3) / 4).tolist()
    assert world.rows[-1] == (hand + [0.1] * 3) * 2 + [0.7, -0.4, -0.3, 0, 0, 0.2]


def test_malformed_fields_still_fail():
    world = World(False)
    world.data["action_spec"]["dim"] += 1
    world.data["action_spec"]["scale"] = None
    with pytest.raises(ValueError, match="cover"):
        rua._Controller(world)
    world.data["action_spec"]["fields"].append(dict(name="gripper", size=1))
    with pytest.raises(ValueError, match="unique"):
        rua._Controller(world)


def chat_reply():
    call = {
        "id": "c1",
        "type": "function",
        "function": {"name": "capture_scene", "arguments": "{}"},
    }
    return {
        "id": "test",
        "model": "model",
        "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {"role": "assistant", "content": None, "tool_calls": [call]},
            }
        ],
    }


def test_official_depth_triangulation_and_submit(monkeypatch):
    pytest.importorskip("uni_robot_agent")
    pytest.importorskip("scipy")
    import base64

    from uni_robot_agent.tools.scene.geometry import project_pixels
    from uni_robot_agent.tools.scene.triangulation import triangulate

    from chamber.rollout import chamber_session
    from chamber.sdk.frames import frame_png

    monkeypatch.setitem(sys.modules, "chamber_session", chamber_session)
    world = World(False)
    matrix = np.eye(4)
    matrix[0, 3] = -1
    cameras = {}
    for name, convention, pose in [("a", "cam_to_world", np.eye(4)), ("b", "world_to_cam", matrix)]:
        cameras[name] = dict(
            axes="opencv",
            convention=convention,
            extrinsics=pose.tolist(),
            intrinsics=[[2, 0, 2], [0, 2, 2], [0, 0, 1]],
        )
    world.data.update(
        snapshot_id=1,
        executed_steps=0,
        done=False,
        submitted=False,
        cameras=list(cameras),
        cameras_meta=cameras,
        max_steps=20,
        info={},
        observation_spec={"control_hz": 20},
        depths={k: np.full((4, 4), 2, dtype=np.float32) for k in cameras},
    )
    png = base64.b64encode(frame_png(np.zeros((4, 4, 3), dtype=np.uint8))).decode()
    world.render = lambda inline: [
        dict(camera=k, snapshot_id=1, data_url="data:image/png;base64," + png) for k in cameras
    ]
    world.snapshot = world.state
    world.submit = lambda: world.data.update(submitted=True)
    backend = rua._Backend(world)
    frames = list(backend.capture().freeze().cameras.values())
    pixels = [[2, 2], [2, 1]]
    for camera, pixel in zip(frames, pixels, strict=True):
        np.testing.assert_allclose(project_pixels(camera, [pixel])["points_xyz"], [[0, 0, 2]])
    np.testing.assert_allclose(triangulate(frames, pixels)["point_xyz"], [0, 0, 2], atol=1e-10)
    assert backend.finish("completion_claimed", "success")["task_success"] is None
    assert world.data["submitted"]


@pytest.mark.parametrize(
    ("name", "arguments", "reason", "errors"),
    [
        ("locate", '{"snapshot_id": "scene"}', "tool_calls", 0),
        ("locate", "{}", "tool_calls", 1),
        ("locate", "{", "length", 1),
        ("locate", '{"snapshot_id": "scene"}', "length", 1),
        ("unknown", "{}", "tool_calls", 1),
    ],
)
def test_format_penalty_counts_at_most_once_per_turn(name, arguments, reason, errors):
    from chamber.rollout.skyrl_adapter import SkycapEpisode

    episode = SkycapEpisode()
    schema = {"type": "object", "required": ["snapshot_id"]}
    payload = {
        "messages": [{"role": "user", "content": "go"}],
        "tools": [{"type": "function", "function": {"name": "locate", "parameters": schema}}],
    }
    choice = chat_reply()["choices"][0]
    choice["message"]["tool_calls"][0]["function"].update(name=name, arguments=arguments)
    choice["finish_reason"] = reason
    rua._record(episode, payload, choice)
    assert episode.turns == 1 and episode.format_errors == errors


def test_messages_roundtrip():
    reply = rua._anthropic_reply(chat_reply())
    image = {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "xyz"},
    }
    body = {
        "system": [{"type": "text", "text": "robot"}],
        "messages": [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": reply["content"]},
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "c1", "content": [image]}],
            },
        ],
        "tools": [{"name": "capture_scene", "input_schema": {"type": "object"}}],
    }
    payload = rua._messages_to_chat(body)
    assert payload["messages"][2]["tool_calls"][0]["id"] == "c1"
    assert payload["messages"][-1]["tool_call_id"] == "c1"
    assert payload["messages"][-1]["content"][0]["image_url"]["url"].endswith(",xyz")
    assert payload["tools"][0]["function"]["parameters"] == {"type": "object"}
    events = list(rua._messages_stream(reply))
    assert "input_json_delta" in events[2] and "message_stop" in events[-1]
    assert reply["usage"] == {"input_tokens": 10, "output_tokens": 3}


@pytest.mark.parametrize("stream", [True, False])
def test_official_responses_codec(stream):
    pytest.importorskip("uni_robot_agent")
    from uni_robot_agent.provider.backends.aliyun.chat_completions import (
        AliyunChatCompletionsAdapter,
    )
    from uni_robot_agent.provider.protocols.messages import message_response

    codec = AliyunChatCompletionsAdapter()
    import base64

    from chamber.sdk.frames import frame_png

    png = frame_png(np.zeros((2, 2, 3), dtype=np.uint8))
    image = {
        "type": "input_image",
        "image_url": "data:image/png;base64," + base64.b64encode(png).decode(),
    }
    body = {
        "model": "model",
        "stream": stream,
        "instructions": "robot",
        "tools": [{"type": "function", "name": "capture_scene", "parameters": {"type": "object"}}],
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "go"}]},
            {"type": "function_call", "name": "capture_scene", "call_id": "c1", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": [image]},
        ],
    }
    encoded = codec.encode_request(body)
    last = encoded.body["messages"][-1]
    assert last["role"] == "tool" and last["tool_call_id"] == "c1"
    assert last["content"][0]["type"] == "image_url"
    decoded = codec.decode_response(json.dumps(chat_reply()).encode(), encoded.decode_state)
    assert b"function_call" in decoded.body
    assert (b"response.completed" in decoded.body) == stream
    reply = rua._anthropic_reply(chat_reply())
    assert message_response("".join(rua._messages_stream(reply)).encode()) == reply


def test_launch_isolated_and_guarded(monkeypatch, tmp_path):
    from chamber.rollout.skyrl_adapter import SkycapEpisode

    monkeypatch.setenv("OPENAI_API_KEY", "host-credential")
    proc = SimpleNamespace(returncode=0, wait=AsyncMock(return_value=0))
    start = AsyncMock(return_value=proc)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", start)
    killed = []
    monkeypatch.setattr("chamber.rollout.harness._kill_group", killed.append)
    bridge = SimpleNamespace(env=lambda: {"CHAMBER_SESSION_TOKEN": "scoped"}, token="scoped")
    asyncio.run(
        rua._launch(
            Path(sys.executable),
            "codex",
            tmp_path,
            bridge,
            ChamberSkycapConfig(),
            SkycapEpisode(),
            "http://localhost/v1",
            "model",
            asyncio.Event(),
        )
    )
    args = start.call_args.kwargs
    env = args["env"]
    assert "OPENAI_API_KEY" not in env and env["CHAMBER_SESSION_TOKEN"] == "scoped"
    assert Path(env["HOME"]) == args["cwd"] == tmp_path and args["start_new_session"]
    assert Path(env["TMPDIR"]).parent == tmp_path and env["CUDA_VISIBLE_DEVICES"] == ""
    guard = Path(env["PATH"].split(os.pathsep)[0])
    assert all((guard / name).resolve().name == "false" for name in ("pkill", "killall", "pgrep"))
    assert killed == [proc]


def test_tool_frame_replaces_initial_exposure():
    first = {"type": "image_url", "image_url": {"url": "data:image/png;base64,first"}}
    latest = {"type": "image_url", "image_url": {"url": "data:image/png;base64,latest"}}
    messages = [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": ""},
        {"role": "tool", "tool_call_id": "id", "content": [latest]},
    ]
    rua._camera_history(messages, [first], 1)
    assert first not in messages[0]["content"]
    assert messages[-1] == {"role": "tool", "tool_call_id": "id", "content": [latest]}


def test_nonreplayable_host_grade_and_gateway(monkeypatch, tmp_path):
    from aiohttp import ClientSession, web

    async def exercise():
        seen = []

        async def generate(request):
            assert request.headers["Authorization"] == "Bearer host-only"
            seen.append(await request.json())
            return web.json_response(chat_reply())

        app = web.Application()
        app.router.add_post("/t/session/v1/chat/completions", generate)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        obs = dict(action_dim=1, instruction="go", rgb=np.zeros((2, 2, 3), dtype=np.uint8))
        worker = SimpleNamespace(
            capabilities=SimpleNamespace(extra={"replayable": False}),
            reset=AsyncMock(return_value=obs),
            verify=AsyncMock(return_value=VerifyResult(success=True, reward=0.75)),
        )

        async def launch(
            python, runtime, workspace, bridge, cfg, episode, endpoint, model, limit, startup
        ):
            async with ClientSession() as session:
                messages = [
                    {"role": "system", "content": "one"},
                    {"role": "system", "content": "two"},
                    {"role": "user", "content": "go"},
                ]
                async with session.post(
                    endpoint + "/chat/completions",
                    json={
                        "messages": messages,
                        "tools": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "capture_scene",
                                    "parameters": {"type": "object"},
                                },
                            }
                        ],
                    },
                ) as res:
                    assert await res.json() == chat_reply()
            assert bridge.submitted is None
            worker.verify.assert_not_awaited()
            episode.harness_exit_code = 0

        monkeypatch.setattr(rua, "_launch", launch)
        monkeypatch.setattr(rua, "_install", lambda runtime: Path(sys.executable))
        try:
            result = await rua.run_open_rua_episode(
                worker,
                RolloutRequest(tmp_path, seed=1),
                cfg=ChamberSkycapConfig(harness="open-rua"),
                model="model",
                cache_salt="salt",
                base_url=f"http://127.0.0.1:{runner.addresses[0][1]}/t/session/v1",
                api_key="host-only",
            )
        finally:
            await runner.cleanup()
        worker.reset.assert_awaited_once()
        worker.verify.assert_awaited_once()
        assert result.submitted and result.reward == 0.75 and result.turns == 1
        assert result.stop_reason == "complete" and result.metrics()["exit_code"] == 0
        assert not os.path.exists(result.workspace)
        assert seen[0]["messages"][0]["content"] == "one\n\ntwo"
        assert seen[0]["messages"][1]["content"][-1]["type"] == "image_url"
        assert seen[0]["cache_salt"] == "salt" and "capture_scene" in str(
            result.messages[-1]["content"]
        )

    asyncio.run(exercise())


def _grade_worker():
    obs = dict(action_dim=1, instruction="go", rgb=np.zeros((2, 2, 3), dtype=np.uint8))
    return SimpleNamespace(
        capabilities=SimpleNamespace(extra={"replayable": False}),
        reset=AsyncMock(return_value=obs),
        verify=AsyncMock(
            return_value=VerifyResult(
                success=True,
                reward=0.75,
                breakdown={"raw_score": 0.8},
                native_scores={"placed": True},
            )
        ),
    )


@pytest.mark.parametrize("turns,grade_fails", [(0, False), (1, False), (2, False), (1, True)])
def test_crashed_child_is_an_error_even_after_the_last_turn(
    monkeypatch, tmp_path, turns, grade_fails
):
    from chamber.cli.checkpoint import Checkpoint
    from chamber.cli.rollout import _harness_summary, _record_result
    from chamber.scoring import read_records
    from tests.unit.test_native_adapter import make_slider_suite

    spawn = HarnessStart.spawn

    async def failing_child(self, episode, python, script, **kwargs):
        episode.turns = turns
        episode.messages = [{"content": "private transcript"}]
        command = "import sys; print('private log', file=sys.stderr); sys.exit(75)"
        return await spawn(self, episode, python, "-c", command, **kwargs)

    monkeypatch.setattr(rua, "_install", lambda runtime: Path(sys.executable))
    monkeypatch.setattr(HarnessStart, "spawn", failing_child)
    worker = _grade_worker()
    if grade_fails:
        worker.verify.side_effect = RuntimeError("no verdict")
    request = RolloutRequest(make_slider_suite(tmp_path) / "slide-a", seed=0)
    checkpoint = Checkpoint({"out": tmp_path, "policy": "open-rua"}, [request])
    started = time.monotonic()
    with pytest.raises(HarnessExitError, match="exit code 75") as caught:
        asyncio.run(
            rua.run_open_rua_episode(
                worker,
                request,
                cfg=ChamberSkycapConfig(harness="open-rua", max_turns=2),
                model="model",
                base_url="http://127.0.0.1/v1",
                api_key="host-only",
            )
        )
    assert worker.verify.await_count == int(turns > 0)
    result = _record_result({"checkpoint": checkpoint}, request, None, caught.value, started)
    summary = _harness_summary([result], 1)
    assert summary["failed_episodes"] == 1 and summary["completed"] == 0
    (failure,) = summary["failed"]
    (row,) = read_records(checkpoint.path)
    assert failure["status"] == row["status"] == "error"
    assert row["error_type"] == "HarnessExitError"
    assert not row["success"] and row["reward"] == 0.0 and not row["native_scores"]
    for details in (failure["error_info"], row):
        assert details["exit_code"] == 75
        assert details["error_kind"] == "infra_error"
        assert details["stop_reason"] == "harness_crash"
        serialized = json.dumps(details)
        for sentinel in ("private transcript", "private log", "host-only"):
            assert sentinel not in serialized
        if turns and not grade_fails:
            assert details["verifier"] == {
                "success": True,
                "reward": 0.75,
                "breakdown": {"raw_score": 0.8},
                "native_scores": {"placed": True},
            }
        else:
            assert "verifier" not in details


@pytest.mark.parametrize(
    "reason,code,error",
    [
        ("complete", 0, None),
        ("max_turns", -signal.SIGUSR1, None),
        ("max_tokens", -signal.SIGUSR1, None),
        ("agent_timeout", -signal.SIGINT, None),
        ("context_length", -signal.SIGINT, None),
        ("callback_timeout", -signal.SIGINT, TimeoutError),
        ("model_error", 1, PolicyError),
    ],
)
def test_host_stops_remain_distinct_from_crashes(monkeypatch, tmp_path, reason, code, error):
    from chamber.cli.checkpoint import _outcome

    async def launch(
        python, runtime, workspace, bridge, cfg, episode, endpoint, model, limit, startup
    ):
        episode.turns = cfg.max_turns
        episode.harness_exit_code = code
        episode.stop_reason = reason
        if reason != "complete":
            limit.set()

    monkeypatch.setattr(rua, "_install", lambda runtime: Path(sys.executable))
    monkeypatch.setattr(rua, "_launch", launch)
    worker = _grade_worker()
    run = rua.run_open_rua_episode(
        worker,
        RolloutRequest(tmp_path, seed=1),
        cfg=ChamberSkycapConfig(harness="open-rua"),
        model="model",
        base_url="http://127.0.0.1/v1",
        api_key=None,
    )
    if error is None:
        episode = asyncio.run(run)
        outcome = _outcome(episode, None)
        assert episode.success and outcome["error_kind"] is None
        worker.verify.assert_awaited_once()
    else:
        with pytest.raises(error) as caught:
            asyncio.run(run)
        assert not isinstance(caught.value, HarnessExitError)
        outcome = _outcome(None, caught.value)
        assert outcome["error_kind"] == "infra_error"
        worker.verify.assert_not_awaited()
    assert outcome["exit_code"] == code
    assert outcome["stop_reason"] == ("max_turns" if reason == "complete" else reason)
