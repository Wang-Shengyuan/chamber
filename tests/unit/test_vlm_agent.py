"""Unit tests for `chamber.agents`: context budget, backends, MCP bridge, agent loop."""

import asyncio
import base64
import copy
import io
import json
from pathlib import Path
from typing import Any

import pytest
from harbor.models.agent.context import AgentContext

from chamber.agents.backends import (
    DummyPixelSolverVLMBackend,
    OpenAICompatibleVLMBackend,
    ScriptedVLMBackend,
    VLMBackendError,
    VLMResponse,
    VLMToolCall,
    load_backend,
    locate_colors,
    parse_openai_response,
)
from chamber.agents.context import (
    PNG_DATA_URL_PREFIX,
    STEP_KEY,
    ContextBudget,
    count_images,
    image_block,
    select_kept_images,
    text_block,
)
from chamber.agents.mcp_bridge import (
    HEREDOC_DELIMITER,
    ExecMcpTransport,
    McpBridge,
    McpBridgeError,
    McpToolResult,
    build_exec_command,
    parse_responses,
)
from chamber.agents.vlm import TRAJECTORY_NAME, EmbodiedVLMAgent
from chamber.runtime.client import WorldClientError
from chamber.runtime.dummy import DummyWorld
from chamber.runtime.mcp import TOOLS, McpProxy
from chamber.runtime.mcp import run as mcp_run
from chamber.runtime.world import Action, ObserveRequest, WorldError

# --------------------------------------------------------------------------- helpers


def _history(n_images: int) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [{"role": "system", "content": "sys"}]
    for step in range(n_images):
        msgs.append(
            {
                "role": "assistant",
                "content": f"turn {step}",
                "tool_calls": [
                    {
                        "id": f"c{step}",
                        "type": "function",
                        "function": {"name": "world_act", "arguments": "{}"},
                    }
                ],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": f"c{step}", "content": f"result {step}"})
        msgs.append(
            {
                "role": "user",
                "content": [text_block(f"frame {step}"), image_block(f"IMG{step}", step)],
            }
        )
    return msgs


def _image_urls(msgs: list[dict[str, Any]]) -> list[str]:
    return [
        b["image_url"]["url"]
        for m in msgs
        if isinstance(m.get("content"), list)
        for b in m["content"]
        if b.get("type") == "image_url"
    ]


def _texts(msgs: list[dict[str, Any]]) -> list[str]:
    out = []
    for m in msgs:
        c = m.get("content")
        if isinstance(c, str):
            out.append(c)
        elif isinstance(c, list):
            out += [b["text"] for b in c if b.get("type") == "text"]
    return out


class FakeProxyEnvironment:
    """Duck-typed Harbor environment: `exec()` feeds the heredoc into an in-process proxy.

    Wraps a real `DummyWorld` through `McpProxy` with a fake client, so the
    agent loop is exercised end to end without subprocesses.
    """

    def __init__(self, world: DummyWorld, fail_tools: set[str] | None = None) -> None:
        self.world = world
        self.commands: list[str] = []
        self.fail_tools = fail_tools or set()
        self.proxy = McpProxy(_InProcessClient(world))

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        self.commands.append(command)
        body = command.split(f"<<'{HEREDOC_DELIMITER}'\n", 1)[1].split(f"\n{HEREDOC_DELIMITER}\n")[
            0
        ]
        lines = []
        for line in body.splitlines():
            msg = json.loads(line)
            if msg.get("method") == "tools/call" and msg["params"]["name"] in self.fail_tools:
                msg["params"]["name"] = "__fail__" + msg["params"]["name"]
            lines.append(json.dumps(msg))
        stdin, stdout = io.BytesIO(("\n".join(lines) + "\n").encode()), io.BytesIO()
        mcp_run(stdin, stdout, self.proxy)  # The real stdio loop, EOF-terminated.
        return _Exec("noise line before protocol\n" + stdout.getvalue().decode(), "", 0)


class _Exec:
    def __init__(self, stdout: str, stderr: str, return_code: int) -> None:
        self.stdout, self.stderr, self.return_code = stdout, stderr, return_code


class _InProcessClient:
    """Mimics `WorldClient`: world errors surface as `WorldClientError` (HTTP 4xx)."""

    def __init__(self, world: DummyWorld) -> None:
        self.world = world

    def _wrap(self, fn, *args):
        try:
            return fn(*args)
        except WorldError as exc:
            raise WorldClientError(400, str(exc)) from None

    def spec(self):
        return self.world.spec()

    def observe(self, cameras=None):
        return self._wrap(self.world.observe, ObserveRequest(cameras=cameras))

    def act(self, tool, args=None, hold_seconds=None):
        action = Action(tool=tool, args=args or {}, hold_seconds=hold_seconds)
        return self._wrap(self.world.act, action)

    def hold(self, seconds):
        return self._wrap(self.world.act, Action(tool="hold", args={"seconds": seconds}))

    def finish(self):
        return self.world.finish()


def _agent(tmp_path: Path, backend: Any, **kwargs: Any) -> EmbodiedVLMAgent:
    return EmbodiedVLMAgent(logs_dir=tmp_path / "agent", backend=backend, **kwargs)


def _world(tmp_path: Path, seed: int = 4) -> DummyWorld:
    return DummyWorld(seed=seed, artifacts_dir=tmp_path / "artifacts", max_steps=30)


def _record(tmp_path: Path) -> dict[str, Any]:
    return json.loads((tmp_path / "artifacts" / "episode_record.json").read_text())


# ---------------------------------------------------------------------- context budget


@pytest.mark.parametrize("n", [0, 1, 3, 4, 5, 9])
@pytest.mark.parametrize("keep_first", [True, False])
def test_budget_caps_images_and_preserves_text(n: int, keep_first: bool) -> None:
    msgs = _history(n)
    original = copy.deepcopy(msgs)
    out, stats = ContextBudget(4, keep_first_image=keep_first).render(msgs)
    assert msgs == original  # Caller list is never mutated.
    urls = _image_urls(out)
    assert len(urls) == min(n, 4) == stats.images_kept
    assert stats.images_total == n and stats.images_evicted == max(n - 4, 0)
    # Text and tool-call history is fully preserved.
    for i in range(n):
        assert f"frame {i}" in _texts(out) and f"result {i}" in _texts(out)
    assert [m.get("tool_calls") for m in out] == [m.get("tool_calls") for m in original]
    assert all(
        STEP_KEY not in b for m in out if isinstance(m["content"], list) for b in m["content"]
    )


def test_budget_keep_first_image_policy() -> None:
    msgs = _history(8)
    kept_first, _ = ContextBudget(3, keep_first_image=True).render(msgs)
    assert _image_urls(kept_first) == [PNG_DATA_URL_PREFIX + f"IMG{i}" for i in (0, 6, 7)]
    recent, _ = ContextBudget(3, keep_first_image=False).render(msgs)
    assert _image_urls(recent) == [PNG_DATA_URL_PREFIX + f"IMG{i}" for i in (5, 6, 7)]
    placeholders = [t for t in _texts(kept_first) if t.startswith("[image omitted")]
    assert placeholders == [f"[image omitted due to context budget: step {i}]" for i in range(1, 6)]


def test_budget_edge_cases() -> None:
    assert select_kept_images(5, 0, True) == set()
    assert select_kept_images(5, 1, True) == {4}  # Budget 1 keeps the latest frame.
    assert select_kept_images(2, 4, True) == {0, 1}
    out, stats = ContextBudget(0).render(_history(2))
    assert count_images(out) == 0 and stats.images_evicted == 2
    msgs = [{"role": "user", "content": [image_block("A"), image_block("B")]}]
    out, _ = ContextBudget(1).render(msgs)
    assert _texts(out) == ["[image omitted due to context budget: image 0]"]
    with pytest.raises(ValueError):
        ContextBudget(-1)


# ---------------------------------------------------------------------- OpenAI backend


def test_openai_payload_and_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_VLM_KEY", "sk-test")
    seen: dict[str, Any] = {}

    def post(url, headers, body, timeout):
        seen.update(url=url, headers=headers, body=body, timeout=timeout)
        return {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": "moving",
                        "tool_calls": [
                            {
                                "id": "call_a",
                                "type": "function",
                                "function": {
                                    "name": "world_act",
                                    "arguments": '{"tool": "move", "args": {"direction": "up"}}',
                                },
                            },
                            {"id": "call_b", "function": {"name": "world_act", "arguments": "{x"}},
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 7},
        }

    backend = OpenAICompatibleVLMBackend(
        "gpt-4o",
        base_url="http://vlm.local/v1/",
        api_key_env="MY_VLM_KEY",
        post_json=post,
        max_tokens=256,
    )
    messages = [{"role": "user", "content": [text_block("hi"), image_block("QUJD", 0)]}]
    resp = asyncio.run(backend.complete(messages, TOOLS))
    assert seen["url"] == "http://vlm.local/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer sk-test"
    body = seen["body"]
    assert body["model"] == "gpt-4o" and body["max_tokens"] == 256 and body["temperature"] == 0.0
    assert body["messages"][0]["content"][1]["image_url"]["url"] == "data:image/png;base64,QUJD"
    fn_names = [t["function"]["name"] for t in body["tools"]]
    assert fn_names == [t["name"] for t in TOOLS] and body["tool_choice"] == "auto"
    assert body["tools"][2]["function"]["parameters"]["required"] == ["tool"]
    assert resp.text == "moving" and (resp.prompt_tokens, resp.completion_tokens) == (120, 7)
    good, bad = resp.tool_calls
    assert good.name == "world_act" and good.arguments["args"] == {"direction": "up"}
    assert good.id == "call_a" and good.parse_error is None
    assert bad.parse_error and bad.to_openai()["function"]["arguments"] == "{x"


def test_openai_errors_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    with pytest.raises(VLMBackendError, match="No API key"):
        asyncio.run(OpenAICompatibleVLMBackend("gpt-4o").complete([], []))

    attempts = []

    def flaky(url, headers, body, timeout):
        attempts.append(1)
        if len(attempts) < 3:
            raise VLMBackendError("busy", 503)
        return {"choices": [{"message": {"content": "ok"}}]}

    backend = OpenAICompatibleVLMBackend(
        "m", base_url="http://x/v1", post_json=flaky, retry_backoff_sec=0
    )
    assert asyncio.run(backend.complete([], [])).text == "ok" and len(attempts) == 3
    assert "tools" not in backend.build_payload([], [])
    assert "Authorization" not in backend.headers()

    def unauthorized(url, headers, body, timeout):
        attempts.append(1)
        raise VLMBackendError("bad key", 401)

    attempts.clear()
    backend = OpenAICompatibleVLMBackend("m", base_url="http://x/v1", post_json=unauthorized)
    with pytest.raises(VLMBackendError, match="401"):
        asyncio.run(backend.complete([], []))
    assert len(attempts) == 1  # 4xx auth errors are not retried.

    backend = OpenAICompatibleVLMBackend(
        "m", base_url="http://x/v1", post_json=lambda *a: {"error": {"message": "nope"}}
    )
    with pytest.raises(VLMBackendError, match="nope"):
        asyncio.run(backend.complete([], []))
    with pytest.raises(VLMBackendError, match="no choices"):
        parse_openai_response({"choices": []})


def test_load_backend_specs() -> None:
    assert isinstance(load_backend("mock_dummy_solver"), DummyPixelSolverVLMBackend)
    assert isinstance(load_backend("scripted", script=[]), ScriptedVLMBackend)
    assert isinstance(
        load_backend("chamber.agents.backends:DummyPixelSolverVLMBackend"),
        DummyPixelSolverVLMBackend,
    )
    custom = ScriptedVLMBackend([])
    assert load_backend(custom) is custom
    with pytest.raises(ValueError, match="Unknown VLM backend"):
        load_backend("nope")


def test_pixel_solver_reads_dummy_world_png(tmp_path: Path) -> None:
    world = _world(tmp_path)
    png = world.render_png()
    found = locate_colors(png, {"agent": (220, 40, 40), "goal": (40, 170, 70)})
    gx, gy = world.goal
    cell = world.cell_px
    assert found["agent"] == pytest.approx((cell / 2 - 0.5, cell / 2 - 0.5))
    assert found["goal"] == pytest.approx((gx * cell + cell / 2 - 0.5, gy * cell + cell / 2 - 0.5))
    solver = DummyPixelSolverVLMBackend()
    b64 = base64.b64encode(png).decode()
    resp = asyncio.run(solver.complete([{"role": "user", "content": [image_block(b64)]}], []))
    expected = "right" if gx > 0 else "down"
    assert resp.tool_calls[0].arguments == {"tool": "move", "args": {"direction": expected}}
    resp = asyncio.run(solver.complete([{"role": "user", "content": "no image"}], []))
    assert resp.tool_calls[0].name == "world_observe"


# ---------------------------------------------------------------------- MCP bridge


def test_exec_command_and_response_parsing() -> None:
    lines = ['{"jsonrpc":"2.0","id":1,"method":"ping"}']
    cmd = build_exec_command("chamber-mcp-stdio", 9000, lines)
    assert f"chamber-mcp-stdio --port 9000 2>\"$_chamber_err\" <<'{HEREDOC_DELIMITER}'" in cmd
    assert lines[0] in cmd.splitlines()
    with pytest.raises(ValueError):
        build_exec_command("chamber-mcp-stdio", None, [HEREDOC_DELIMITER])
    parsed = parse_responses('junk\n{"jsonrpc":"2.0","id":2,"result":{}}\n{bad\n')
    assert parsed == {2: {"jsonrpc": "2.0", "id": 2, "result": {}}}
    result = McpToolResult.from_result(
        {
            "content": [
                text_block('{"step": 3}'),
                {"type": "image", "data": "AAA", "mimeType": "image/png"},
            ],
            "isError": False,
        }
    )
    assert result.images_png_b64 == ["AAA"] and result.json_payload() == {"step": 3}


def test_exec_transport_errors() -> None:
    class Env:
        def __init__(self, stdout: str, rc: int) -> None:
            self.stdout, self.rc = stdout, rc

        async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
            return _Exec(self.stdout, "chamber-mcp-stdio: not found", self.rc)

    bridge = McpBridge(ExecMcpTransport(Env("", 127), world_port=1))
    with pytest.raises(McpBridgeError, match="return_code=127.*not found"):
        asyncio.run(bridge.list_tools())
    err = "\n".join(
        json.dumps(m)
        for m in (
            {"jsonrpc": "2.0", "id": 1, "result": {}},
            {"jsonrpc": "2.0", "id": 2, "error": {"code": -32602, "message": "Unknown tool: x"}},
        )
    )
    bridge = McpBridge(ExecMcpTransport(Env(err, 0)))
    with pytest.raises(McpBridgeError, match="-32602"):
        asyncio.run(bridge.call_tool("x"))


# ---------------------------------------------------------------------- agent loop


def test_agent_solves_dummy_world_over_exec_bridge(tmp_path: Path) -> None:
    world = _world(tmp_path)
    env = FakeProxyEnvironment(world)
    agent = _agent(tmp_path, "mock_dummy_solver", max_images_in_context=3)
    ctx = AgentContext()
    asyncio.run(agent.setup(env))
    asyncio.run(agent.run("Reach the goal.", env, ctx))
    record = _record(tmp_path)
    assert record["metrics"]["reached_goal"] is True and record["metrics"]["success"] == 1.0
    traj = json.loads((tmp_path / "agent" / TRAJECTORY_NAME).read_text())
    assert traj["finished"] and not traj["auto_finished"] and traj["stop_reason"] == "world_finish"
    distance = sum(world.goal)
    assert len(traj["turns"]) == distance + 1  # One move per turn, then world_finish.
    assert all(t["context"]["images_kept"] <= 3 for t in traj["turns"])
    assert traj["totals"]["max_images_evicted"] == max(distance + 1 - 3, 0)
    assert ctx.n_input_tokens == traj["totals"]["prompt_tokens"] > 0
    assert ctx.n_output_tokens == 12 * len(traj["turns"])
    assert ctx.metadata["finished"] is True and ctx.metadata["turns"] == len(traj["turns"])
    assert ctx.metadata["trajectory_path"].endswith(TRAJECTORY_NAME)
    # Every MCP call is one exec carrying a full initialize + call batch.
    assert traj["n_mcp_execs"] == len(env.commands) == 3 + distance + 1
    assert all('"method":"initialize"' in c for c in env.commands)


def test_agent_auto_finishes_on_max_turns(tmp_path: Path) -> None:
    env = FakeProxyEnvironment(_world(tmp_path))
    hold = VLMResponse(
        text="wait",
        tool_calls=[VLMToolCall("world_hold", {"seconds": 0.5}, id="h")],
        prompt_tokens=10,
        completion_tokens=2,
    )
    agent = _agent(tmp_path, ScriptedVLMBackend([hold] * 10), max_turns=3)
    ctx = AgentContext()
    asyncio.run(agent.run("Reach the goal.", env, ctx))
    traj = agent.trajectory
    assert traj["stop_reason"] == "max_turns" and traj["auto_finished"] and traj["finished"]
    record = _record(tmp_path)
    assert record["total_steps"] == 3 and record["metrics"]["success"] == 0.0
    assert (ctx.n_input_tokens, ctx.n_output_tokens) == (30, 6)


def test_agent_recovers_from_tool_errors(tmp_path: Path) -> None:
    env = FakeProxyEnvironment(_world(tmp_path), fail_tools={"world_hold"})
    script = [
        VLMResponse("bad args", [VLMToolCall("world_act", {"tool": "fly"}, id="a")]),
        VLMResponse("unknown", [VLMToolCall("teleport", {}, id="b")]),
        VLMResponse("broken json", [VLMToolCall("world_act", id="c", parse_error="bad json")]),
        VLMResponse("server fail", [VLMToolCall("world_hold", {"seconds": 1}, id="d")]),
        VLMResponse(
            "recover", [VLMToolCall("world_act", {"tool": "move", "args": {"dx": 1}}, id="e")]
        ),
        VLMResponse("finish", [VLMToolCall("world_finish", {}, id="f")]),
    ]
    backend = ScriptedVLMBackend(script)
    agent = _agent(tmp_path, backend)
    asyncio.run(agent.run("Reach the goal.", env, AgentContext()))
    traj = agent.trajectory
    assert traj["totals"]["tool_errors"] == 4 and traj["stop_reason"] == "world_finish"
    assert not traj["auto_finished"] and _record(tmp_path)["total_steps"] == 1
    # The model saw each error as a tool message.
    last_messages = backend.calls[-1][0]
    tool_msgs = [m for m in last_messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["a", "b", "c", "d", "e"]
    assert all(m["content"].startswith("ERROR: ") for m in tool_msgs[:4])
    assert "Unknown tool 'teleport'" in tool_msgs[1]["content"]
    assert "image(s) in the next message" in tool_msgs[4]["content"]


def test_agent_no_tool_calls_and_backend_error_still_finish(tmp_path: Path) -> None:
    env = FakeProxyEnvironment(_world(tmp_path))
    agent = _agent(tmp_path, ScriptedVLMBackend([VLMResponse("I give up")]))
    asyncio.run(agent.run("x", env, AgentContext()))
    assert agent.trajectory["stop_reason"] == "no_tool_calls" and agent.trajectory["auto_finished"]
    assert _record(tmp_path)["finished"] is True

    env = FakeProxyEnvironment(_world(tmp_path / "b"))
    agent = _agent(tmp_path / "b", ScriptedVLMBackend([VLMBackendError("down", 500)]))
    ctx = AgentContext()
    asyncio.run(agent.run("x", env, ctx))
    assert ctx.metadata["stop_reason"] == "backend_error" and ctx.metadata["finished"]
    assert "down" in agent.trajectory["error"]
    assert (tmp_path / "b" / "artifacts" / "episode_record.json").exists()


def test_agent_initial_prompt_and_config(tmp_path: Path) -> None:
    env = FakeProxyEnvironment(_world(tmp_path))
    backend = ScriptedVLMBackend([])
    agent = _agent(tmp_path, backend, world_port=9123)
    asyncio.run(agent.run("Do the thing.", env, AgentContext()))
    messages, tools = backend.calls[0]
    assert messages[0]["role"] == "system"
    first = messages[1]["content"]
    assert "Do the thing." in first[0]["text"] and "world_id" in first[1]["text"]
    assert first[-1]["image_url"]["url"].startswith(PNG_DATA_URL_PREFIX)
    assert [t["name"] for t in tools] == [t["name"] for t in TOOLS]
    assert "--port 9123" in env.commands[0]
    assert agent.name() == "chamber-vlm" and agent.version() == "0.1.0"


def test_agent_openai_wiring(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ALT_KEY", "k")
    agent = EmbodiedVLMAgent(
        logs_dir=tmp_path,
        model="gpt-4.1-mini",
        api_key_env="ALT_KEY",
        base_url="http://vlm:8000/v1",
        max_tokens=64,
    )
    backend = agent.backend
    assert isinstance(backend, OpenAICompatibleVLMBackend)
    assert (backend.model, backend.base_url, backend.api_key, backend.max_tokens) == (
        "gpt-4.1-mini",
        "http://vlm:8000/v1",
        "k",
        64,
    )
    with pytest.raises(ValueError):
        EmbodiedVLMAgent(logs_dir=tmp_path, max_turns=0)


def test_scripted_backend_accepts_json_script() -> None:
    from chamber.agents.backends import load_backend

    backend = load_backend(
        "scripted",
        script=[{"text": "go", "tool_calls": [{"name": "world_act", "arguments": {"tool": "x"}}]}],
    )
    first = asyncio.run(backend.complete([], []))
    assert first.text == "go" and first.tool_calls[0].name == "world_act"
    assert first.tool_calls[0].arguments == {"tool": "x"} and first.tool_calls[0].id == "call_0_0"
    assert asyncio.run(backend.complete([], [])).tool_calls == []
