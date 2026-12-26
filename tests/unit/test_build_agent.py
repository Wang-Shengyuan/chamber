"""Unit tests for `ChamberBuildAgent`: tool loop, sandbox tools, trajectory, context."""

import asyncio
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from harbor.models.agent.context import AgentContext

from chamber.agents.backends import (
    OpenAICompatibleVLMBackend,
    RequestLedger,
    ScriptedVLMBackend,
    VLMBackendError,
    VLMBudgetExceededError,
    VLMResponse,
    VLMToolCall,
)
from chamber.agents.build_agent import (
    MAX_WRITE_BYTES,
    TOOLS,
    TRAJECTORY_NAME,
    ChamberBuildAgent,
    truncate_middle,
)


class _Exec:
    def __init__(self, stdout: str, stderr: str, return_code: int) -> None:
        self.stdout, self.stderr, self.return_code = stdout, stderr, return_code


class LocalExecEnvironment:
    """Duck-typed Harbor environment: `exec()` runs bash locally in a scratch dir."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.calls: list[dict[str, Any]] = []

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        self.calls.append({"command": command, "cwd": cwd, "timeout_sec": timeout_sec})
        proc = subprocess.run(
            ["bash", "-c", command],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        return _Exec(proc.stdout, proc.stderr, proc.returncode)


def _call(name: str, i: int, **arguments: Any) -> VLMToolCall:
    return VLMToolCall(name=name, arguments=arguments, id=f"c{i}")


def _resp(*calls: VLMToolCall, text: str | None = None) -> VLMResponse:
    return VLMResponse(text=text, tool_calls=list(calls), prompt_tokens=100, completion_tokens=20)


def _agent(tmp_path: Path, backend: Any, **kwargs: Any) -> ChamberBuildAgent:
    work = tmp_path / "app"
    work.mkdir(exist_ok=True)
    return ChamberBuildAgent(
        logs_dir=tmp_path / "agent", backend=backend, workdir=str(work), **kwargs
    )


def _traj(tmp_path: Path) -> dict[str, Any]:
    return json.loads((tmp_path / "agent" / TRAJECTORY_NAME).read_text())


def test_tools_schema() -> None:
    assert [t["name"] for t in TOOLS] == ["read_file", "write_file", "run_command", "finish"]
    for tool in TOOLS:
        assert tool["inputSchema"]["type"] == "object" and tool["inputSchema"]["required"]


def test_build_loop_writes_runs_and_finishes(tmp_path: Path) -> None:
    spec = tmp_path / "spec.yaml"
    spec.write_text("bbox: [60, 40, 50]\n")
    script = "import pathlib\npathlib.Path('output').mkdir(exist_ok=True)\n"
    script += "pathlib.Path('output/bracket.stl').write_text('solid x\\nendsolid x\\n')\n"
    script += "print('built é')\n"  # Non-ASCII survives the base64 heredoc.
    backend = ScriptedVLMBackend(
        [
            _resp(_call("read_file", 0, path=str(spec)), text="Reading the spec."),
            _resp(_call("write_file", 1, path="build.py", content=script)),
            _resp(_call("run_command", 2, command="python3 build.py && ls output")),
            _resp(_call("finish", 3, summary="bracket saved")),
        ]
    )
    env = LocalExecEnvironment(tmp_path)
    agent = _agent(tmp_path, backend, max_turns=10)
    ctx = AgentContext()
    asyncio.run(agent.setup(env))
    asyncio.run(agent.run("Model the bracket.", env, ctx))

    assert (tmp_path / "app" / "build.py").read_text() == script
    assert (tmp_path / "app" / "output" / "bracket.stl").is_file()
    traj = _traj(tmp_path)
    assert traj["finished"] and traj["stop_reason"] == "finish"
    assert traj["finish_summary"] == "bracket saved"
    assert len(traj["turns"]) == 4 and len(backend.calls) == 4
    results = [t["tool_results"][0] for t in traj["turns"]]
    assert "bbox: [60, 40, 50]" in results[0]["text"] and not results[0]["is_error"]
    assert results[1]["text"].startswith(f"wrote {len(script.encode())} bytes")
    assert "exit_code: 0" in results[2]["text"] and "built é" in results[2]["text"]
    assert "bracket.stl" in results[2]["text"]
    assert traj["totals"] == {
        "prompt_tokens": 400,
        "completion_tokens": 80,
        "tool_calls": 4,
        "tool_errors": 0,
        "api_requests": None,  # Scripted backends send no HTTP requests.
    }
    # The model saw the tool results in OpenAI format, ids paired with calls.
    last_msgs, tools = backend.calls[-1]
    assert [t["name"] for t in tools] == [t["name"] for t in TOOLS]
    tool_msgs = [m for m in last_msgs if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["c0", "c1", "c2"]
    assert last_msgs[0]["role"] == "system" and "Model the bracket." in last_msgs[1]["content"]
    assert traj["messages"][-1]["role"] == "tool"  # Full conversation saved.
    assert ctx.n_input_tokens == 400 and ctx.n_output_tokens == 80
    assert ctx.metadata["agent"] == "chamber-build" and ctx.metadata["finished"] is True
    assert ctx.metadata["trajectory_path"].endswith(TRAJECTORY_NAME)
    assert all(c["cwd"] == str(tmp_path / "app") for c in env.calls)


def test_tool_errors_are_observations(tmp_path: Path) -> None:
    bad = VLMToolCall(name="run_command", id="bad", parse_error="Invalid JSON arguments: x")
    backend = ScriptedVLMBackend(
        [
            _resp(
                _call("read_file", 0, path="missing.txt"),
                _call("nope", 1),
                bad,
                _call("run_command", 2, command="echo out; echo err >&2; exit 3"),
                _call("write_file", 3, path="x.txt"),
                _call("run_command", 4, command=""),
            ),
        ]
    )
    env = LocalExecEnvironment(tmp_path)
    agent = _agent(tmp_path, backend, max_turns=3)
    asyncio.run(agent.run("x", env, AgentContext()))
    traj = _traj(tmp_path)
    res = traj["turns"][0]["tool_results"]
    assert all(r["is_error"] for r in res) and traj["totals"]["tool_errors"] == 6
    assert "read_file failed" in res[0]["text"]
    assert "Unknown tool 'nope'" in res[1]["text"]
    assert "Invalid JSON" in res[2]["text"]
    assert "exit_code: 3" in res[3]["text"] and "out" in res[3]["text"] and "err" in res[3]["text"]
    assert "needs string" in res[4]["text"] and "non-empty" in res[5]["text"]
    # Script exhausted: a text-only reply gets one nudge, a second one ends the loop.
    assert traj["stop_reason"] == "no_tool_calls" and len(traj["turns"]) == 3
    assert not traj["finished"]


def test_max_turns_timeout_clamp_and_write_cap(tmp_path: Path) -> None:
    calls = [_call("run_command", i, command="true", timeout_sec=99999) for i in range(5)]
    huge = "x" * (MAX_WRITE_BYTES + 1)
    backend = ScriptedVLMBackend(
        [_resp(_call("write_file", 9, path="big.txt", content=huge))] + [_resp(c) for c in calls]
    )
    env = LocalExecEnvironment(tmp_path)
    agent = _agent(tmp_path, backend, max_turns=3, max_command_timeout_sec=120)
    asyncio.run(agent.run("x", env, AgentContext()))
    traj = _traj(tmp_path)
    assert traj["stop_reason"] == "max_turns" and len(traj["turns"]) == 3
    assert "too large" in traj["turns"][0]["tool_results"][0]["text"]
    assert not (tmp_path / "app" / "big.txt").exists()
    assert [c["timeout_sec"] for c in env.calls] == [120, 120]


def test_backend_error_is_recorded(tmp_path: Path) -> None:
    backend = ScriptedVLMBackend([VLMBackendError("bad key", 401)])
    agent = _agent(tmp_path, backend)
    ctx = AgentContext()
    asyncio.run(agent.run("x", LocalExecEnvironment(tmp_path), ctx))
    traj = _traj(tmp_path)
    assert traj["stop_reason"] == "backend_error" and "401" in traj["error"]
    assert len(traj["turns"]) == 1 and ctx.metadata["stop_reason"] == "backend_error"


def test_openai_backend_wiring_and_request_count(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MY_KEY", "test-key-value-123")
    seen: list[dict[str, Any]] = []

    def post(url, headers, body, timeout):
        seen.append(body)
        return {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "t1",
                                "function": {"name": "finish", "arguments": '{"summary": "ok"}'},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 50, "completion_tokens": 5},
        }

    agent = ChamberBuildAgent(
        logs_dir=tmp_path / "agent",
        model="deepseek-v4.1-flash",
        api_key_env="MY_KEY",
        base_url="http://llm.local/v2/llm",
        backend_kwargs={"post_json": post, "ledger": None},
    )
    assert isinstance(agent.backend, OpenAICompatibleVLMBackend)
    assert agent.backend.url == "http://llm.local/v2/llm/chat/completions"
    ctx = AgentContext()
    asyncio.run(agent.run("x", LocalExecEnvironment(tmp_path), ctx))
    body = seen[0]
    assert body["model"] == "deepseek-v4.1-flash" and body["max_tokens"] == 4096
    assert [t["function"]["name"] for t in body["tools"]] == [t["name"] for t in TOOLS]
    traj = _traj(tmp_path)
    assert traj["totals"]["api_requests"] == 1 and ctx.metadata["api_requests"] == 1
    assert "test-key-value-123" not in json.dumps(traj)


def test_request_ledger_caps_requests(tmp_path: Path) -> None:
    ledger = RequestLedger(tmp_path / "ledger.jsonl", cap=2)
    sent = []

    def post(url, headers, body, timeout):
        sent.append(1)
        return {"choices": [{"message": {"content": "ok"}}]}

    backend = OpenAICompatibleVLMBackend(
        "m", base_url="http://x/v1", post_json=post, ledger=ledger, api_key="k"
    )
    asyncio.run(backend.complete([], []))
    asyncio.run(backend.complete([], []))
    with pytest.raises(VLMBudgetExceededError, match="2/2"):
        asyncio.run(backend.complete([], []))
    assert len(sent) == 2 and backend.n_requests == 2 and ledger.count() == 2
    lines = [json.loads(x) for x in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert [x["n"] for x in lines] == [1, 2] and set(lines[0]) == {"n", "t", "model"}


def test_ledger_from_env_counts_retries(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CHAMBER_VLM_REQUEST_LEDGER", str(tmp_path / "l.jsonl"))
    monkeypatch.setenv("CHAMBER_VLM_REQUEST_CAP", "10")
    attempts = []

    def flaky(url, headers, body, timeout):
        attempts.append(1)
        if len(attempts) < 2:
            raise VLMBackendError("busy", 503)
        return {"choices": [{"message": {"content": "ok"}}]}

    backend = OpenAICompatibleVLMBackend(
        "m", base_url="http://x/v1", post_json=flaky, retry_backoff_sec=0
    )
    assert backend.ledger is not None and backend.ledger.cap == 10
    asyncio.run(backend.complete([], []))
    assert backend.n_requests == 2 and backend.ledger.count() == 2


def test_truncate_middle_keeps_tail() -> None:
    text = "A" * 100 + "Traceback: boom"
    out = truncate_middle(text, 60)
    assert out.endswith("Traceback: boom") and "truncated" in out
    assert truncate_middle("short", 60) == "short"


def test_cli_routes_base_url_to_chamber_agents(tmp_path: Path) -> None:
    from chamber.cli.main import agent_config

    cfg = agent_config(
        "chamber.agents.build_agent:ChamberBuildAgent", "m", {"base_url": "https://llm/v2"}
    )
    assert cfg.kwargs == {"llm_base_url": "https://llm/v2"}
    assert agent_config("x.y:Agent", "m", {"base_url": "u"}).kwargs == {"base_url": "u"}
    agent = ChamberBuildAgent(logs_dir=tmp_path, model="m", **cfg.kwargs)
    assert agent.backend.base_url == "https://llm/v2"


def test_responses_api_mode_roundtrip() -> None:
    from chamber.agents.backends import chat_to_responses_input, parse_responses_response
    from chamber.agents.context import image_block, text_block

    seen: dict[str, Any] = {}

    def post(url, headers, body, timeout):
        seen.update(url=url, body=body)
        return {
            "status": "completed",
            "output": [
                {"type": "reasoning", "summary": []},
                {"type": "message", "content": [{"type": "output_text", "text": "moving"}]},
                {"type": "function_call", "call_id": "fc1", "name": "finish",
                 "arguments": '{"summary": "s"}'},
            ],
            "usage": {"input_tokens": 70, "output_tokens": 9},
        }  # fmt: skip

    backend = OpenAICompatibleVLMBackend(
        "gpt-6-astra",
        base_url="http://llm/v2/llm",
        api="responses",
        reasoning_effort="low",
        temperature=None,
        post_json=post,
        api_key="k",
        ledger=None,
    )
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [text_block("look"), image_block("QUJD", 0)]},
        {
            "role": "assistant",
            "content": "ok",
            "tool_calls": [VLMToolCall("read_file", {"path": "a"}, "c0").to_openai()],
        },
        {"role": "tool", "tool_call_id": "c0", "content": "data"},
    ]
    resp = asyncio.run(backend.complete(messages, TOOLS))
    assert seen["url"] == "http://llm/v2/llm/responses"
    body = seen["body"]
    assert body["instructions"] == "sys" and body["reasoning"] == {"effort": "low"}
    assert body["max_output_tokens"] == 1024 and "temperature" not in body
    assert body["tools"][0] == {"type": "function", "name": "read_file",
                                "description": TOOLS[0]["description"],
                                "parameters": TOOLS[0]["inputSchema"]}  # fmt: skip
    assert body["input"] == [
        {"role": "user", "content": [
            {"type": "input_text", "text": "look"},
            {"type": "input_image", "image_url": "data:image/png;base64,QUJD"},
        ]},
        {"role": "assistant", "content": "ok"},
        {"type": "function_call", "call_id": "c0", "name": "read_file",
         "arguments": '{"path": "a"}'},
        {"type": "function_call_output", "call_id": "c0", "output": "data"},
    ]  # fmt: skip
    assert resp.text == "moving" and resp.tool_calls[0].name == "finish"
    assert resp.tool_calls[0].id == "fc1" and resp.tool_calls[0].arguments == {"summary": "s"}
    assert (resp.prompt_tokens, resp.completion_tokens) == (70, 9)
    assert chat_to_responses_input([])[0] is None
    bad = parse_responses_response(
        {"output": [{"type": "function_call", "name": "x", "arguments": "{bad"}]}
    )
    assert bad.tool_calls[0].parse_error
    with pytest.raises(VLMBackendError, match="no output"):
        parse_responses_response({})
    with pytest.raises(ValueError, match="api must be"):
        OpenAICompatibleVLMBackend("m", api="bogus")
