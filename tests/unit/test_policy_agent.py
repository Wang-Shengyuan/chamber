"""`PolicyServerAgent` closed loop: mock HTTP / OpenPI WebSocket policy servers + a real world.

The world is a `DummyWorld` behind the real `WorldHTTPServer` (with a `policy`
track policy); the fake environment runs the agent's exec command (the stdlib
bridge) with bash, exactly as the sandbox would.
"""

import asyncio
import base64
import json
import socket
import subprocess
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from harbor.models.agent.context import AgentContext
from typer.testing import CliRunner

from chamber.agents.msgpack_lite import NDArray, packb, unpackb
from chamber.agents.policy_agent import (
    TRAJECTORY_NAME,
    BridgeError,
    PolicyServerAgent,
    bridge_command,
    parse_bridge_output,
)
from chamber.agents.policy_client import HttpPolicyClient, PolicyClientError
from chamber.cli import main as cli
from chamber.runtime.dummy import DummyWorld
from chamber.runtime.png import encode_png
from chamber.runtime.server import WorldHTTPServer
from chamber.runtime.signing import load_verified_record, reset_process_secret
from chamber.sdk.track import TrackPolicy, reset_session

SECRET = "policy-agent-secret"
API_KEY = "sk-test-policy-key"


class _Exec:
    def __init__(self, stdout: str, stderr: str, return_code: int) -> None:
        self.stdout, self.stderr, self.return_code = stdout, stderr, return_code


class BashEnvironment:
    """Duck-typed Harbor environment: `exec()` runs the command with bash."""

    def __init__(self) -> None:
        self.commands: list[str] = []

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        self.commands.append(command)
        proc = await asyncio.to_thread(
            subprocess.run, ["bash", "-c", command], capture_output=True, text=True, timeout=60
        )
        return _Exec(proc.stdout, proc.stderr, proc.returncode)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("CHAMBER_TRACK", raising=False)
    monkeypatch.delenv("CHAMBER_TRACKS", raising=False)
    monkeypatch.setenv("CHAMBER_RECORD_SECRET", SECRET)
    reset_process_secret()
    reset_session()
    yield
    reset_process_secret()
    reset_session()


def _serve_thread(server) -> Iterator[Any]:
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


@pytest.fixture
def world(tmp_path: Path) -> DummyWorld:
    return DummyWorld(seed=3, max_steps=30, artifacts_dir=tmp_path / "artifacts")


def _world_server(world: DummyWorld, tools: set[str] | None = None):
    policy = TrackPolicy("policy", None if tools is None else frozenset(tools))
    return WorldHTTPServer(world, port=0, track=policy)


def _png_b64() -> str:
    return base64.b64encode(encode_png(2, 2, bytes(12), 3)).decode()


def _moves_toward(position: list[int], goal: tuple[int, int], n: int) -> list[list[int]]:
    x, y = position
    out = []
    for _ in range(n):
        dx = (goal[0] > x) - (goal[0] < x)
        dy = (goal[1] > y) - (goal[1] < y) if dx == 0 else 0
        x, y = x + dx, y + dy
        out.append([dx, dy])
    return out


class _PolicyHandler(BaseHTTPRequestHandler):
    server: Any

    def log_message(self, *args: Any) -> None:
        pass

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append({"body": body, "auth": self.headers.get("Authorization")})
        obs = body["observation"]
        reply = {
            "actions": _moves_toward(obs["proprio"]["position"], self.server.goal, 2),
            "predicted_frames": [_png_b64(), _png_b64()],
            "predicted_rollout": {"horizon": 2},
            "metadata": {"model": "mock-wam"},
        }
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def _policy_server(goal: tuple[int, int]) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _PolicyHandler)
    server.requests = []  # type: ignore[attr-defined]
    server.goal = goal  # type: ignore[attr-defined]
    return server


def _agent(tmp_path: Path, port: int, **kw: Any) -> PolicyServerAgent:
    return PolicyServerAgent(
        logs_dir=tmp_path / "agent",
        action_space="dummy.grid.delta/1",
        proprio_layout="dummy.grid.position/1",
        world_port=port,
        **kw,
    )


# --------------------------------------------------------------------------- bridge


def test_bridge_command_roundtrip(world):
    for server in _serve_thread(_world_server(world, {"move"})):
        cmd = bridge_command(server.port, [{"path": "/health"}], 10)
        out = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=30)
        status, done, world_ms, payload = parse_bridge_output(out.stdout)
        assert (status, done) == (200, 1) and world_ms >= 0
        assert payload["track"] == "policy"
        cmd = bridge_command(server.port, [{"path": "/act", "body": {"tool": "nope"}}], 10)
        out = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=30)
        status, done, _, payload = parse_bridge_output(out.stdout)
        assert (status, done) == (403, 0) and payload["type"] == "ToolNotAllowedError"
    with socket.socket() as probe:  # A port nothing listens on.
        probe.bind(("127.0.0.1", 0))
        dead = probe.getsockname()[1]
    out = subprocess.run(
        ["bash", "-c", bridge_command(dead, [{"path": "/health"}], 5)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    status, done, _, payload = parse_bridge_output(out.stdout)
    assert (status, done) == (599, 0) and payload["error"].startswith("bridge:")
    with pytest.raises(BridgeError):
        parse_bridge_output("garbage")


# --------------------------------------------------------------------------- http loop


def test_http_closed_loop_solves_and_logs_wam(world, tmp_path, monkeypatch):
    monkeypatch.setenv("POLICY_KEY", API_KEY)
    goal = world.goal
    env = BashEnvironment()
    for wserver in _serve_thread(_world_server(world, {"move"})):
        for pserver in _serve_thread(_policy_server(goal)):
            url = f"http://127.0.0.1:{pserver.server_address[1]}/infer"
            agent = _agent(tmp_path, wserver.port, policy_url=url, policy_api_key_env="POLICY_KEY")
            ctx = AgentContext()
            asyncio.run(agent.setup(env))
            asyncio.run(agent.run("Reach the goal.", env, ctx))
            requests = pserver.requests

    # The policy saw Chamber's canonical observation + convention ids; the key went in a header.
    first = requests[0]
    assert first["auth"] == f"Bearer {API_KEY}"
    body = first["body"]
    assert body["protocol"] == "chamber.policy/1" and body["action_space"] == "dummy.grid.delta/1"
    assert body["proprio_layout"] == "dummy.grid.position/1"
    assert body["instruction"] == world.spec().task_text  # prompt_source="world".
    assert base64.b64decode(body["observation"]["images"]["top"])[:4] == b"\x89PNG"
    # The API key never reached the sandbox side (no exec command carries it).
    assert all(API_KEY not in c and "POLICY_KEY" not in c for c in env.commands)

    traj = json.loads((tmp_path / "agent" / TRAJECTORY_NAME).read_text())
    distance = abs(goal[0]) + abs(goal[1])
    assert traj["stop_reason"] in {"max_chunks", "world_done"} or traj["totals"]["chunks"] > 0
    assert traj["finish"]["finished"] is True
    # 1 chunk = 1 exec: spec + observe + one exec per chunk + finish.
    assert agent.n_execs == traj["totals"]["chunks"] + 3
    assert ctx.metadata["mean_exec_ms_per_chunk"] > 0
    assert all(c["exec_ms"] > 0 and "world_ms" in c for c in traj["chunks"] if "exec_ms" in c)

    # WAM frames: saved, flagged visualization-only, never trusted or graded.
    wam = traj["wam"]
    assert wam["graded"] is False and wam["trusted"] is False
    assert wam["chunks"] and all(
        e["graded"] is False and e["trusted"] is False for e in wam["chunks"]
    )
    first_frame = wam["chunks"][0]["frames"][0]["path"]
    assert (tmp_path / "agent" / first_frame).read_bytes()[:4] == b"\x89PNG"

    record, reason = load_verified_record(world.artifacts_dir, secret=SECRET)
    assert reason == "ok", reason
    assert record["track"] == "policy" and record["used_tools"] == ["move"]
    assert record["metrics"]["reached_goal"] is True
    assert record["total_steps"] >= distance


def test_disallowed_tool_stops_with_403_and_fails(world, tmp_path):
    env = BashEnvironment()
    for wserver in _serve_thread(_world_server(world, {"hold"})):
        for pserver in _serve_thread(_policy_server(world.goal)):
            url = f"http://127.0.0.1:{pserver.server_address[1]}/"
            agent = _agent(tmp_path, wserver.port, policy_url=url, max_chunks=5)
            asyncio.run(agent.run("x", env, AgentContext()))
    traj = json.loads((tmp_path / "agent" / TRAJECTORY_NAME).read_text())
    assert traj["stop_reason"] == "tool_not_allowed"
    assert "[403]" in traj["chunks"][0]["error"]
    assert world.step == 0  # Nothing executed.
    record, reason = load_verified_record(world.artifacts_dir, secret=SECRET)
    assert reason == "ok" and record["used_tools"] == [] and record["track"] == "policy"
    assert record["metrics"]["success"] == 0.0


def test_policy_server_errors_surface_and_episode_is_still_finished(world, tmp_path):
    env = BashEnvironment()
    for wserver in _serve_thread(_world_server(world)):
        agent = _agent(tmp_path, wserver.port, policy_url="http://127.0.0.1:9/never")
        with pytest.raises(PolicyClientError):
            asyncio.run(agent.run("x", env, AgentContext()))
    traj = json.loads((tmp_path / "agent" / TRAJECTORY_NAME).read_text())
    assert traj["stop_reason"] == "error" and traj["finish"]["finished"] is True
    assert (world.artifacts_dir / "episode_record.json").is_file()


def test_missing_api_key_env_fails_fast(monkeypatch):
    monkeypatch.delenv("NOPE_KEY", raising=False)
    with pytest.raises(PolicyClientError, match="NOPE_KEY"):
        HttpPolicyClient("http://x", api_key_env="NOPE_KEY")
    with pytest.raises(PolicyClientError):
        HttpPolicyClient("ftp://x")


# --------------------------------------------------------------------------- openpi loop


def test_openpi_websocket_closed_loop(world, tmp_path, monkeypatch):
    from websockets.asyncio.server import serve

    monkeypatch.setenv("OPENPI_KEY", API_KEY)
    goal = world.goal
    seen: dict[str, Any] = {"obs": [], "headers": None}

    async def handler(ws):
        seen["headers"] = ws.request.headers.get("Authorization")
        await ws.send(packb({"policy": "mock-openpi"}, builtin=True))
        async for message in ws:
            obs = unpackb(message, builtin=True)
            seen["obs"].append(obs)
            image = obs["images"]["top"]
            assert isinstance(image, NDArray) and image.dtype == "|u1"
            position = [int(v) for v in obs["proprio"]["position"].tolist()]
            moves = [float(v) for m in _moves_toward(position, goal, 3) for v in m]
            actions = NDArray.from_values(moves, "<f4")
            actions = NDArray(actions.data, "<f4", (3, 2))
            await ws.send(packb({"actions": actions, "server_timing": {"infer_ms": 1.0}}))

    async def main() -> PolicyServerAgent:
        env = BashEnvironment()
        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            for wserver in _serve_thread(_world_server(world, {"move"})):
                agent = _agent(
                    tmp_path,
                    wserver.port,
                    policy_url=f"ws://127.0.0.1:{port}",
                    policy_protocol="openpi",
                    policy_api_key_env="OPENPI_KEY",
                    max_chunks=10,
                )
                await agent.run("x", env, AgentContext())
        return agent

    agent = asyncio.run(main())
    assert seen["headers"] == f"Api-Key {API_KEY}"
    assert seen["obs"] and seen["obs"][0]["prompt"] == world.spec().task_text
    traj = json.loads((tmp_path / "agent" / TRAJECTORY_NAME).read_text())
    assert agent.client.server_metadata == {"policy": "mock-openpi"}
    assert traj["chunks"][0]["policy_metadata"] == {"server_timing": {"infer_ms": 1.0}}
    assert traj["wam"]["chunks"] == []
    record, reason = load_verified_record(world.artifacts_dir, secret=SECRET)
    assert reason == "ok" and record["metrics"]["reached_goal"] is True
    assert record["track"] == "policy"


# --------------------------------------------------------------------------- CLI


def test_cli_policy_agent_wiring(example_task, tmp_path, monkeypatch):
    seen: dict[str, Any] = {}

    async def fake_run_job(config, plugins=()):
        seen["config"] = config
        job = type("J", (), {"job_dir": tmp_path / "jobs" / "j"})()
        return job, type("R", (), {"trial_results": []})()

    monkeypatch.setattr(cli, "_run_job", fake_run_job)
    runner = CliRunner()
    args = ["run", str(example_task), "--skip-lint", "--jobs-dir", str(tmp_path / "jobs")]
    result = runner.invoke(
        cli.app,
        [
            *args,
            "--agent", "policy", "--policy-url", "http://10.0.0.5:8000/act",
            "--policy-family", "raw", "--policy-api-key-env", "MY_KEY",
            "--policy-chunk-size", "8", "--policy-max-chunks", "40",
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    config = seen["config"]
    agent = config.agents[0]
    assert agent.import_path == "chamber.agents.policy_agent:PolicyServerAgent"
    assert agent.kwargs == {
        "policy_url": "http://10.0.0.5:8000/act",
        "policy_family": "raw",
        "policy_api_key_env": "MY_KEY",
        "chunk_size": 8,
        "max_chunks": 40,
    }
    assert config.environment.kwargs == {"track": "policy"}

    assert runner.invoke(cli.app, [*args, "--agent", "policy"]).exit_code != 0  # No URL.
    bad = runner.invoke(cli.app, [*args, "--agent", "nop", "--policy-url", "http://x"])
    assert bad.exit_code != 0


@pytest.mark.parametrize(
    ("agent", "track", "import_path"),
    [
        ("vlm", "vlm", "chamber.agents.vlm:EmbodiedVLMAgent"),
        ("chamber.agents.vlm:EmbodiedVLMAgent", "vlm", "chamber.agents.vlm:EmbodiedVLMAgent"),
        ("build", "coding", "chamber.agents.build_agent:ChamberBuildAgent"),
        ("oracle", "oracle", None),
        ("nop", "coding", None),
        ("terminus-2", "coding", None),
    ],
)
def test_agent_tracks(agent, track, import_path, example_task):
    config = cli.build_job_config([example_task], agent=agent, env="bwrap")
    assert config.environment.kwargs == {"track": track}
    assert config.agents[0].import_path == import_path
    # An explicit --ek track wins (the benchmark operator is trusted; agent code is not).
    config = cli.build_job_config(
        [example_task], agent=agent, env="bwrap", env_kwargs={"track": "coding"}
    )
    assert config.environment.kwargs == {"track": "coding"}
