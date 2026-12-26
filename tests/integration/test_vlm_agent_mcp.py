"""Live loop: DummyWorld subprocess + real `chamber-mcp-stdio` + `EmbodiedVLMAgent`.

The fake Harbor environment's `exec()` runs each command through `bash -c`
on the host with stderr merged into stdout, the way Harbor's Docker exec
does, so the exec-bridged MCP transport is tested against the real proxy.
"""

import asyncio
import json
import os
import queue
import subprocess
import sys
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from harbor.environments.base import ExecResult
from harbor.models.agent.context import AgentContext

from chamber.agents.backends import DummyPixelSolverVLMBackend
from chamber.agents.mcp_bridge import McpBridge
from chamber.agents.vlm import TRAJECTORY_NAME, EmbodiedVLMAgent
from chamber.runtime.dummy import DummyWorld
from chamber.runtime.server import READY_PREFIX

SEED = 7
VENV_BIN = Path(sys.executable).parent


@dataclass
class LiveWorld:
    proc: subprocess.Popen[str]
    port: int
    artifacts: Path

    @property
    def record(self) -> dict[str, Any]:
        return json.loads((self.artifacts / "episode_record.json").read_text())


def _readline(stream: Any, timeout: float) -> str:
    q: queue.Queue[str] = queue.Queue()
    threading.Thread(target=lambda: q.put(stream.readline()), daemon=True).start()
    try:
        return q.get(timeout=timeout)
    except queue.Empty:
        raise TimeoutError("timed out waiting for the world server") from None


@pytest.fixture
def live_world(tmp_path: Path) -> Iterator[LiveWorld]:
    artifacts = tmp_path / "artifacts"
    cmd = [
        sys.executable,
        "-m",
        "chamber.runtime.dummy",
        "--port",
        "0",
        "--seed",
        str(SEED),
        "--artifacts-dir",
        str(artifacts),
        "--max-steps",
        "30",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        line = _readline(proc.stdout, 20.0)
        assert line.startswith(READY_PREFIX), line
        yield LiveWorld(proc, int(line.strip().split("port=")[1]), artifacts)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


class HostExecEnvironment:
    """In-process stand-in for a Harbor `BaseEnvironment`: only `exec()` is used."""

    def __init__(self) -> None:
        self.commands: list[str] = []

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        self.commands.append(command)
        full_env = {**os.environ, **(env or {})}
        full_env["PATH"] = f"{VENV_BIN}{os.pathsep}{full_env.get('PATH', '')}"
        proc = await asyncio.create_subprocess_exec(
            "bash",
            "-c",
            command,
            cwd=cwd,
            env=full_env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        out, _ = await asyncio.wait_for(proc.communicate(), timeout_sec or 60)
        assert proc.returncode is not None
        return ExecResult(stdout=out.decode(), stderr=None, return_code=proc.returncode)


def test_vlm_agent_solves_live_world_over_environment_exec(
    live_world: LiveWorld, tmp_path: Path
) -> None:
    env = HostExecEnvironment()
    agent = EmbodiedVLMAgent(
        logs_dir=tmp_path / "agent",
        backend="mock_dummy_solver",
        world_port=live_world.port,
        max_images_in_context=3,
        max_turns=30,
    )
    ctx = AgentContext()
    asyncio.run(agent.setup(env))
    asyncio.run(agent.run("Move the red square onto the green square.", env, ctx))

    record = live_world.record
    assert record["metrics"]["reached_goal"] is True
    assert record["metrics"]["success"] == 1.0
    gx, gy = DummyWorld.goal_for_seed(SEED)
    assert record["total_steps"] == gx + gy  # Shortest path, solved from pixels alone.

    traj = json.loads((tmp_path / "agent" / TRAJECTORY_NAME).read_text())
    assert traj["stop_reason"] == "world_finish" and not traj["auto_finished"]
    assert traj["world_spec"]["blind"] is True  # No goal coordinates leak to the agent.
    assert traj["totals"]["images_received"] == 1 + gx + gy  # Real PNG frames via MCP.
    assert all(t["context"]["images_kept"] <= 3 for t in traj["turns"])
    moves = [r for t in traj["turns"] for r in t["tool_results"] if r["name"] == "world_act"]
    assert [r["step"] for r in moves] == list(range(1, gx + gy + 1))
    assert all(r["n_images"] == 1 and not r["is_error"] for r in moves)
    assert ctx.metadata["finished"] is True and ctx.n_input_tokens > 0
    assert len(env.commands) == traj["n_mcp_execs"] == 3 + gx + gy + 1
    assert all("chamber-mcp-stdio --port" in c for c in env.commands)


def test_subprocess_transport_against_live_world(live_world: LiveWorld) -> None:
    async def scenario() -> None:
        bridge = McpBridge.over_subprocess(
            mcp_cmd=str(VENV_BIN / "chamber-mcp-stdio"), world_port=live_world.port
        )
        async with bridge:
            names = [t["name"] for t in await bridge.list_tools()]
            assert names[0] == "world_spec" and "world_finish" in names
            obs = await bridge.call_tool("world_observe")
            assert len(obs.images_png_b64) == 1 and obs.json_payload()["step"] == 0
            solver = DummyPixelSolverVLMBackend()
            for _ in range(20):
                msgs = [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": "data:image/png;base64," + obs.images_png_b64[0]
                                },
                            }
                        ],
                    }
                ]
                call = (await solver.complete(msgs, [])).tool_calls[0]
                obs = await bridge.call_tool(call.name, call.arguments)
                assert not obs.is_error, obs.text
                if call.name == "world_finish":
                    break
            bad = await bridge.call_tool("world_act", {"tool": "move"})
            assert bad.is_error and "finished" in bad.text.lower()

    asyncio.run(scenario())
    assert live_world.record["metrics"]["success"] == 1.0


def test_exec_transport_reports_missing_proxy(live_world: LiveWorld, tmp_path: Path) -> None:
    env = HostExecEnvironment()
    agent = EmbodiedVLMAgent(
        logs_dir=tmp_path / "agent",
        backend="mock_dummy_solver",
        world_port=live_world.port,
        mcp_cmd="chamber-mcp-stdio-does-not-exist",
    )
    ctx = AgentContext()
    with pytest.raises(Exception, match="return_code=127"):
        asyncio.run(agent.run("x", env, ctx))
    traj = json.loads((tmp_path / "agent" / TRAJECTORY_NAME).read_text())
    assert traj["stop_reason"] == "error" and traj["finished"] is False
