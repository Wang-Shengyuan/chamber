"""Live process tests: DummyWorld subprocess + WorldClient + `chamber-mcp-stdio` proxy."""

import base64
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from chamber.runtime.client import WorldClient, WorldClientError
from chamber.runtime.dummy import DummyWorld
from chamber.runtime.png import PNG_MAGIC, decode_png_header
from chamber.runtime.server import READY_PREFIX
from chamber.runtime.world import EpisodeRecord, FinishAck

SEED = 4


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
        raise TimeoutError("timed out waiting for subprocess output") from None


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
        "20",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        line = _readline(proc.stdout, 20.0)
        assert line.startswith(READY_PREFIX), (line, proc.stderr.read() if proc.poll() else "")
        port = int(line.strip().split("port=")[1])
        yield LiveWorld(proc, port, artifacts)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    assert proc.returncode is not None


def _oracle(client: WorldClient) -> None:
    gx, gy = DummyWorld.goal_for_seed(SEED)
    for _ in range(gx):
        client.act("move", {"direction": "right"})
    for _ in range(gy):
        client.act("move", {"direction": "down"})


def test_client_oracle_reaches_goal(live_world: LiveWorld) -> None:
    client = WorldClient(live_world.port, timeout_s=10)
    health = client.wait_ready(timeout_s=10)
    assert health["status"] == "ok" and health["world_id"] == "dummy/grid-reach"
    spec = client.spec()
    assert spec.blind and spec.max_steps == 20

    obs0 = client.observe()
    png = base64.b64decode(obs0.images_png_b64["top"])
    assert png.startswith(PNG_MAGIC) and decode_png_header(png) == (80, 80, 3)
    assert client.observe(cameras=["top"]).step == obs0.step == 0

    _oracle(client)
    obs = client.hold(0.5)
    assert obs.step == sum(DummyWorld.goal_for_seed(SEED)) + 1
    assert "reached_goal" not in obs.info
    assert client.observe().sim_time_s == obs.sim_time_s

    with pytest.raises(WorldClientError) as bad:
        client.act("fly")
    assert bad.value.status == 400
    with pytest.raises(WorldClientError) as no_reset:
        client.reset()
    assert no_reset.value.status == 404

    ack = client.finish()
    assert isinstance(ack, FinishAck) and ack.finished
    assert ack.total_steps == obs.step
    assert client.finish() == ack  # idempotent

    record = EpisodeRecord.model_validate(live_world.record)
    assert record.metrics["reached_goal"] is True
    assert record.metrics["final_distance"] == 0
    assert record.total_steps == obs.step
    for rel in record.frames_saved:
        assert (live_world.artifacts / rel).read_bytes().startswith(PNG_MAGIC)

    with pytest.raises(WorldClientError) as after:
        client.act("move", {"direction": "left"})
    assert after.value.status == 409
    assert client.health()["finished"] is True


def test_client_nop_fails(live_world: LiveWorld) -> None:
    client = WorldClient(live_world.port, timeout_s=10)
    client.wait_ready(timeout_s=10)
    client.finish()
    record = live_world.record
    assert record["metrics"]["reached_goal"] is False
    assert record["total_steps"] == 0


def test_concurrent_acts_serialize(live_world: LiveWorld) -> None:
    client = WorldClient(live_world.port, timeout_s=10)
    client.wait_ready(timeout_s=10)
    steps: list[int] = []
    lock = threading.Lock()

    def worker() -> None:
        obs = WorldClient(live_world.port, timeout_s=10).hold(0.1)
        with lock:
            steps.append(obs.step)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(steps) == list(range(1, 9))
    assert client.observe().step == 8


def test_wait_ready_times_out_when_nothing_listens() -> None:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with pytest.raises(WorldClientError):
        WorldClient(port, timeout_s=1).wait_ready(timeout_s=0.3)


# --------------------------------------------------------------------------- MCP


def _mcp_command() -> list[str]:
    script = Path(sys.executable).parent / "chamber-mcp-stdio"
    found = script if script.exists() else shutil.which("chamber-mcp-stdio")
    assert found, "console script chamber-mcp-stdio is not installed (run `uv sync`)"
    return [str(found)]


class McpSession:
    def __init__(self, port: int) -> None:
        env = os.environ | {"CHAMBER_WORLD_PORT": str(port)}
        self.proc = subprocess.Popen(
            _mcp_command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        self._next_id = 0

    def send(self, payload: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._next_id += 1
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": self._next_id, "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg)
        resp = json.loads(_readline(self.proc.stdout, 20.0))
        assert resp["jsonrpc"] == "2.0" and resp["id"] == self._next_id
        return resp

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = self.request("tools/call", {"name": name, "arguments": arguments or {}})
        return resp["result"]

    def close(self) -> int:
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        return self.proc.wait(timeout=10)


def _image_blocks(result: dict[str, Any]) -> list[dict[str, Any]]:
    return [c for c in result["content"] if c["type"] == "image"]


def test_mcp_stdio_round_trip(live_world: LiveWorld) -> None:
    WorldClient(live_world.port).wait_ready(timeout_s=10)
    mcp = McpSession(live_world.port)
    try:
        init = mcp.request(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "pytest", "version": "0"},
            },
        )["result"]
        assert init["protocolVersion"] == "2025-06-18"
        assert init["serverInfo"]["name"] == "chamber-mcp-stdio"
        assert "tools" in init["capabilities"]
        mcp.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        assert mcp.request("ping")["result"] == {}

        tools = mcp.request("tools/list")["result"]["tools"]
        assert {t["name"] for t in tools} == {
            "world_spec",
            "world_observe",
            "world_act",
            "world_hold",
            "world_finish",
        }

        spec = json.loads(mcp.call("world_spec")["content"][0]["text"])
        assert spec["world_id"] == "dummy/grid-reach"

        observed = mcp.call("world_observe")
        assert observed["isError"] is False
        (image,) = _image_blocks(observed)
        assert image["mimeType"] == "image/png"
        png = base64.b64decode(image["data"])
        assert png.startswith(PNG_MAGIC) and decode_png_header(png) == (80, 80, 3)
        assert json.loads(observed["content"][0]["text"])["step"] == 0

        gx, gy = DummyWorld.goal_for_seed(SEED)
        for _ in range(gx):
            res = mcp.call("world_act", {"tool": "move", "args": {"direction": "right"}})
            assert res["isError"] is False and _image_blocks(res)
        for _ in range(gy):
            res = mcp.call("world_act", {"tool": "move", "args": {"dy": 1}, "include_image": False})
            assert not _image_blocks(res)
        held = mcp.call("world_hold", {"seconds": 1.0})
        summary = json.loads(held["content"][0]["text"])
        assert summary["step"] == gx + gy + 1
        assert "reached_goal" not in summary["info"]

        bad = mcp.call("world_act", {"tool": "fly"})
        assert bad["isError"] is True and "400" in bad["content"][0]["text"]
        unknown = mcp.request("tools/call", {"name": "nope", "arguments": {}})
        assert unknown["error"]["code"] == -32602
        assert mcp.request("bogus/method")["error"]["code"] == -32601

        finished = json.loads(mcp.call("world_finish")["content"][0]["text"])
        assert finished["finished"] is True and "metrics" not in finished
        after = mcp.call("world_act", {"tool": "hold"})
        assert after["isError"] is True and "409" in after["content"][0]["text"]
    finally:
        code = mcp.close()
    assert code == 0
    assert live_world.record["metrics"]["reached_goal"] is True


def test_mcp_reports_unreachable_world() -> None:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mcp = McpSession(port)
    try:
        mcp.request("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}})
        res = mcp.call("world_observe")
        assert res["isError"] is True and "unreachable" in res["content"][0]["text"]
    finally:
        assert mcp.close() == 0
