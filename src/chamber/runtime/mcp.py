"""`chamber-mcp-stdio`: a stdio MCP server that proxies to the loopback world server.

Speaks newline-delimited JSON-RPC 2.0 on stdin/stdout (the MCP stdio
transport) and forwards tool calls to `WorldClient` at
`127.0.0.1:$CHAMBER_WORLD_PORT`. Stdout carries only protocol messages; logs
go to stderr. A host-side agent can run it via `environment.exec(...)`.
"""

import argparse
import contextlib
import json
import sys
from typing import IO, Any

from pydantic import ValidationError

from chamber.runtime.client import WorldClient, WorldClientError
from chamber.sdk.world import MCP_PROXY_CMD, Observation

SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
SERVER_VERSION = "0.1.0"

_OBSERVATION_FIELDS = {"include_image": {"type": "boolean", "default": True}}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "world_spec",
        "description": "Return the world spec: task text, cameras, tools, clock, step budget.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "world_observe",
        "description": "Observe the world without advancing time. Returns camera image(s).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "cameras": {"type": "array", "items": {"type": "string"}},
                **_OBSERVATION_FIELDS,
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "world_act",
        "description": "Apply one world tool (see world_spec.tools); blocks until applied.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "tool": {"type": "string"},
                "args": {"type": "object"},
                "hold_seconds": {"type": "number", "minimum": 0},
                **_OBSERVATION_FIELDS,
            },
            "required": ["tool"],
            "additionalProperties": False,
        },
    },
    {
        "name": "world_hold",
        "description": "Let simulated time pass without acting.",
        "inputSchema": {
            "type": "object",
            "properties": {"seconds": {"type": "number", "minimum": 0}, **_OBSERVATION_FIELDS},
            "required": ["seconds"],
            "additionalProperties": False,
        },
    },
    {
        "name": "world_finish",
        "description": "End the episode. No further actions are accepted afterwards.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
]
_TOOL_NAMES = {t["name"] for t in TOOLS}


class _RpcError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _text(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def observation_content(obs: Observation, include_image: bool = True) -> list[dict[str, Any]]:
    summary = {
        "step": obs.step,
        "sim_time_s": obs.sim_time_s,
        "done": obs.done,
        "proprio": obs.proprio,
        "info": obs.info,
        "cameras": sorted(obs.images_png_b64),
    }
    content = [_text(json.dumps(summary))]
    if include_image:
        for name in sorted(obs.images_png_b64):
            content.append(_text(f"camera: {name}"))
            content.append(
                {"type": "image", "data": obs.images_png_b64[name], "mimeType": "image/png"}
            )
    return content


class McpProxy:
    def __init__(self, client: WorldClient) -> None:
        self.client = client

    def call_tool(self, name: str, args: dict[str, Any]) -> list[dict[str, Any]]:
        include_image = bool(args.get("include_image", True))
        if name == "world_spec":
            return [_text(self.client.spec().model_dump_json())]
        if name == "world_observe":
            obs = self.client.observe(cameras=args.get("cameras"))
            return observation_content(obs, include_image)
        if name == "world_act":
            obs = self.client.act(
                args["tool"], args=args.get("args") or {}, hold_seconds=args.get("hold_seconds")
            )
            return observation_content(obs, include_image)
        if name == "world_hold":
            return observation_content(self.client.hold(float(args["seconds"])), include_image)
        if name == "world_finish":
            return [_text(self.client.finish().model_dump_json())]
        raise _RpcError(-32602, f"Unknown tool: {name}")

    def handle(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method")
        params = msg.get("params") or {}
        if method == "initialize":
            requested = params.get("protocolVersion")
            version = (
                requested
                if requested in SUPPORTED_PROTOCOL_VERSIONS
                else SUPPORTED_PROTOCOL_VERSIONS[0]
            )
            return {
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": MCP_PROXY_CMD, "version": SERVER_VERSION},
                "instructions": "Call world_spec first, then observe/act/hold, then world_finish.",
            }
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": TOOLS}
        if method == "tools/call":
            name = params.get("name")
            args = params.get("arguments") or {}
            if name not in _TOOL_NAMES:
                raise _RpcError(-32602, f"Unknown tool: {name}")
            if not isinstance(args, dict):
                raise _RpcError(-32602, "arguments must be an object")
            try:
                return {"content": self.call_tool(name, args), "isError": False}
            except (WorldClientError, ValidationError, KeyError, TypeError, ValueError) as exc:
                return {"content": [_text(f"{type(exc).__name__}: {exc}")], "isError": True}
        raise _RpcError(-32601, f"Method not found: {method}")


def _error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def run(stdin: IO[bytes], stdout: IO[bytes], proxy: McpProxy) -> None:
    def send(payload: dict[str, Any]) -> None:
        stdout.write(json.dumps(payload, separators=(",", ":")).encode() + b"\n")
        stdout.flush()

    for raw in stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            send(_error(None, -32700, str(exc)))
            continue
        if not isinstance(msg, dict) or "method" not in msg:
            if isinstance(msg, dict) and ("result" in msg or "error" in msg):
                continue  # A response to a server->client request; we send none.
            send(_error(None, -32600, "Invalid request"))
            continue
        is_request = "id" in msg
        try:
            result = proxy.handle(msg)
        except _RpcError as exc:
            if is_request:
                send(_error(msg["id"], exc.code, exc.message))
            continue
        except Exception as exc:  # noqa: BLE001 - never crash the transport
            print(f"{MCP_PROXY_CMD}: internal error: {exc!r}", file=sys.stderr, flush=True)
            if is_request:
                send(_error(msg["id"], -32603, str(exc)))
            continue
        if is_request:
            send({"jsonrpc": "2.0", "id": msg["id"], "result": result})


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog=MCP_PROXY_CMD)
    parser.add_argument("--port", type=int, default=None, help="Default: $CHAMBER_WORLD_PORT")
    parser.add_argument("--url", default=None, help="Override the world base URL")
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args(argv)
    client = WorldClient(args.port, base_url=args.url, timeout_s=args.timeout)
    with contextlib.suppress(BrokenPipeError, KeyboardInterrupt):
        run(sys.stdin.buffer, sys.stdout.buffer, McpProxy(client))


if __name__ == "__main__":
    main()
