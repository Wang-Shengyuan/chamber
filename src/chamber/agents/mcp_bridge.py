"""MCP client for `chamber-mcp-stdio`, over a local subprocess or `environment.exec`.

Two transports speak the same newline-delimited JSON-RPC 2.0 dialect:

* `SubprocessMcpTransport` keeps one `chamber-mcp-stdio` process alive and
  talks to it over stdin/stdout pipes (host-process worlds, local testing).
* `ExecMcpTransport` runs over a Harbor `BaseEnvironment.exec()`, which is
  request/response only. Each request is sent as a one-shot batch
  (`initialize`, `notifications/initialized`, the request) through a quoted
  heredoc; the proxy answers every line and exits at EOF. The proxy is
  stateless (all state lives in the world server), so one process per call is
  correct and needs no host port. Works the same under Docker and bwrap.
"""

import asyncio
import contextlib
import itertools
import json
import os
import shlex
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from chamber.spec.wire import MCP_PROXY_CMD

MCP_PROTOCOL_VERSION = "2025-06-18"
CLIENT_INFO = {"name": "chamber-vlm", "version": "0.1.0"}
HEREDOC_DELIMITER = "CHAMBER_MCP_EOF"
# Image observations arrive as single (large) JSON lines.
_STREAM_LIMIT = 64 * 1024 * 1024


class McpBridgeError(RuntimeError):
    """Transport failure or JSON-RPC error from the proxy."""

    def __init__(self, message: str, code: int | None = None) -> None:
        super().__init__(message if code is None else f"[{code}] {message}")
        self.code = code


@dataclass
class McpToolResult:
    text: str
    images_png_b64: list[str] = field(default_factory=list)
    is_error: bool = False
    texts: list[str] = field(default_factory=list)
    content: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_result(cls, result: dict[str, Any]) -> "McpToolResult":
        content = list(result.get("content") or [])
        texts = [str(b.get("text", "")) for b in content if b.get("type") == "text"]
        images = [
            str(b["data"])
            for b in content
            if b.get("type") == "image" and b.get("mimeType", "image/png") == "image/png"
        ]
        return cls(
            text="\n".join(texts),
            images_png_b64=images,
            is_error=bool(result.get("isError", False)),
            texts=texts,
            content=content,
        )

    def json_payload(self) -> Any:
        """The first text block parsed as JSON (observation summary, spec, record)."""
        if not self.texts:
            return None
        try:
            return json.loads(self.texts[0])
        except json.JSONDecodeError:
            return None


def _request(msg_id: int, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params or {}}


def _initialize(msg_id: int) -> dict[str, Any]:
    return _request(
        msg_id,
        "initialize",
        {"protocolVersion": MCP_PROTOCOL_VERSION, "capabilities": {}, "clientInfo": CLIENT_INFO},
    )


_INITIALIZED = {"jsonrpc": "2.0", "method": "notifications/initialized"}


def _encode(msg: dict[str, Any]) -> str:
    return json.dumps(msg, separators=(",", ":"))


def parse_responses(stdout: str) -> dict[Any, dict[str, Any]]:
    """Map JSON-RPC response ids to messages; ignore non-protocol lines."""
    out: dict[Any, dict[str, Any]] = {}
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(msg, dict) and msg.get("jsonrpc") == "2.0" and "id" in msg:
            out[msg["id"]] = msg
    return out


def _unwrap(msg: dict[str, Any] | None, method: str) -> dict[str, Any]:
    if msg is None:
        raise McpBridgeError(f"No response to {method!r} from {MCP_PROXY_CMD}")
    if "error" in msg:
        err = msg["error"] or {}
        raise McpBridgeError(str(err.get("message", err)), err.get("code"))
    result = msg.get("result")
    if not isinstance(result, dict):
        raise McpBridgeError(f"Malformed result for {method!r}: {result!r}")
    return result


class McpTransport(Protocol):
    async def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send one JSON-RPC request; return its `result` or raise `McpBridgeError`."""
        ...

    async def close(self) -> None: ...


class ExecEnvironment(Protocol):
    """The slice of Harbor's `BaseEnvironment` this transport needs."""

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> Any: ...


def proxy_argv(mcp_cmd: str, world_port: int | None) -> list[str]:
    argv = shlex.split(mcp_cmd)
    if not argv:
        raise ValueError("mcp_cmd must not be empty")
    if world_port is not None:
        argv += ["--port", str(int(world_port))]
    return argv


def build_exec_command(mcp_cmd: str, world_port: int | None, lines: Sequence[str]) -> str:
    """POSIX-sh command feeding `lines` to the proxy via a quoted heredoc.

    The proxy's stderr goes to a temp file so it cannot interleave with JSON
    lines when the environment merges stderr into stdout (Harbor's Docker
    exec does); on failure it is replayed to stderr for diagnostics.
    """
    for line in lines:
        if "\n" in line or line.strip() == HEREDOC_DELIMITER:
            raise ValueError("heredoc payload lines must be single-line JSON")
    proxy = shlex.join(proxy_argv(mcp_cmd, world_port))
    body = "\n".join(lines)
    return (
        '_chamber_err="$(mktemp 2>/dev/null || echo /tmp/chamber-mcp-stdio.$$.err)"\n'
        f"{proxy} 2>\"$_chamber_err\" <<'{HEREDOC_DELIMITER}'\n"
        f"{body}\n"
        f"{HEREDOC_DELIMITER}\n"
        "_chamber_rc=$?\n"
        'if [ "$_chamber_rc" -ne 0 ]; then cat "$_chamber_err" >&2; fi\n'
        'rm -f "$_chamber_err"\n'
        'exit "$_chamber_rc"'
    )


class ExecMcpTransport:
    def __init__(
        self,
        environment: ExecEnvironment,
        *,
        mcp_cmd: str = MCP_PROXY_CMD,
        world_port: int | None = None,
        timeout_sec: int | None = 300,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        user: str | int | None = None,
    ) -> None:
        self.environment = environment
        self.mcp_cmd = mcp_cmd
        self.world_port = world_port
        self.timeout_sec = timeout_sec
        self.env = dict(env or {})
        if world_port is not None:
            self.env.setdefault("CHAMBER_WORLD_PORT", str(int(world_port)))
        self.cwd = cwd
        self.user = user
        self.n_execs = 0

    async def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        lines = [
            _encode(_initialize(1)),
            _encode(_INITIALIZED),
            _encode(_request(2, method, params)),
        ]
        command = build_exec_command(self.mcp_cmd, self.world_port, lines)
        self.n_execs += 1
        result = await self.environment.exec(
            command,
            cwd=self.cwd,
            env=self.env or None,
            timeout_sec=self.timeout_sec,
            user=self.user,
        )
        stdout = getattr(result, "stdout", None) or ""
        responses = parse_responses(stdout)
        if 2 not in responses:
            rc = getattr(result, "return_code", None)
            stderr = (getattr(result, "stderr", None) or "").strip()
            tail = (stderr or stdout.strip())[-2000:]
            raise McpBridgeError(
                f"{MCP_PROXY_CMD} via environment.exec returned no response to {method!r} "
                f"(return_code={rc}): {tail}"
            )
        _unwrap(responses.get(1), "initialize")
        return _unwrap(responses[2], method)

    async def close(self) -> None:
        return None


class SubprocessMcpTransport:
    """A persistent local `chamber-mcp-stdio` subprocess over pipes."""

    def __init__(
        self,
        *,
        mcp_cmd: str = MCP_PROXY_CMD,
        world_port: int | None = None,
        timeout_sec: float = 300.0,
        env: dict[str, str] | None = None,
    ) -> None:
        self.argv = proxy_argv(mcp_cmd, world_port)
        self.world_port = world_port
        self.timeout_sec = timeout_sec
        self.env = dict(env or {})
        self._proc: asyncio.subprocess.Process | None = None
        self._ids = itertools.count(1)
        self._lock = asyncio.Lock()

    async def _start(self) -> asyncio.subprocess.Process:
        env = {**os.environ, **self.env}
        if self.world_port is not None:
            env["CHAMBER_WORLD_PORT"] = str(int(self.world_port))
        try:
            proc = await asyncio.create_subprocess_exec(
                *self.argv,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                env=env,
                limit=_STREAM_LIMIT,
            )
        except OSError as exc:
            raise McpBridgeError(f"Cannot start {self.argv!r}: {exc}") from exc
        self._proc = proc
        await self._send(proc, _initialize(next(self._ids)))
        await self._send(proc, _INITIALIZED, expect_reply=False)
        return proc

    async def _send(
        self, proc: asyncio.subprocess.Process, msg: dict[str, Any], expect_reply: bool = True
    ) -> dict[str, Any]:
        assert proc.stdin is not None and proc.stdout is not None
        try:
            proc.stdin.write(_encode(msg).encode() + b"\n")
            await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as exc:
            raise McpBridgeError(f"{MCP_PROXY_CMD} pipe closed: {exc}") from exc
        if not expect_reply:
            return {}
        while True:
            try:
                raw = await asyncio.wait_for(proc.stdout.readline(), self.timeout_sec)
            except TimeoutError as exc:
                raise McpBridgeError(f"Timed out waiting for {msg.get('method')!r}") from exc
            if not raw:
                raise McpBridgeError(f"{MCP_PROXY_CMD} exited (rc={proc.returncode})")
            reply = parse_responses(raw.decode(errors="replace")).get(msg["id"])
            if reply is not None:
                return _unwrap(reply, str(msg.get("method")))

    async def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        async with self._lock:
            proc = self._proc if self._proc and self._proc.returncode is None else None
            if proc is None:
                proc = await self._start()
            return await self._send(proc, _request(next(self._ids), method, params))

    async def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None or proc.returncode is not None:
            return
        if proc.stdin is not None:
            with contextlib.suppress(Exception):
                proc.stdin.close()
        try:
            await asyncio.wait_for(proc.wait(), 5)
        except TimeoutError:
            proc.kill()
            await proc.wait()


class McpBridge:
    """High-level MCP client: `list_tools()` and `call_tool()`."""

    def __init__(self, transport: McpTransport) -> None:
        self.transport = transport
        self._tools: list[dict[str, Any]] | None = None

    @classmethod
    def over_environment(cls, environment: ExecEnvironment, **kwargs: Any) -> "McpBridge":
        return cls(ExecMcpTransport(environment, **kwargs))

    @classmethod
    def over_subprocess(cls, **kwargs: Any) -> "McpBridge":
        return cls(SubprocessMcpTransport(**kwargs))

    async def list_tools(self, refresh: bool = False) -> list[dict[str, Any]]:
        if self._tools is None or refresh:
            result = await self.transport.request("tools/list")
            self._tools = list(result.get("tools") or [])
        return self._tools

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> McpToolResult:
        result = await self.transport.request(
            "tools/call", {"name": name, "arguments": arguments or {}}
        )
        return McpToolResult.from_result(result)

    async def close(self) -> None:
        await self.transport.close()

    async def __aenter__(self) -> "McpBridge":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()


__all__ = [
    "ExecMcpTransport",
    "McpBridge",
    "McpBridgeError",
    "McpToolResult",
    "McpTransport",
    "SubprocessMcpTransport",
    "build_exec_command",
    "parse_responses",
]
