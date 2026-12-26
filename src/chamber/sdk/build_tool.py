"""`BuildEngineTool`: the protocol of `kind = "build"` engines, whatever their transport.

A build engine turns a program (a CAD script, a modelling DSL, a `bpy` script) into
files (STL / STEP / GLB / PNG). Chamber needs three things from it, all engine-neutral:

* `available()`: is the engine (binary, MCP server, Python module) reachable here?
* `build(request)`: run the program and produce `request.outputs` in `request.workdir`.
* the outputs re-checked by Chamber itself (`chamber.sdk.mesh`), never trusted from the
  engine's own report.

How the program reaches the engine is the engine's declared `EngineCapabilities.transport`
(`cli`: a subprocess; `mcp_native`: the engine is itself an MCP server, driven over
stdio JSON-RPC with `call_mcp_tool`). `ExternalBuildTool` implements the shared part (timing,
output collection, mesh checks, the pure-Python `reference` stand-in used where the engine
is not installed, e.g. CI on macOS); a pack implements `_invoke` for its engine.
"""

import json
import subprocess
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from chamber.sdk.mesh import MeshReport, check_stl
from chamber.spec.engines import Transport

MESH_SUFFIXES = (".stl",)
MCP_PROTOCOL_VERSION = "2025-06-18"


class BuildEngineError(RuntimeError):
    """The engine ran but did not produce the requested outputs."""


class BuildEngineUnavailableError(BuildEngineError):
    """The engine is not installed here and the request has no `reference` stand-in."""


@dataclass(frozen=True)
class BuildRequest:
    """One build: the engine `source` program and the files it must write.

    `reference` is an optional pure-Python stand-in (`reference(workdir)` writes the same
    `outputs`), used only when the engine itself is unavailable; the result says so
    (`backend = "reference"`), so a grader or a report never mistakes it for the engine.
    """

    source: str
    outputs: tuple[str, ...]
    workdir: Path
    reference: Callable[[Path], None] | None = None
    timeout_s: float = 120.0
    options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BuildResult:
    backend: str  # The transport that ran (`cli`, `mcp_native`, ...) or `reference`.
    outputs: dict[str, Path]
    meshes: dict[str, MeshReport]
    log: str = ""
    seconds: float = 0.0

    @property
    def watertight(self) -> bool:
        return bool(self.meshes) and all(m.watertight for m in self.meshes.values())


@runtime_checkable
class BuildEngineTool(Protocol):
    engine_id: str
    transport: Transport

    def available(self) -> bool: ...

    def build(self, request: BuildRequest) -> BuildResult: ...


class ExternalBuildTool(ABC):
    """Shared `BuildEngineTool` logic; subclasses set `engine_id` / `transport` and
    implement `available()` and `_invoke()`."""

    engine_id: str = ""
    transport: Transport = "cli"

    @abstractmethod
    def available(self) -> bool: ...

    @abstractmethod
    def _invoke(self, request: BuildRequest) -> str:
        """Run `request.source` on the engine; return its log."""

    def prewarm(self) -> None:
        """Build engines start in milliseconds; nothing to warm by default."""
        return None

    def build(self, request: BuildRequest) -> BuildResult:
        workdir = Path(request.workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        if self.available():
            backend, log = self.transport, self._invoke(request)
        elif request.reference is not None:
            request.reference(workdir)
            backend, log = "reference", f"{self.engine_id} unavailable: pure-Python reference"
        else:
            raise BuildEngineUnavailableError(f"{self.engine_id} is not available here")
        seconds = time.perf_counter() - start
        missing = [name for name in request.outputs if not (workdir / name).is_file()]
        if missing:
            raise BuildEngineError(f"{self.engine_id} did not write {missing}:\n{log}")
        outputs = {name: workdir / name for name in request.outputs}
        meshes = {
            name: check_stl(path) for name, path in outputs.items() if path.suffix in MESH_SUFFIXES
        }
        return BuildResult(backend, outputs, meshes, log, seconds)


def run_cli(argv: Sequence[str], *, cwd: Path, timeout_s: float) -> str:
    """Run an engine CLI; its combined output, or `BuildEngineError` on a non-zero exit."""
    proc = subprocess.run(
        list(argv), cwd=cwd, capture_output=True, text=True, timeout=timeout_s, check=False
    )
    log = proc.stdout + proc.stderr
    if proc.returncode != 0:
        raise BuildEngineError(f"{argv[0]} exited {proc.returncode}:\n{log}")
    return log


def call_mcp_tool(
    argv: Sequence[str],
    tool: str,
    arguments: Mapping[str, Any],
    *,
    cwd: Path,
    timeout_s: float,
) -> dict[str, Any]:
    """Call one tool of a stdio MCP server (`initialize`, `initialized`, `tools/call`).

    Returns the `tools/call` result (`content`, `isError`, ...); raises `BuildEngineError`
    on a JSON-RPC error or a tool error.
    """
    messages = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "chamber", "version": "0.1"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": tool, "arguments": dict(arguments)},
        },
    ]
    stdin = "".join(json.dumps(m) + "\n" for m in messages)
    proc = subprocess.run(
        list(argv),
        cwd=cwd,
        input=stdin,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    for line in proc.stdout.splitlines():
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if not isinstance(message, dict) or message.get("id") != 2:
            continue
        if "error" in message:
            raise BuildEngineError(f"{argv[0]} {tool}: {message['error']}")
        result = message.get("result") or {}
        if result.get("isError"):
            raise BuildEngineError(f"{argv[0]} {tool} failed: {mcp_text(result)}")
        return result
    raise BuildEngineError(f"{argv[0]} returned no {tool} result:\n{proc.stdout}{proc.stderr}")


def mcp_text(result: Mapping[str, Any]) -> str:
    """The text parts of an MCP tool result, joined."""
    parts = result.get("content") or []
    return "\n".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))


__all__ = [
    "MCP_PROTOCOL_VERSION",
    "MESH_SUFFIXES",
    "BuildEngineError",
    "BuildEngineTool",
    "BuildEngineUnavailableError",
    "BuildRequest",
    "BuildResult",
    "ExternalBuildTool",
    "Transport",
    "call_mcp_tool",
    "mcp_text",
    "run_cli",
]
