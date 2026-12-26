"""`ChamberBuildAgent`: a host-side LLM coding agent for `kind = "build"` tasks.

Like `EmbodiedVLMAgent`, the agent runs in the Harbor orchestrator process, so the
sandbox needs no network: the model only reaches the task through four tools, each
executed inside the trial environment with `environment.exec()`:

* `read_file(path)`: read a text file (e.g. `/chamber/task/world/spec.yaml`),
* `write_file(path, content)`: write a script or data file (e.g. `/app/build.py`),
* `run_command(command, timeout_sec)`: run headless Blender / Python checks,
* `finish(summary)`: end the loop.

The model is called through the same `VLMBackend` interface (the OpenAI-compatible
backend by default). The full conversation, every tool call and result, token counts
and timing go to `build_trajectory.json` in `logs_dir`.
"""

import base64
import json
import posixpath
import shlex
import time
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from chamber.agents.backends import VLMBackend, VLMResponse, VLMToolCall, load_backend

AGENT_NAME = "chamber-build"
AGENT_VERSION = "0.1.0"
TRAJECTORY_NAME = "build_trajectory.json"
FINISH_TOOL = "finish"
DEFAULT_WORKDIR = "/app"
MAX_WRITE_BYTES = 90_000  # One heredoc in one `bash -c` argument (MAX_ARG_STRLEN is 128 KiB).

DEFAULT_SYSTEM_PROMPT = (
    "You are a 3D physical-coding agent working in a sandboxed Linux machine with "
    "headless Blender 4.2 (`blender -b --factory-startup --python script.py -- args`) "
    "and Python 3 with numpy, trimesh and PyYAML. There is no network and no display. "
    "You act only through tools: `read_file`, `write_file`, `run_command` and `finish`. "
    "Read the task spec, write a Blender Python script under /app, run it, check the "
    "outputs yourself (e.g. load the STL with trimesh and print watertightness, bounds "
    "and volume), fix problems, and call `finish` once the deliverables are saved. "
    "Use one or a few tool calls per turn; keep scripts self-contained."
)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "read_file",
        "description": "Read a UTF-8 text file in the sandbox (truncated to max_chars).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute path, or relative to /app."},
                "max_chars": {"type": "integer", "minimum": 1, "default": 20000},
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "Create or overwrite a text file in the sandbox (parent dirs are created).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute path, or relative to /app."},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "run_command",
        "description": (
            "Run a bash command in the sandbox (cwd /app). Returns the exit code and the "
            "truncated stdout/stderr."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout_sec": {"type": "integer", "minimum": 1, "default": 60},
            },
            "required": ["command"],
        },
    },
    {
        "name": FINISH_TOOL,
        "description": "End the task once the deliverables are saved. Give a short summary.",
        "inputSchema": {
            "type": "object",
            "properties": {"summary": {"type": "string"}},
            "required": ["summary"],
        },
    },
]
TOOL_NAMES = {t["name"] for t in TOOLS}


def truncate_middle(text: str, limit: int) -> str:
    """Keep the head and the tail (errors usually sit at the end)."""
    if len(text) <= limit:
        return text
    head = limit // 3
    tail = limit - head
    return f"{text[:head]}\n... [{len(text) - limit} chars truncated] ...\n{text[-tail:]}"


class ChamberBuildAgent(BaseAgent):
    """Closed-loop LLM coding agent for `kind = "build"` Chamber tasks."""

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *args: Any,
        backend: str | VLMBackend = "openai",
        backend_kwargs: dict[str, Any] | None = None,
        model: str | None = None,
        max_turns: int = 10,
        api_key_env: str = "OPENAI_API_KEY",
        base_url: str | None = None,
        llm_base_url: str | None = None,
        temperature: float | None = 0.0,
        max_tokens: int | None = 4096,
        workdir: str = DEFAULT_WORKDIR,
        default_command_timeout_sec: int = 60,
        max_command_timeout_sec: int = 300,
        max_output_chars: int = 6000,
        max_read_chars: int = 20000,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(logs_dir, model_name, *args, **kwargs)
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        self.max_turns = int(max_turns)
        self.workdir = workdir
        self.default_command_timeout_sec = int(default_command_timeout_sec)
        self.max_command_timeout_sec = int(max_command_timeout_sec)
        self.max_output_chars = int(max_output_chars)
        self.max_read_chars = int(max_read_chars)
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self.backend_name = backend if isinstance(backend, str) else type(backend).__name__
        self.llm_model = model or self._default_model()
        backend_kwargs = dict(backend_kwargs or {})
        if isinstance(backend, str) and backend in {"openai", "openai_compatible"}:
            backend_kwargs = {
                "model": self.llm_model,
                "base_url": llm_base_url or base_url,
                "api_key_env": api_key_env,
                "temperature": temperature,
                "max_tokens": max_tokens,
                **backend_kwargs,
            }
        self._backend_spec = backend
        self._backend_kwargs = backend_kwargs
        self._backend: VLMBackend | None = None
        self.trajectory: dict[str, Any] = {}

    def _default_model(self) -> str | None:
        if not self.model_name:
            return None
        name = self.model_name
        return name.split("/", 1)[1] if name.startswith("openai/") else name

    @staticmethod
    def name() -> str:
        return AGENT_NAME

    def version(self) -> str | None:
        return AGENT_VERSION

    @property
    def backend(self) -> VLMBackend:
        if self._backend is None:
            self._backend = load_backend(self._backend_spec, **self._backend_kwargs)
        return self._backend

    async def setup(self, environment: BaseEnvironment) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        _ = self.backend  # Fail fast on a bad backend spec.

    # ------------------------------------------------------------------ tools

    def _abspath(self, path: str) -> str:
        return posixpath.normpath(path if path.startswith("/") else f"{self.workdir}/{path}")

    async def _exec(
        self, environment: BaseEnvironment, command: str, timeout_sec: int
    ) -> tuple[int | None, str, str]:
        result = await environment.exec(command, cwd=self.workdir, timeout_sec=timeout_sec)
        return result.return_code, result.stdout or "", result.stderr or ""

    async def tool_read_file(self, env: BaseEnvironment, args: dict[str, Any]) -> tuple[str, bool]:
        path = args.get("path")
        if not isinstance(path, str) or not path:
            return "read_file needs a non-empty string `path`", True
        limit = min(int(args.get("max_chars") or self.max_read_chars), self.max_read_chars)
        full = self._abspath(path)
        rc, out, err = await self._exec(env, f"cat -- {shlex.quote(full)}", 30)
        if rc != 0:
            return f"read_file failed (rc={rc}): {truncate_middle(err or out, 2000)}", True
        return truncate_middle(out, limit), False

    async def tool_write_file(self, env: BaseEnvironment, args: dict[str, Any]) -> tuple[str, bool]:
        path, content = args.get("path"), args.get("content")
        if not isinstance(path, str) or not path or not isinstance(content, str):
            return "write_file needs string `path` and `content`", True
        data = content.encode()
        if len(data) > MAX_WRITE_BYTES:
            return f"write_file content too large ({len(data)} > {MAX_WRITE_BYTES} bytes)", True
        full = self._abspath(path)
        encoded = base64.encodebytes(data).decode()
        delim = "CHAMBER_BUILD_EOF"
        command = (
            f"mkdir -p -- {shlex.quote(posixpath.dirname(full) or '/')} && "
            f"base64 -d > {shlex.quote(full)} <<'{delim}'\n{encoded}{delim}\n"
        )
        rc, out, err = await self._exec(env, command, 30)
        if rc != 0:
            return f"write_file failed (rc={rc}): {truncate_middle(err or out, 2000)}", True
        return f"wrote {len(data)} bytes to {full}", False

    async def tool_run_command(
        self, env: BaseEnvironment, args: dict[str, Any]
    ) -> tuple[str, bool]:
        command = args.get("command")
        if not isinstance(command, str) or not command.strip():
            return "run_command needs a non-empty string `command`", True
        try:
            timeout = int(args.get("timeout_sec") or self.default_command_timeout_sec)
        except (TypeError, ValueError):
            timeout = self.default_command_timeout_sec
        timeout = max(1, min(timeout, self.max_command_timeout_sec))
        started = time.monotonic()
        try:
            rc, out, err = await self._exec(env, command, timeout)
        except Exception as exc:  # noqa: BLE001 - surface timeouts etc. to the model
            return f"run_command failed: {type(exc).__name__}: {exc}", True
        elapsed = time.monotonic() - started
        half = self.max_output_chars // 2
        text = (
            f"exit_code: {rc}\nelapsed_s: {elapsed:.1f}\n"
            f"--- stdout ---\n{truncate_middle(out, half)}\n"
            f"--- stderr ---\n{truncate_middle(err, half)}"
        )
        return text, rc != 0

    async def execute_tool(self, env: BaseEnvironment, call: VLMToolCall) -> tuple[str, bool]:
        if call.parse_error:
            return call.parse_error, True
        if call.name not in TOOL_NAMES:
            return f"Unknown tool {call.name!r}; available: {sorted(TOOL_NAMES)}", True
        if call.name == FINISH_TOOL:
            return "finished", False
        handler = {
            "read_file": self.tool_read_file,
            "write_file": self.tool_write_file,
            "run_command": self.tool_run_command,
        }[call.name]
        try:
            return await handler(env, call.arguments)
        except Exception as exc:  # noqa: BLE001 - a tool failure is an observation
            return f"{call.name} failed: {type(exc).__name__}: {exc}", True

    # ------------------------------------------------------------------ loop

    def _update_context(self, context: AgentContext, extra: dict[str, Any]) -> None:
        t = self.trajectory
        context.n_input_tokens = t["totals"]["prompt_tokens"]
        context.n_output_tokens = t["totals"]["completion_tokens"]
        context.n_cache_tokens = context.n_cache_tokens or 0
        context.metadata = {
            **(context.metadata or {}),
            "agent": AGENT_NAME,
            "backend": self.backend_name,
            "model": self.llm_model,
            "turns": len(t["turns"]),
            "tool_calls": t["totals"]["tool_calls"],
            "tool_errors": t["totals"]["tool_errors"],
            "api_requests": getattr(self._backend, "n_requests", None),
            "finished": t["finished"],
            "stop_reason": t["stop_reason"],
            **extra,
        }

    def _write_trajectory(self) -> Path:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        path = self.logs_dir / TRAJECTORY_NAME
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.trajectory, indent=2, default=str) + "\n")
        tmp.replace(path)
        return path

    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        backend = self.backend
        started = time.monotonic()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": f"Task instruction:\n{instruction.strip()}"},
        ]
        self.trajectory = t = {
            "agent": {"name": AGENT_NAME, "version": AGENT_VERSION},
            "backend": self.backend_name,
            "model": self.llm_model,
            "config": {
                "max_turns": self.max_turns,
                "workdir": self.workdir,
                "max_command_timeout_sec": self.max_command_timeout_sec,
                "max_output_chars": self.max_output_chars,
            },
            "instruction": instruction,
            "tools": [t["name"] for t in TOOLS],
            "turns": [],
            "messages": messages,
            "finished": False,
            "finish_summary": None,
            "stop_reason": None,
            "error": None,
            "totals": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "tool_calls": 0,
                "tool_errors": 0,
                "api_requests": None,
            },
        }
        nudged = False
        try:
            for turn in range(1, self.max_turns + 1):
                response = await self._complete(backend, messages, t, turn)
                if response is None:
                    break
                record = t["turns"][-1]
                assistant: dict[str, Any] = {"role": "assistant", "content": response.text}
                if response.tool_calls:
                    assistant["tool_calls"] = [c.to_openai() for c in response.tool_calls]
                messages.append(assistant)
                if not response.tool_calls:
                    if nudged:
                        t["stop_reason"] = "no_tool_calls"
                        break
                    nudged = True  # One reminder, then a text-only reply ends the loop.
                    messages.append(
                        {
                            "role": "user",
                            "content": "Act through the tools; call `finish` when the "
                            "deliverables are saved.",
                        }
                    )
                    continue
                for call in response.tool_calls:
                    t["totals"]["tool_calls"] += 1
                    call_started = time.monotonic()
                    text, is_error = await self.execute_tool(environment, call)
                    if is_error:
                        t["totals"]["tool_errors"] += 1
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
                    record["tool_results"].append(
                        {
                            "id": call.id,
                            "name": call.name,
                            "arguments": call.arguments,
                            "is_error": is_error,
                            "text": text,
                            "elapsed_s": round(time.monotonic() - call_started, 3),
                        }
                    )
                    if call.name == FINISH_TOOL and not is_error:
                        t["finished"] = True
                        t["finish_summary"] = call.arguments.get("summary")
                self._update_context(context, {})
                if t["finished"]:
                    t["stop_reason"] = "finish"
                    break
            else:
                t["stop_reason"] = "max_turns"
        except Exception as exc:
            t["error"] = f"{type(exc).__name__}: {exc}"
            t["stop_reason"] = t["stop_reason"] or "error"
            raise
        finally:
            t["wall_time_s"] = round(time.monotonic() - started, 3)
            t["totals"]["api_requests"] = getattr(backend, "n_requests", None)
            self._update_context(context, {"trajectory_path": str(self._write_trajectory())})

    async def _complete(
        self,
        backend: VLMBackend,
        messages: list[dict[str, Any]],
        t: dict[str, Any],
        turn: int,
    ) -> VLMResponse | None:
        record: dict[str, Any] = {"turn": turn, "tool_results": []}
        t["turns"].append(record)
        call_started = time.monotonic()
        try:
            response = await backend.complete(list(messages), TOOLS)
        except Exception as exc:  # noqa: BLE001 - record and stop; the verifier still grades
            self.logger.warning("LLM backend failed on turn %d: %s", turn, exc)
            record["error"] = f"{type(exc).__name__}: {exc}"
            t["error"] = record["error"]
            t["stop_reason"] = "backend_error"
            return None
        record["latency_s"] = round(time.monotonic() - call_started, 3)
        t["totals"]["prompt_tokens"] += response.prompt_tokens
        t["totals"]["completion_tokens"] += response.completion_tokens
        record["response"] = {
            "text": response.text,
            "tool_calls": [
                {"id": c.id, "name": c.name, "arguments": c.arguments, "parse_error": c.parse_error}
                for c in response.tool_calls
            ],
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "finish_reason": response.finish_reason,
        }
        return response


__all__ = ["AGENT_NAME", "AGENT_VERSION", "TOOLS", "TRAJECTORY_NAME", "ChamberBuildAgent"]
