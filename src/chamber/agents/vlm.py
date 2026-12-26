"""`EmbodiedVLMAgent`: a host-side multimodal Harbor agent driving a Chamber world.

The agent runs in the Harbor orchestrator process and reaches the world only
through `chamber-mcp-stdio`, executed inside the trial environment via
`environment.exec()` (or as a local subprocess with `mcp_transport="subprocess"`).
Each turn it trims old images with `ContextBudget`, asks the `VLMBackend` for
tool calls, executes them over MCP, and appends text results and new frames.
The episode always ends with `world_finish` so `episode_record.json` is flushed.
"""

import base64
import json
import struct
import time
from pathlib import Path
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

from chamber.agents.backends import VLMBackend, VLMResponse, load_backend
from chamber.agents.context import BudgetStats, ContextBudget, image_block, text_block
from chamber.agents.mcp_bridge import McpBridge, McpBridgeError, McpToolResult
from chamber.sdk.world import DEFAULT_WORLD_PORT
from chamber.spec.wire import MCP_PROXY_CMD

AGENT_NAME = "chamber-vlm"
AGENT_VERSION = "0.1.0"
TRAJECTORY_NAME = "vlm_trajectory.json"
FINISH_TOOL = "world_finish"

DEFAULT_SYSTEM_PROMPT = (
    "You are an embodied agent controlling a simulated world through tools. "
    "Each observation includes camera images. Act with `world_act` using the world "
    "tools listed in the world spec, look again with `world_observe` if needed, and "
    "call `world_finish` exactly once when the task is complete. Prefer one action "
    "per turn and check the new image before the next action."
)


def _truncate(text: str, limit: int = 4000) -> str:
    return text if len(text) <= limit else text[:limit] + f"... [{len(text) - limit} chars]"


PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def png_summary(images_b64: list[str]) -> list[dict[str, Any]]:
    """Size and PNG-signature check of each frame (the pixels stay out of the log)."""
    out = []
    for img in images_b64:
        try:
            raw = base64.b64decode(img, validate=True)
        except (ValueError, TypeError):
            out.append({"bytes": 0, "png": False})
            continue
        width = height = None
        if raw[:8] == PNG_MAGIC and raw[12:16] == b"IHDR":
            width, height = struct.unpack(">II", raw[16:24])
        out.append({"bytes": len(raw), "png": raw[:8] == PNG_MAGIC, "w": width, "h": height})
    return out


def _observation_step(result: McpToolResult) -> int | None:
    payload = result.json_payload()
    if isinstance(payload, dict) and isinstance(payload.get("step"), int):
        return payload["step"]
    return None


class EmbodiedVLMAgent(BaseAgent):
    """Closed-loop VLM agent for `kind = "world"` Chamber tasks."""

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        *args: Any,
        backend: str | VLMBackend = "openai",
        backend_kwargs: dict[str, Any] | None = None,
        model: str | None = None,
        max_turns: int = 30,
        max_images_in_context: int = 4,
        keep_first_image: bool = True,
        api_key_env: str = "OPENAI_API_KEY",
        base_url: str | None = None,
        llm_base_url: str | None = None,
        temperature: float | None = 0.0,
        max_tokens: int | None = 1024,
        world_port: int | None = DEFAULT_WORLD_PORT,
        mcp_cmd: str = MCP_PROXY_CMD,
        mcp_transport: str = "exec",
        mcp_timeout_sec: int = 300,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> None:
        # `base_url` is consumed here: BaseAgent rejects it unless the agent
        # declares MODEL_CONNECTION, and it belongs to the VLM backend anyway.
        super().__init__(logs_dir, model_name, *args, **kwargs)
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        if mcp_transport not in {"exec", "subprocess"}:
            raise ValueError("mcp_transport must be 'exec' or 'subprocess'")
        self.max_turns = int(max_turns)
        self.budget = ContextBudget(int(max_images_in_context), bool(keep_first_image))
        self.world_port = None if world_port is None else int(world_port)
        self.mcp_cmd = mcp_cmd
        self.mcp_transport = mcp_transport
        self.mcp_timeout_sec = int(mcp_timeout_sec)
        self.system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self.backend_name = backend if isinstance(backend, str) else type(backend).__name__
        self.vlm_model = model or self._default_model()
        backend_kwargs = dict(backend_kwargs or {})
        if isinstance(backend, str) and backend in {"openai", "openai_compatible"}:
            backend_kwargs = {
                "model": self.vlm_model,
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

    def make_bridge(self, environment: BaseEnvironment) -> McpBridge:
        if self.mcp_transport == "subprocess":
            return McpBridge.over_subprocess(
                mcp_cmd=self.mcp_cmd,
                world_port=self.world_port,
                timeout_sec=float(self.mcp_timeout_sec),
            )
        return McpBridge.over_environment(
            environment,
            mcp_cmd=self.mcp_cmd,
            world_port=self.world_port,
            timeout_sec=self.mcp_timeout_sec,
        )

    # ------------------------------------------------------------------ loop

    async def _call(self, bridge: McpBridge, name: str, arguments: dict[str, Any]) -> McpToolResult:
        try:
            return await bridge.call_tool(name, arguments)
        except McpBridgeError as exc:
            return McpToolResult(text=f"McpBridgeError: {exc}", is_error=True, texts=[str(exc)])

    def _observation_message(self, label: str, result: McpToolResult) -> dict[str, Any] | None:
        if not result.images_png_b64:
            return None
        step = _observation_step(result)
        where = f" (step {step})" if step is not None else ""
        content: list[dict[str, Any]] = [text_block(f"{label}{where}:")]
        content += [image_block(img, step) for img in result.images_png_b64]
        return {"role": "user", "content": content}

    def _update_context(self, context: AgentContext, extra: dict[str, Any]) -> None:
        t = self.trajectory
        context.n_input_tokens = t["totals"]["prompt_tokens"]
        context.n_output_tokens = t["totals"]["completion_tokens"]
        context.n_cache_tokens = context.n_cache_tokens or 0
        context.metadata = {
            **(context.metadata or {}),
            "agent": AGENT_NAME,
            "backend": self.backend_name,
            "model": self.vlm_model,
            "turns": len(t["turns"]),
            "tool_calls": t["totals"]["tool_calls"],
            "tool_errors": t["totals"]["tool_errors"],
            "images_received": t["totals"]["images_received"],
            "max_images_in_context": self.budget.max_images,
            "keep_first_image": self.budget.keep_first_image,
            "max_images_evicted": t["totals"]["max_images_evicted"],
            "finished": t["finished"],
            "auto_finished": t["auto_finished"],
            "stop_reason": t["stop_reason"],
            "api_requests": getattr(self._backend, "n_requests", None),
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
        self.trajectory = t = {
            "agent": {"name": AGENT_NAME, "version": AGENT_VERSION},
            "backend": self.backend_name,
            "model": self.vlm_model,
            "config": {
                "max_turns": self.max_turns,
                "max_images_in_context": self.budget.max_images,
                "keep_first_image": self.budget.keep_first_image,
                "world_port": self.world_port,
                "mcp_cmd": self.mcp_cmd,
                "mcp_transport": self.mcp_transport,
            },
            "instruction": instruction,
            "world_spec": None,
            "turns": [],
            "finished": False,
            "auto_finished": False,
            "stop_reason": None,
            "finish_result": None,
            "error": None,
            "totals": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "tool_calls": 0,
                "tool_errors": 0,
                "images_received": 0,
                "max_images_evicted": 0,
            },
        }
        bridge = self.make_bridge(environment)
        finish_result: McpToolResult | None = None
        try:
            tools = await bridge.list_tools()
            tool_names = {tool["name"] for tool in tools}
            spec = await self._call(bridge, "world_spec", {})
            t["world_spec"] = spec.json_payload() or spec.text
            initial = await self._call(bridge, "world_observe", {})
            t["totals"]["images_received"] += len(initial.images_png_b64)
            t["initial_images"] = png_summary(initial.images_png_b64)

            first: list[dict[str, Any]] = [
                text_block(f"Task instruction:\n{instruction.strip()}"),
                text_block(f"World spec (JSON):\n{spec.text}"),
                text_block(f"Initial observation:\n{initial.texts[0] if initial.texts else ''}"),
            ]
            obs = self._observation_message("Initial camera image", initial)
            first += obs["content"] if obs else []
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": first},
            ]

            for turn in range(1, self.max_turns + 1):
                rendered, stats = self.budget.render(messages)
                response = await self._complete(backend, rendered, tools, t, turn, stats)
                if response is None:
                    break
                record = t["turns"][-1]
                assistant: dict[str, Any] = {"role": "assistant", "content": response.text}
                if response.tool_calls:
                    assistant["tool_calls"] = [c.to_openai() for c in response.tool_calls]
                messages.append(assistant)
                if not response.tool_calls:
                    t["stop_reason"] = "no_tool_calls"
                    break

                frames: list[dict[str, Any]] = []
                for call in response.tool_calls:
                    t["totals"]["tool_calls"] += 1
                    if call.parse_error:
                        result = McpToolResult(text=call.parse_error, is_error=True)
                    elif call.name not in tool_names:
                        result = McpToolResult(
                            text=f"Unknown tool {call.name!r}; available: {sorted(tool_names)}",
                            is_error=True,
                        )
                    else:
                        result = await self._call(bridge, call.name, call.arguments)
                    if result.is_error:
                        t["totals"]["tool_errors"] += 1
                    t["totals"]["images_received"] += len(result.images_png_b64)
                    text = ("ERROR: " if result.is_error else "") + result.text
                    if result.images_png_b64:
                        text += f"\n[{len(result.images_png_b64)} image(s) in the next message]"
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
                    record["tool_results"].append(
                        {
                            "id": call.id,
                            "name": call.name,
                            "arguments": call.arguments,
                            "is_error": result.is_error,
                            "text": _truncate(result.text),
                            "n_images": len(result.images_png_b64),
                            "images": png_summary(result.images_png_b64),
                            "step": _observation_step(result),
                        }
                    )
                    frame = self._observation_message(f"Camera image after {call.name}", result)
                    if frame:
                        frames.extend(frame["content"])
                    if call.name == FINISH_TOOL and not result.is_error:
                        finish_result = result
                if frames:
                    messages.append({"role": "user", "content": frames})
                self._update_context(context, {})
                if finish_result is not None:
                    t["stop_reason"] = "world_finish"
                    break
            else:
                t["stop_reason"] = "max_turns"
        except Exception as exc:
            t["error"] = f"{type(exc).__name__}: {exc}"
            t["stop_reason"] = t["stop_reason"] or "error"
            raise
        finally:
            try:
                if finish_result is None:
                    # Safety net: always flush the episode record.
                    t["auto_finished"] = True
                    finish_result = await self._call(bridge, FINISH_TOOL, {})
                t["finished"] = not finish_result.is_error
                t["finish_result"] = finish_result.json_payload() or finish_result.text
            finally:
                await bridge.close()
                t["wall_time_s"] = round(time.monotonic() - started, 3)
                t["n_mcp_execs"] = getattr(bridge.transport, "n_execs", None)
                t["totals"]["api_requests"] = getattr(backend, "n_requests", None)
                self._update_context(context, {"trajectory_path": str(self._write_trajectory())})

    async def _complete(
        self,
        backend: VLMBackend,
        rendered: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        t: dict[str, Any],
        turn: int,
        stats: BudgetStats,
    ) -> VLMResponse | None:
        record: dict[str, Any] = {"turn": turn, "context": stats.as_dict(), "tool_results": []}
        t["turns"].append(record)
        t["totals"]["max_images_evicted"] = max(
            t["totals"]["max_images_evicted"], stats.images_evicted
        )
        try:
            response = await backend.complete(rendered, tools)
        except Exception as exc:  # noqa: BLE001 - record, then finish the episode
            self.logger.warning("VLM backend failed on turn %d: %s", turn, exc)
            record["error"] = f"{type(exc).__name__}: {exc}"
            t["error"] = record["error"]
            t["stop_reason"] = "backend_error"
            return None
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


__all__ = ["AGENT_NAME", "AGENT_VERSION", "TRAJECTORY_NAME", "EmbodiedVLMAgent"]
