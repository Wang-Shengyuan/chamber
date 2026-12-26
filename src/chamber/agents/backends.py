"""Pluggable VLM backends: OpenAI-compatible HTTP plus deterministic mocks.

Backends receive OpenAI-format chat `messages` and MCP-format `tools`
(`{"name", "description", "inputSchema"}`) and return a `VLMResponse`.
"""

import asyncio
import base64
import importlib
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from chamber.agents.context import PNG_DATA_URL_PREFIX
from chamber.sdk.png import decode_png


@dataclass
class VLMToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    id: str = ""
    parse_error: str | None = None
    raw_arguments: str | None = None

    def to_openai(self) -> dict[str, Any]:
        raw = self.raw_arguments if self.parse_error else json.dumps(self.arguments)
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": raw or "{}"},
        }


@dataclass
class VLMResponse:
    text: str | None
    tool_calls: list[VLMToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str | None = None
    raw: dict[str, Any] | None = None


class VLMBackendError(RuntimeError):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(f"[{status}] {message}" if status else message)
        self.status = status


class VLMBudgetExceededError(VLMBackendError):
    """The shared request ledger is full: no HTTP request was sent."""


REQUEST_LEDGER_ENV = "CHAMBER_VLM_REQUEST_LEDGER"
REQUEST_CAP_ENV = "CHAMBER_VLM_REQUEST_CAP"


class RequestLedger:
    """Cross-process hard cap on live HTTP requests.

    One JSON line per request attempt (timestamp + model, never credentials),
    appended under an exclusive `flock`; `reserve()` refuses once `cap` lines
    exist. Point every run of an evaluation at the same file
    (`$CHAMBER_VLM_REQUEST_LEDGER`, cap `$CHAMBER_VLM_REQUEST_CAP`) to bound the
    total number of requests across jobs, retries included.
    """

    def __init__(self, path: str | os.PathLike[str], cap: int | None = None) -> None:
        self.path = os.fspath(path)
        self.cap = cap

    @classmethod
    def from_env(cls) -> "RequestLedger | None":
        path = os.environ.get(REQUEST_LEDGER_ENV)
        if not path:
            return None
        cap = os.environ.get(REQUEST_CAP_ENV)
        return cls(path, int(cap) if cap else None)

    def count(self) -> int:
        try:
            with open(self.path, encoding="utf-8") as fh:
                return sum(1 for line in fh if line.strip())
        except FileNotFoundError:
            return 0

    def reserve(self, model: str) -> int:
        """Record one request; returns its 1-based index or raises when full."""
        import fcntl

        with open(self.path, "a+", encoding="utf-8") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                fh.seek(0)
                used = sum(1 for line in fh if line.strip())
                if self.cap is not None and used >= self.cap:
                    raise VLMBudgetExceededError(
                        f"Request budget exhausted: {used}/{self.cap} requests used"
                    )
                entry = {"n": used + 1, "t": round(time.time(), 3), "model": model}
                fh.write(json.dumps(entry) + "\n")
                fh.flush()
                return used + 1
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)


@runtime_checkable
class VLMBackend(Protocol):
    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> VLMResponse: ...


def mcp_tools_to_openai(tools: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("inputSchema") or {"type": "object", "properties": {}},
            },
        }
        for t in tools
    ]


def parse_openai_response(payload: dict[str, Any]) -> VLMResponse:
    choices = payload.get("choices") or []
    if not choices:
        raise VLMBackendError(f"Response has no choices: {str(payload)[:500]}")
    choice = choices[0] or {}
    message = choice.get("message") or {}
    content = message.get("content")
    if isinstance(content, list):  # Some servers return content parts.
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    calls: list[VLMToolCall] = []
    for i, call in enumerate(message.get("tool_calls") or []):
        fn = call.get("function") or {}
        raw = fn.get("arguments")
        args: dict[str, Any] = {}
        error = None
        if isinstance(raw, dict):
            args, raw = raw, json.dumps(raw)
        elif raw:
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                error = f"Invalid JSON arguments: {exc}"
            else:
                if isinstance(parsed, dict):
                    args = parsed
                else:
                    error = "Tool arguments must be a JSON object"
        calls.append(
            VLMToolCall(
                name=str(fn.get("name", "")),
                arguments=args,
                id=str(call.get("id") or f"call_{i}"),
                parse_error=error,
                raw_arguments=raw if isinstance(raw, str) else None,
            )
        )
    usage = payload.get("usage") or {}
    return VLMResponse(
        text=content or None,
        tool_calls=calls,
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        finish_reason=choice.get("finish_reason"),
        raw=payload,
    )


def chat_to_responses_input(
    messages: Sequence[dict[str, Any]],
) -> tuple[str | None, list[dict[str, Any]]]:
    """OpenAI chat `messages` -> Responses API `(instructions, input items)`."""
    instructions: list[str] = []
    items: list[dict[str, Any]] = []
    for msg in messages:
        role, content = msg.get("role"), msg.get("content")
        if role == "system":
            instructions.append(content if isinstance(content, str) else json.dumps(content))
        elif role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": msg.get("tool_call_id", ""),
                    "output": content if isinstance(content, str) else json.dumps(content),
                }
            )
        elif role == "assistant":
            if content:
                items.append({"role": "assistant", "content": content})
            for call in msg.get("tool_calls") or []:
                fn = call.get("function") or {}
                items.append(
                    {
                        "type": "function_call",
                        "call_id": call.get("id", ""),
                        "name": fn.get("name", ""),
                        "arguments": fn.get("arguments") or "{}",
                    }
                )
        else:
            parts: list[dict[str, Any]] = []
            for block in content if isinstance(content, list) else [content]:
                if isinstance(block, str):
                    parts.append({"type": "input_text", "text": block})
                elif block.get("type") == "text":
                    parts.append({"type": "input_text", "text": block.get("text", "")})
                elif block.get("type") == "image_url":
                    image = block.get("image_url") or {}
                    part = {"type": "input_image", "image_url": image.get("url", "")}
                    if image.get("detail"):
                        part["detail"] = image["detail"]
                    parts.append(part)
            items.append({"role": "user", "content": parts})
    return ("\n\n".join(instructions) or None), items


def parse_responses_response(payload: dict[str, Any]) -> VLMResponse:
    """A Responses API (`/responses`) payload -> `VLMResponse`."""
    output = payload.get("output")
    if not isinstance(output, list):
        raise VLMBackendError(f"Response has no output: {str(payload)[:500]}")
    texts: list[str] = []
    calls: list[VLMToolCall] = []
    for item in output:
        kind = item.get("type")
        if kind == "message":
            for part in item.get("content") or []:
                if part.get("type") in {"output_text", "text"}:
                    texts.append(part.get("text", ""))
        elif kind == "function_call":
            raw = item.get("arguments") or ""
            args: dict[str, Any] = {}
            error = None
            try:
                parsed = json.loads(raw) if raw else {}
            except json.JSONDecodeError as exc:
                error = f"Invalid JSON arguments: {exc}"
            else:
                if isinstance(parsed, dict):
                    args = parsed
                else:
                    error = "Tool arguments must be a JSON object"
            calls.append(
                VLMToolCall(
                    name=str(item.get("name", "")),
                    arguments=args,
                    id=str(item.get("call_id") or item.get("id") or f"call_{len(calls)}"),
                    parse_error=error,
                    raw_arguments=raw,
                )
            )
    usage = payload.get("usage") or {}
    return VLMResponse(
        text="".join(texts) or None,
        tool_calls=calls,
        prompt_tokens=int(usage.get("input_tokens") or 0),
        completion_tokens=int(usage.get("output_tokens") or 0),
        finish_reason=payload.get("status"),
        raw=payload,
    )


PostJson = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]
_RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


def _urllib_post_json(
    url: str, headers: dict[str, str], body: dict[str, Any], timeout: float
) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST")
    for key, value in headers.items():
        req.add_header(key, value)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:2000]
        raise VLMBackendError(f"HTTP error from {url}: {detail}", exc.code) from None
    except (urllib.error.URLError, OSError) as exc:
        raise VLMBackendError(f"Cannot reach {url}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise VLMBackendError(f"Non-JSON response from {url}: {exc}") from exc


class OpenAICompatibleVLMBackend:
    """`/v1/chat/completions` client with multimodal `image_url` + tool calling.

    Stdlib only (`urllib`, run in a worker thread). The API key comes from
    `api_key` or the `api_key_env` environment variable. `api="responses"` talks
    to `/responses` instead (needed by reasoning models that refuse function
    tools on chat completions); `reasoning_effort` then goes to `reasoning.effort`.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float | None = 0.0,
        max_tokens: int | None = 1024,
        timeout_sec: float = 120.0,
        max_retries: int = 2,
        retry_backoff_sec: float = 1.0,
        extra_body: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
        parallel_tool_calls: bool | None = None,
        post_json: PostJson | None = None,
        ledger: RequestLedger | None = None,
        api: str = "chat",
        reasoning_effort: str | None = None,
    ) -> None:
        if not model:
            raise ValueError("OpenAICompatibleVLMBackend needs a model name")
        self.model = model
        self.base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key_env = api_key_env
        self.api_key = api_key if api_key is not None else os.environ.get(api_key_env)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.retry_backoff_sec = retry_backoff_sec
        self.extra_body = dict(extra_body or {})
        self.extra_headers = dict(extra_headers or {})
        self.parallel_tool_calls = parallel_tool_calls
        self._post_json = post_json or _urllib_post_json
        self.ledger = ledger if ledger is not None else RequestLedger.from_env()
        self.n_requests = 0  # HTTP attempts sent by this backend, retries included.
        if api not in {"chat", "responses"}:
            raise ValueError("api must be 'chat' or 'responses'")
        self.api = api
        self.reasoning_effort = reasoning_effort

    @property
    def url(self) -> str:
        return f"{self.base_url}/{'responses' if self.api == 'responses' else 'chat/completions'}"

    def headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def build_payload(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        if self.api == "responses":
            return self._responses_payload(messages, tools)
        body: dict[str, Any] = {"model": self.model, "messages": messages}
        if self.reasoning_effort is not None:
            body["reasoning_effort"] = self.reasoning_effort
        if tools:
            body["tools"] = mcp_tools_to_openai(tools)
            body["tool_choice"] = "auto"
            if self.parallel_tool_calls is not None:
                body["parallel_tool_calls"] = self.parallel_tool_calls
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.max_tokens is not None:
            body["max_tokens"] = self.max_tokens
        body.update(self.extra_body)
        return body

    def _responses_payload(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        instructions, items = chat_to_responses_input(messages)
        body: dict[str, Any] = {"model": self.model, "input": items, "store": False}
        if instructions:
            body["instructions"] = instructions
        if tools:
            body["tools"] = [
                {"type": "function", **t["function"]} for t in mcp_tools_to_openai(tools)
            ]
            body["tool_choice"] = "auto"
            if self.parallel_tool_calls is not None:
                body["parallel_tool_calls"] = self.parallel_tool_calls
        if self.reasoning_effort is not None:
            body["reasoning"] = {"effort": self.reasoning_effort}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.max_tokens is not None:
            body["max_output_tokens"] = self.max_tokens
        body.update(self.extra_body)
        return body

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> VLMResponse:
        if not self.api_key and "api.openai.com" in self.base_url:
            raise VLMBackendError(f"No API key: set ${self.api_key_env}")
        body = self.build_payload(messages, tools)
        attempt = 0
        while True:
            if self.ledger is not None:
                self.ledger.reserve(self.model)  # Raises before sending when full.
            self.n_requests += 1
            try:
                payload = await asyncio.to_thread(
                    self._post_json, self.url, self.headers(), body, self.timeout_sec
                )
                break
            except VLMBackendError as exc:
                retryable = exc.status is None or exc.status in _RETRY_STATUS
                if not retryable or attempt >= self.max_retries:
                    raise
                attempt += 1
                await asyncio.sleep(self.retry_backoff_sec * 2 ** (attempt - 1))
        if isinstance(payload, dict) and payload.get("error"):
            raise VLMBackendError(f"API error: {payload['error']}")
        if self.api == "responses":
            return parse_responses_response(payload)
        return parse_openai_response(payload)


Script = Sequence[
    VLMResponse | dict[str, Any] | Callable[[list[dict[str, Any]], list[dict[str, Any]]], Any]
]


class ScriptedVLMBackend:
    """Replays a fixed script; then answers with text only (ending the loop)."""

    def __init__(self, script: Script, final_text: str = "done") -> None:
        self.script = list(script)
        self.final_text = final_text
        self.calls: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> VLMResponse:
        self.calls.append((messages, tools))
        index = len(self.calls) - 1
        if index >= len(self.script):
            return VLMResponse(text=self.final_text, prompt_tokens=_approx_tokens(messages))
        item = self.script[index]
        if callable(item):
            item = item(messages, tools)
            if asyncio.iscoroutine(item):
                item = await item
        if isinstance(item, Exception):
            raise item
        if isinstance(item, dict):
            item = response_from_dict(item, index)
        return item


def response_from_dict(data: dict[str, Any], index: int = 0) -> VLMResponse:
    """A `VLMResponse` from JSON (`{"text": ..., "tool_calls": [{"name", "arguments"}]}`),
    so `--ak backend=scripted` scripts can be passed on the command line."""
    calls = [
        VLMToolCall(
            name=c["name"],
            arguments=dict(c.get("arguments") or {}),
            id=c.get("id") or f"call_{index}_{j}",
        )
        for j, c in enumerate(data.get("tool_calls") or [])
    ]
    return VLMResponse(text=data.get("text"), tool_calls=calls)


def _approx_tokens(messages: list[dict[str, Any]]) -> int:
    chars = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            chars += sum(len(b.get("text", "")) for b in content if isinstance(b, dict))
            n_images = sum(
                1 for b in content if isinstance(b, dict) and b.get("type") == "image_url"
            )
            chars += 85 * 4 * n_images  # ~85 tokens per low-detail image
    return (chars + 3) // 4


def latest_png(messages: list[dict[str, Any]]) -> bytes | None:
    for msg in reversed(messages):
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in reversed(content):
            if isinstance(block, dict) and block.get("type") == "image_url":
                url = (block.get("image_url") or {}).get("url", "")
                if url.startswith(PNG_DATA_URL_PREFIX):
                    return base64.b64decode(url[len(PNG_DATA_URL_PREFIX) :])
    return None


AGENT_RGB = (220, 40, 40)
GOAL_RGB = (40, 170, 70)


def locate_colors(
    png: bytes, colors: dict[str, tuple[int, int, int]]
) -> dict[str, tuple[float, float] | None]:
    """Pixel-space centroid of each exact RGB color (None if absent)."""
    width, height, channels, pixels = decode_png(png)
    sums = {k: [0, 0, 0] for k in colors}
    lookup = {rgb: k for k, rgb in colors.items()}
    for y in range(height):
        row = y * width * channels
        for x in range(width):
            i = row + x * channels
            key = lookup.get((pixels[i], pixels[i + 1], pixels[i + 2]))
            if key is not None:
                acc = sums[key]
                acc[0] += x
                acc[1] += y
                acc[2] += 1
    return {k: (s[0] / s[2], s[1] / s[2]) if s[2] else None for k, s in sums.items()}


class DummyPixelSolverVLMBackend:
    """Solves `DummyWorld` from pixels only: red agent square to green goal.

    Reads the most recent PNG in the context, emits one `world_act` move per
    turn (x first, then y), and calls `world_finish` once the goal pixels are
    covered by the agent. With no image in context it calls `world_observe`.
    """

    def __init__(self, tolerance_px: float = 2.0, max_moves: int = 100) -> None:
        self.tolerance_px = tolerance_px
        self.max_moves = max_moves
        self.n_calls = 0
        self.moves: list[str] = []

    def _call(self, name: str, arguments: dict[str, Any] | None = None) -> VLMToolCall:
        return VLMToolCall(name=name, arguments=arguments or {}, id=f"call_{self.n_calls}")

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> VLMResponse:
        self.n_calls += 1
        tokens = _approx_tokens(messages)
        png = latest_png(messages)
        if png is None:
            call, text = self._call("world_observe"), "I need an observation."
        else:
            found = locate_colors(png, {"agent": AGENT_RGB, "goal": GOAL_RGB})
            agent, goal = found["agent"], found["goal"]
            if goal is None or agent is None or len(self.moves) >= self.max_moves:
                call, text = self._call("world_finish"), "The red square is on the goal."
            else:
                dx, dy = goal[0] - agent[0], goal[1] - agent[1]
                if abs(dx) > self.tolerance_px:
                    direction = "right" if dx > 0 else "left"
                elif abs(dy) > self.tolerance_px:
                    direction = "down" if dy > 0 else "up"
                else:
                    direction = None
                if direction is None:
                    call, text = self._call("world_finish"), "Aligned with the goal."
                else:
                    self.moves.append(direction)
                    call = self._call(
                        "world_act", {"tool": "move", "args": {"direction": direction}}
                    )
                    text = f"Goal is {direction}; moving {direction}."
        return VLMResponse(text=text, tool_calls=[call], prompt_tokens=tokens, completion_tokens=12)


BACKEND_ALIASES = {
    "openai": "openai",
    "openai_compatible": "openai",
    "mock_dummy_solver": "mock_dummy_solver",
    "dummy_pixel_solver": "mock_dummy_solver",
    "scripted": "scripted",
}


def load_backend(spec: str | VLMBackend, **kwargs: Any) -> VLMBackend:
    """Build a backend from an alias, a `module:Class` path, or pass one through."""
    if not isinstance(spec, str):
        return spec
    kind = BACKEND_ALIASES.get(spec)
    if kind == "openai":
        return OpenAICompatibleVLMBackend(**kwargs)
    if kind == "mock_dummy_solver":
        return DummyPixelSolverVLMBackend(**kwargs)
    if kind == "scripted":
        return ScriptedVLMBackend(kwargs.pop("script", []), **kwargs)
    if ":" in spec:
        module_name, _, attr = spec.partition(":")
        obj = getattr(importlib.import_module(module_name), attr)
        backend = obj(**kwargs) if isinstance(obj, type) or callable(obj) else obj
        if not hasattr(backend, "complete"):
            raise TypeError(f"{spec} did not produce a VLMBackend (no complete())")
        return backend
    raise ValueError(f"Unknown VLM backend {spec!r}; use {sorted(BACKEND_ALIASES)} or module:Class")


__all__ = [
    "DummyPixelSolverVLMBackend",
    "OpenAICompatibleVLMBackend",
    "RequestLedger",
    "ScriptedVLMBackend",
    "VLMBackend",
    "VLMBackendError",
    "VLMBudgetExceededError",
    "VLMResponse",
    "VLMToolCall",
    "latest_png",
    "load_backend",
    "locate_colors",
    "chat_to_responses_input",
    "mcp_tools_to_openai",
    "parse_openai_response",
    "parse_responses_response",
    "response_from_dict",
]
