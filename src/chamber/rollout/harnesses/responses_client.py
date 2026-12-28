"""Per-episode client for stateless OpenAI Responses endpoints."""

import asyncio
import json
import os
import re
import time
import uuid
from contextlib import nullcontext, suppress
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlparse

import httpx

from chamber.rollout.episode import DEFAULT_TOOL_OUTPUT_TOKENS
from chamber.rollout.harnesses.vlm_tools import (
    IncompleteResponse,
    ProviderTimeoutError,
    RequestProgress,
    ToolCall,
    ToolTurnResponse,
    episode_deadline,
    validated_usage,
)
from chamber.rollout.protocol import PolicyError

_HTTP_TIMEOUTS = {408, 504}
_RETRYABLE_STATUSES = {429, 502, 503} | _HTTP_TIMEOUTS
_MODEL_ALIASES = {"k3.2-flash": "kimi-k3.2-flash"}


def resolve_api_key(path: str | None = None) -> str | None:
    if path is not None:
        try:
            key = Path(path).expanduser().read_text(encoding="utf-8").strip()
        except (OSError, ValueError, RuntimeError):
            raise ValueError("Cannot read --api-key-file") from None
        if not key:
            raise ValueError("Empty --api-key-file")
    else:
        key = (os.getenv("CHAMBER_POLICY_API_KEY") or "").strip() or (
            os.getenv("OPENAI_API_KEY") or ""
        ).strip()
    if key and (not key.isascii() or not key.isprintable() or " " in key):
        raise ValueError("Invalid API key format")
    return key or None


def _inputs(messages, outputs):
    instructions = []
    items = []
    prior = iter(outputs)
    for message in messages:
        role = message["role"]
        content = message.get("content") or ""
        if role == "system":
            instructions.append(content)
        elif role == "user":
            parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
            items.append(
                {
                    "role": role,
                    "content": [
                        {"type": "input_image", "image_url": p["image_url"]["url"]}
                        if p["type"] == "image_url"
                        else {"type": "input_text", "text": p["text"]}
                        for p in parts
                    ],
                }
            )
        elif role == "assistant":
            # Keep interleaved reasoning (including encrypted content) and calls intact.
            # Only the user frames in the current bounded history are ever re-encoded.
            items.extend(next(prior))
        elif role == "tool":
            items.append(
                dict(type="function_call_output", call_id=message["tool_call_id"], output=content)
            )
        else:
            raise PolicyError("Unsupported message role")
    return "\n\n".join(instructions), items


async def _stream(response, progress: RequestProgress):
    data = []
    done = {}
    async for line in response.aiter_lines():
        if line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
        if line or not data:
            continue
        payload = "\n".join(data)
        data.clear()
        if payload == "[DONE]":
            break
        event = json.loads(payload)
        progress.capture_usage(event)
        kind = event["type"]
        if kind in ("response.failed", "error"):
            raise PolicyError("Responses stream failed")
        if kind == "response.incomplete":
            return {**event["response"], "status": "incomplete"}
        if kind == "response.output_item.done":
            index = event.get("output_index", len(done))
            if type(index) is not int or index < 0 or index in done:
                raise PolicyError("Invalid output index")
            done[index] = event["item"]
        if kind == "response.completed":
            result = event["response"]
            if done:
                output = result.get("output")
                if output:
                    if any(i >= len(output) or output[i] != item for i, item in done.items()):
                        raise PolicyError("Inconsistent Responses output")
                else:
                    result["output"] = [done[i] for i in range(len(done))]
            return result
    raise PolicyError("Responses stream ended before completion")


def _capture_error_usage(payload: bytes, progress: RequestProgress) -> None:
    """Extract validated usage from JSON or SSE error responses without leaking bodies."""
    text = payload.decode("utf-8-sig", errors="ignore")
    with suppress(ValueError, RecursionError):
        progress.capture_usage(json.loads(text))
        return
    data: list[str] = []
    # WHATWG EventSource splits only on CRLF, CR, or LF (never Unicode U+2028/U+2029).
    for line in [*re.split(r"\r\n|\r|\n", text), ""]:
        if line == "":
            if data:
                chunk = "\n".join(data).strip()
                data.clear()
                if chunk and chunk != "[DONE]":
                    try:
                        progress.capture_usage(json.loads(chunk))
                    except (ValueError, RecursionError):
                        if '"usage"' in chunk:
                            progress.unbilled = False
        elif line.startswith("data:"):
            value = line[5:]
            data.append(value[1:] if value.startswith(" ") else value)
        elif '"usage"' in line:
            # A malformed JSON receipt is not evidence of a free request.
            progress.unbilled = False


def _model_matches(requested: str, returned: str) -> bool:
    """Allow a provider namespace or snapshot without relaxing the model family."""
    provider, _, model = requested.rpartition("/")
    actual_provider, _, actual = returned.rpartition("/")
    if provider != actual_provider:
        if provider and actual_provider:
            return False
        if not re.fullmatch(r"[\w.-]+", provider or actual_provider):
            return False
    if actual == model:
        return True
    # Strip a snapshot only from the reply. A pinned request must match its own date.
    base = re.sub(r"-(?:\d{4}-\d{2}-\d{2}|\d{8}|latest|preview)\Z", "", actual)
    return _MODEL_ALIASES.get(model, model) == _MODEL_ALIASES.get(base, base)


def _verify(response, model, names, seen):
    returned = response.get("model")
    if not isinstance(returned, str) or not _model_matches(model, returned):
        raise PolicyError("Responses model mismatch")
    if response.get("status") == "incomplete":
        raise IncompleteResponse(response)
    if response.get("status") != "completed":
        raise PolicyError("Responses request did not complete")
    turn = ToolTurnResponse(usage=validated_usage(response.get("usage")), raw=response)
    for item in response["output"]:
        if item.get("status") == "incomplete":
            raise IncompleteResponse(response)
        if item.get("status", "completed") != "completed":
            raise PolicyError("Incomplete Responses output item")
        if item["type"] == "reasoning":
            turn.reasoning_items.append(item)
        elif item["type"] == "message":
            for part in item["content"]:
                if part["type"] == "output_text":
                    turn.text += part["text"]
        elif item["type"] == "function_call":
            name, key = item["name"], item["call_id"]
            if name not in names or not isinstance(key, str) or not key.strip() or key in seen:
                raise PolicyError("Undeclared tool or invalid call ID")
            args = item["arguments"]
            if not isinstance(args, str) or not isinstance(json.loads(args), dict):
                raise PolicyError("Invalid function arguments")
            seen.add(key)
            turn.tool_calls.append(ToolCall(key, name, args))
        else:
            raise PolicyError("Unexpected Responses output item")
    if not turn.tool_calls and not turn.text.strip():
        raise PolicyError("Empty Responses output")
    return turn


def _retry_delay(header, attempt):
    try:
        delay = float(header)
    except (ValueError, TypeError):
        try:
            delay = parsedate_to_datetime(header).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            delay = 2**attempt
    return min(30.0, max(0.0, delay))


async def request_with_retries(client, send, *, retryable=_HTTP_TIMEOUTS):
    """Retry only complete, unbilled HTTP errors.

    Each send captures usage and returns (status, result, Retry-After). A transport
    or stream failure escapes immediately, as it may have consumed a partial turn.
    """
    progress = client.progress
    loop = asyncio.get_running_loop()
    deadline = episode_deadline.get()
    status = None
    try:
        async with asyncio.timeout_at(deadline) as budget:
            for attempt in range(client.max_retries + 1):
                progress.phase = "queue"
                async with client.semaphore or nullcontext():
                    # Initial queue time belongs to the episode. Retries, including
                    # backoff and requeueing, share the first dispatch's timeout.
                    now = loop.time()
                    if not attempt:
                        limit = now + client.timeout
                        deadline = min(limit, deadline) if deadline is not None else limit
                        budget.reschedule(deadline)
                    if now >= deadline:
                        raise TimeoutError
                    progress.dispatch()
                    status, result, retry_after = await send()
                if (
                    status not in retryable
                    or attempt == client.max_retries
                    or not progress.unbilled
                ):
                    if status in _HTTP_TIMEOUTS:
                        raise ProviderTimeoutError(
                            f"Provider request timed out (HTTP {status})", progress
                        )
                    return status, result
                progress.usage = None
                progress.usage_inconsistent = False
                progress.phase = "backoff"
                delay = _retry_delay(retry_after, attempt)
                if loop.time() + delay >= deadline:
                    raise TimeoutError
                await asyncio.sleep(delay)
    except TimeoutError:
        raise ProviderTimeoutError("Provider request timed out", progress) from None
    except asyncio.CancelledError:
        # A gateway timeout was already received. Keep that classification
        # if its retry is interrupted, but preserve ordinary cancellation.
        if status not in _HTTP_TIMEOUTS:
            raise
        raise ProviderTimeoutError("Provider retry interrupted", progress) from None


@dataclass
class ResponsesTools:
    base_url: str
    api_key: str | None = field(repr=False)
    model: str
    timeout: float = 900
    reasoning_effort: str | None = None
    stream: bool = True
    prompt_cache_key: str | None = None
    idle_timeout: float | None = None
    semaphore: asyncio.Semaphore | None = None
    max_retries: int = 3
    release_session: bool | None = None
    progress: RequestProgress = field(default_factory=RequestProgress, init=False)
    _outputs: list[list[dict]] = field(default_factory=list, init=False, repr=False)
    _client: httpx.AsyncClient = field(init=False, repr=False)

    def __post_init__(self):
        key = self.prompt_cache_key or uuid.uuid4().hex
        self.prompt_cache_key = re.sub(r"[^A-Za-z0-9_-]", "_", key)[:128]
        host = (urlparse(self.base_url).hostname or "").lower()
        loopback = host in ("127.0.0.1", "localhost", "::1")
        if self.release_session is None:
            self.release_session = self.base_url.rstrip("/").endswith("/pool/v1")
        self._client = httpx.AsyncClient(
            trust_env=not loopback,
            follow_redirects=False,
            timeout=httpx.Timeout(
                self.timeout if self.idle_timeout is None else self.idle_timeout,
                connect=min(30.0, self.timeout),
            ),
        )

    async def close(self):
        try:
            if self.release_session and self.prompt_cache_key:
                headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
                with suppress(Exception):
                    await self._client.post(
                        f"{self.base_url.rstrip('/')}/sessions/{self.prompt_cache_key}/release",
                        json={},
                        headers=headers,
                        timeout=10.0,
                    )
        finally:
            await self._client.aclose()

    async def turn(self, *, messages, tools, max_tokens=None):
        self.progress = RequestProgress()
        try:
            instructions, items = _inputs(messages, self._outputs)
            definitions = [{"type": "function", **t["function"]} for t in tools]
            body = dict(
                model=self.model,
                instructions=instructions,
                input=items,
                tools=definitions,
                prompt_cache_key=self.prompt_cache_key,
                store=False,
                stream=self.stream,
            )
            if self.reasoning_effort is not None:
                body["reasoning"] = {"effort": self.reasoning_effort}
            if max_tokens is None:
                max_tokens = DEFAULT_TOOL_OUTPUT_TOKENS
            if type(max_tokens) is not int or max_tokens <= 0:
                raise PolicyError("max_output_tokens must be a positive integer")
            body["max_output_tokens"] = max_tokens
            response = await self._request(body)
            if self.api_key and self.api_key in json.dumps(response, ensure_ascii=False):
                raise PolicyError("Credentials detected in provider output")
            if self.progress.usage is not None:
                response["usage"] = self.progress.usage
            seen = {i["call_id"] for i in items if i.get("type") == "function_call"}
            turn = _verify(response, self.model, {t["name"] for t in definitions}, seen)
            turn.usage_inconsistent = self.progress.usage_inconsistent
            self._outputs.append(response["output"])
            return turn
        except (PolicyError, asyncio.CancelledError) as exc:
            self.progress.annotate(exc, include_usage=True)
            raise
        except httpx.TimeoutException:
            error = ProviderTimeoutError("Responses network phase timed out", self.progress)
        except TimeoutError:
            error = ProviderTimeoutError("Responses request timed out", self.progress)
        except Exception:
            # Provider bodies and transport exceptions can contain request credentials.
            error = PolicyError("Responses request failed or malformed response")
        self.progress.annotate(error, include_usage=True)
        raise error from None

    async def _request(self, body):
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

        async def send():
            async with self._client.stream(
                "POST", self.base_url.rstrip("/") + "/responses", json=body, headers=headers
            ) as response:
                if response.status_code != 200:
                    # Keep the status even for non-JSON or SSE gateway error responses.
                    _capture_error_usage(await response.aread(), self.progress)
                    return response.status_code, None, response.headers.get("Retry-After")
                if self.stream:
                    result = await _stream(response, self.progress)
                else:
                    result = json.loads(await response.aread())
                    self.progress.capture_usage(result)
                return 200, result, None

        status, result = await request_with_retries(self, send, retryable=_RETRYABLE_STATUSES)
        if status != 200:
            raise PolicyError(f"Responses request failed (HTTP {status})")
        return result
