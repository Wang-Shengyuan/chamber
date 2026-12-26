"""Ready-made `PolicyClient`s: baselines, OpenAI-compatible VLM servers, local VLMs, VLAs.

Stdlib + numpy at import time; `httpx`, `torch`, `transformers`, `peft` and `lerobot` are
imported only when a policy that needs them is built.

* `RandomActionPolicy`: uniform actions in the world's bounds (`action_dim` / `action_low`
  / `action_high` from the task worker's reset observation, the request's
  `task_metadata`, or the constructor), optionally as `chunk`-step action chunks.
* `CallablePolicy`: any `fn(request) -> action | PolicyResponse` (sync or async).
* `OpenAICompatVlmPolicy`: a vLLM / SGLang server. `api="chat"` posts
  `/v1/chat/completions` (images as PNG data URLs, `logprobs` + `return_token_ids`);
  `api="generate"` posts SGLang's native `/generate` (token-in: a prompt builder may
  return `input_ids`; `output_token_logprobs` give the exact sampled ids). The routing key
  travels as the `X-Session-Id` header (and optionally a body field) for sticky sessions /
  prefix-cache routing. `action_parser(text, request)` turns the completion into an
  action. `reload_weights` / `sleep` / `wake_up` call the server's control endpoints
  (SGLang `/update_weights_from_disk`, vLLM `/sleep?level=N` + `/wake_up` by default).
* `LocalTorchVlmPolicy`: an in-process Hugging Face (optionally PEFT/LoRA) VLM with
  batched generation, exact `prompt_ids` / `response_ids` / per-token `logprobs`,
  in-memory `reload_weights` and `sleep` (to CPU) / `wake_up`.
* `VlaPolicyClient`: continuous action-chunk VLAs, either a batched HTTP policy server
  (`POST {server_url}/infer_batch`) or an in-process model with LeRobot's
  `predict_action_chunk` API (`from_lerobot_pretrained`, e.g. pi0.5), batched over
  multi-camera RGB + proprio + the language instruction.

Every policy reads the instruction / action spec the task worker puts in an episode's
reset observation (remembered per `session_id`), so later turns need not repeat them.
"""

import asyncio
import base64
import inspect
import json
import re
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from chamber.rollout.action_spec import ActionSpec
from chamber.rollout.protocol import PolicyRequest, PolicyResponse
from chamber.rollout.transport import JsonHttp as JsonHttp

RESET_KEYS = ("instruction", "action_dim", "action_low", "action_high", "action_spec")
SESSION_HEADER = "X-Session-Id"


# --------------------------------------------------------------------------- helpers


class SessionMemory:
    """The reset-only observation fields of recent sessions (bounded LRU)."""

    def __init__(self, capacity: int = 8192) -> None:
        self.capacity = capacity
        self._data: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def info(self, request: PolicyRequest) -> dict[str, Any]:
        obs = request.observation
        known = self._data.pop(request.session_id, {})
        known |= {k: obs[k] for k in RESET_KEYS if k in obs}
        meta = request.task_metadata or {}
        known |= {k: meta[k] for k in RESET_KEYS if k in meta and k not in known}
        self._data[request.session_id] = known
        while len(self._data) > self.capacity:
            self._data.popitem(last=False)
        return known


def images_of(observation: Mapping[str, Any]) -> dict[str, Any]:
    """Camera frames of an observation: its `H x W x C` arrays, by camera name."""
    return {k: v for k, v in observation.items() if getattr(v, "ndim", 0) == 3}


def png_data_url(frame: Any) -> str:
    from chamber.sdk.frames import frame_png

    return "data:image/png;base64," + base64.b64encode(frame_png(frame)).decode()


def _floats(value: Any) -> list[float]:
    return [float(x) for x in (value.tolist() if hasattr(value, "tolist") else value)]


def default_prompt(request: PolicyRequest, info: Mapping[str, Any]) -> str:
    spec = ActionSpec.from_info(info)
    lines = [f"Task: {info.get('instruction') or 'complete the task'}"]
    proprio = request.observation.get("proprio")
    if proprio is not None:
        lines.append(f"Proprio: {json.dumps([round(x, 4) for x in _floats(proprio)])}")
    lines.append(f"Reply with the next action as a JSON list of {spec.prompt()}.")
    return "\n".join(lines)


_ARRAY = re.compile(r"\[[-+0-9eE.,\s\[\]]*\]")
_THINK = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def split_reasoning(text: str, explicit: str | None = None) -> tuple[str, str]:
    """Split `(reasoning, answer)` from `reasoning_content` or `<think>` tags."""
    if explicit:
        return str(explicit).strip(), text
    matches = _THINK.findall(text or "")
    if not matches:
        return "", text
    reasoning = "\n".join(m.strip() for m in matches if m.strip())
    answer = _THINK.sub("", text).strip()
    return reasoning, answer


def parse_action_text(text: str, request: PolicyRequest | None = None) -> Any:
    """The first JSON list (or list of lists: an action chunk) of numbers in `text`.

    When `<think>...</think>` tags are present, prefer numbers outside the thinking block so
    scratchpad lists never shadow the final action."""
    _, answer = split_reasoning(text)
    for candidate in (answer, text):
        for match in _ARRAY.finditer(candidate or ""):
            try:
                value = json.loads(match.group(0))
            except json.JSONDecodeError:
                continue
            if isinstance(value, list) and value:
                return value
    raise ValueError(f"no action list in policy output {text[:200]!r}")


class _Versioned:
    """`version` plus a no-op `reload_weights` / `sleep` / `wake_up` (baselines)."""

    def __init__(self, version: str) -> None:
        self._version = version
        self.reloads: list[str] = []
        self.asleep = False

    @property
    def version(self) -> str:
        return self._version

    async def reload_weights(self, version: str, state_ref: Any) -> None:
        self._version = version
        self.reloads.append(version)

    async def sleep(self, level: int = 1) -> None:
        self.asleep = True

    async def wake_up(self) -> None:
        self.asleep = False


# --------------------------------------------------------------------------- baselines


class RandomActionPolicy(_Versioned):
    """Uniform random actions (or `chunk`-step chunks) in the world's action bounds."""

    def __init__(
        self,
        action_dim: int | None = None,
        *,
        low: float | None = None,
        high: float | None = None,
        chunk: int = 1,
        seed: int = 0,
        version: str = "random",
    ) -> None:
        import numpy as np

        super().__init__(version)
        self.action_dim, self.low, self.high, self.chunk = action_dim, low, high, chunk
        self.rng = np.random.default_rng(seed)
        self.memory = SessionMemory()

    async def infer_batch(
        self, requests: Sequence[PolicyRequest], *, routing_key: str | None = None
    ) -> list[PolicyResponse]:
        out = []
        for request in requests:
            info = self.memory.info(request)
            spec = ActionSpec.from_info(info)
            if self.action_dim or self.low is not None or self.high is not None:
                spec = ActionSpec(
                    self.action_dim or spec.dim,
                    self.low if self.low is not None else spec.low,
                    self.high if self.high is not None else spec.high,
                )
            action = spec.sample(self.rng, self.chunk)
            out.append(PolicyResponse(action=action, policy_version=self.version))
        return out


class CallablePolicy(_Versioned):
    """`fn(request)` (sync or async) -> an action or a full `PolicyResponse`, per request.

    `on_reload(version, state_ref)` (optional, sync or async) receives weight reloads.
    """

    def __init__(
        self,
        fn: Callable[[PolicyRequest], Any],
        *,
        version: str = "callable",
        on_reload: Callable[[str, Any], Any] | None = None,
    ) -> None:
        super().__init__(version)
        self.fn = fn
        self.on_reload = on_reload

    async def infer_batch(
        self, requests: Sequence[PolicyRequest], *, routing_key: str | None = None
    ) -> list[PolicyResponse]:
        out = []
        for request in requests:
            result = self.fn(request)
            if inspect.isawaitable(result):
                result = await result
            if not isinstance(result, PolicyResponse):
                result = PolicyResponse(action=result)
            result.policy_version = result.policy_version or self.version
            out.append(result)
        return out

    async def reload_weights(self, version: str, state_ref: Any) -> None:
        if self.on_reload is not None:
            result = self.on_reload(version, state_ref)
            if inspect.isawaitable(result):
                await result
        await super().reload_weights(version, state_ref)


# --------------------------------------------------------------------------- VLM servers


PromptBuilder = Callable[[PolicyRequest, Mapping[str, Any]], Mapping[str, Any]]
ActionParser = Callable[[str, PolicyRequest], Any]


def default_chat_prompt(request: PolicyRequest, info: Mapping[str, Any]) -> dict[str, Any]:
    """`{"messages": [...]}`: the task text plus every camera frame as a PNG data URL."""
    content: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": png_data_url(frame)}}
        for frame in images_of(request.observation).values()
    ]
    content.append({"type": "text", "text": default_prompt(request, info)})
    return {"messages": [{"role": "user", "content": content}]}


def default_generate_prompt(request: PolicyRequest, info: Mapping[str, Any]) -> dict[str, Any]:
    """`{"text", "image_data"}` for SGLang `/generate` (return `input_ids` for token-in)."""
    return {
        "text": default_prompt(request, info),
        "image_data": [png_data_url(f) for f in images_of(request.observation).values()],
    }


class OpenAICompatVlmPolicy:
    """A vLLM / SGLang VLM server as a batched `PolicyClient` (see the module docstring)."""

    def __init__(
        self,
        base_url: str,
        model: str = "default",
        *,
        api: str = "chat",
        api_key: str | None = None,
        prompt_builder: PromptBuilder | None = None,
        action_parser: ActionParser = parse_action_text,
        sampling: Mapping[str, Any] | None = None,
        session_header: str | None = SESSION_HEADER,
        session_body_field: str | None = None,
        control_url: str | None = None,
        reload_path: str = "/update_weights_from_disk",
        reload_payload: Callable[[str, Any], Mapping[str, Any]] | None = None,
        sleep_path: str = "/sleep?level={level}",
        wake_path: str = "/wake_up",
        max_concurrency: int = 64,
        timeout_s: float = 120.0,
        version: str = "v0",
        http: JsonHttp | None = None,
    ) -> None:
        if api not in ("chat", "generate"):
            raise ValueError(f"api must be 'chat' or 'generate', got {api!r}")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api = api
        self.prompt_builder = prompt_builder or (
            default_chat_prompt if api == "chat" else default_generate_prompt
        )
        self.action_parser = action_parser
        self.sampling = dict(sampling or {"temperature": 1.0, "max_tokens": 64})
        self.session_header = session_header
        self.session_body_field = session_body_field
        self.control_url = (control_url or self.base_url).rstrip("/")
        self.reload_path, self.sleep_path, self.wake_path = reload_path, sleep_path, wake_path
        self.reload_payload = reload_payload or (
            lambda version, ref: {"model_path": str(ref), "weight_version": version}
        )
        self.http = http or JsonHttp(
            timeout_s=timeout_s, headers={"Authorization": f"Bearer {api_key}"} if api_key else None
        )
        self._limit = asyncio.Semaphore(max_concurrency)
        self._version = version
        self.memory = SessionMemory()

    @property
    def version(self) -> str:
        return self._version

    async def infer_batch(
        self, requests: Sequence[PolicyRequest], *, routing_key: str | None = None
    ) -> list[PolicyResponse]:
        return list(await asyncio.gather(*(self._one(r, routing_key) for r in requests)))

    def _routing(self, request: PolicyRequest, batch_key: str | None) -> tuple[dict, dict]:
        key = request.routing_key or batch_key or request.session_id
        headers = {self.session_header: key} if self.session_header else {}
        body = {self.session_body_field: key} if self.session_body_field else {}
        return headers, body

    async def _one(self, request: PolicyRequest, batch_key: str | None) -> PolicyResponse:
        info = self.memory.info(request)
        prompt = dict(self.prompt_builder(request, info))
        headers, body = self._routing(request, batch_key)
        async with self._limit:
            if self.api == "chat":
                payload = {
                    "model": self.model,
                    **prompt,
                    **self.sampling,
                    "logprobs": True,
                    "return_token_ids": True,
                    **body,
                }
                data = await self.http.post(
                    f"{self.base_url}/v1/chat/completions", payload, headers
                )
                text, reasoning, prompt_ids, response_ids, logprobs = self._parse_chat(data)
            else:
                params = {k: v for k, v in self.sampling.items() if k != "max_tokens"}
                if "max_tokens" in self.sampling:
                    params["max_new_tokens"] = self.sampling["max_tokens"]
                payload = {
                    **prompt,
                    "sampling_params": params,
                    "return_logprob": True,
                    **({"logprob_start_len": 0} if "input_ids" not in prompt else {}),
                    **body,
                }
                data = await self.http.post(f"{self.base_url}/generate", payload, headers)
                text, prompt_ids, response_ids, logprobs = self._parse_generate(data)
                reasoning, _ = split_reasoning(text)
                prompt_ids = list(prompt.get("input_ids") or prompt_ids)
        if len(logprobs) != len(response_ids):
            # Without exact sampled ids there is nothing to train on: keep the text only.
            response_ids, logprobs = [], []
        resp_info: dict[str, Any] = {"text": text}
        if reasoning:
            resp_info["reasoning"] = reasoning
        return PolicyResponse(
            action=self.action_parser(text, request),
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            logprobs=logprobs,
            policy_version=self.version,
            info=resp_info,
        )

    @staticmethod
    def _parse_chat(
        data: Mapping[str, Any],
    ) -> tuple[str, str, list[int], list[int], list[float]]:
        choice = data["choices"][0]
        msg = choice.get("message") or {}
        text = msg.get("content") or choice.get("text") or ""
        explicit_reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        reasoning, _ = split_reasoning(text, explicit=explicit_reasoning)
        content = ((choice.get("logprobs") or {}).get("content")) or []
        logprobs = [float(c["logprob"]) for c in content]
        response_ids = list(choice.get("token_ids") or [])
        if (
            not response_ids
            and content
            and all(str(c.get("token", "")).startswith("token_id:") for c in content)
        ):  # vLLM `return_tokens_as_token_ids`
            response_ids = [int(str(c["token"]).split(":", 1)[1]) for c in content]
        prompt_ids = list(data.get("prompt_token_ids") or choice.get("prompt_token_ids") or [])
        return text, reasoning, prompt_ids, response_ids, logprobs

    @staticmethod
    def _parse_generate(data: Any) -> tuple[str, list[int], list[int], list[float]]:
        if isinstance(data, list):
            data = data[0]
        meta = data.get("meta_info") or {}
        out = meta.get("output_token_logprobs") or []
        logprobs = [float(x[0]) for x in out]
        response_ids = list(data.get("output_ids") or [int(x[1]) for x in out])
        prompt_ids = [int(x[1]) for x in meta.get("input_token_logprobs") or []]
        return str(data.get("text", "")), prompt_ids, response_ids, logprobs

    async def reload_weights(self, version: str, state_ref: Any) -> None:
        payload = self.reload_payload(version, state_ref)
        await self.http.post(f"{self.control_url}{self.reload_path}", payload)
        self._version = version

    async def sleep(self, level: int = 1) -> None:
        await self.http.post(
            f"{self.control_url}{self.sleep_path.format(level=level)}", {"level": level}
        )

    async def wake_up(self) -> None:
        await self.http.post(f"{self.control_url}{self.wake_path}", {})

    async def close(self) -> None:
        await self.http.aclose()


_MODEL_CLIENTS = ["LocalTorchVlmPolicy", "VlaPolicyClient", "load_state_dict", "apply_state_dict"]


def __getattr__(name):
    """Compatibility exports for optional model clients."""
    if name in _MODEL_CLIENTS:
        from importlib import import_module

        return getattr(import_module("chamber.plugins.torch_policy"), name)
    raise AttributeError(name)


__all__ = [
    *_MODEL_CLIENTS,
    "CallablePolicy",
    "JsonHttp",
    "OpenAICompatVlmPolicy",
    "RandomActionPolicy",
    "SessionMemory",
    "default_chat_prompt",
    "default_generate_prompt",
    "default_prompt",
    "images_of",
    "parse_action_text",
    "png_data_url",
]
