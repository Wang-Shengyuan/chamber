"""Framework-independent policy configuration, verified results and direct episodes."""

import asyncio
import dataclasses
import datetime as _dt
import json
import logging
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlsplit

from chamber.rollout.action_spec import ActionSpec
from chamber.rollout.harnesses import DIRECT_HARNESSES, HARNESSES, Harness, controller_options
from chamber.rollout.policies import images_of, parse_action_text, png_data_url, split_reasoning
from chamber.rollout.protocol import (
    ErrorKind,
    PolicyError,
    RolloutRequest,
    StepResult,
    VerifyResult,
    reset_metadata,
)
from chamber.rollout.transport import PostJson, _is_context_length, post_json
from chamber.rollout.wire import WorkerCallError, WorkerCrashedError, breaks_world, step_timings
from chamber.rollout.worker_group import wait_cleanup

_CLOSE_TIMEOUT_S = 5.0

#: Attempts per trajectory (Harbor's `MAX_NUM_RETRIES_PER_TRIAL`).
MAX_NUM_RETRIES_PER_TRIAL = 2
#: skycap authenticates nothing unless `require_api_key`, but a bearer header is always sent.
PLACEHOLDER_API_KEY = "skycap"
#: What an older user turn keeps once its camera frames are dropped from the history.
OMITTED_IMAGES_TEXT = "[camera frames of this step omitted]"

DEFAULT_SYSTEM_PROMPT = (
    "You control a robot in a physics simulator. Each turn you see the robot's cameras and "
    "its proprioception. You may think first, then end your reply with the next action as a "
    "JSON list of numbers."
)

REASONING_EFFORTS = ("low", "medium", "high", "xhigh", "max")
RESPONSES_RUNTIMES = ("responses", "responses-sync")
DEFAULT_TOOL_OUTPUT_TOKENS = 16384

OnMalformed = Literal["retry", "noop"]


# --------------------------------------------------------------------------- config


@dataclass(kw_only=True)
class RemoteConfig:
    remote_rollout_urls: tuple[str, ...] = ()
    remote_rollout_token: str | None = field(default=None, repr=False)
    prefetch_ttl_s: float = 900.0

    def validate_remote(self):
        if not 0 < self.prefetch_ttl_s <= 3600:
            raise ValueError("prefetch_ttl_s must be in (0,3600]")
        if isinstance(self.remote_rollout_urls, str):
            raise ValueError("remote_rollout_urls must be a list of server URLs")
        self.remote_rollout_urls = tuple(self.remote_rollout_urls)


@dataclass(kw_only=True)
class CaptureConfig:
    skycap_port: int | None = None
    skycap_public_base_url: str | None = None

    def validate_capture(self):
        if self.skycap_port is not None and not 1 <= self.skycap_port <= 65535:
            raise ValueError("skycap_port must be a TCP port")
        if self.skycap_public_base_url is not None:
            url = urlsplit(self.skycap_public_base_url)
            if (
                url.scheme not in ("http", "https")
                or not url.hostname
                or url.username is not None
                or url.query
                or url.fragment
                or url.port == 0
            ):
                raise ValueError("skycap_public_base_url must be an HTTP(S) base URL")


@dataclass
class EpisodeConfig(RemoteConfig, CaptureConfig):
    """Control one Chamber world through a multi-turn policy conversation.

    `max_turns` counts model calls (a malformed reply uses one). `chunk` > 1 asks for an
    action chunk (a list of `chunk` action lists) per turn. `max_history_images` keeps
    only that many most recent user turns' camera frames. `max_retries` is the attempts
    per trajectory (a failed attempt is retried on a fresh trajectory). `sandbox`,
    `physics`, `sim_gpus`, `workers`, `target_vram_utilization` and `allow_shared_proc`
    size and launch the warm pool (`WorkerSpec.from_task` / `WarmWorldPool.auto_size`);
    `calibrate_vram` sizes a single-task pool from one probe worker's measured VRAM instead
    of the declared `vram_gb` (the probe is kept as worker #1).
    `dense_reward_key` trains on that key of the verifier's breakdown instead of its
    `reward` (shaping); `None` trains on the verified `reward`. `format_penalty` > 0
    subtracts `format_penalty * malformed replies / model calls` from that reward (format
    shaping: a zero-shot policy that never succeeds still gets a GRPO signal for replying
    with well-formed actions).

    For Open-RUA, set `stop_on_length=True` on the trainer to stop at the first
    `finish_reason="length"` (reported as `max_tokens`) before executing a partial
    tool call. The default False passes the truncated reply through to the agent.

    `harness` picks the track: `"direct"` (VLA / direct visuomotor: one action per reply)
    or `"direct-vlm"` (structured actions with a server-installed adapter selected by
    `harness_runtime`) or `"mini-swe-agent"` (VLM physical coding: upstream
    mini-swe-agent `harness_version`,
    or the binary `harness_bin`, writes and runs code against the warm world; `max_turns`
    is then its step limit, `episode_timeout_s` the hard wall-clock limit of an episode and
    `harness_command_timeout_s` that of one shell command).
    """

    max_turns: int | None = None
    chunk: int = 1
    max_history_images: int = 4
    system_prompt: str | None = None
    stop_on_success: bool = True
    stop_on_length: bool = False
    max_retries: int = MAX_NUM_RETRIES_PER_TRIAL
    sandbox: str = "auto"
    physics: str = "auto"
    sim_gpus: tuple[int, ...] | None = None
    workers: int | None = None
    target_vram_utilization: float = 0.85
    calibrate_vram: bool = False
    temperature: float = 1.0
    max_tokens: int | None = None
    max_output_tokens: int | None = None
    max_episode_tokens: int | None = None
    max_idle_turns: int | None = None
    allow_shared_proc: bool = False
    dense_reward_key: str | None = None
    format_penalty: float = 0.0
    on_malformed: OnMalformed = "retry"
    request_timeout_s: float = 300.0
    harness: Harness = "direct"
    harness_version: str = "2.4.6"
    harness_bin: str | None = None
    episode_timeout_s: float = 300.0
    harness_command_timeout_s: float = 60.0
    guard_host_processes: bool = True
    harness_runtime: str | None = None
    harness_options: dict[str, Any] | None = None
    codex_multi_agent: bool = False
    reasoning_effort: str | None = None
    profile_steps: bool = False

    def __post_init__(self) -> None:
        if self.max_turns is None:
            self.max_turns = 128 if self.harness == "vlm-tools" else 10
        responses = self.harness == "vlm-tools" and self.harness_runtime in RESPONSES_RUNTIMES
        if self.harness == "vlm-tools" and self.harness_runtime not in (
            None,
            "chat",
            *RESPONSES_RUNTIMES,
        ):
            raise ValueError("Unsupported vlm-tools runtime")
        if self.reasoning_effort is not None and (
            not responses or self.reasoning_effort not in REASONING_EFFORTS
        ):
            raise ValueError("Invalid reasoning effort or runtime")
        for key in ("max_output_tokens", "max_episode_tokens", "max_idle_turns"):
            limit = getattr(self, key)
            if limit is not None and (
                self.harness != "vlm-tools" or type(limit) is not int or limit < 1
            ):
                raise ValueError(f"{key} requires vlm-tools and a positive limit")
        if self.max_output_tokens is not None:
            if self.max_tokens not in (None, self.max_output_tokens):
                raise ValueError("Conflicting max_tokens and max_output_tokens")
            self.max_tokens = self.max_output_tokens
        if self.max_tokens is None:
            self.max_tokens = DEFAULT_TOOL_OUTPUT_TOKENS if self.harness == "vlm-tools" else 256
        if self.harness == "vlm-tools" and (
            type(self.max_tokens) is not int or self.max_tokens < 1
        ):
            raise ValueError("max_tokens must be a positive integer for vlm-tools")
        if self.max_turns < 1:
            raise ValueError(f"max_turns must be >= 1, got {self.max_turns}")
        if self.chunk < 1:
            raise ValueError(f"chunk must be >= 1, got {self.chunk}")
        if self.max_history_images < 0:
            raise ValueError(f"max_history_images must be >= 0, got {self.max_history_images}")
        if self.max_retries < 1:
            raise ValueError(f"max_retries must be >= 1, got {self.max_retries}")
        if self.format_penalty < 0:
            raise ValueError(f"format_penalty must be >= 0, got {self.format_penalty}")
        if self.on_malformed not in ("retry", "noop"):
            raise ValueError(f"on_malformed must be 'retry' or 'noop', got {self.on_malformed!r}")
        if not isinstance(self.codex_multi_agent, bool):
            raise ValueError("codex_multi_agent must be a boolean")
        if not isinstance(self.profile_steps, bool):
            raise ValueError("profile_steps must be a boolean")
        if self.harness not in HARNESSES:
            raise ValueError(f"harness must be one of {HARNESSES}, got {self.harness!r}")
        if self.harness not in DIRECT_HARNESSES:
            self.stop_on_success = self.harness == "vlm-tools"
        if self.episode_timeout_s <= 0:
            raise ValueError(f"episode_timeout_s must be > 0, got {self.episode_timeout_s}")
        self.validate_remote()
        self.validate_capture()
        if self.sim_gpus is not None:
            self.sim_gpus = tuple(int(i) for i in self.sim_gpus)

    @classmethod
    def from_mapping(cls, data: "EpisodeConfig | Mapping[str, Any] | None") -> Any:
        """A config from a mapping (an OmegaConf node, a dict) or an existing config."""
        if isinstance(data, EpisodeConfig):
            return data
        known = {f.name for f in dataclasses.fields(cls)}
        values = dict(data or {})
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"unknown {cls.__name__} keys: {unknown}")
        return cls(**values)


# --------------------------------------------------------------------------- episode


@dataclass
class EpisodeResult:
    """World-side results of a verified episode, independent of policy token capture."""

    reward: float = 0.0
    success: bool = False
    breakdown: dict[str, float] = field(default_factory=dict)
    stop_reason: str = "complete"
    turns: int = 0
    sim_steps: int = 0
    format_errors: int = 0
    rejected_actions: int = 0
    texts: list[str] = field(default_factory=list)
    reasoning: list[str] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    reset_sec: float = 0.0
    sim_step_sec: float = 0.0
    policy_sec: float = 0.0
    verify_sec: float = 0.0
    started_at: _dt.datetime | None = None
    reset_done_at: _dt.datetime | None = None
    agent_done_at: _dt.datetime | None = None
    finished_at: _dt.datetime | None = None
    # Harness subprocesses only.
    harness_exit_code: int | None = None
    harness_log: str = ""
    submitted: bool = False
    workspace: str | None = None
    reset_info: dict[str, Any] = field(default_factory=dict)

    request_id: str | None = None
    attempt: int | None = None
    resolved_dataset_version: str | None = None
    timings_ms: dict[str, float | None] | None = None
    worker: dict[str, Any] | None = None
    effective_config_summary: dict[str, Any] | None = None
    bytes: dict[str, int] | None = None
    completion_tokens: int | None = None
    token_usage: dict[str, int] = field(default_factory=dict)
    native_scores: dict[str, Any] = field(default_factory=dict)
    reward_valid: bool = True
    trainable: bool = True
    error_kind: ErrorKind | None = None
    error_type: str | None = None

    def metrics(self) -> dict[str, Any]:
        """Common fields for trainer annotations, episode stats and ATIF."""
        return {
            **{
                k: getattr(self, k)
                for k in (
                    "request_id",
                    "attempt",
                    "resolved_dataset_version",
                    "timings_ms",
                    "worker",
                    "bytes",
                    "effective_config_summary",
                    "error_kind",
                    "error_type",
                )
                if getattr(self, k) is not None
            },
            "valid_agent_turns": self.turns - self.format_errors,
            "format_errors": self.format_errors,
            "sim_steps": self.sim_steps,
            "stop_reason": self.stop_reason,
            "reward_valid": self.reward_valid,
            "trainable": self.trainable,
            **({"token_usage": self.token_usage} if self.token_usage else {}),
            **({"exit_code": self.harness_exit_code} if self.harness_exit_code is not None else {}),
            **({"raw_score": self.breakdown["raw_score"]} if "raw_score" in self.breakdown else {}),
            **({"native_scores": self.native_scores} if self.native_scores else {}),
        }


def apply_verdict(episode: EpisodeResult, verdict: Any, cfg: EpisodeConfig) -> None:
    """The worker's verdict as the episode's reward (dense key, format shaping)."""
    result = VerifyResult.checked(verdict, episode.reset_info)
    key = cfg.dense_reward_key
    reward = float(result.breakdown[key] if key and key in result.breakdown else result.reward)
    if cfg.format_penalty and episode.turns and result.reward_valid:
        reward -= cfg.format_penalty * episode.format_errors / episode.turns
    if not math.isfinite(reward):
        result = VerifyResult.invalid("InvalidRewardError")
    episode.reward = reward if result.reward_valid else 0.0
    episode.success, episode.breakdown = result.success, result.breakdown
    episode.native_scores = result.native_scores
    episode.reward_valid, episode.trainable = result.reward_valid, result.trainable
    episode.error_kind, episode.error_type = result.error_kind, result.error_type


def _now() -> _dt.datetime:
    return _dt.datetime.now(_dt.UTC)


def _floats(value: Any) -> list[float]:
    return [float(x) for x in (value.tolist() if hasattr(value, "tolist") else value)]


@dataclass
class _ActionSpec(ActionSpec):
    instruction: str = ""


def _action_spec(worker: Any, obs: Mapping[str, Any]) -> _ActionSpec:
    extra = getattr(getattr(worker, "capabilities", None), "extra", {}) or {}
    spec = _ActionSpec.from_info({**extra, **obs})
    spec.instruction = str(obs.get("instruction") or "complete the task")
    return spec


def _turn_text(spec: _ActionSpec, obs: Mapping[str, Any], turn: int, chunk: int) -> str:
    lines = [f"Task: {spec.instruction}", f"Step {turn}."]
    proprio = obs.get("proprio")
    if proprio is not None:
        lines.append(f"Proprio: {json.dumps([round(x, 4) for x in _floats(proprio)])}")
    lines.append(_action_request(spec, chunk))
    return "\n".join(lines)


def _action_request(spec: _ActionSpec, chunk: int) -> str:
    one = f"a JSON list of {spec.prompt()}"
    if chunk <= 1:
        return f"Reply with the next action as {one}."
    return f"Reply with the next {chunk} actions as a JSON list of {chunk} lists, each {one}."


def _user_turn(obs: Mapping[str, Any], text: str) -> dict[str, Any]:
    content: list[dict[str, Any]] = [
        {"type": "image_url", "image_url": {"url": png_data_url(frame)}}
        for frame in images_of(obs).values()
    ]
    content.append({"type": "text", "text": text})
    return {"role": "user", "content": content}


def _has_images(message: Mapping[str, Any]) -> bool:
    content = message.get("content")
    return isinstance(content, list) and any(
        isinstance(p, Mapping) and p.get("type") == "image_url" for p in content
    )


def bound_history_images(messages: list[dict[str, Any]], max_turns_with_images: int) -> int:
    """Drop the camera frames of all but the newest `max_turns_with_images` user turns.

    A dropped turn keeps its text plus `OMITTED_IMAGES_TEXT`. Returns how many turns lost
    their frames."""
    with_images = [i for i, m in enumerate(messages) if m.get("role") == "user" and _has_images(m)]
    drop = with_images[: max(0, len(with_images) - max_turns_with_images)]
    for i in drop:
        parts = [p for p in messages[i]["content"] if p.get("type") != "image_url"]
        messages[i] = {
            **messages[i],
            "content": [{"type": "text", "text": OMITTED_IMAGES_TEXT}, *parts],
        }
    return len(drop)


def count_images(messages: Sequence[Mapping[str, Any]]) -> int:
    """`image_url` parts in a conversation."""
    return sum(
        1
        for m in messages
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if isinstance(p, Mapping) and p.get("type") == "image_url"
    )


def parse_action(text: str, spec: _ActionSpec, chunk: int) -> list[Any]:
    """The reply's action (`chunk == 1`: one list) or action chunk, clipped to the bounds.

    Raises `ValueError` on a reply without a well-formed action of the world's size."""
    value = parse_action_text(text)
    rows = value if value and all(isinstance(v, list) for v in value) else [value]
    if chunk <= 1 and len(rows) != 1:
        rows = rows[:1]
    rows = rows[: max(1, chunk)]
    if not isinstance(spec, ActionSpec):
        spec = ActionSpec(spec.dim, spec.low, spec.high)
    clipped = [spec.clip(row) for row in rows]
    return clipped[0] if chunk <= 1 else clipped


def _format_error(error: Exception, spec: _ActionSpec, chunk: int) -> str:
    return f"Your last reply had no valid action ({error}). {_action_request(spec, chunk)}"


async def run_episode(
    worker: Any,
    request: RolloutRequest,
    *,
    base_url: str,
    model: str,
    config: EpisodeConfig | None = None,
    api_key: str | None = None,
    cache_salt: str | None = None,
    post: PostJson = post_json,
) -> EpisodeResult:
    """One multi-turn VLM episode on a checked-out warm `worker` (see the module docstring).

    Raises `WorkerCrashedError` when `reset` fails (the world is poisoned), `PolicyError`
    when the model server fails (the world is intact), and lets world crashes, timeouts
    and cancellation through. Bad model text never raises."""
    cfg = config or EpisodeConfig()
    episode = EpisodeResult(started_at=_now())
    route = base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {api_key or PLACEHOLDER_API_KEY}"}

    async def policy_post(path, payload, timeout=_CLOSE_TIMEOUT_S):
        return await post(f"{route}/{path.lstrip('/')}", payload, headers, timeout)

    adapter = None
    if cfg.harness == "direct-vlm":
        from chamber.rollout.harnesses.direct_vlm import load_adapter

        adapter = load_adapter(cfg.harness_runtime, request, cfg)
    try:
        return await _run_episode(
            worker, request, episode, cfg, adapter, model, cache_salt, policy_post
        )
    except asyncio.CancelledError:
        episode.stop_reason = "cancelled"
        raise
    except TimeoutError:
        episode.stop_reason = "timeout"
        raise
    except Exception:
        episode.stop_reason = "error"
        raise
    finally:
        if close := getattr(adapter, "close", None):
            await wait_cleanup(asyncio.create_task(_finalize(close, episode, policy_post)))


async def _finalize(close, episode, post):
    """Bound even an uncooperative hook. Never replace the episode's original outcome."""
    log = logging.getLogger(__name__)

    async def invoke():
        try:
            await close(episode, post=post)
        except Exception as exc:
            log.warning("Policy cleanup failed (%s)", type(exc).__name__)

    task = asyncio.create_task(invoke())
    _, pending = await asyncio.wait({task}, timeout=_CLOSE_TIMEOUT_S)
    if pending:
        task.cancel()
        log.warning("Policy cleanup timed out")


async def _run_episode(worker, request, episode, cfg, adapter, model, cache_salt, post):
    spans = {} if cfg.profile_steps else None

    t = time.monotonic()
    try:
        obs = await worker.reset(
            request.seed, {**request.physical_options, **controller_options(cfg)}
        )
    except WorkerCallError as exc:
        raise WorkerCrashedError(f"reset failed: {exc}") from exc
    episode.reset_sec = time.monotonic() - t
    episode.reset_done_at = _now()
    episode.reset_info = reset_metadata(obs.get("info"), request.seed)
    messages: list[dict[str, Any]] = []
    if adapter is None:
        spec = _action_spec(worker, obs)
        messages.append({"role": "system", "content": cfg.system_prompt or DEFAULT_SYSTEM_PROMPT})
        messages.append(_user_turn(obs, _turn_text(spec, obs, 0, cfg.chunk)))
        bound_history_images(messages, cfg.max_history_images)
    sim_turn = 0
    budget = request.max_turns or cfg.max_turns
    for call in range(budget):
        last_call = call + 1 >= budget
        options = {}
        if adapter is not None:
            # PNG compression can monopolize the loop that drains every worker's pipe.
            if spans is not None:
                started = time.monotonic()
            messages, options = await asyncio.to_thread(adapter.format_turn, obs, call, messages)
            if spans is not None:
                elapsed = (time.monotonic() - started) * 1000
                spans["format_turn_ms"] = spans.get("format_turn_ms", 0) + elapsed
            bound_history_images(messages, cfg.max_history_images)
        payload: dict[str, Any] = {
            **options,
            "model": model,
            "messages": messages,
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
        }
        if cache_salt is not None:
            # An OpenAI client's `extra_body={"cache_salt": ...}` lands here, top level.
            payload["cache_salt"] = cache_salt
        t = time.monotonic()
        try:
            status, body = await post("chat/completions", payload, cfg.request_timeout_s)
        except (asyncio.CancelledError, KeyboardInterrupt, TimeoutError):
            raise
        except Exception:  # noqa: BLE001 - the model server, not the world
            raise PolicyError("model call failed") from None
        finally:
            episode.policy_sec += time.monotonic() - t
        if _is_context_length(status, body):
            episode.stop_reason = "context_length"
            break
        if status != 200:
            raise PolicyError(f"model call returned HTTP {status}")
        text, reasoning = _reply(body)
        usage = body.get("usage") if isinstance(body, dict) else None
        tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
        complete_usage = call == 0 or episode.completion_tokens is not None
        if type(tokens) is int and tokens >= 0 and complete_usage:
            episode.completion_tokens = (episode.completion_tokens or 0) + tokens
        else:
            episode.completion_tokens = None
        episode.turns += 1
        episode.texts.append(text)
        if reasoning:
            episode.reasoning.append(reasoning)
        # The reply exactly as skycap returned it, `<think>` included, so the next prompt
        # extends the captured tokens instead of forking the graph.
        messages.append({"role": "assistant", "content": text})
        if adapter is not None and cfg.stop_on_length and _truncated(body):
            episode.stop_reason = "max_tokens"
            break

        try:
            action = (
                adapter.parse_action(text, reasoning)
                if adapter is not None
                else parse_action(text, spec, cfg.chunk)
            )
        except ValueError as exc:
            episode.format_errors += 1
            if adapter is not None:
                if adapter.stop_on_malformed:
                    episode.stop_reason = "invalid_action"
                    break
                continue
            if cfg.on_malformed == "retry":
                if not last_call:
                    error = _format_error(exc, spec, cfg.chunk)
                    messages.append({"role": "user", "content": error})
                continue
            zero = spec.clip([0.0] * spec.dim) if spec.dim else []
            action = zero if cfg.chunk <= 1 else [zero]

        t = time.monotonic()
        if spans is not None:
            token = step_timings.set(spans)
        try:
            if adapter is not None:
                res = await adapter.execute(worker, action)
            else:
                res: StepResult = await (
                    worker.step_chunk(action) if cfg.chunk > 1 else worker.step(action)
                )
        except WorkerCallError as exc:
            if not exc.retryable:
                raise
            # The live world rejected this action before simulation: tell the model.
            episode.sim_step_sec += time.monotonic() - t
            episode.rejected_actions += 1
            if not last_call:
                rejected = "The simulator rejected that action."
                messages.append({"role": "user", "content": rejected})
            continue
        finally:
            if spans is not None:
                step_timings.reset(token)
        episode.sim_step_sec += time.monotonic() - t
        episode.sim_steps += int(getattr(res, "applied_steps", res.steps))
        sim_turn += 1
        obs = res.observation
        if res.done or (cfg.stop_on_success and bool(res.info.get("success"))) or last_call:
            break
        if adapter is None:
            messages.append(_user_turn(obs, _turn_text(spec, obs, sim_turn, cfg.chunk)))
            bound_history_images(messages, cfg.max_history_images)
    episode.agent_done_at = _now()

    t = time.monotonic()
    verdict = await worker.verify()
    episode.verify_sec = time.monotonic() - t
    episode.finished_at = _now()
    apply_verdict(episode, verdict, cfg)
    episode.timings_ms = {"policy_http_ms": episode.policy_sec * 1000}
    if spans is not None:
        episode.timings_ms.update(spans, sim_step_ms=episode.sim_step_sec * 1000)
    episode.messages = messages
    return episode


def _truncated(body: Any) -> bool:
    try:
        return body["choices"][0]["finish_reason"] == "length"
    except (KeyError, IndexError, TypeError):
        return False


def _reply(body: Any) -> tuple[str, str]:
    """`(text, reasoning)` of a chat completion; malformed bodies count as empty text."""
    try:
        choice = body["choices"][0]
        message = choice.get("message") or {}
        text = message.get("content") or choice.get("text") or ""
        explicit = message.get("reasoning_content") or message.get("reasoning")
    except (KeyError, IndexError, TypeError, AttributeError):
        return "", ""
    reasoning, _ = split_reasoning(str(text), explicit=explicit)
    return str(text), reasoning


world_broken = breaks_world
RemoteRolloutConfig = EpisodeConfig
