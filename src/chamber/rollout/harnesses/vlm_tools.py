"""Model-independent tool loop. Only the host reads depth and verifies the world."""

import asyncio
import json
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from chamber.rollout.episode import EpisodeResult, _now, apply_verdict, bound_history_images
from chamber.rollout.geometry import calibrated_cameras, inspect_depth
from chamber.rollout.policies import images_of, png_data_url
from chamber.rollout.protocol import PolicyError
from chamber.rollout.session_bridge import _snapshot_metadata, agent_options
from chamber.rollout.transport import post_json
from chamber.rollout.wire import WorkerCallError, WorkerCrashedError

MAX_IDLE_TURNS = 5


class _MeteredFailure(PolicyError):
    """Failed model attempt with counters for the checkpoint journal."""

    turns: int = 0
    sim_steps: int = 0
    token_usage: dict[str, int] | None = None


class ProviderTimeoutError(_MeteredFailure):
    """A model request timed out before yielding a usable response."""


class IncompleteResponse(_MeteredFailure):
    def __init__(self, response):
        self.usage = response.get("usage") or {}
        reason = (response.get("incomplete_details") or {}).get("reason")
        self.truncated = reason == "max_output_tokens"
        super().__init__("Responses output truncated" if self.truncated else "Incomplete response")


@dataclass
class ToolCall:
    call_id: str
    name: str
    arguments: dict | str

    def message(self):
        args = self.arguments
        return {
            "type": "function",
            "id": self.call_id,
            "function": {
                "name": self.name,
                "arguments": args if isinstance(args, str) else json.dumps(args),
            },
        }


@dataclass
class ToolTurnResponse:
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning_items: list[Any] = field(default_factory=list)
    text: str = ""
    usage: dict = field(default_factory=dict)
    raw: Any = None
    truncated: bool = False


@dataclass
class _CallRecord:
    name: str
    arguments: str
    reply: str | None = None


def _validated_calls(calls: list[ToolCall], seen: dict[str, _CallRecord]) -> dict[str, ToolCall]:
    """Check the entire turn before dispatching even its first motion."""
    unique = {}
    for call in calls:
        key = call.call_id
        if not all(isinstance(part, str) and part.strip() for part in (key, call.name)):
            raise PolicyError("Invalid tool call ID or name")
        try:
            args = json.loads(call.arguments) if isinstance(call.arguments, str) else call.arguments
            if not isinstance(args, dict):
                raise ValueError
            canonical = json.dumps(args, sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (ValueError, TypeError):
            raise PolicyError("Invalid tool call arguments") from None
        record = seen.setdefault(key, _CallRecord(call.name, canonical))
        if (record.name, record.arguments) != (call.name, canonical):
            raise PolicyError("Conflicting reuse of tool call ID")
        unique.setdefault(key, call)
    return unique


class ToolModelClient(Protocol):
    """One instance per episode. Stateful transports can retain their own continuation IDs."""

    async def turn(
        self, *, messages: list[dict], tools: list[dict], max_tokens: int | None
    ) -> ToolTurnResponse: ...


@dataclass
class ChatTools:
    base_url: str
    api_key: str | None = field(repr=False)
    model: str
    temperature: float
    timeout: float
    cache_salt: str | None = None
    semaphore: asyncio.Semaphore | None = None

    async def turn(self, *, messages, tools, max_tokens):
        body = dict(
            model=self.model,
            messages=messages,
            tools=tools,
            temperature=self.temperature,
            max_tokens=max_tokens,
            tool_choice="required",
        )
        if self.cache_salt is not None:
            body["cache_salt"] = self.cache_salt
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            async with self.semaphore or nullcontext():
                status, raw = await post_json(
                    self.base_url.rstrip("/") + "/chat/completions", body, headers, self.timeout
                )
            if status in (408, 504):
                raise ProviderTimeoutError("Chat request timed out")
            if status != 200:
                raise PolicyError(f"tool request failed (HTTP {status})")
            if self.api_key and self.api_key in json.dumps(raw, ensure_ascii=False):
                raise PolicyError("Credentials detected in provider output")
            choice = raw["choices"][0]
            if choice.get("finish_reason") == "length":
                return ToolTurnResponse(usage=raw.get("usage") or {}, truncated=True)
            message = choice["message"]
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            return ToolTurnResponse(
                tool_calls=[
                    ToolCall(c["id"], c["function"]["name"], c["function"]["arguments"])
                    for c in message.get("tool_calls") or []
                ],
                reasoning_items=[reasoning] if reasoning else [],
                text=message.get("content") or "",
                usage=raw.get("usage") or {},
                raw=raw,
            )
        except TimeoutError:
            raise ProviderTimeoutError("Chat request timed out") from None
        except PolicyError:
            raise
        except Exception:
            raise PolicyError("tool request failed or malformed response") from None


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Target(Args):
    position: list[float] = Field(min_length=3, max_length=3, description="World XYZ in metres")
    quaternion: list[float] = Field(
        min_length=4, max_length=4, description="World orientation WXYZ"
    )
    gripper: Annotated[float, Field(ge=0, le=1)] | Literal["open", "close"] | None = Field(
        default=None, description="Closure, 0 open to 1 closed. Omit to hold."
    )

    @model_validator(mode="after")
    def normalized(self):
        norm = np.linalg.norm(self.quaternion)
        if not np.isfinite(norm) or norm < 1e-8:
            raise ValueError("invalid orientation")
        self.quaternion = (self.quaternion / norm).tolist()
        if isinstance(self.gripper, str):
            self.gripper = float(self.gripper == "close")
        return self


class Dual(Args):
    arms: dict[Literal["left", "right"], Target] = Field(min_length=1, max_length=2)


class Wait(Args):
    steps: int = Field(ge=1, le=100)


class Base(Args):
    dx: float = Field(ge=-1, le=1)
    dy: float = Field(ge=-1, le=1)
    dyaw: float = Field(ge=-3.14159, le=3.14159)


class Hand(Args):
    arm: Literal["arm", "left", "right"]
    preset: Literal["open", "pinch", "power_grasp", "point"] | None = None
    fingers: list[float] | None = Field(
        default=None, description="Joint targets in radians, native order"
    )


class Depth(Args):
    camera: str
    u: int | None = None
    v: int | None = None
    pixels: list[Annotated[list[int], Field(min_length=2, max_length=2)]] | None = Field(
        default=None, min_length=1, max_length=64
    )

    @model_validator(mode="after")
    def points(self):
        if self.pixels is None and self.u is not None and self.v is not None:
            self.pixels = [[self.u, self.v]]
        elif self.pixels is None or self.u is not None or self.v is not None:
            raise ValueError("supply either u and v or pixels")
        return self


def tool_set(obs):
    caps = obs.get("tool_capabilities", ())
    arms = obs.get("robot_spec", {}).get("arms", {})
    tools = {}
    if not arms or "move_eef" not in caps or "wait_steps" not in caps:
        raise PolicyError("vlm-tools requires a scalar world with EEF and hold control")
    tools["move_eef"] = (
        Target if len(arms) == 1 else Dual,
        "Move one arm or both synchronously. Omitted arms hold.",
    )
    if names := calibrated_cameras(obs):
        tools["inspect_depth"] = (
            Depth,
            f"Read u,v or a list of [u,v] pixels from top left without stepping. Cameras: {names}",
        )
    tools["wait_steps"] = (Wait, "Hold targets for the requested number of control steps.")
    if "move_base" in caps:
        tools["move_base"] = (
            Base,
            "Relative chassis motion in the starting base frame, metres and radians.",
        )
    if "set_hand" in caps:
        widths = {name: arm["gripper"]["dof"] for name, arm in arms.items()}
        tools["set_hand"] = (
            Hand,
            f"Send either preset or fingers. Arm names and finger joint counts: {widths}",
        )
    tools["finish"] = (Args, "Submit the current state.")
    tools["give_up"] = (Args, "Stop and grade the current state.")
    return tools


def _instructions(arms):
    text = (
        "EE poses are world XYZ metres then WXYZ. Use world_xyz from inspect_depth. "
        "gripper_position is a raw sensor reading. The gripper command is a closed fraction "
        "(0 open, 1 closed). move_eef reports reached for the requested EE poses "
        "(within 3 mm and 0.02 radians), independent of grip. "
        f"After {MAX_IDLE_TURNS} consecutive turns without a control step the episode ends."
    )
    for name, spec in arms.items():
        offset = spec.get("tcp_offset", spec.get("grasp_center_offset"))
        if offset is not None:
            offset = np.asarray(offset, dtype=float)
            if offset.shape == (3,) and np.isfinite(offset).all():
                text += f" {name} TCP/grasp-center offset in local EE metres: {offset.tolist()}."
    return text


def _reached(obs, targets):
    """Use only measured poses, never a simulator task predicate. q and -q are equivalent."""
    arms = obs.get("robot_state", {}).get("arms", {})
    measured = True
    for name, target in targets.items():
        pose = np.asarray(arms.get(name, {}).get("ee_pose"), dtype=float)
        if pose.shape != (7,) or not np.isfinite(pose).all():
            measured = False
            continue
        norm = np.linalg.norm(pose[3:])
        if norm < 1e-8:
            measured = False
            continue
        if np.linalg.norm(pose[:3] - target["position"]) > 0.003 or abs(
            np.dot(pose[3:] / norm, target["quaternion"])
        ) < np.cos(0.02 / 2):
            return False
    return True if measured else None


def _visual(obs, cameras, remaining_steps):
    parts = []
    for name, frame in images_of(obs).items():
        if name not in cameras:
            continue
        parts.append({"type": "text", "text": f"{name} ({frame.shape[1]} x {frame.shape[0]})"})
        parts.append({"type": "image_url", "image_url": {"url": png_data_url(frame)}})
    state = _snapshot_metadata(obs).get("robot_state", {})
    state["remaining_steps"] = remaining_steps
    parts.append({"type": "text", "text": json.dumps(state)})
    return {"role": "user", "content": parts}


def _arguments(call, tools, arms):
    cls = tools[call.name][0]
    value = (
        cls.model_validate_json(call.arguments)
        if isinstance(call.arguments, str)
        else cls.model_validate(call.arguments)
    )
    if isinstance(value, Hand):
        width = arms[value.arm]["gripper"]["dof"]
        if (value.preset is None) == (value.fingers is None) or (
            value.fingers is not None and len(value.fingers) != width
        ):
            raise ValueError("expected one preset or a full hand")
    args = value.model_dump(exclude_none=True)
    return {"arms": {"arm": args}} if cls is Target else args


async def _execute(call, tools, arms, obs, worker, episode):
    """Return the public reply, optional new exposure and optional stop reason."""
    try:
        args = _arguments(call, tools, arms)
    except (KeyError, TypeError, ValueError):
        episode.rejected_actions += 1
        return {"error": "Unknown tool or invalid arguments. Check the tool schema."}, None, None
    if call.name in ("finish", "give_up"):
        episode.submitted = True
        return {"ended": True}, None, call.name
    if call.name == "inspect_depth":
        points = [inspect_depth(obs, args["camera"], u, v) for u, v in args["pixels"]]
        return points, None, None

    start = time.monotonic()
    try:
        res = await worker.step({"_chamber_tool": call.name, "arguments": args})
    except WorkerCallError as exc:
        if not exc.retryable:
            raise
        episode.rejected_actions += 1
        return {"error": "Motion rejected. Check target and reachability."}, None, None
    finally:
        episode.sim_step_sec += time.monotonic() - start
    episode.sim_steps += res.applied_steps
    reply = {"applied_steps": res.applied_steps}
    if call.name == "move_eef":
        reply["reached"] = _reached(res.observation, args["arms"])
    return reply, res.observation, "world_done" if res.done else None


def _record_turn(episode, turn, start):
    """Meter a complete or partial reply before deciding whether any call may run."""
    episode.policy_sec += time.monotonic() - start
    episode.turns += 1
    episode.texts.append(turn.text)
    episode.reasoning.extend(
        item if isinstance(item, str) else json.dumps(item) for item in turn.reasoning_items
    )
    usage = turn.usage
    inputs = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
    outputs = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
    counters = {
        "input_tokens": usage.get("input_tokens", usage.get("prompt_tokens")),
        "cached_input_tokens": inputs.get(
            "cached_tokens", usage.get("cached_input_tokens", usage.get("cache_read_tokens"))
        ),
        "output_tokens": usage.get("output_tokens", usage.get("completion_tokens")),
        "reasoning_tokens": outputs.get("reasoning_tokens", usage.get("reasoning_tokens")),
    }
    for key, value in counters.items():
        if type(value) is int and value >= 0:
            episode.token_usage[key] = episode.token_usage.get(key, 0) + value
    # The legacy completion count is defined only for fully metered episodes.
    tokens = counters["output_tokens"]
    if type(tokens) is not int or tokens < 0:
        episode.completion_tokens = None
    elif episode.turns == 1 or episode.completion_tokens is not None:
        episode.completion_tokens = episode.token_usage["output_tokens"]
    # Cached input and reasoning are subsets of the two primary counters.
    prompt = counters["input_tokens"]
    if type(prompt) is int and prompt >= 0 and type(tokens) is int and tokens >= 0:
        return prompt + tokens
    total = usage.get("total_tokens")
    return total if type(total) is int and total >= 0 else None


async def _loop(worker, obs, client, episode, cfg, budget):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + cfg.episode_timeout_s
    tools = tool_set(obs)
    schemas = [
        {
            "type": "function",
            "function": {"name": name, "description": desc, "parameters": cls.model_json_schema()},
        }
        for name, (cls, desc) in tools.items()
    ]
    arms = obs["robot_spec"]["arms"]
    cameras = obs.get("observation_spec", {}).get("cameras") or list(obs.get("cameras_meta", {}))
    history = episode.messages
    prompt = cfg.system_prompt or "Use tools to control the robot. Use finish or give_up to stop."
    history.append({"role": "system", "content": f"{prompt} {_instructions(arms)}"})
    history.append({"role": "user", "content": obs.get("instruction") or "Complete the task."})
    seen: dict[str, _CallRecord] = {}
    max_steps = obs.get("max_steps")
    if max_steps is None and hasattr(worker, "capabilities"):
        max_steps = worker.capabilities.extra.get("max_steps")
    idle_turns = 0
    refresh = True
    tokens_left = cfg.max_episode_tokens
    for _ in range(budget):
        max_tokens = cfg.max_tokens
        if cfg.max_episode_tokens is not None:
            if tokens_left is None:
                return "token_usage_unavailable"
            if tokens_left <= 0:
                return "max_episode_tokens"
            max_tokens = min(max_tokens, tokens_left)
        if idle_turns >= MAX_IDLE_TURNS:
            return "no_progress"
        before = episode.sim_steps
        start = None
        try:
            async with asyncio.timeout_at(deadline):
                if refresh:
                    remaining = max_steps - before if max_steps is not None else None
                    history.append(await asyncio.to_thread(_visual, obs, cameras, remaining))
                    bound_history_images(history, cfg.max_history_images)
                    refresh = False
                if loop.time() >= deadline:
                    raise TimeoutError
                start = time.monotonic()
                turn = await client.turn(
                    messages=list(history), tools=schemas, max_tokens=max_tokens
                )
        except IncompleteResponse as exc:
            _record_turn(episode, ToolTurnResponse(usage=exc.usage), start)
            if exc.truncated:
                return "max_tokens"
            raise
        except TimeoutError:
            if start is None and episode.sim_steps:
                return "agent_timeout"
            raise ProviderTimeoutError("Model queue or request timed out") from None
        used = _record_turn(episode, turn, start)
        if tokens_left is not None:
            tokens_left = tokens_left - used if used is not None else None
        if turn.truncated:
            return "max_tokens"
        calls = _validated_calls(turn.tool_calls, seen)
        message = {"role": "assistant", "content": turn.text}
        history.append(message)
        idle_turns += 1
        if not calls:
            episode.format_errors += 1
            history.append({"role": "user", "content": "Call a tool with a unique call ID."})
            continue
        message["tool_calls"] = [call.message() for call in calls.values()]
        stop = None
        for key, call in calls.items():
            record = seen[key]
            if record.reply is None:
                if loop.time() >= deadline:
                    if not episode.sim_steps:
                        raise ProviderTimeoutError("Episode timed out before the first action")
                    return "agent_timeout"
                # An interrupted motion has unknown progress. Propagate the timeout
                # to the pool instead of verifying and reusing a possibly stale wire.
                async with asyncio.timeout_at(deadline):
                    reply, updated, stop = await _execute(call, tools, arms, obs, worker, episode)
                if updated is not None:
                    obs, refresh = updated, True
                record.reply = json.dumps(reply)
            history.append({"role": "tool", "tool_call_id": key, "content": record.reply})
            if stop:
                return stop
        if episode.sim_steps > before:
            idle_turns = 0
    return "max_turns"


async def run_vlm_tools_episode(
    worker,
    request,
    *,
    cfg,
    client: ToolModelClient | None = None,
    base_url="",
    api_key=None,
    model="",
    cache_salt=None,
    start_limiter=None,
    semaphore=None,
):
    episode = EpisodeResult(started_at=_now())
    start = time.monotonic()
    if client is None:
        if cfg.harness_runtime in (None, "chat"):
            client = ChatTools(
                base_url,
                api_key,
                model,
                cfg.temperature,
                cfg.request_timeout_s,
                cache_salt,
                semaphore,
            )
        else:
            from chamber.rollout.harnesses.responses_client import ResponsesTools

            client = ResponsesTools(
                base_url,
                api_key,
                model,
                timeout=cfg.request_timeout_s,
                stream=cfg.harness_runtime == "responses",
                reasoning_effort=cfg.reasoning_effort,
                prompt_cache_key=request.session_id,
                semaphore=semaphore,
            )
    try:
        try:
            options = agent_options(request.physical_options, stop_on_success=cfg.stop_on_success)
            obs = await worker.reset(request.seed, options)
        except WorkerCallError as exc:
            if exc.retryable:
                raise WorkerCrashedError("unexpected action rejection during reset") from exc
            raise
        episode.reset_sec = time.monotonic() - start
        episode.reset_done_at = _now()
        episode.reset_info = dict(obs.get("info") or {})
        episode.stop_reason = await _loop(
            worker, obs, client, episode, cfg, request.max_turns or cfg.max_turns
        )
    except _MeteredFailure as exc:
        # A failed attempt still consumed the previous turns' tokens and control steps.
        exc.turns = episode.turns
        exc.sim_steps = episode.sim_steps
        exc.token_usage = episode.token_usage
        raise
    finally:
        if close := getattr(client, "close", None):
            await close()
    episode.agent_done_at = _now()
    start = time.monotonic()
    try:
        verdict = await worker.verify()
    except WorkerCallError as exc:
        if exc.retryable:
            raise WorkerCrashedError("unexpected action rejection during verification") from exc
        raise
    episode.verify_sec = time.monotonic() - start
    episode.finished_at = _now()
    apply_verdict(episode, verdict, cfg)
    return episode
