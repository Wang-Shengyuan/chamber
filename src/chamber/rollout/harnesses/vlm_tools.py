"""Model-independent tool loop. Only the host reads depth and verifies the world."""

import asyncio
import json
import math
import time
from collections.abc import Mapping
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from chamber.rollout.episode import EpisodeResult, _now, apply_verdict, bound_history_images
from chamber.rollout.geometry import calibrated_cameras, inspect_depth
from chamber.rollout.harnesses.tool_motion import EE_ANGLE_TOL, EE_POS_TOL
from chamber.rollout.policies import images_of, png_data_url
from chamber.rollout.protocol import PolicyError, reset_metadata
from chamber.rollout.session_bridge import _snapshot_metadata, agent_options
from chamber.rollout.transport import RAW_BODY_LIMIT, post_json
from chamber.rollout.wire import WorkerCallError, WorkerCrashedError

MAX_IDLE_TURNS = 10
MAX_DEPTH_PIXELS = 64
# Reserve a high-detail frame allowance independently of PNG compression.
IMAGE_TOKEN_RESERVE = 4096
# Preserve the ToolModelClient interface for injected clients while making the
# episode limit available during HTTP backoff.
episode_deadline: ContextVar[float | None] = ContextVar("episode_deadline", default=None)


def _unbilled_usage(receipt) -> bool:
    """Unknown or malformed charges can veto a replay without entering the journal."""
    pending = [receipt]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            pending.extend(value.values())
        elif value is not None and value != 0:
            return False
    return True


@dataclass
class RequestProgress:
    """Dispatch is per logical turn, including earlier HTTP attempts during backoff."""

    phase: Literal["queue", "backoff", "request"] = "queue"
    dispatched: bool = False
    usage: dict[str, int] | None = None
    usage_inconsistent: bool = False
    unbilled: bool = True

    def dispatch(self):
        self.phase = "request"
        self.dispatched = True

    def capture_usage(self, payload):
        """Events and retries report snapshots of one turn, not separate charges."""
        pending = [payload]
        while pending:
            source = pending.pop()
            if not isinstance(source, dict):
                continue
            pending.extend((source.get("error"), source.get("response")))
            receipt = source.get("usage")
            if receipt is None:
                continue
            self.unbilled &= _unbilled_usage(receipt)
            counts, conflict = _parse_usage(receipt)
            self.usage_inconsistent |= conflict
            for key, count in counts.items():
                if self.usage is None:
                    self.usage = {}
                self.usage[key] = max(self.usage.get(key, 0), count)

    def annotate(self, exc, *, include_usage=False):
        if not hasattr(exc, "request_dispatched"):
            exc.request_dispatched = self.dispatched
        timed = isinstance(exc, (asyncio.CancelledError, ProviderTimeoutError, TimeoutError))
        if timed and not hasattr(exc, "timeout_phase"):
            exc.timeout_phase = self.phase
        if include_usage and self.usage is not None:
            exc.usage = self.usage
            exc.usage_inconsistent = self.usage_inconsistent


class ProviderTimeoutError(PolicyError):
    """A model request timed out before yielding a usable response."""

    def __init__(self, message, progress: RequestProgress | None = None):
        super().__init__(message)
        if isinstance(progress, RequestProgress):
            self.timeout_phase = progress.phase
            self.request_dispatched = progress.dispatched


class IncompleteResponse(PolicyError):
    def __init__(self, response):
        self.usage = validated_usage(response.get("usage"))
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
    usage_inconsistent: bool = False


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
    max_retries: int = 3
    progress: RequestProgress = field(default_factory=RequestProgress, init=False)

    async def turn(self, *, messages, tools, max_tokens):
        from chamber.rollout.harnesses.responses_client import (
            _capture_error_usage,
            request_with_retries,
        )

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
        self.progress = RequestProgress()

        async def send():
            status, raw = await post_json(
                self.base_url.rstrip("/") + "/chat/completions", body, headers, self.timeout
            )
            self.progress.capture_usage(raw)
            if status in (408, 504) and isinstance(raw, dict) and isinstance(raw.get("raw"), str):
                _capture_error_usage(raw["raw"].encode(), self.progress)
                # post_json bounds non-JSON diagnostics. A truncated receipt is unsafe to replay.
                if len(raw["raw"]) >= RAW_BODY_LIMIT:
                    raise ProviderTimeoutError("Chat request timed out", self.progress)
            return status, raw, raw.get("retry_after") if isinstance(raw, dict) else None

        try:
            status, raw = await request_with_retries(self, send)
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
        except (PolicyError, asyncio.CancelledError) as exc:
            self.progress.annotate(exc, include_usage=True)
            raise
        except TimeoutError:
            error = ProviderTimeoutError("Chat request timed out", self.progress)
        except Exception:
            error = PolicyError("tool request failed or malformed response")
        self.progress.annotate(error, include_usage=True)
        raise error from None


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
        default=None, min_length=1, max_length=MAX_DEPTH_PIXELS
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


def _instructions(arms, max_idle_turns=MAX_IDLE_TURNS):
    text = (
        "EE poses are world XYZ metres then WXYZ. Use world_xyz from inspect_depth. "
        f"Batch up to {MAX_DEPTH_PIXELS} [u, v] pixels in one inspect_depth call. "
        "inspect_depth does not execute a control step. "
        "The move_eef gripper argument is a closed fraction "
        "(0 open, 1 closed). move_eef reports reached for the requested EE poses "
        "(within 3 mm and 0.02 radians), independent of grip. "
        f"After {max_idle_turns} consecutive turns without a control step the episode ends."
    )
    described_grip = False
    for name, spec in arms.items():
        offset = spec.get("tcp_offset", spec.get("grasp_center_offset"))
        if offset is not None:
            offset = np.asarray(offset, dtype=float)
            if offset.shape == (3,) and np.isfinite(offset).all():
                text += f" {name} TCP/grasp-center offset in local EE metres: {offset.tolist()}."
        tcp = spec.get("tcp_description")
        if isinstance(tcp, str) and tcp.strip():
            text += f" {name} TCP: {tcp.strip()}"
        gripper = spec.get("gripper")
        description = gripper.get("description") if isinstance(gripper, Mapping) else None
        if isinstance(description, str) and description.strip():
            text += f" {name} gripper: {description.strip()}"
            described_grip = True
    if not described_grip:
        text += " gripper_position is a raw sensor reading."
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
        if np.linalg.norm(pose[:3] - target["position"]) > EE_POS_TOL or abs(
            np.dot(pose[3:] / norm, target["quaternion"])
        ) < np.cos(EE_ANGLE_TOL / 2):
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


_PLAN_STATUSES = {
    "success",
    "ik_failed",
    "rrt_failed",
    "toppra_failed",
    "empty_path",
    "planning_failed",
    "held",
}
_MOTION_STATUSES = _PLAN_STATUSES | {"applied", "pending", "reached", "stalled", "failed"}


def _motion_status(value):
    """Allow public motion diagnostics only, never arbitrary simulator strings or objects."""
    if type(value) is bool or (isinstance(value, str) and value in _MOTION_STATUSES):
        return value
    if not isinstance(value, Mapping):
        return None
    fields = {}
    for key in ("requested", "applied", "reached", "stalled"):
        if type(value.get(key)) is bool:
            fields[key] = value[key]
    status = value.get("status")
    if isinstance(status, str) and status in _MOTION_STATUSES:
        fields["status"] = status
    for key in ("pos_err", "yaw_err", "position_error_m", "rotation_error_rad"):
        number = value.get(key)
        if type(number) in (int, float) and 0 <= number < math.inf:
            fields[key] = number
    return fields or None


def _public_receipt(receipt, name, arms):
    if not isinstance(receipt, Mapping):
        return {}
    public = {}
    plans = receipt.get("planning")
    if isinstance(plans, Mapping):
        planning = {}
        for side in arms:
            plan = plans.get(side)
            if not isinstance(plan, Mapping) or type(plan.get("requested")) is not bool:
                continue
            status = plan.get("status")
            if isinstance(status, str) and status in _PLAN_STATUSES:
                planning[side] = {"requested": plan["requested"], "status": status}
        if planning:
            public["planning"] = planning
    if name == "move_base":
        base = _motion_status(receipt.get("base"))
        if isinstance(base, dict):
            fields = {k: base[k] for k in ("pos_err", "yaw_err", "reached", "stalled") if k in base}
            if fields:
                public["base"] = fields
    for key in ("arm", "hand"):
        value = receipt.get(key)
        status = _motion_status(value)
        if status is not None:
            public[key] = status
        elif isinstance(value, Mapping):
            by_arm = {arm: _motion_status(value.get(arm)) for arm in arms}
            if valid := {k: v for k, v in by_arm.items() if v is not None}:
                public[key] = valid
    return public


async def _execute(call, tools, arms, obs, worker, episode, deadline):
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
        async with asyncio.timeout_at(deadline):
            res = await worker.step({"_chamber_tool": call.name, "arguments": args})
    except BaseException as exc:
        if isinstance(exc, WorkerCallError):
            if exc.retryable:
                episode.rejected_actions += 1
                return {"error": "Motion rejected. Check target and reachability."}, None, None
            if type(exc.applied_steps) is int and exc.applied_steps > 0:
                episode.sim_steps += exc.applied_steps
        # An interrupted command may have advanced beyond the last acknowledged tick.
        exc.sim_steps_uncertain = True
        raise
    finally:
        episode.sim_step_sec += time.monotonic() - start
    episode.sim_steps += res.applied_steps
    reply: dict[str, Any] = {"applied_steps": res.applied_steps}
    reply.update(_public_receipt(res.info.get("receipt"), call.name, arms))
    rejected = bool(res.info.get("ik_rejected"))
    if rejected:
        episode.rejected_actions += 1
        reply.update(
            ik_rejected=True, error="Motion rejected by IK. Check target and reachability."
        )
    if call.name == "move_eef":
        failed = any(
            plan["requested"] and plan["status"].endswith("_failed")
            for plan in reply.get("planning", {}).values()
        )
        reply["reached"] = False if rejected or failed else _reached(res.observation, args["arms"])
    return reply, res.observation, "world_done" if res.done else None


def validated_usage(usage) -> dict[str, int]:
    """Only non-negative, known counters may escape the provider response."""
    return _parse_usage(usage)[0]


def _parse_usage(usage) -> tuple[dict[str, int], bool]:
    """Keep the largest valid alias and flag disagreements within a single receipt."""
    if not isinstance(usage, dict):
        return {}, False

    def detail(group, key):
        details = usage.get(group)
        return details.get(key) if isinstance(details, dict) else None

    aliases = {
        "input_tokens": (usage.get("input_tokens"), usage.get("prompt_tokens")),
        "cached_input_tokens": (
            detail("input_tokens_details", "cached_tokens"),
            detail("prompt_tokens_details", "cached_tokens"),
            usage.get("cached_input_tokens"),
            usage.get("cache_read_tokens"),
        ),
        "output_tokens": (usage.get("output_tokens"), usage.get("completion_tokens")),
        "reasoning_tokens": (
            detail("output_tokens_details", "reasoning_tokens"),
            detail("completion_tokens_details", "reasoning_tokens"),
            usage.get("reasoning_tokens"),
        ),
        "total_tokens": (usage.get("total_tokens"),),
    }
    counters = {}
    conflict = False
    for key, values in aliases.items():
        valid = {v for v in values if type(v) is int and v >= 0}
        if valid:
            counters[key] = max(valid)
            conflict |= len(valid) > 1
    return counters, conflict


def _record_turn(episode, turn, start, budget=None):
    """Meter a complete or partial reply before deciding whether any call may run."""
    episode.policy_sec += time.monotonic() - start
    episode.turns += 1
    episode.texts.append(turn.text)
    episode.reasoning.extend(
        item if isinstance(item, str) else json.dumps(item) for item in turn.reasoning_items
    )
    counters, conflict = _parse_usage(turn.usage)
    inputs, tokens = counters.get("input_tokens"), counters.get("output_tokens")
    total = counters.get("total_tokens")
    subtotal = (inputs or 0) + (tokens or 0)
    complete = inputs is not None and tokens is not None
    # Cache reads and reasoning are subsets, but still provide lower bounds
    # when a provider omits the corresponding primary counter.
    billed = max(
        total or 0,
        max(inputs or 0, counters.get("cached_input_tokens", 0))
        + max(tokens or 0, counters.get("reasoning_tokens", 0)),
    )
    conflict |= total is not None and (total < subtotal or (complete and total != subtotal))
    # Preserve a cumulative total even when only some turns supply a breakdown.
    if total is not None or "total_tokens" in episode.token_usage:
        previous = episode.token_usage
        previous.setdefault(
            "total_tokens", previous.get("input_tokens", 0) + previous.get("output_tokens", 0)
        )
        counters["total_tokens"] = billed
    for key, value in counters.items():
        episode.token_usage[key] = episode.token_usage.get(key, 0) + value
    # The legacy completion count is defined only for fully metered episodes.
    if tokens is None:
        episode.completion_tokens = None
    elif episode.turns == 1 or episode.completion_tokens is not None:
        episode.completion_tokens = episode.token_usage["output_tokens"]
    if budget is not None:
        budget.charge(inputs, billed, metered=complete or total is not None)
        if budget.remaining <= 0:
            return "token_budget"
    if conflict or turn.usage_inconsistent:
        return "token_usage_inconsistent"
    return None


def _estimate_input_tokens(messages, schemas, reasoning):
    """Reserve one token per UTF-8 byte of text and framing, plus vision tokens."""
    text = []
    images = 0
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            parts = [part for part in content if part["type"] != "image_url"]
            images += len(content) - len(parts)
            message = {**message, "content": parts}
        text.append(message)
    payload = {"messages": text, "tools": schemas, "reasoning": reasoning}
    return len(json.dumps(payload, ensure_ascii=False).encode()) + images * IMAGE_TOKEN_RESERVE


@dataclass
class _TokenBudget:
    remaining: int
    metered: bool = True
    input_floor: int = 0
    overhead: int = 0
    estimate: int = 0

    def reserve(self, episode, schemas, max_tokens):
        self.estimate = _estimate_input_tokens(episode.messages, schemas, episode.reasoning)
        reserved = max(self.input_floor, self.estimate + self.overhead)
        return min(max_tokens, self.remaining - reserved)

    def charge(self, inputs, total, *, metered):
        self.remaining -= total
        self.metered = metered
        if inputs is None:
            inputs = total  # Bound the next input conservatively for total-only receipts.
        self.input_floor = max(self.input_floor, inputs)
        self.overhead = max(self.overhead, inputs - self.estimate)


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
    max_idle_turns = cfg.max_idle_turns if cfg.max_idle_turns is not None else MAX_IDLE_TURNS
    history.append({"role": "system", "content": f"{prompt} {_instructions(arms, max_idle_turns)}"})
    history.append({"role": "user", "content": obs.get("instruction") or "Complete the task."})
    seen: dict[str, _CallRecord] = {}
    max_steps = obs.get("max_steps")
    if max_steps is None and hasattr(worker, "capabilities"):
        max_steps = worker.capabilities.extra.get("max_steps")
    idle_turns = 0
    refresh = True
    tokens = _TokenBudget(cfg.max_episode_tokens) if cfg.max_episode_tokens is not None else None
    for _ in range(budget):
        max_tokens = cfg.max_tokens
        if tokens is not None and not tokens.metered:
            return "token_usage_unavailable"
        if idle_turns >= max_idle_turns:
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
                if tokens is not None:
                    max_tokens = tokens.reserve(episode, schemas, max_tokens)
                    if max_tokens < 1:
                        return "token_budget"
                if loop.time() >= deadline:
                    raise TimeoutError
                start = time.monotonic()
                token = episode_deadline.set(deadline)
                try:
                    turn = await client.turn(
                        messages=list(history), tools=schemas, max_tokens=max_tokens
                    )
                finally:
                    episode_deadline.reset(token)
        except BaseException as exc:
            # asyncio.timeout_at wraps the annotated cancellation in TimeoutError.
            receipt = exc.__cause__ if isinstance(exc, TimeoutError) and exc.__cause__ else exc
            stop = None
            if start is not None and (usage := getattr(receipt, "usage", None)) is not None:
                turn = ToolTurnResponse(
                    usage=usage, usage_inconsistent=getattr(receipt, "usage_inconsistent", False)
                )
                stop = _record_turn(episode, turn, start, tokens)
            if isinstance(exc, TimeoutError):
                if start is None and episode.sim_steps:
                    return "agent_timeout"
                progress = getattr(client, "progress", None) if start is not None else None
                raise ProviderTimeoutError("Model queue or request timed out", progress) from None
            if isinstance(exc, IncompleteResponse) and exc.truncated:
                return stop or "max_tokens"
            raise
        if stop := _record_turn(episode, turn, start, tokens):
            return stop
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
                reply, updated, stop = await _execute(
                    call, tools, arms, obs, worker, episode, deadline
                )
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
        return await _run_episode(worker, request, client, cfg, episode, start)
    except BaseException as exc:
        # Preserve the original type and traceback for pool health and selective resume.
        exc.turns = episode.turns
        exc.sim_steps = episode.sim_steps
        exc.token_usage = episode.token_usage
        exc.reset_info = episode.reset_info
        if isinstance(progress := getattr(client, "progress", None), RequestProgress):
            progress.annotate(exc)
        raise


async def _run_episode(worker, request, client, cfg, episode, start):
    close = getattr(client, "close", None)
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
        episode.reset_info = reset_metadata(obs.get("info"), request.seed)
        episode.stop_reason = await _loop(
            worker, obs, client, episode, cfg, request.max_turns or cfg.max_turns
        )
    except BaseException:
        # A cleanup failure must not change the pool's decision about a failed motion.
        if close:
            with suppress(Exception):
                await close()
        raise
    if close:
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
