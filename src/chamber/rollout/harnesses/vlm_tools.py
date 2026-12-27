"""Model-independent tool loop. Only the host reads depth and verifies the world."""

import asyncio
import json
import time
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
            status, raw = await post_json(
                self.base_url.rstrip("/") + "/chat/completions", body, headers, self.timeout
            )
            if status != 200:
                raise PolicyError(f"tool request failed (HTTP {status})")
            if self.api_key and self.api_key in json.dumps(raw, ensure_ascii=False):
                raise PolicyError("Credentials detected in provider output")
            choice = raw["choices"][0]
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
                truncated=choice.get("finish_reason") == "length",
            )
        except (TimeoutError, PolicyError):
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


def _visual(obs, cameras):
    parts = []
    for name, frame in images_of(obs).items():
        if name not in cameras:
            continue
        parts.append({"type": "text", "text": f"{name} ({frame.shape[1]} x {frame.shape[0]})"})
        parts.append({"type": "image_url", "image_url": {"url": png_data_url(frame)}})
    state = _snapshot_metadata(obs).get("robot_state", {})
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
    return {"applied_steps": res.applied_steps}, res.observation, "world_done" if res.done else None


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
    history.append(
        {
            "role": "system",
            "content": cfg.system_prompt
            or "Use tools to control the robot. EE poses are world XYZ metres then WXYZ. "
            "Use finish when done or give_up to stop.",
        }
    )
    history.append({"role": "user", "content": obs.get("instruction") or "Complete the task."})
    seen: dict[str, _CallRecord] = {}
    refresh = True
    for _ in range(budget):
        try:
            async with asyncio.timeout_at(deadline):
                if refresh:
                    history.append(await asyncio.to_thread(_visual, obs, cameras))
                    bound_history_images(history, cfg.max_history_images)
                    refresh = False
                start = time.monotonic()
                turn = await client.turn(
                    messages=list(history), tools=schemas, max_tokens=cfg.max_tokens
                )
        except TimeoutError:
            return "agent_timeout"
        episode.policy_sec += time.monotonic() - start
        episode.turns += 1
        episode.texts.append(turn.text)
        episode.reasoning.extend(
            item if isinstance(item, str) else json.dumps(item) for item in turn.reasoning_items
        )
        tokens = turn.usage.get("completion_tokens", turn.usage.get("output_tokens"))
        if (
            type(tokens) is int
            and tokens >= 0
            and (episode.turns == 1 or episode.completion_tokens is not None)
        ):
            episode.completion_tokens = (episode.completion_tokens or 0) + tokens
        else:
            episode.completion_tokens = None
        if turn.truncated:
            return "max_tokens"
        calls = _validated_calls(turn.tool_calls, seen)
        message = {"role": "assistant", "content": turn.text}
        history.append(message)
        if not calls:
            episode.format_errors += 1
            history.append({"role": "user", "content": "Call a tool with a unique call ID."})
            continue
        message["tool_calls"] = [call.message() for call in calls.values()]
        stop = None
        for key, call in calls.items():
            record = seen[key]
            if record.reply is None:
                if stop:
                    reply = {"error": "episode ended"}
                else:
                    if loop.time() >= deadline:
                        return "agent_timeout"
                    # An interrupted motion has unknown progress. Propagate the timeout
                    # to the pool instead of verifying and reusing a possibly stale wire.
                    async with asyncio.timeout_at(deadline):
                        reply, updated, stop = await _execute(
                            call, tools, arms, obs, worker, episode
                        )
                    if updated is not None:
                        obs, refresh = updated, True
                record.reply = json.dumps(reply)
            history.append({"role": "tool", "tool_call_id": key, "content": record.reply})
        if stop:
            return stop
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
                base_url, api_key, model, cfg.temperature, cfg.request_timeout_s, cache_salt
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
            obs = await worker.reset(request.seed, agent_options(request.physical_options))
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
