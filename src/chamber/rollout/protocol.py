"""The rollout contract: requests, trajectories, timing, and the policy/world protocols.

Pure data plus `typing.Protocol`s (stdlib only), shared by evaluation and RL post-training:

* `RolloutMode`: `eval` = one fresh, isolated world per episode, frozen policy (no weight
  reloads), verifier verdicts only; `rl` = warm worlds reused via `reset(seed)`, hot weight
  reloads, GRPO groups.
* `TopologyMode`: `collocated` = simulators and the policy share GPUs; `disaggregated` =
  dedicated simulator GPUs and dedicated policy/trainer GPUs (RLinf-VLA).
* `RolloutTrajectory` is token-level and lines up with veRL's `AgentLoopOutput`
  (`chamber.rollout.verl_adapter`): `input_ids`, a strict 0/1 `assistant_loss_mask`
  (1 = a token the policy sampled; observation/image/env tokens are 0), per-token
  `logprobs` (aligned with `input_ids`, 0.0 where the mask is 0), per-turn
  `multi_modal_data` and VAGEN-style `turn_rewards`.
* `PolicyClient.infer_batch(..., routing_key=...)` carries a KV-cache affinity key
  (session or GRPO group id) so prefix caches (SGLang RadixAttention, vLLM prefix caching)
  reuse the shared multi-turn visual prefix; `reload_weights()` hot-swaps weights between
  RL steps without touching any simulator.
* `WorldWorker` / `BatchedWorldWorker` are what a warm pool holds. Workers declare what
  they can do in `WorkerCapabilities`; the rollout kernel never looks at engine names.
* Off-policy control (AReaL's `max_head_offpolicyness`): every turn carries the monotonic
  integer `policy_version_id` of the weights that produced it; a trajectory's `staleness`
  is how many reloads behind the trainer its oldest turn is.
* `SleepablePolicy` is the optional memory hook of collocated RL loops (veRL / RLinf):
  `sleep()` offloads KV cache / weights while the trainer or simulators need the GPU,
  `wake_up()` restores them.
"""

import dataclasses
import math
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

EndReason = Literal["success", "terminated", "max_steps", "policy_budget", "env_unstable", "error"]
ErrorKind = Literal["invalid_action", "env_unstable", "infra_error"]
RolloutMode = Literal["eval", "rl"]
TopologyMode = Literal["collocated", "disaggregated"]
ROLLOUT_MODES: tuple[RolloutMode, ...] = ("eval", "rl")
TOPOLOGY_MODES: tuple[TopologyMode, ...] = ("collocated", "disaggregated")


class RolloutError(RuntimeError):
    """Base class for rollout failures."""


class TrajectoryError(RolloutError, ValueError):
    """A trajectory whose token, mask, and logprob streams disagree."""


class ModeViolationError(RolloutError):
    """An operation the current `RolloutMode` forbids (e.g. reloading weights in `eval`)."""


class PolicyError(RolloutError):
    """The policy failed a turn, e.g. the server was down or returned invalid output."""


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


# --------------------------------------------------------------------------- requests


def physical_options(options: Mapping[str, Any] | None) -> dict[str, Any]:
    """Keep sibling order on the policy side of the reset boundary."""
    if options is not None:
        if not isinstance(options, Mapping):
            raise ValueError("reset options must be a mapping")
        if "adapter" in options or "adapter_kwargs" in options:
            raise ValueError("adapter overrides are local launch options only")
    return {k: v for k, v in (options or {}).items() if k != "group_index"}


def validate_reset_seeds(info: Mapping[str, Any], seed: int) -> None:
    """Check raw evidence before stamping the request or flattening seed aliases."""
    requested = info.get("requested_seed")
    if requested is not None and (type(requested) is not int or requested != seed):
        raise ValueError("reset_info.requested_seed does not match seed")
    # A sampler may realize a different seed, but its own identifiers must agree.
    actual = None
    for key in ("seed", "actual_seed", "trial_index"):
        value = info.get(key)
        if value is None:
            continue
        if type(value) is not int or (actual is not None and value != actual):
            raise ValueError(f"invalid or conflicting reset_info.{key}={value!r}")
        actual = value


def reset_metadata(info: Mapping[str, Any] | None, seed: int) -> dict[str, Any]:
    info = info or {}
    validate_reset_seeds(info, seed)
    return {**info, "requested_seed": seed}


@dataclass(frozen=True)
class RolloutRequest:
    """One episode: a task at a seed. `group_id` ties GRPO siblings together."""

    task_dir: str | Path
    seed: int
    prompt_id: str = ""
    group_id: str | None = None
    max_turns: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    session_id: str = field(default_factory=lambda: _new_id("sess"))
    reset_seeds: tuple[int, ...] | None = None
    reset_options: dict[str, Any] | None = None

    @property
    def physical_options(self) -> dict[str, Any]:
        """An explicit empty dict opts out of legacy metadata-based resets."""
        return physical_options(self.metadata if self.reset_options is None else self.reset_options)

    @property
    def routing_key(self) -> str:
        """KV-cache affinity key: siblings of a GRPO group share their prompt prefix."""
        return self.group_id or self.session_id


@dataclass(frozen=True)
class GrpoGroupRequest:
    """`group_size` episodes of the identical `(task, seed)`, for group-relative advantages."""

    task_dir: str | Path
    seed: int
    group_size: int
    prompt_id: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)
    max_turns: int | None = None
    group_id: str = field(default_factory=lambda: _new_id("grp"))
    reset_options: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.group_size < 1:
            raise ValueError(f"group_size must be >= 1, got {self.group_size}")

    def expand(self) -> list[RolloutRequest]:
        return [
            RolloutRequest(
                task_dir=self.task_dir,
                seed=self.seed,
                prompt_id=self.prompt_id,
                group_id=self.group_id,
                max_turns=self.max_turns,
                metadata={**self.metadata, "group_index": i},
                reset_options=self.reset_options,
                session_id=f"{self.group_id}/{i}",
            )
            for i in range(self.group_size)
        ]


# --------------------------------------------------------------------------- timing


@dataclass
class RolloutTiming:
    """Where an episode's wall-clock went. `boot_sec` is 0 for warm (reused) workers."""

    boot_sec: float = 0.0
    reset_sec: float = 0.0
    sim_step_sec: float = 0.0
    policy_infer_sec: float = 0.0
    verify_sec: float = 0.0
    queue_sec: float = 0.0
    total_sec: float = 0.0

    PHASES = ("boot_sec", "reset_sec", "sim_step_sec", "policy_infer_sec", "verify_sec")

    def add(self, other: "RolloutTiming") -> "RolloutTiming":
        return RolloutTiming(
            **{
                f.name: getattr(self, f.name) + getattr(other, f.name)
                for f in dataclasses.fields(self)
            }
        )

    def to_dict(self) -> dict[str, float]:
        return {f.name: round(getattr(self, f.name), 6) for f in dataclasses.fields(self)}


# --------------------------------------------------------------------------- trajectories


def reward_flags(*sources: Mapping[str, Any]) -> tuple[bool, bool]:
    """A verifier or SDK can veto credit or training. Absent flags are legacy verdicts."""
    valid = all(
        isinstance(s, Mapping) and s.get("valid", True) == 1 and s.get("reward_valid", True) == 1
        for s in sources
    )
    return valid, valid and all(s.get("trainable", True) == 1 for s in sources)


def finite_rewards(values: Iterable[float]) -> bool:
    try:
        return all(math.isfinite(v) for v in values)
    except (TypeError, ValueError, OverflowError):
        return False


@dataclass
class TurnRecord:
    """One observe -> infer -> act turn."""

    turn: int
    prompt_ids: list[int]
    response_ids: list[int]
    logprobs: list[float]
    action: Any = None
    reward: float = 0.0
    sim_steps: int = 0
    policy_version: str = ""
    multi_modal: dict[str, Any] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)
    policy_version_id: int = 0

    def __post_init__(self) -> None:
        if len(self.logprobs) != len(self.response_ids):
            raise TrajectoryError(
                f"turn {self.turn}: {len(self.logprobs)} logprobs for "
                f"{len(self.response_ids)} response tokens"
            )


@dataclass
class RolloutTrajectory:
    """A finished episode, token-aligned for RL trainers."""

    request: RolloutRequest
    input_ids: list[int] = field(default_factory=list)
    assistant_loss_mask: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    multi_modal_data: list[dict[str, Any]] = field(default_factory=list)
    turn_rewards: list[float] = field(default_factory=list)
    episode_reward: float = 0.0
    success: bool = False
    reward_breakdown: dict[str, float] = field(default_factory=dict)
    timing: RolloutTiming = field(default_factory=RolloutTiming)
    turns: list[TurnRecord] = field(default_factory=list)
    sim_steps: int = 0
    worker_id: str = ""
    worker_reused: bool = False
    policy_versions: list[str] = field(default_factory=list)
    error: str | None = None
    # Reloads between the oldest turn's weights and the trainer's when the episode ended.
    staleness: int = 0
    stale: bool = False
    reset_info: dict[str, Any] = field(default_factory=dict)
    terminated: bool = False
    truncated: bool = False
    end_reason: EndReason | None = None
    applied_steps: int = 0
    error_kind: ErrorKind | None = None
    native_scores: dict[str, Any] = field(default_factory=dict)
    error_type: str | None = None
    reward_valid: bool = True
    trainable: bool = True

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated

    def record_step(self, result: "StepResult") -> None:
        self.applied_steps += result.applied_steps
        self.terminated = result.terminated
        self.truncated = result.truncated
        self.end_reason = result.end_reason

    def finish(self) -> None:
        if not self.done:
            self.truncated = True
            self.end_reason = "policy_budget"

    def record_verdict(self, verdict: "VerifyResult") -> None:
        result = VerifyResult.checked(verdict, self.reset_info, *(t.info for t in self.turns))
        self.native_scores = result.native_scores
        self.episode_reward, self.success = result.reward, result.success
        self.reward_breakdown = result.breakdown
        self.reward_valid, self.trainable = result.reward_valid, result.trainable
        self.error_kind, self.error_type = result.error_kind, result.error_type
        if not result.reward_valid:
            self.error = result.error_type or "InvalidRewardError"
            self.end_reason = "error"
        elif self.end_reason == "success" and not self.success:
            self.end_reason = "terminated"

    def __post_init__(self) -> None:
        self.reset_info = reset_metadata(self.reset_info, self.request.seed)
        if self.error is not None or not self.reward_valid:
            self.reward_valid = self.trainable = False
            self.error_kind = self.error_kind or "infra_error"
        self.validate()

    def validate(self) -> None:
        n = len(self.input_ids)
        if len(self.assistant_loss_mask) != n or len(self.logprobs) != n:
            raise TrajectoryError(
                f"input_ids ({n}), assistant_loss_mask ({len(self.assistant_loss_mask)}) and "
                f"logprobs ({len(self.logprobs)}) must have the same length"
            )
        bad = {m for m in self.assistant_loss_mask if m not in (0, 1)}
        if bad:
            raise TrajectoryError(f"assistant_loss_mask must be strictly 0/1, got {sorted(bad)}")
        leaked = [
            i
            for i, (m, lp) in enumerate(zip(self.assistant_loss_mask, self.logprobs, strict=True))
            if m == 0 and lp != 0.0
        ]
        if leaked:
            raise TrajectoryError(
                f"logprobs at masked (non-assistant) positions {leaked[:5]} must be 0.0"
            )

    def append_turn(self, turn: TurnRecord) -> None:
        """Append observation tokens (mask 0) then sampled tokens (mask 1)."""
        self.input_ids += [*turn.prompt_ids, *turn.response_ids]
        self.assistant_loss_mask += [0] * len(turn.prompt_ids) + [1] * len(turn.response_ids)
        self.logprobs += [0.0] * len(turn.prompt_ids) + [float(x) for x in turn.logprobs]
        self.multi_modal_data.append(dict(turn.multi_modal))
        self.turn_rewards.append(float(turn.reward))
        self.sim_steps += turn.sim_steps
        if turn.policy_version and (
            not self.policy_versions or self.policy_versions[-1] != turn.policy_version
        ):
            self.policy_versions.append(turn.policy_version)
        self.turns.append(turn)

    def episode_metrics(self) -> dict[str, Any]:
        """Direct policies record one valid turn per applied response."""
        metrics = {
            "reward_valid": self.reward_valid,
            "trainable": self.trainable,
            "valid_agent_turns": self.num_turns,
            "format_errors": 0,
            "sim_steps": self.sim_steps,
            "stop_reason": self.end_reason or ("error" if self.error else "complete"),
        }
        if "raw_score" in self.reward_breakdown:
            metrics["raw_score"] = self.reward_breakdown["raw_score"]
        if self.native_scores:
            metrics["native_scores"] = self.native_scores
        return metrics

    @property
    def num_turns(self) -> int:
        return len(self.turns)

    @property
    def min_policy_version_id(self) -> int | None:
        """The oldest weights (integer version) any turn was sampled with."""
        return min((t.policy_version_id for t in self.turns), default=None)

    @property
    def max_policy_version_id(self) -> int | None:
        return max((t.policy_version_id for t in self.turns), default=None)

    def staleness_at(self, current_version_id: int) -> int:
        """Reloads between this trajectory's oldest turn and `current_version_id`."""
        oldest = self.min_policy_version_id
        return 0 if oldest is None else max(0, current_version_id - oldest)

    @property
    def assistant_tokens(self) -> int:
        return sum(self.assistant_loss_mask)


# --------------------------------------------------------------------------- policy side


@dataclass(frozen=True)
class PolicyRequest:
    """What the policy sees for one turn. `observation` holds proprio arrays and frames."""

    session_id: str
    turn: int
    observation: Mapping[str, Any]
    routing_key: str | None = None
    task_metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class PolicyResponse:
    """The policy's answer: an action (or action chunk) plus its token-level record.

    `prompt_ids` are the observation tokens the policy's processor produced for this turn
    (text/image placeholders: never trained on); `response_ids`/`logprobs` are the tokens
    it sampled (e.g. VLA action-bin tokens) and their log-probabilities.
    """

    action: Any
    response_ids: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    prompt_ids: list[int] = field(default_factory=list)
    policy_version: str = ""
    info: dict[str, Any] = field(default_factory=dict)
    # Stamped by the scheduler's `MicroBatcher` (the integer version that served the batch).
    policy_version_id: int | None = None


@runtime_checkable
class PolicyClient(Protocol):
    """A (possibly remote) batched policy: a VLM/VLA server or an in-process model."""

    @property
    def version(self) -> str: ...

    async def infer_batch(
        self, requests: Sequence[PolicyRequest], *, routing_key: str | None = None
    ) -> list[PolicyResponse]:
        """One response per request, in order. `routing_key` is set when the whole batch
        shares one KV-cache affinity key; each request also carries its own."""
        ...

    async def reload_weights(self, version: str, state_ref: Any) -> None:
        """Swap to new weights (a state dict, a checkpoint path, a NCCL handle, ...)."""
        ...


@runtime_checkable
class SleepablePolicy(Protocol):
    """A policy that can release GPU memory between rollout phases (veRL / RLinf pattern).

    `level=1` offloads the KV cache (weights stay resident); `level=2` also offloads the
    weights. `wake_up()` restores whatever `sleep()` released.
    """

    async def sleep(self, level: int = 1) -> None: ...

    async def wake_up(self) -> None: ...


# --------------------------------------------------------------------------- world side


@dataclass(frozen=True)
class WorkerCapabilities:
    """What a simulator worker declares about itself (never inferred from its engine)."""

    warm_reset: bool = True
    vectorized: bool = False
    num_envs: int = 1
    step_chunk: bool = True
    max_chunk: int = 500
    vram_gb: float = 0.0
    extra: Mapping[str, Any] = field(default_factory=dict)
    replayable: bool = True
    independent_lanes: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "WorkerCapabilities":
        known = {f.name for f in dataclasses.fields(cls)}
        return cls(
            **{k: v for k, v in data.items() if k in known and k != "extra"},
            extra={k: v for k, v in data.items() if k not in known},
        )


@dataclass
class StepResult:
    observation: dict[str, Any]
    reward: float = 0.0
    done: bool = False
    steps: int = 1
    info: dict[str, Any] = field(default_factory=dict)
    terminated: bool = False
    truncated: bool = False
    end_reason: EndReason | None = None
    applied_steps: int = -1

    def __post_init__(self) -> None:
        # Legacy workers send only done and steps.
        if self.done and not self.truncated:
            self.terminated = True
        self.done = self.terminated or self.truncated
        if self.applied_steps == -1:
            self.applied_steps = self.steps
        if self.done and self.end_reason is None:
            if self.terminated:
                self.end_reason = "success" if self.info.get("success") else "terminated"
            else:
                self.end_reason = "max_steps"


@dataclass
class VerifyResult:
    reward: float
    success: bool
    breakdown: dict[str, float] = field(default_factory=dict)
    native_scores: dict[str, Any] = field(default_factory=dict)
    reward_valid: bool = True
    trainable: bool = True
    error_kind: ErrorKind | None = None
    error_type: str | None = None
    lane: int | None = None

    @classmethod
    def invalid(cls, error_type: str, keys: Sequence[str] = ()) -> "VerifyResult":
        return cls(
            0.0,
            False,
            dict.fromkeys(keys, 0.0),
            reward_valid=False,
            trainable=False,
            error_kind="infra_error",
            error_type=error_type,
        )

    @classmethod
    def checked(cls, verdict: Any, *info: Mapping[str, Any]) -> "VerifyResult":
        """Normalize wire replies and in-process workers before using any reward."""
        if isinstance(verdict, Mapping):
            data = verdict
        else:
            fields = (*cls.__dataclass_fields__, "valid", "info")
            data = {k: getattr(verdict, k) for k in fields if hasattr(verdict, k)}
        breakdown = data.get("breakdown", {})
        native = data.get("native_scores") or {}
        if (
            not isinstance(breakdown, Mapping)
            or not isinstance(native, Mapping)
            or data.get("success") not in (True, False)
            or not finite_rewards((data.get("reward"), *breakdown.values()))
        ):
            result = cls.invalid("InvalidRewardError")
            result.lane = data.get("lane")
            return result
        valid, trainable = reward_flags(data, breakdown, native, data.get("info") or {}, *info)
        return cls(
            float(data["reward"]) if valid else 0.0,
            valid and bool(data["success"]),
            dict(breakdown),
            dict(native),
            reward_valid=valid,
            trainable=trainable,
            error_kind=data.get("error_kind") or (None if valid else "env_unstable"),
            error_type=data.get("error_type") or (None if valid else "InvalidRewardError"),
            lane=data.get("lane"),
        )


def check_batch_verdicts(verdicts: Sequence[Any], count: int) -> None:
    """Validate the entire reply before assigning positional grades to live lanes."""
    if len(verdicts) != count:
        raise RolloutError(f"verify_batch returned {len(verdicts)} verdicts for {count} lanes")
    # Older workers only implement the positional contract. Once an identity
    # is supplied, every verdict must identify the expected lane.
    lanes = [
        v.get("lane") if isinstance(v, Mapping) else getattr(v, "lane", None) for v in verdicts
    ]
    if all(lane is None for lane in lanes):
        return
    for i, lane in enumerate(lanes):
        if type(lane) is not int or lane != i:
            raise RolloutError(f"verify_batch returned lane {lane!r} at index {i}")


@runtime_checkable
class WorldWorker(Protocol):
    """One simulator process (or in-process world) a pool can boot, reset and reuse."""

    worker_id: str
    capabilities: WorkerCapabilities
    boot_sec: float

    async def start(self) -> None: ...

    async def reset(
        self, seed: int, options: Mapping[str, Any] | None = None
    ) -> dict[str, Any]: ...

    async def step(self, action: Any) -> StepResult: ...

    async def step_chunk(self, actions: Sequence[Any]) -> StepResult: ...

    async def verify(self) -> VerifyResult: ...

    async def close(self) -> None: ...


@runtime_checkable
class BatchedWorldWorker(WorldWorker, Protocol):
    """A worker hosting `capabilities.num_envs` lockstep envs (GPU-vectorized sims)."""

    async def reset_batch(
        self, seeds: Sequence[int], options: Mapping[str, Any] | None = None
    ) -> list[dict[str, Any]]: ...

    async def step_batch(self, actions: Sequence[Sequence[Any]]) -> list[StepResult]: ...

    async def verify_batch(self) -> list[VerifyResult]: ...


def is_batched(worker: WorldWorker) -> bool:
    return (
        worker.capabilities.vectorized
        and worker.capabilities.num_envs > 1
        and isinstance(worker, BatchedWorldWorker)
    )


__all__ = [
    "ROLLOUT_MODES",
    "TOPOLOGY_MODES",
    "BatchedWorldWorker",
    "GrpoGroupRequest",
    "ModeViolationError",
    "PolicyClient",
    "PolicyError",
    "PolicyRequest",
    "PolicyResponse",
    "RolloutError",
    "RolloutMode",
    "RolloutRequest",
    "RolloutTiming",
    "RolloutTrajectory",
    "SleepablePolicy",
    "StepResult",
    "TopologyMode",
    "TrajectoryError",
    "TurnRecord",
    "VerifyResult",
    "WorkerCapabilities",
    "WorldWorker",
    "is_batched",
]
