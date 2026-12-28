"""Typed public wire models. Use model_json_schema() for machine-readable documentation."""

import dataclasses
import datetime
import time
import uuid
from typing import Annotated, Any
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, create_model

from chamber.rollout.episode import EpisodeConfig, EpisodeResult

# The node owns execution, dependencies and process isolation.
OPTIONS = (
    "max_turns",
    "chunk",
    "max_history_images",
    "system_prompt",
    "stop_on_success",
    "stop_on_length",
    "temperature",
    "max_tokens",
    "max_episode_tokens",
    "max_idle_turns",
    "dense_reward_key",
    "format_penalty",
    "on_malformed",
    "request_timeout_s",
    "harness",
    "harness_runtime",
    "harness_options",
    "codex_multi_agent",
    "reasoning_effort",
    "profile_steps",
    "episode_timeout_s",
    "harness_command_timeout_s",
)


class WireModel(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)


EpisodeOptions = create_model(
    "EpisodeOptions",
    __config__=ConfigDict(extra="forbid", strict=True, allow_inf_nan=False),
    **{f.name: (f.type, f.default) for f in dataclasses.fields(EpisodeConfig) if f.name in OPTIONS},
)

RequestId = Annotated[str, Field(pattern=r"^[a-zA-Z0-9._:/-]{1,128}$")]


class RolloutInput(WireModel):
    dataset: str | None = None
    task_id: str | None = None
    task_dir: str | None = None
    seed: int
    model_name: str = Field(min_length=1)
    policy_base_url: str
    api_key: str | None = Field(default=None, repr=False)
    cache_salt: str | None = Field(default=None, repr=False)
    request_id: RequestId | None = None
    attempt: int = Field(default=0, ge=0)
    config: EpisodeOptions = Field(default_factory=EpisodeOptions, repr=False)


class WarmTarget(WireModel, extra="forbid"):
    dataset: str
    task_id: str
    count: int = Field(gt=0)


class WarmInput(WireModel, extra="forbid"):
    tasks: list[WarmTarget] = Field(min_length=1, max_length=1024)


class WarmResult(WireModel):
    started: int
    capacity: dict[str, Any] | None = None


class PrefetchTarget(WireModel, extra="forbid"):
    dataset: str
    task_id: str
    seed: int


class PrefetchInput(WireModel, extra="forbid"):
    queue: bool = False
    ttl_s: float = Field(default=300, gt=0, le=3600)
    request_id: RequestId | None = None
    replace: bool = False
    batch_id: RequestId | None = None
    tasks: list[PrefetchTarget] = Field(min_length=1, max_length=1024)
    config: EpisodeOptions = Field(default_factory=EpisodeOptions, repr=False)


class PrefetchResult(WireModel):
    scheduled: int = Field(ge=0)
    skipped: int = Field(ge=0)
    queued: int = Field(default=0, ge=0)
    expired: int = Field(default=0, ge=0)
    hits: int = Field(default=0, ge=0)


class Health(WireModel):
    effective_workers: int
    max_queue: int
    active_episodes: int
    queued_episodes: int
    rejected_overload: int
    cancelled_disconnect: int
    completed: int
    failed: int
    gpus: list[int]


class HealthResult(Health):
    ok: bool


class StatsResult(Health, extra="allow"):
    prefetch_pending: int = Field(default=0, ge=0)
    prefetch_failures: int = Field(default=0, ge=0)
    prefetched_resets: int = Field(default=0, ge=0)
    prefetch_queued: int = Field(default=0, ge=0)
    prefetch_running: int = Field(default=0, ge=0)
    prefetch_ready: int = Field(default=0, ge=0)
    prefetch_consumed: int = Field(default=0, ge=0)
    prefetch_superseded: int = Field(default=0, ge=0)
    prefetch_expired: int = Field(default=0, ge=0)
    prefetch_displaced: int = Field(default=0, ge=0)
    prefetch_scheduled: int = Field(default=0, ge=0)
    prefetch_hits: int = Field(default=0, ge=0)
    booting: int | None = None
    resident_workers: int | None = None
    max_parallel_boots: int | None = None
    max_parallel_resets: int | None = None


class Timings(WireModel):
    """Monotonic ms. Slot includes boot, total includes all spans. Null is unobserved.

    format_turn is outside sim_step. Inside sim_step, worker_roundtrip includes
    worker_ipc (framing, transport and scheduling) and worker. Only the latter
    contains adapter_step, explicit adapter_render and adapter_observe.
    """

    admission_ms: float | None = None
    lock_wait_ms: float | None = None
    slot_wait_ms: float | None = None
    boot_ms: float | None = None
    reset_ms: float | None = None
    reset_wait_ms: float | None = None
    harness_ready_ms: float | None = None
    harness_start_wait_ms: float | None = None
    harness_launch_ms: float | None = None
    harness_first_req_ms: float | None = None
    policy_http_ms: float | None = None
    sim_step_ms: float | None = None
    verify_ms: float | None = None
    cleanup_ms: float | None = None
    total_ms: float | None = None


class ProfiledTimings(Timings):
    """Optional response extension. Unprofiled v1 responses retain their exact keys."""

    format_turn_ms: float | None = None
    worker_roundtrip_ms: float | None = None
    worker_ipc_ms: float | None = None
    worker_ms: float | None = None
    adapter_step_ms: float | None = None
    adapter_render_ms: float | None = None
    adapter_observe_ms: float | None = None


class WorkerInfo(WireModel):
    worker_id: str | None
    reused: bool
    cold_boot: bool


class RolloutOutput(WireModel):
    reward: float
    success: bool
    turns: int
    completion_tokens: int | None = None
    sim_steps: int
    stop_reason: str
    breakdown: dict[str, float]
    format_errors: int = 0
    rejected_actions: int = 0
    reset_sec: float | None = None
    sim_step_sec: float | None = None
    policy_sec: float | None = None
    verify_sec: float | None = None
    submitted: bool = False
    harness_exit_code: int | None = None
    exit_code: int | None = None
    started_at: str | None = None
    reset_done_at: str | None = None
    agent_done_at: str | None = None
    finished_at: str | None = None
    request_id: RequestId | None = None
    attempt: int | None = None
    resolved_dataset_version: str | None = None
    worker: WorkerInfo | None = None
    timings_ms: Timings | ProfiledTimings | None = None
    effective_config_summary: dict[str, Any] | None = None
    bytes: dict[str, int] | None = None
    valid_agent_turns: int | None = None
    raw_score: float | None = None
    policy_calls: int | None = None
    error: None = None
    error_kind: str | None = None
    error_type: str | None = None
    reward_valid: bool = True
    trainable: bool = True

    def episode(self):
        data = self.model_dump()
        for key in TIMESTAMPS:
            if data[key]:
                data[key] = datetime.datetime.fromisoformat(data[key])
        if data["harness_exit_code"] is None:
            data["harness_exit_code"] = self.exit_code
        return EpisodeResult(
            **{k: v for k, v in data.items() if k in EpisodeResult.__dataclass_fields__}
        )


TIMESTAMPS = tuple(k for k in RolloutOutput.model_fields if k.endswith("_at"))
METRICS = tuple(
    k
    for k in RolloutOutput.model_fields
    if k in EpisodeResult.__dataclass_fields__ and k not in TIMESTAMPS
)


class ErrorResult(WireModel):
    error: str
    error_kind: str
    detail: str
    stage: str
    retryable: bool
    admitted: bool
    sim_steps_executed: int | None
    request_id: RequestId


@dataclasses.dataclass
class Trace:
    started: float = dataclasses.field(default_factory=time.monotonic)
    request_id: str = dataclasses.field(default_factory=lambda: uuid.uuid4().hex)
    stage: str = "validation"
    request_bytes: int | None = None
    admitted: bool = False
    steps: int | None = 0
    admission_ms: float | None = None
    lock_wait_ms: float | None = None
    slot_wait_ms: float | None = None
    boot_ms: float | None = None
    worker_id: str | None = None
    reset_wait_ms: float | None = None
    cleanup_started: float | None = None


def origin(route, *, allow_path=True):
    url = urlsplit(route)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.query
        or url.fragment
        or url.port == 0
        or "\\" in route
        or any(ch.isspace() for ch in route)
        or (not allow_path and url.path not in ("", "/"))
    ):
        raise ValueError("invalid policy origin")
    return url.scheme, url.hostname, url.port or (443 if url.scheme == "https" else 80)


# Only fixed diagnostics may cross the control plane or enter trainer logs.
DETAILS = {
    "auth": "Check the rollout bearer token.",
    "route": "Unknown rollout endpoint.",
    "invalid_request": "Check the registry task, policy URL and episode options.",
    "overloaded": "All workers and queue slots are occupied.",
    "capacity": "Insufficient live resources for a new worker.",
    "timeout": "Worker acquisition or episode exceeded its time limit.",
    "worker": "Simulator or harness failed on the rollout node.",
    "policy": "Policy request failed. Check the callback URL and model service.",
    "transport": "Could not reach the rollout node.",
    "protocol": "Invalid rollout response.",
}


class RemoteError(RuntimeError):
    def __init__(self, kind, retryable, *, retry_after=None, detail=None, metadata=None):
        metadata = metadata or {}
        self.stage = metadata.get("stage")
        self.request_id = metadata.get("request_id")
        self.admitted = metadata.get("admitted")
        self.sim_steps_executed = metadata.get("sim_steps_executed")
        self.error_kind = kind
        self.retryable = retryable
        self.retry_after = retry_after
        self.detail = detail if detail in DETAILS.values() else DETAILS.get(kind)
        super().__init__(f"remote rollout failed ({kind}): {self.detail or 'HTTP error'}")


def failure(status, kind, trace):
    return status, ErrorResult(
        error={"auth": "unauthorized", "route": "not found"}.get(kind, kind),
        error_kind=kind,
        detail=DETAILS[kind],
        stage=trace.stage,
        retryable=status in (429, 502, 504),
        admitted=trace.admitted,
        sim_steps_executed=trace.steps,
        request_id=trace.request_id,
    ).model_dump()
