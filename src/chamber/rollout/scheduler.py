"""`AsyncRolloutPool`: one asyncio rollout kernel for leaderboard eval and RL post-training.

* **Streaming, no batch barrier** (AReaL / slime-style): `lanes` coroutines (one per
  pooled world) each pull the next request, check out a world, run the episode and push
  the trajectory to an output queue the caller consumes as episodes finish. A long-tail
  episode only holds its own lane. `stream_groups()` yields a GRPO group the moment its
  last sibling finishes, independent of other groups.
* **Shared dynamic micro-batching** (`MicroBatcher`): every episode's per-turn policy
  call is queued; a flush happens at `max_batch`, after `max_wait_ms`, or as soon as every
  episode currently waiting on the policy is queued. Pending requests are grouped by
  `routing_key` (stable, first-arrival order) so a GRPO group's siblings land in the same
  `infer_batch` call (`routing_key=` set when a batch is single-key): KV/prefix-cache
  locality for the shared visual prompt.
* **Hot weight reload**: `reload_weights()` waits for the in-flight batch, swaps weights
  in the `PolicyClient`, and lets episodes continue on the same warm simulators; each
  turn records the `policy_version` (and monotonic `policy_version_id`) that produced it.
  Forbidden in `eval` mode (`ModeViolationError`).
* **Bounded staleness** (AReaL's `max_head_offpolicyness`): with `max_staleness=k`, a
  finished trajectory whose oldest turn is more than `k` reloads behind is flagged
  `stale` and dropped from `stream()` / `run()` / `stream_groups()` (counted in
  `summary()["staleness"]`).
* **Sleep / wake** (veRL / RLinf collocated loops): `sleep_policy()` waits for the
  in-flight batch and offloads a `SleepablePolicy`; queued turns wait until
  `wake_policy()`.
* **Multi-task routing**: the world pool's `acquire(request)` picks the worker; a
  `MultiTaskWorldPool` routes by `request.task_dir`, and a vectorized checkout only
  batches requests of the same task.
* Vectorized workers (`capabilities.vectorized`) take `num_envs` requests per checkout
  and are stepped in lockstep with `reset_batch` / `step_batch`.
* `RolloutBenchmarkStats` turns a run into episodes/GPU-hour, steps/s, a
  boot/reset/sim/policy/verify breakdown, peak VRAM, and cost per 1k episodes.
"""

import asyncio
import contextlib
import dataclasses
import inspect
import time
from collections import deque
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from chamber.rollout.protocol import (
    TOPOLOGY_MODES,
    GrpoGroupRequest,
    ModeViolationError,
    PolicyClient,
    PolicyError,
    PolicyRequest,
    PolicyResponse,
    RolloutError,
    RolloutMode,
    RolloutRequest,
    RolloutTiming,
    RolloutTrajectory,
    SleepablePolicy,
    StepResult,
    TopologyMode,
    TurnRecord,
    is_batched,
)
from chamber.rollout.warm_pool import MultiTaskWorldPool, WarmWorldPool, WorkerSlot, task_key
from chamber.rollout.wire import WorkerCallError, WorkerCrashedError

# Episode failures that leave the world healthy and in sync: it stays warm.
_WORLD_INTACT = (PolicyError, ValueError)


def breaks_world(exc: BaseException) -> bool:
    """Whether a failed episode's world must be torn down and replaced.

    A crashed / desynced worker (`WorkerCrashedError`), a timeout, an OS error and any
    interruption (cancellation) do; a policy error, an op the live worker rejected
    (`WorkerCallError`) or a bad value (`ValueError`) do not. Anything else does, to be
    safe."""
    if isinstance(exc, WorkerCallError):
        return not exc.retryable
    if isinstance(exc, WorkerCrashedError | TimeoutError | OSError):
        return True
    return not isinstance(exc, _WORLD_INTACT)


# --------------------------------------------------------------------------- micro-batcher


@dataclass
class _Pending:
    request: PolicyRequest
    future: asyncio.Future[PolicyResponse]
    enqueued: float


@dataclass
class BatcherStats:
    batches: int = 0
    requests: int = 0
    single_key_batches: int = 0
    max_batch_seen: int = 0
    infer_sec: float = 0.0
    reloads: int = 0
    reload_sec: float = 0.0
    versions: list[str] = field(default_factory=list)
    sleeps: int = 0
    asleep_sec: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "batches": self.batches,
            "requests": self.requests,
            "mean_batch": round(self.requests / self.batches, 3) if self.batches else 0.0,
            "max_batch": self.max_batch_seen,
            "single_key_batch_fraction": round(self.single_key_batches / self.batches, 3)
            if self.batches
            else 0.0,
            "infer_sec": round(self.infer_sec, 4),
            "reloads": self.reloads,
            "reload_sec": round(self.reload_sec, 4),
            "versions": list(self.versions),
            "sleeps": self.sleeps,
            "asleep_sec": round(self.asleep_sec, 4),
        }


def sticky_batches(
    pending: Sequence[Any], max_batch: int, key: Callable[[Any], str | None]
) -> list[list[Any]]:
    """Group by routing key (first-arrival order of keys, stable within a key), then chunk."""
    order: dict[str | None, int] = {}
    for item in pending:
        order.setdefault(key(item), len(order))
    ranked = sorted(pending, key=lambda item: order[key(item)])
    return [ranked[i : i + max_batch] for i in range(0, len(ranked), max_batch)]


def _session_rounds(pending: list[_Pending]) -> list[list[_Pending]]:
    """Separate consecutive turns before routing can reorder them within a flush."""
    rounds: list[list[_Pending]] = []
    counts: dict[str, int] = {}
    for item in pending:
        session = item.request.session_id
        index = counts.get(session, 0)
        if index == len(rounds):
            rounds.append([])
        rounds[index].append(item)
        if session:
            counts[session] = index + 1
    return rounds


class MicroBatcher:
    """Coalesces concurrent per-episode policy calls into `PolicyClient.infer_batch`.

    `version` / `version_id` are the weights currently served: `version_id` starts at 0
    and goes up by one per `reload_weights()`; every response is stamped with the id
    of the batch that produced it.
    """

    def __init__(
        self,
        policy: PolicyClient,
        *,
        max_batch: int = 64,
        max_wait_ms: float = 2.0,
        waiting_hint: Callable[[], int] | None = None,
    ) -> None:
        self.policy = policy
        self.max_batch = max_batch
        self.max_wait_s = max_wait_ms / 1000.0
        self.waiting_hint = waiting_hint
        self.stats = BatcherStats()
        self.version: str = str(getattr(policy, "version", "") or "")
        self.version_id = 0
        self._queue: list[_Pending] = []
        self._wake = asyncio.Event()
        self._gate = asyncio.Lock()
        self._awake = asyncio.Event()
        self._awake.set()
        self._asleep_at: float | None = None
        self._task: asyncio.Task[None] | None = None

    @property
    def asleep(self) -> bool:
        return not self._awake.is_set()

    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop(), name="chamber-microbatcher")

    async def close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        for p in self._queue:
            if not p.future.done():
                p.future.cancel()
        self._queue.clear()

    async def infer(self, request: PolicyRequest) -> PolicyResponse:
        fut: asyncio.Future[PolicyResponse] = asyncio.get_running_loop().create_future()
        self._queue.append(_Pending(request, fut, time.monotonic()))
        self._wake.set()
        return await fut

    def _ready(self, first_at: float) -> bool:
        if len(self._queue) >= self.max_batch:
            return True
        if self.waiting_hint is not None and len(self._queue) >= self.waiting_hint():
            return True
        return time.monotonic() - first_at >= self.max_wait_s

    async def _loop(self) -> None:
        while True:
            if not self._queue:
                self._wake.clear()
                await self._wake.wait()
                continue
            first_at = self._queue[0].enqueued
            while not self._ready(first_at):
                self._wake.clear()
                remaining = self.max_wait_s - (time.monotonic() - first_at)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._wake.wait(), max(remaining, 0.0005))
            pending, self._queue = self._queue, []
            for ready in _session_rounds(pending):
                for batch in sticky_batches(ready, self.max_batch, lambda p: p.request.routing_key):
                    await self._dispatch(batch)

    async def _dispatch(self, batch: list[_Pending]) -> None:
        keys = {p.request.routing_key for p in batch}
        routing_key = next(iter(keys)) if len(keys) == 1 else None
        await self._awake.wait()  # A sleeping policy holds its turns until wake_up().
        async with self._gate:
            version_id = self.version_id
            t0 = time.monotonic()
            try:
                responses = await self.policy.infer_batch(
                    [p.request for p in batch], routing_key=routing_key
                )
                if len(responses) != len(batch):
                    raise RuntimeError(
                        f"policy returned {len(responses)} responses for {len(batch)} requests"
                    )
            except Exception as exc:  # noqa: BLE001 - fail the episodes, keep the batcher alive
                for p in batch:
                    if not p.future.done():
                        p.future.set_exception(exc)
                return
            self.stats.infer_sec += time.monotonic() - t0
        self.stats.batches += 1
        self.stats.requests += len(batch)
        self.stats.max_batch_seen = max(self.stats.max_batch_seen, len(batch))
        self.stats.single_key_batches += routing_key is not None
        for p, r in zip(batch, responses, strict=True):
            if r.policy_version_id is None:
                r.policy_version_id = version_id
            if not p.future.done():
                p.future.set_result(r)

    async def reload_weights(self, version: str, state_ref: Any) -> float:
        """Swap weights between batches; returns the seconds the policy was paused."""
        async with self._gate:
            t0 = time.monotonic()
            await self.policy.reload_weights(version, state_ref)
            dt = time.monotonic() - t0
            self.version, self.version_id = version, self.version_id + 1
        self.stats.reloads += 1
        self.stats.reload_sec += dt
        self.stats.versions.append(version)
        return dt

    async def sleep(self, level: int = 1) -> float:
        """Wait for the in-flight batch, then offload the policy; returns the seconds taken."""
        policy = _sleepable(self.policy)
        async with self._gate:
            if self.asleep:
                return 0.0
            t0 = time.monotonic()
            self._awake.clear()
            try:
                await policy.sleep(level)
            except BaseException:
                self._awake.set()
                raise
            self._asleep_at = time.monotonic()
            self.stats.sleeps += 1
            return self._asleep_at - t0

    async def wake_up(self) -> float:
        policy = _sleepable(self.policy)
        async with self._gate:
            if not self.asleep:
                return 0.0
            t0 = time.monotonic()
            await policy.wake_up()
            if self._asleep_at is not None:
                self.stats.asleep_sec += time.monotonic() - self._asleep_at
            self._asleep_at = None
            self._awake.set()
            return time.monotonic() - t0


def _sleepable(policy: PolicyClient) -> SleepablePolicy:
    if not isinstance(policy, SleepablePolicy):
        raise TypeError(f"{type(policy).__name__} is not a SleepablePolicy (no sleep/wake_up)")
    return policy


# --------------------------------------------------------------------------- telemetry


@dataclass
class RolloutBenchmarkStats:
    """Throughput, time breakdown and cost of one rollout run.

    Fractions are shares of aggregate worker-time (`boot + reset + sim + policy + verify`
    summed over workers/episodes), so they stay meaningful with many concurrent lanes.
    `vram` is the live `chamber.gpu.vram_monitor.VramStats` of the run (when sampled);
    `dropped_stale` / `max_staleness_seen` report the off-policy filter.
    """

    label: str
    mode: str
    episodes: int
    failed_episodes: int
    wall_sec: float
    gpu_count: int
    sim_steps: int
    episodes_per_gpu_hour: float
    steps_per_sec: float
    boot_fraction: float
    reset_fraction: float
    sim_fraction: float
    policy_fraction: float
    verify_fraction: float
    boot_sec_total: float
    worker_boots: int
    worker_restarts: int
    mean_episode_sec: float
    peak_vram_gb: float
    price_per_gpu_hour: float
    estimated_cost_per_1k_episodes: float
    success_rate: float
    mean_episode_reward: float
    extra: dict[str, Any] = field(default_factory=dict)
    prefetched_resets: int = 0
    reset_saved_sec: float = 0.0
    dropped_stale: int = 0
    max_staleness_seen: int = 0
    vram: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_run(
        cls,
        label: str,
        trajectories: Sequence[RolloutTrajectory],
        *,
        wall_sec: float,
        mode: str,
        gpu_count: int = 1,
        pool_summary: Mapping[str, Any] | None = None,
        peak_vram_gb: float = 0.0,
        price_per_gpu_hour: float = 2.0,
        extra: Mapping[str, Any] | None = None,
        vram_stats: Any = None,
        dropped_stale: int = 0,
        max_staleness_seen: int = 0,
    ) -> "RolloutBenchmarkStats":
        pool = dict(pool_summary or {})
        vram = vram_stats.to_dict() if hasattr(vram_stats, "to_dict") else dict(vram_stats or {})
        peak_vram_gb = max(peak_vram_gb, float(vram.get("peak_vram_gb", 0.0) or 0.0))
        ok = [t for t in trajectories if t.error is None]
        total = RolloutTiming()
        for t in ok:
            total = total.add(t.timing)
        # Fresh-worker boots are on the episodes; warm boots are the pool's (amortized).
        boot = pool.get("boot_sec_total", total.boot_sec)
        busy = (
            boot + total.reset_sec + total.sim_step_sec + total.policy_infer_sec + total.verify_sec
        )
        frac = (lambda x: round(x / busy, 4)) if busy > 0 else (lambda x: 0.0)
        gpu_hours = wall_sec / 3600.0 * max(gpu_count, 1)
        eph = len(ok) / gpu_hours if gpu_hours > 0 else 0.0
        steps = sum(t.sim_steps for t in ok)
        return cls(
            label=label,
            mode=mode,
            episodes=len(ok),
            failed_episodes=len(trajectories) - len(ok),
            wall_sec=round(wall_sec, 3),
            gpu_count=gpu_count,
            sim_steps=steps,
            episodes_per_gpu_hour=round(eph, 1),
            steps_per_sec=round(steps / wall_sec, 2) if wall_sec > 0 else 0.0,
            boot_fraction=frac(boot),
            reset_fraction=frac(total.reset_sec),
            sim_fraction=frac(total.sim_step_sec),
            policy_fraction=frac(total.policy_infer_sec),
            verify_fraction=frac(total.verify_sec),
            boot_sec_total=round(boot, 3),
            worker_boots=int(pool.get("boots", 0)),
            worker_restarts=int(pool.get("restarts", 0)),
            prefetched_resets=int(pool.get("prefetched_resets", 0)),
            reset_saved_sec=float(pool.get("reset_saved_sec", 0)),
            mean_episode_sec=round(total.total_sec / len(ok), 4) if ok else 0.0,
            peak_vram_gb=round(peak_vram_gb, 3),
            price_per_gpu_hour=price_per_gpu_hour,
            estimated_cost_per_1k_episodes=round(1000.0 / eph * price_per_gpu_hour, 4)
            if eph > 0
            else 0.0,
            success_rate=round(sum(t.success for t in ok) / len(trajectories), 4) if ok else 0.0,
            mean_episode_reward=round(sum(t.episode_reward for t in ok) / len(trajectories), 4)
            if ok
            else 0.0,
            extra=dict(extra or {}),
            dropped_stale=int(dropped_stale),
            max_staleness_seen=max(
                int(max_staleness_seen), max((t.staleness for t in trajectories), default=0)
            ),
            vram=vram,
        )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# --------------------------------------------------------------------------- rollout pool


@dataclass
class StalenessStats:
    flagged: int = 0
    dropped: int = 0
    max_seen: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "flagged_stale": self.flagged,
            "dropped_stale": self.dropped,
            "max_staleness_seen": self.max_seen,
        }


def _is_chunk(action: Any) -> bool:
    ndim = getattr(action, "ndim", None)
    if ndim is not None:
        return ndim >= 2
    return isinstance(action, list | tuple) and bool(action) and isinstance(action[0], list | tuple)


def _as_list(action: Any) -> Any:
    return action.tolist() if hasattr(action, "tolist") else action


def _images(observation: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in observation.items() if getattr(v, "ndim", 0) == 3}


async def _next(
    done: "asyncio.Queue[RolloutTrajectory]", live: set["asyncio.Task[None]"]
) -> RolloutTrajectory:
    """The next finished trajectory, or the error of the lane that died first.

    Waits on the output queue and the live lanes together, so lanes that all exit (or
    fail, e.g. their pool lost every worker) before `total` trajectories arrive raise
    instead of leaving the consumer blocked forever."""
    while True:
        if not done.empty():
            return done.get_nowait()
        if not live:
            raise RolloutError("every rollout lane exited before all trajectories finished")
        getter = asyncio.ensure_future(done.get())
        try:
            finished, _ = await asyncio.wait({getter, *live}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            if not getter.done():
                getter.cancel()
        for task in finished - {getter}:
            live.discard(task)
            if not task.cancelled() and task.exception() is not None:
                if getter.done() and not getter.cancelled():
                    done.put_nowait(getter.result())  # Keep it; the error goes first.
                raise task.exception()  # type: ignore[misc]
        if getter.done() and not getter.cancelled():
            return getter.result()


def execution_order(
    requests: Iterable[RolloutRequest],
    worlds: WarmWorldPool | MultiTaskWorldPool,
    *,
    duration_hint: Callable[[RolloutRequest], float] | None = None,
) -> list[RolloutRequest]:
    """Rank whole groups by their longest sibling, then cluster by the first task."""
    if duration_hint is not None:
        groups: dict[str | int, list[RolloutRequest]] = {}
        for index, request in enumerate(requests):
            key = request.group_id if request.group_id is not None else index
            groups.setdefault(key, []).append(request)
        units = list(groups.values())
        units.sort(key=lambda unit: max(map(duration_hint, unit)), reverse=True)
        if not isinstance(worlds, MultiTaskWorldPool):
            return [request for unit in units for request in unit]
    elif not isinstance(worlds, MultiTaskWorldPool):
        return list(requests)
    else:
        units = ([request] for request in requests)
    batches: dict[str, list[RolloutRequest]] = {}
    for unit in units:
        batches.setdefault(task_key(unit[0].task_dir), []).extend(unit)
    order = list(batches)
    if duration_hint is None:
        order.sort(
            key=lambda key: worlds.pools[key].spec.vram_gb if key in worlds.pools else 0,
            reverse=True,
        )
    return [request for key in order for request in batches[key]]


class AsyncRolloutPool:
    def __init__(
        self,
        worlds: "WarmWorldPool | MultiTaskWorldPool",
        policy: PolicyClient,
        *,
        topology: TopologyMode = "collocated",
        max_turns: int = 10,
        max_batch: int = 64,
        max_wait_ms: float = 2.0,
        keep_images: bool = False,
        max_staleness: int | None = None,
        drop_stale: bool = True,
        max_consecutive_call_errors: int = 2,
        mode: RolloutMode | None = None,
        duration_hint: Callable[[RolloutRequest], float] | None = None,
        on_episode: Callable[[RolloutTrajectory], None] | None = None,
    ) -> None:
        if topology not in TOPOLOGY_MODES:
            raise ValueError(f"topology must be one of {TOPOLOGY_MODES}, got {topology!r}")
        if max_staleness is not None and max_staleness < 0:
            raise ValueError(f"max_staleness must be >= 0 or None, got {max_staleness}")
        self.worlds = worlds
        self.duration_hint = duration_hint
        self.on_episode = on_episode
        # A frozen eval policy can use a reusable simulator pool.
        self._mode = mode or worlds.mode
        self.policy = policy
        self.topology: TopologyMode = topology
        self.max_turns = max_turns
        self.keep_images = keep_images
        self.max_staleness = max_staleness
        self.drop_stale = drop_stale
        self.max_consecutive_call_errors = max(1, int(max_consecutive_call_errors))
        self.staleness = StalenessStats()
        self._in_episode = 0
        self._in_sim = 0
        self.batcher = MicroBatcher(
            policy,
            max_batch=max_batch,
            max_wait_ms=max_wait_ms,
            waiting_hint=lambda: max(1, self._in_episode - self._in_sim),
        )

    @property
    def mode(self) -> RolloutMode:
        return self._mode

    @property
    def policy_version(self) -> str:
        return self.batcher.version

    @property
    def policy_version_id(self) -> int:
        """Monotonic integer version of the served weights (+1 per reload)."""
        return self.batcher.version_id

    async def prefetch(self, task_id, seed, options=None):
        """Overlap an upcoming reset with training on an idle warm worker."""
        return await self.worlds.prefetch(task_id, seed, options)

    async def start(self) -> "AsyncRolloutPool":
        await self.worlds.start()
        await self.batcher.start()
        return self

    async def close(self) -> None:
        await self.batcher.close()
        await self.worlds.close()
        # Release the policy's connections (e.g. an `httpx.AsyncClient`); clients reopen
        # lazily, so a policy shared with a later pool keeps working.
        closer = getattr(self.policy, "aclose", None) or getattr(self.policy, "close", None)
        if callable(closer):
            result = closer()
            if inspect.isawaitable(result):
                await result

    async def __aenter__(self) -> "AsyncRolloutPool":
        return await self.start()

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def reload_weights(self, version: str, state_ref: Any) -> float:
        if self.mode == "eval":
            raise ModeViolationError(
                "eval mode evaluates one frozen policy; reload_weights is an rl-mode operation"
            )
        return await self.batcher.reload_weights(version, state_ref)

    async def sleep_policy(self, level: int = 1) -> float:
        """Offload a `SleepablePolicy` between batches; episodes' next turns wait for wake."""
        return await self.batcher.sleep(level)

    async def wake_policy(self) -> float:
        return await self.batcher.wake_up()

    def _settle(self, traj: RolloutTrajectory) -> None:
        """Stamp a finished trajectory's staleness and flag it past `max_staleness`."""
        traj.staleness = traj.staleness_at(self.policy_version_id)
        stats = self.staleness
        stats.max_seen = max(stats.max_seen, traj.staleness)
        if self.max_staleness is not None and traj.staleness > self.max_staleness:
            traj.stale = True
            stats.flagged += 1
            stats.dropped += self.drop_stale

    # ------------------------------------------------------------------ one episode

    async def _policy(
        self, req: RolloutRequest, turn: int, obs: Mapping[str, Any]
    ) -> tuple[PolicyResponse, float]:
        t0 = time.monotonic()
        try:
            resp = await self.batcher.infer(
                PolicyRequest(
                    req.session_id,
                    turn,
                    obs,
                    routing_key=req.routing_key,
                    task_metadata=req.metadata,
                )
            )
        except PolicyError:
            raise
        except Exception as exc:  # The world is fine; only this turn's policy call failed.
            raise PolicyError(f"{type(exc).__name__}: {exc}") from exc
        return resp, time.monotonic() - t0

    async def _act(self, slot: WorkerSlot, action: Any) -> StepResult:
        worker = slot.worker
        if not _is_chunk(action):
            return await worker.step(_as_list(action))
        actions = _as_list(action)
        if worker.capabilities.step_chunk:
            return await worker.step_chunk(actions)
        result = StepResult(observation={}, steps=0)
        for a in actions:
            try:
                r = await worker.step(a)
            except WorkerCallError as exc:
                if not result.applied_steps:
                    raise
                raise WorkerCallError(
                    str(exc),
                    error_kind="infra_error" if exc.error_kind == "infra_error" else "env_unstable",
                    remote_type=exc.remote_type,
                    applied_steps=result.applied_steps + exc.applied_steps,
                ) from exc
            result = StepResult(
                r.observation,
                result.reward + r.reward,
                steps=result.steps + r.steps,
                info=r.info,
                terminated=r.terminated,
                truncated=r.truncated,
                end_reason=r.end_reason,
                applied_steps=result.applied_steps + r.applied_steps,
            )
            if r.done:
                break
        return result

    def _turn(
        self, turn: int, obs: Mapping[str, Any], resp: PolicyResponse, res: StepResult
    ) -> TurnRecord:
        turn_info = {
            **res.info,
            "terminated": res.terminated,
            "truncated": res.truncated,
            "end_reason": res.end_reason,
            "applied_steps": res.applied_steps,
        }
        if resp.info:
            if "text" in resp.info:
                turn_info["policy_text"] = resp.info["text"]
            if "reasoning" in resp.info:
                turn_info["reasoning"] = resp.info["reasoning"]
        return TurnRecord(
            turn=turn,
            prompt_ids=list(resp.prompt_ids),
            response_ids=list(resp.response_ids),
            logprobs=list(resp.logprobs),
            action=_as_list(resp.action),
            reward=res.reward,
            sim_steps=res.steps,
            policy_version=resp.policy_version,
            policy_version_id=resp.policy_version_id or 0,
            multi_modal=_images(obs)
            if self.keep_images
            else {k: list(getattr(v, "shape", ())) for k, v in _images(obs).items()},
            info=turn_info,
        )

    async def _episode(
        self, slot: WorkerSlot, traj: RolloutTrajectory, queued_at: float, fresh: bool
    ) -> RolloutTrajectory:
        req = traj.request
        tm = traj.timing
        start = time.monotonic()
        tm.queue_sec = start - queued_at
        if fresh:
            tm.boot_sec = slot.worker.boot_sec
        t = time.monotonic()
        try:
            obs = await slot.worker.reset(req.seed, req.physical_options)
        except WorkerCallError as exc:
            # A simulator that fails reset() itself is poisoned and must be rebooted.
            raise WorkerCrashedError(f"reset failed: {exc}") from exc
        traj.reset_info = {**(obs.get("info") or {}), "requested_seed": req.seed}
        tm.reset_sec = time.monotonic() - t
        for turn in range(req.max_turns or self.max_turns):
            resp, dt = await self._policy(req, turn, obs)
            tm.policy_infer_sec += dt
            t = time.monotonic()
            self._in_sim += 1
            try:
                res = await self._act(slot, resp.action)
            finally:
                self._in_sim -= 1
            tm.sim_step_sec += time.monotonic() - t
            traj.record_step(res)
            traj.append_turn(self._turn(turn, obs, resp, res))
            obs = res.observation
            if res.done:
                break
        t = time.monotonic()
        traj.finish()
        verdict = await slot.worker.verify()
        tm.verify_sec = time.monotonic() - t
        traj.native_scores = getattr(verdict, "native_scores", {})
        traj.episode_reward, traj.success, traj.reward_breakdown = (
            verdict.reward,
            verdict.success,
            verdict.breakdown,
        )
        tm.total_sec = time.monotonic() - start + tm.boot_sec
        return traj

    async def _batched_episodes(
        self, slot: WorkerSlot, trajs: list[RolloutTrajectory], queued_at: float, fresh: bool
    ) -> list[RolloutTrajectory]:
        worker: Any = slot.worker
        reqs = [traj.request for traj in trajs]
        start = time.monotonic()
        t = time.monotonic()
        try:
            observations = await worker.reset_batch(
                [r.seed for r in reqs], reqs[0].physical_options
            )
        except WorkerCallError as exc:
            raise WorkerCrashedError(f"reset_batch failed: {exc}") from exc
        for traj, obs in zip(trajs, observations, strict=False):
            traj.reset_info = {**(obs.get("info") or {}), "requested_seed": traj.request.seed}
        reset = time.monotonic() - t
        n_envs = worker.capabilities.num_envs
        live = [True] * len(reqs)
        for turn in range(max((r.max_turns or self.max_turns) for r in reqs)):
            idx = [
                i
                for i, alive in enumerate(live)
                if alive and turn < (reqs[i].max_turns or self.max_turns)
            ]
            if not idx:
                break
            results = await asyncio.gather(
                *(self._policy(reqs[i], turn, observations[i]) for i in idx)
            )
            for i, (_, dt) in zip(idx, results, strict=True):
                trajs[i].timing.policy_infer_sec += dt
            actions: list[Any] = [None] * n_envs
            for i, (resp, _) in zip(idx, results, strict=True):
                actions[i] = _as_list(resp.action)
            t = time.monotonic()
            self._in_sim += len(idx)
            try:
                steps = await worker.step_batch(actions)
            finally:
                self._in_sim -= len(idx)
            dt_sim = time.monotonic() - t
            for i, (resp, _) in zip(idx, results, strict=True):
                trajs[i].timing.sim_step_sec += dt_sim / len(idx)
                trajs[i].record_step(steps[i])
                trajs[i].append_turn(self._turn(turn, observations[i], resp, steps[i]))
                observations[i] = steps[i].observation
                live[i] = not steps[i].done
        t = time.monotonic()
        verdicts = await worker.verify_batch()
        dt_verify = time.monotonic() - t
        for traj, verdict in zip(trajs, verdicts, strict=False):
            traj.finish()
            tm = traj.timing
            tm.queue_sec = start - queued_at
            tm.reset_sec = reset / len(reqs)
            tm.verify_sec = dt_verify / len(reqs)
            tm.boot_sec = worker.boot_sec / len(reqs) if fresh else 0.0
            tm.total_sec = time.monotonic() - start + tm.boot_sec
            traj.native_scores = getattr(verdict, "native_scores", {})
            traj.episode_reward, traj.success, traj.reward_breakdown = (
                verdict.reward,
                verdict.success,
                verdict.breakdown,
            )
        return trajs

    # ------------------------------------------------------------------ streaming

    async def _stream_all(
        self, requests: Iterable[RolloutRequest]
    ) -> AsyncIterator[RolloutTrajectory]:
        """Every trajectory (stale ones flagged, not dropped) in completion order."""
        await self.start()
        now = time.monotonic()
        todo: deque[tuple[RolloutRequest, float]] = deque(
            (r, now)
            for r in execution_order(requests, self.worlds, duration_hint=self.duration_hint)
        )
        total = len(todo)
        done: asyncio.Queue[RolloutTrajectory] = asyncio.Queue()

        def siblings(first: RolloutRequest, room: int, *, take=True) -> list[RolloutRequest]:
            """Up to `room` more queued requests a vectorized worker of `first` can host."""
            key = task_key(first.task_dir)
            picked = [
                item
                for item in todo
                if task_key(item[0].task_dir) == key
                and item[0].physical_options == first.physical_options
            ][:room]
            if take:
                for item in picked:
                    todo.remove(item)
            return [r for r, _ in picked]

        async def lane() -> None:
            while todo:
                first, queued_at = todo.popleft()
                started = time.monotonic()
                batch = [RolloutTrajectory(request=first)]
                self._in_episode += 1
                slot: WorkerSlot | None = None
                broken = False
                try:

                    def vector_request(width, first=first):
                        more = siblings(first, width - 1, take=False)
                        return dataclasses.replace(
                            first, reset_seeds=(first.seed, *(r.seed for r in more))
                        )

                    slot = await self.worlds.acquire(first, vector_request=vector_request)
                    fresh = (
                        self.worlds.pool_for(first.task_dir).cold
                        if isinstance(self.worlds, MultiTaskWorldPool)
                        else self.worlds.cold
                    )
                    # Lane capacity is known only after a lazy worker's hello.
                    target = min(total, self.worlds.size * len(slot.siblings))
                    while len(lanes) < target:
                        extra = asyncio.create_task(lane(), name=f"chamber-lane-{len(lanes)}")
                        lanes.append(extra)
                        live.add(extra)
                    batched = is_batched(slot.worker)
                    if batched:
                        more = siblings(first, slot.worker.capabilities.num_envs - 1)
                        batch.extend(RolloutTrajectory(request=r) for r in more)
                        self._in_episode += len(more)
                    for traj in batch:
                        traj.worker_id = slot.worker.worker_id
                        traj.worker_reused = slot.episodes > 0
                    if batched:
                        for traj in await self._batched_episodes(slot, batch, queued_at, fresh):
                            done.put_nowait(traj)
                    else:
                        done.put_nowait(await self._episode(slot, batch[0], queued_at, fresh))
                    slot.consecutive_call_errors = 0
                except Exception as exc:  # noqa: BLE001 - surface as failed trajectories
                    broken = breaks_world(exc)
                    if not broken and slot is not None and isinstance(exc, WorkerCallError):
                        slot.consecutive_call_errors += 1
                        if slot.consecutive_call_errors >= self.max_consecutive_call_errors:
                            broken = True
                    # Discard partial training tokens, retaining identity and confirmed progress.
                    kind = getattr(exc, "error_kind", None)
                    if kind is None and isinstance(exc, TimeoutError | OSError):
                        kind = "infra_error"
                    per_env = getattr(exc, "applied_steps_by_env", None) or []
                    for index, traj in enumerate(batch):
                        partial = per_env[index] if index < len(per_env) else 0
                        if len(batch) == 1:
                            partial = getattr(exc, "applied_steps", 0)
                        done.put_nowait(
                            RolloutTrajectory(
                                request=traj.request,
                                reset_info=traj.reset_info,
                                timing=RolloutTiming(total_sec=time.monotonic() - started),
                                error_kind=kind,
                                error_type=getattr(exc, "remote_type", None) or type(exc).__name__,
                                truncated=True,
                                end_reason="env_unstable" if kind == "env_unstable" else "error",
                                applied_steps=traj.applied_steps + partial,
                                sim_steps=traj.sim_steps + partial,
                                error=f"{type(exc).__name__}: {exc}",
                            )
                        )
                except BaseException as exc:
                    # Cancelled mid-episode: the world's state (and pipe) is unknown.
                    broken = True
                    if isinstance(exc, asyncio.CancelledError) and self.on_episode is not None:
                        # The consumer is shutting down and may never drain the queue.
                        for traj in batch:
                            traj.error = f"{type(exc).__name__}: {exc}"
                            traj.error_type = type(exc).__name__
                            traj.error_kind = "infra_error"
                            traj.timing.total_sec = time.monotonic() - started
                            self.on_episode(traj)
                    raise
                finally:
                    self._in_episode -= len(batch)
                    if slot is not None:
                        await self.worlds.release(slot, broken=broken)

        lanes = [
            asyncio.create_task(lane(), name=f"chamber-lane-{i}")
            for i in range(min(self.worlds.size, max(total, 1)))
        ]
        live = set(lanes)
        finished = False
        try:
            for _ in range(total):
                traj = await _next(done, live)
                self._settle(traj)
                if self.on_episode is not None:
                    self.on_episode(traj)
                yield traj
            finished = True
        finally:
            # Normal end: let lanes finish releasing (tearing down) their worlds. Early
            # exit (consumer broke off, error): cancel what is still running.
            if not finished:
                for task in lanes:
                    task.cancel()
            await asyncio.gather(*lanes, return_exceptions=True)

    async def stream(self, requests: Iterable[RolloutRequest]) -> AsyncIterator[RolloutTrajectory]:
        """Yield trajectories in completion order; one lane per pooled world.

        With `max_staleness` (and `drop_stale`), too-stale trajectories are not yielded."""
        async for traj in self._stream_all(requests):
            if not (traj.stale and self.drop_stale):
                yield traj

    async def run(self, requests: Iterable[RolloutRequest]) -> list[RolloutTrajectory]:
        """All (kept) trajectories, in request order."""
        reqs = list(requests)
        index = {r.session_id: i for i, r in enumerate(reqs)}
        out: list[RolloutTrajectory | None] = [None] * len(reqs)
        async for traj in self.stream(reqs):
            out[index[traj.request.session_id]] = traj
        return [t for t in out if t is not None]

    async def stream_groups(
        self,
        groups: Iterable[GrpoGroupRequest],
        *,
        include: Callable[[RolloutRequest], bool] | None = None,
    ) -> AsyncIterator[list[RolloutTrajectory]]:
        """Yield each GRPO group as soon as all of its siblings have finished.

        Dropped (stale) siblings still complete their group but are left out of it; a
        group whose every sibling was dropped is not yielded."""
        requests = {
            g.group_id: [r for r in g.expand() if include is None or include(r)] for g in groups
        }
        acc: dict[str, list[RolloutTrajectory]] = {gid: [] for gid in requests}
        async for traj in self._stream_all(r for group in requests.values() for r in group):
            gid = traj.request.group_id or ""
            acc[gid].append(traj)
            if len(acc[gid]) == len(requests[gid]):
                kept = [t for t in acc.pop(gid) if not (t.stale and self.drop_stale)]
                if kept:
                    yield sorted(kept, key=lambda t: t.request.metadata.get("group_index", 0))

    def summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "topology": self.topology,
            "worlds": self.worlds.summary(),
            "batcher": self.batcher.stats.to_dict(),
            "policy_version_id": self.policy_version_id,
            "staleness": {"max_staleness": self.max_staleness, **self.staleness.to_dict()},
        }


__all__ = [
    "AsyncRolloutPool",
    "BatcherStats",
    "breaks_world",
    "MicroBatcher",
    "RolloutBenchmarkStats",
    "StalenessStats",
    "sticky_batches",
]
