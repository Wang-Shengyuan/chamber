"""Replica-preserving intent queue and single-slot speculative resets."""

from __future__ import annotations

import asyncio
import copy
import math
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from chamber.rollout.protocol import RolloutRequest, WorldWorker, physical_options

if TYPE_CHECKING:
    from chamber.rollout.single_pool import WarmWorldPool
    from chamber.rollout.worker_group import PoolCounters, WorkerSlot


@dataclass(frozen=True)
class ResetKey:
    seeds: tuple[int, ...]
    options: Mapping[str, Any]

    @classmethod
    def of(cls, seed: int | Sequence[int], options: Mapping[str, Any] | None):
        seeds = (
            tuple(seed)
            if isinstance(seed, Sequence) and not isinstance(seed, (str, bytes, bytearray))
            else (seed,)
        )
        if not seeds or any(type(s) is not int for s in seeds):
            raise ValueError("expected an integer seed or nonempty sequence of integer seeds")
        return cls(seeds, copy.deepcopy(physical_options(options)))

    @classmethod
    def request(cls, request, options=None):
        if isinstance(request, RolloutRequest):
            seeds = request.seed if request.reset_seeds is None else request.reset_seeds
            opts = request.physical_options
            if request.reset_options is None and not opts:
                opts = options
            return cls.of(seeds, opts)
        return None

    @classmethod
    def target(cls, target, options):
        if isinstance(target, RolloutRequest):
            return target.task_dir, cls.request(target, options)
        if not isinstance(target, (tuple, list)) or len(target) not in (2, 3):
            raise ValueError("expected a request or (task, seed[, reset_options])")
        task, seed = target[:2]
        if len(target) == 3 and target[2] is not None:
            options = target[2]
        return task, cls.of(seed, options)


@dataclass(eq=False)
class Intent:
    pool: WarmWorldPool
    key: ResetKey
    expires: float
    batch_id: str | None = None
    state: Literal["queued", "running", "ready"] = "queued"
    owner: PreparedWorker | None = None
    claimed: bool = False
    revoked: bool = False


@dataclass
class Foreground:
    admitted: int = 0
    active: int = 0

    @property
    def queued(self) -> int:
        return self.admitted - self.active


class PrefetchQueue:
    """All transitions run synchronously on the pool loop. One intent per replica."""

    def __init__(self, wake: Callable[[], None] = lambda: None):
        self.wake = wake
        self.items: list[Intent] = []
        self.counts: Counter[str] = Counter()
        self.batch_id: str | None = None
        self.retired: deque[str] = deque(maxlen=1024)

    def finish(self, item: Intent, reason: str):
        if item.claimed or item.revoked:
            return
        self.items.remove(item)
        self.counts[reason] += 1
        if reason == "consumed":
            item.claimed = True
        else:
            item.revoked = True
            if item.owner:
                item.owner.revoke(item)

    def expire(self):
        now = time.monotonic()
        for item in list(self.items):
            if item.expires <= now:
                self.finish(item, "expired")

    def clear(self):
        for item in list(self.items):
            self.finish(item, "superseded")

    def checkout(self, pool: WarmWorldPool, slot: WorkerSlot | None, key: ResetKey | None):
        self.expire()
        if key is None:
            return
        attached = slot.worker.intent if slot and isinstance(slot.worker, PreparedWorker) else None
        if attached and not attached.revoked:
            if attached.key == key:
                self.finish(attached, "consumed")
                return
            self.finish(attached, "displaced")
        for item in self.items:
            if item.pool is pool and item.owner is None and item.key == key:
                self.finish(item, "consumed")
                return

    def drain(self, slots: Callable[[WarmWorldPool], Iterable[WorkerSlot]]):
        self.expire()
        for item in list(self.items):
            if item.owner is None and item.pool.prepare(slots(item.pool), item):
                self.counts["scheduled"] += 1

    def submit(
        self,
        targets: Sequence[tuple[WarmWorldPool, ResetKey]],
        slots,
        *,
        capacity: int,
        queue=False,
        ttl_s=300,
        replace=False,
        batch_id=None,
    ):
        if not isinstance(ttl_s, (int, float)) or not math.isfinite(ttl_s) or ttl_s <= 0:
            raise ValueError("ttl_s must be finite and positive")
        self.expire()
        pools = {p for p, _ in targets}
        if batch_id is not None and batch_id != self.batch_id:
            if batch_id in self.retired:
                return dict(
                    scheduled=0, queued=0, skipped=len(targets), expired=self.counts["expired"]
                )
            if self.batch_id:
                self.retired.append(self.batch_id)
            self.clear()
            self.batch_id = batch_id
        elif replace:
            for item in list(self.items):
                if item.pool in pools:
                    self.finish(item, "superseded")
        scheduled = queued = 0
        expires = time.monotonic() + ttl_s
        waiting = sum(i.owner is None for i in self.items)
        for pool, key in targets:
            if not pool.can_prefetch(key):
                continue
            item = Intent(pool, key, expires, batch_id)
            if slots and pool.prepare(slots(pool), item):
                scheduled += 1
            elif queue and waiting + queued < capacity:
                queued += 1
            else:
                continue
            self.items.append(item)
        self.counts["scheduled"] += scheduled
        return dict(
            scheduled=scheduled,
            queued=queued,
            skipped=len(targets) - queued - scheduled,
            expired=self.counts["expired"],
        )

    def summary(self):
        self.expire()
        totals = self.counts + Counter(item.state for item in self.items)
        return {
            "prefetch_" + k: totals[k]
            for k in (
                "queued",
                "running",
                "ready",
                "scheduled",
                "consumed",
                "superseded",
                "expired",
                "displaced",
            )
        }


class ResetLimiter:
    """One budget per host pool, shared by all tasks and speculative resets."""

    def __init__(self, limit: int | None):
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("max_parallel_resets must be a positive integer")
        self.limit = limit
        self.semaphore = asyncio.Semaphore(limit) if limit is not None else None


class PreparedWorker:
    """One speculative reset, owned by the slot until consumed or drained."""

    def __init__(self, worker: WorldWorker, counters: PoolCounters, limiter: ResetLimiter):
        self.intent: Intent | None = None
        self.worker = worker
        self.limiter = limiter
        self.reset_wait_ms = 0.0
        # Runtime-checkable protocols inspect attributes statically on Python 3.12.
        self.worker_id = worker.worker_id
        self.boot_sec = worker.boot_sec
        self.counters = counters
        if worker.capabilities.vectorized:
            self.step_batch = worker.step_batch
            self.verify_batch = worker.verify_batch
        self.pending = None

    @property
    def capabilities(self):
        return self.worker.capabilities

    async def start(self):
        await self.worker.start()

    async def step(self, action):
        return await self.worker.step(action)

    async def step_chunk(self, actions):
        return await self.worker.step_chunk(actions)

    async def verify(self):
        return await self.worker.verify()

    async def close(self):
        await self.drain()
        await self.worker.close()

    def __getattr__(self, name):
        return getattr(self.worker, name)

    async def _reset(self, reset, seed, options, item=None):
        self.reset_wait_ms = 0.0
        start = time.monotonic()
        async with self.limiter.semaphore or nullcontext():
            self.reset_started = time.monotonic()
            if item is not None:
                if not item.claimed and self.reset_started >= item.expires:
                    item.pool.prefetch_queue.finish(item, "expired")
                    return
                item.state = "running"
            self.reset_wait_ms = (
                (self.reset_started - start) * 1000 if self.limiter.semaphore else 0
            )
            self.counters.reset_wait_ms += self.reset_wait_ms
            return await reset(seed, options)

    def prepare(self, item: Intent):
        if self.pending is not None:
            return False
        self.intent = item
        item.owner = self
        self.counters.prefetch_pending += 1

        async def run():
            try:
                opts = copy.deepcopy(item.key.options)
                if self.capabilities.vectorized:
                    obs = await self._reset(
                        self.worker.reset_batch, list(item.key.seeds), opts, item
                    )
                else:
                    obs = await self._reset(self.worker.reset, item.key.seeds[0], opts, item)
                item.state = "ready"
                return obs
            except Exception:
                self.counters.prefetch_failures += 1
                item.pool.prefetch_queue.finish(item, "failed")
                raise
            finally:
                self.finished = time.monotonic()

        def completed(task):
            self.counters.prefetch_pending -= 1
            if not task.cancelled():
                task.exception()
            if item.revoked and self.pending is task:
                self.intent = self.pending = None
                item.pool.prefetch_queue.wake()

        self.pending = asyncio.create_task(run())
        self.pending.add_done_callback(completed)
        return True

    def revoke(self, item: Intent):
        # Never interrupt the wire after a reset frame has been sent.
        if item.state == "queued" or self.pending.done():
            if self.pending is not asyncio.current_task():
                self.pending.cancel()
            self.intent = self.pending = None

    async def drain(self):
        if self.intent:
            self.intent.pool.prefetch_queue.finish(self.intent, "displaced")
        if self.pending is not None:
            await asyncio.shield(asyncio.gather(self.pending, return_exceptions=True))
            self.intent = self.pending = None

    async def _consume(self, key, reset, seed):
        item = self.intent
        if item and not item.revoked and key == item.key:
            item.pool.prefetch_queue.finish(item, "consumed")
            checkout = time.monotonic()
            pending = self.pending
            try:
                obs = await asyncio.shield(pending)
            finally:
                if pending.done():
                    self.intent = self.pending = None
            self.counters.prefetched_resets += 1
            saved = min(self.finished, checkout) - self.reset_started
            self.counters.reset_saved_sec += max(0, saved)
            self.reset_wait_ms = min(self.reset_wait_ms, max(0, -saved) * 1000)
            return obs
        await self.drain()
        return await self._reset(reset, seed, key.options)

    async def reset(self, seed, options=None):
        return await self._consume(ResetKey.of(seed, options), self.worker.reset, seed)

    async def reset_batch(self, seeds, options=None):
        return await self._consume(ResetKey.of(seeds, options), self.worker.reset_batch, seeds)
