"""Group overlapping scalar episodes on a lockstep worker without speculative ticks."""

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, replace

from chamber.rollout.prefetch import PreparedWorker
from chamber.rollout.protocol import RolloutRequest, WorldWorker, check_batch_verdicts
from chamber.rollout.worker_group import CheckoutResult, WorkerSlot


class CoalescingBatchCoordinator:
    """One cohort per checkout. None permanently retires a lane for this reset.

    Admit siblings during the reset window, then wait for every active policy at
    each tick. Verification waits until all policies finish, so verify_batch never
    freezes a sibling still waiting for its policy.
    """

    def __init__(self, worker, coalesce_window_ms=3.0, *, slot: WorkerSlot | None = None):
        self.slot = slot
        self.users = 0
        self.worker = worker
        self.width = worker.capabilities.num_envs
        self.window = coalesce_window_ms / 1000
        self.count = 0
        self.sealed = False
        self.failure = None
        self.pending = {}
        self.active = set()
        self.timer = None
        self.task = None

    def checkout(self):
        if self.sealed or self.count >= self.width:
            raise RuntimeError("cohort is full")
        lane = _Lane(self, self.count)
        self.active.add(self.count)
        self.count += 1
        if self.count == self.width:
            self._seal()
        return lane

    def _seal(self):
        self.sealed = True
        if self.timer:
            self.timer.cancel()
        self._schedule()

    def abort(self, exc):
        self.failure = exc
        self.sealed = True
        if self.timer:
            self.timer.cancel()
        for _, f in self.pending.values():
            if not f.done():
                f.set_exception(exc)
        self.pending.clear()

    async def call(self, i, value):
        if self.failure:
            raise self.failure
        if i not in self.active or i in self.pending:
            raise RuntimeError("invalid lane request")
        future = asyncio.get_running_loop().create_future()
        self.pending[i] = (value, future)
        if not self.sealed and self.timer is None:
            self.timer = asyncio.get_running_loop().call_later(self.window, self._seal)
        self._schedule()
        try:
            return await future
        except asyncio.CancelledError:
            self.abort(RuntimeError("lane cancelled"))
            raise

    def _schedule(self):
        if self.sealed and self.active and self.active <= self.pending.keys() and not self.failure:
            self.task = asyncio.create_task(self._flush())

    async def _flush(self):
        try:
            values = {i: v for i, (v, _) in self.pending.items()}
            if all(v is None for v in values.values()):
                results = await self.worker.verify_batch()
                check_batch_verdicts(results, self.count)
                ready = list(values)
                self.active.clear()
            elif all(isinstance(v, tuple) for v in values.values()):
                seeds, options = zip(*(values[i] for i in range(self.count)), strict=True)
                if any(o != options[0] for o in options):
                    raise ValueError("lockstep reset options differ")
                results = await self.worker.reset_batch(list(seeds), options[0])
                ready = list(values)
            else:
                self.active = {i for i, v in values.items() if v is not None}
                length = min(len(values[i]) for i in self.active)
                actions = [
                    values[i][:length] if i in self.active else None for i in range(self.width)
                ]
                results = await self.worker.step_batch(actions)
                ready = list(self.active)
            for i in ready:
                result = results[i]
                _, future = self.pending.pop(i)
                future.set_result(result)
        except BaseException as exc:
            self.abort(exc)


class _Lane:
    def __init__(self, group, index):
        self.group = group
        self.index = index
        self.worker_id = f"{group.worker.worker_id}/{index}"
        self.capabilities = replace(group.worker.capabilities, num_envs=1, vectorized=False)
        self.verified = False
        self.started = False

    @property
    def reset_wait_ms(self):
        worker = self.group.worker
        return worker.reset_wait_ms if isinstance(worker, PreparedWorker) else 0.0

    async def reset(self, seed, options=None):
        if self.started:
            raise RuntimeError("lockstep episodes cannot independently reset")
        self.started = True
        return await self.group.call(self.index, (seed, options or {}))

    async def step(self, action):
        return await self.step_chunk([action])

    async def step_chunk(self, actions):
        remaining = list(actions)
        if not remaining:
            raise ValueError("empty chunk")
        reward = steps = 0
        while remaining:
            result = await self.group.call(self.index, remaining)
            steps += result.applied_steps
            reward += result.reward
            if result.done or not result.applied_steps:
                break
            remaining = remaining[result.applied_steps :]
        return replace(result, reward=reward, applied_steps=steps, steps=steps)

    async def verify(self):
        result = await self.group.call(self.index, None)
        self.verified = True
        return result


@dataclass
class Checkout:
    worker: WorldWorker
    broken: bool = False

    def failed(self, exc: BaseException) -> None:
        from chamber.rollout.episode import world_broken

        self.broken |= world_broken(exc)


class EpisodePool:
    """Expose a pool's vector slots as scalar episode callbacks."""

    def __init__(self, pool, coalesce_window_ms=3.0):
        self.pool = pool
        self.groups = {}
        self.locks = {}
        self.window = coalesce_window_ms

    async def run(self, request, episode, *, trace=None):
        async with self.checkout(request, trace=trace) as checkout:
            return await episode(checkout.worker)

    @asynccontextmanager
    async def checkout(
        self, request: RolloutRequest, *, trace=None, scalar_only: bool = False
    ) -> AsyncIterator[Checkout]:
        key = str(request.task_dir)
        scalar = self.pool.scalar_hint(request.task_dir) is True
        if scalar_only and (not scalar or request.reset_seeds is not None):
            raise ValueError("interactive sessions require a scalar worker and a single seed")
        lock = nullcontext() if scalar else self.locks.setdefault(key, asyncio.Lock())
        started = time.monotonic()
        async with lock:
            acquired = time.monotonic()
            if trace:
                trace.lock_wait_ms = 0.0 if scalar else (acquired - started) * 1000
                trace.stage = "slot"
            group = self.groups.get(key)
            joined = group is not None and not group.sealed
            if group is None or group.sealed:
                slot = await self.pool.acquire(request)
                worker = slot.worker
                if (
                    not scalar_only
                    and worker.capabilities.vectorized
                    and worker.capabilities.num_envs > 1
                ):
                    group = CoalescingBatchCoordinator(worker, self.window, slot=slot)
                    self.groups[key] = group
                else:
                    group = None
            if group:
                slot = group.slot
                worker = group.checkout()
                group.users += 1
        if trace:
            checkout: CheckoutResult = slot.checkout_result(worker, joined=joined)
            trace.slot_wait_ms = (time.monotonic() - acquired) * 1000
            trace.boot_ms = checkout.boot_ms
            trace.worker_id = checkout.worker_id
            trace.stage = "episode"
        state = Checkout(worker)
        try:
            if scalar_only and (
                worker.capabilities.vectorized or worker.capabilities.num_envs != 1
            ):
                raise ValueError("interactive sessions require a scalar worker")
            yield state
            slot.consecutive_call_errors = 0
        except BaseException as exc:
            state.failed(exc)
            raise
        finally:
            if trace:
                trace.cleanup_started = time.monotonic()
            if group:
                if not worker.verified:
                    group.abort(RuntimeError("episode left before verification"))
                group.users -= 1
                if not group.users:
                    if self.groups.get(key) is group:
                        del self.groups[key]
                    try:
                        if group.task:
                            if group.failure:
                                # No remaining lane can consume a wedged batch reply.
                                group.task.cancel()
                            await asyncio.gather(group.task, return_exceptions=True)
                    finally:
                        await self.pool.release(slot, broken=bool(group.failure) or state.broken)
            else:
                await self.pool.release(slot, broken=state.broken)
