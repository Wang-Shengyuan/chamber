"""Shared admission, placement and LRU for multiple tasks. Public pool API."""

import asyncio
import contextlib
import time
from collections import Counter, OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

from chamber.gpu.pool import GpuAdmissionTimeout, GpuLease, GpuPool, GpuRequest
from chamber.rollout.admission import AdmissionOutcome, CapacityError, LiveAdmission
from chamber.rollout.lease import WorldSession, lease_session
from chamber.rollout.packing import (
    PackingDecision,
    auto_pack_plan,
    default_cpu_workers,
    sub_pool,
)
from chamber.rollout.prefetch import Foreground, PrefetchQueue, ResetKey, ResetLimiter
from chamber.rollout.protocol import (
    RolloutError,
    RolloutMode,
    RolloutRequest,
    TopologyMode,
)
from chamber.rollout.single_pool import (
    MIN_PROBE_VRAM_GB,
    BootCircuit,
    BootGate,
    Lifecycle,
    VramCalibration,
    VramReader,
    WarmWorldPool,
    default_vram_reader,
    packing_plan,
    reserve_policy,
)
from chamber.rollout.worker_group import (
    PoolCounters,
    WorkerSlot,
    wait_cleanup,
)
from chamber.rollout.worker_spec import (
    WorkerFactory,
    WorkerSpec,
    subprocess_worker_factory,
    task_key,
)


class MultiTaskWorldPool:
    """One age-aware admission queue and one idle LRU across all task recipes.

    Per-task sizes are replica ceilings, not reservations. Only admission is serialized:
    slow worker starts run concurrently and releases never wait behind an acquire.
    """

    def __init__(
        self,
        specs: Sequence[WorkerSpec],
        factory: "WorkerFactory",
        gpu_pool: GpuPool,
        *,
        mode: RolloutMode = "rl",
        sizes: Mapping[str, int] | int | None = None,
        per_worker_headroom_gb: float = 0.0,
        lease_timeout_s: float | None = None,
        lifecycle: "Lifecycle | None" = None,
        eager: bool = False,
        max_resident_workers: int | None = None,
        reserve_policy_gb: float = 0.0,
        decisions: Mapping[str, PackingDecision] | None = None,
        max_parallel_boots: int = 4,
        max_parallel_boots_per_gpu: int | None = None,
        max_parallel_resets: int | None = None,
        live: LiveAdmission | None = None,
    ) -> None:
        if not specs:
            raise ValueError("MultiTaskWorldPool needs at least one WorkerSpec")
        self.gpu_pool = gpu_pool
        self.mode: RolloutMode = mode
        self.eager = eager
        self.reserve_policy_gb = reserve_policy_gb
        self.live = live
        self.decisions = {task_key(k): d for k, d in (decisions or {}).items()}
        wanted = {task_key(k): v for k, v in sizes.items()} if isinstance(sizes, Mapping) else {}
        free = [gpu_pool.free_gb(i) - reserve_policy_gb for i in gpu_pool.devices]
        gpu_slots = cpu_slots = 0
        self.pools: dict[str, WarmWorldPool] = {}
        self.reset_limiter = ResetLimiter(max_parallel_resets)
        boot_gate = BootGate(max_parallel_boots_per_gpu)
        boot_circuits = {}
        self.prefetch_queue = PrefetchQueue(self.drain_intents)
        for spec in specs:
            key = task_key(spec.task_dir or spec.name)
            if key in self.pools:
                raise ValueError(f"duplicate task {key}")
            decision = self.decisions.get(key)
            headroom = decision.per_worker_headroom_gb if decision else per_worker_headroom_gb
            spec = spec.for_pool(gpu_pool)
            if spec.vram_gb > 0:
                if not decision and max(free) < spec.vram_gb + headroom:
                    headroom = 0.0
                need = spec.vram_gb + headroom
                if not live and sum(f >= need for f in free) < max(1, spec.gpus):
                    raise RolloutError(f"{spec.name}: needs {need:g} GB per GPU, free GB: {free}")
                slots = (
                    decision.total_workers
                    if decision
                    else sum(int(max(0, f) // need) for f in free)
                )
                gpu_slots = max(gpu_slots, slots)
            else:
                slots = decision.total_workers if decision else 1
            size = slots
            if isinstance(sizes, int):
                size = sizes
            elif sizes is not None:
                size = wanted.get(key, sizes.get(spec.name, 1))
            if not spec.vram_gb:
                cpu_slots += max(1, int(size))
            if live and max_resident_workers and spec.vram_gb and sizes is None and live.calibrate:
                size = max_resident_workers
            self.pools[key] = WarmWorldPool(
                spec,
                factory,
                gpu_pool,
                mode=mode,
                size=max(1, int(size)),
                per_worker_headroom_gb=headroom,
                lease_timeout_s=lease_timeout_s,
                lifecycle=lifecycle,
                decision=decision,
                limiter=self.reset_limiter,
                boot_gate=boot_gate,
                live=live,
                prefetch_queue=self.prefetch_queue,
            )
            if spec.boot_group:
                # Share evidence only across the same dataset and runtime. A single
                # broken task must not prevent a sibling's first launch.
                launch = (
                    spec.boot_group,
                    spec.engine,
                    spec.sandbox,
                    spec.world_python,
                    spec.command[:1],
                    tuple(sorted(spec.env.items())),
                )
                circuit = boot_circuits.setdefault(launch, BootCircuit(min_tasks=2))
                self.pools[key].boot_circuits.append(circuit)
        lifecycles = {pool.lifecycle for pool in self.pools.values()}
        self.lifecycle = lifecycles.pop() if len(lifecycles) == 1 else "mixed"
        if max_resident_workers is not None and max_resident_workers < 1:
            raise ValueError("max_resident_workers must be positive")
        if self.decisions:
            cpu_slots = min(cpu_slots, default_cpu_workers())
        self.max_resident_workers = min(
            sum(p.size for p in self.pools.values()),
            cpu_slots + gpu_slots,
            max_resident_workers or (cpu_slots + gpu_slots),
        )
        if live and max_resident_workers and (live.calibrate or not self.decisions):
            self.max_resident_workers = min(
                max_resident_workers, sum(p.size for p in self.pools.values())
            )
        if type(max_parallel_boots) is not int or max_parallel_boots < 1:
            raise ValueError("max_parallel_boots must be positive")
        self.max_parallel_boots = max_parallel_boots
        self._booting = 0
        self._warming = set()
        self._boots_done = asyncio.Event()
        self._boots_done.set()
        self.foreground = Foreground()
        self._owner: dict[int, WarmWorldPool] = {}
        self._idle: OrderedDict[int, tuple[WarmWorldPool, WorkerSlot]] = OrderedDict()
        self._resident: Counter[WarmWorldPool] = Counter()
        self._restart_due: Counter[WarmWorldPool] = Counter()
        self._admission = asyncio.Lock()
        self._waiters: dict[int, WarmWorldPool] = {}
        self._probing: set[int] = set()
        self._bypasses: Counter[int] = Counter()
        self._evicting = False
        self._start_lock = asyncio.Lock()
        self._changed = asyncio.Event()
        self._closed = False
        self._seq = 0
        self._policy_lease: GpuLease | None = None
        self._started = False

    @classmethod
    def auto_size(
        cls,
        specs: Sequence[WorkerSpec],
        factory: "WorkerFactory",
        gpu_pool: GpuPool,
        *,
        mode: RolloutMode = "rl",
        topology: TopologyMode = "collocated",
        target_vram_utilization: float = 0.85,
        policy_reserved_gb: float = 0.0,
        per_worker_headroom_gb: float = 0.5,
        sim_gpus: Sequence[int] | None = None,
        policy_gpus: Sequence[int] | None = None,
        max_workers_per_task: int | None = None,
        max_resident_workers: int | None = None,
        **kwargs: Any,
    ) -> "MultiTaskWorldPool":
        """Plan each recipe against the whole device budget; leases arbitrate the mix."""
        if not specs:
            raise ValueError("MultiTaskWorldPool needs at least one WorkerSpec")
        if max_resident_workers is not None and max_resident_workers < 1:
            raise ValueError("max_resident_workers must be positive")
        if max_workers_per_task is not None and max_workers_per_task < 1:
            raise ValueError("max_workers_per_task must be positive")
        specs = [spec.for_pool(gpu_pool) for spec in specs]
        n_cpu = sum(1 for spec in specs if spec.vram_gb <= 0)
        cpu_share = max(1, default_cpu_workers() // max(1, n_cpu))
        decisions: dict[str, PackingDecision] = {}
        sized: list[WorkerSpec] = []
        for spec in specs:
            cpu = spec.vram_gb <= 0
            decision = auto_pack_plan(
                gpu_pool,
                spec,
                topology=topology,
                target_vram_utilization=target_vram_utilization,
                policy_reserved_gb=policy_reserved_gb,
                per_worker_headroom_gb=0.0 if cpu else per_worker_headroom_gb,
                sim_gpus=sim_gpus,
                policy_gpus=policy_gpus,
                max_workers=max_resident_workers,
                cpu_workers=cpu_share,
            )
            if not decision.total_workers:
                # Utilization and headroom are soft targets for a single large world.
                decision = auto_pack_plan(
                    gpu_pool,
                    spec,
                    topology=topology,
                    target_vram_utilization=1.0,
                    policy_reserved_gb=policy_reserved_gb,
                    per_worker_headroom_gb=0.0,
                    sim_gpus=sim_gpus,
                    policy_gpus=policy_gpus,
                    max_workers=max_resident_workers,
                )
                if not decision.total_workers:
                    raise RolloutError(f"{spec.name}: " + "; ".join(decision.notes))
            decisions[task_key(spec.task_dir or spec.name)] = decision
            sized.append(spec.with_num_envs(decision.num_envs))
        first = next(iter(decisions.values()))
        return cls(
            sized,
            factory,
            sub_pool(gpu_pool, first.sim_gpus),
            mode=mode,
            sizes=max_workers_per_task,
            per_worker_headroom_gb=per_worker_headroom_gb,
            reserve_policy_gb=first.policy_reserved_gb,
            max_resident_workers=max_resident_workers,
            decisions=decisions,
            **kwargs,
        )

    @property
    def size(self) -> int:
        return self.max_resident_workers

    @property
    def cold(self) -> bool:
        return self.lifecycle == "cold_sandbox"

    @property
    def live_workers(self) -> int:
        return sum(p.live_workers for p in self.pools.values())

    def lease_session(
        self, request: RolloutRequest
    ) -> contextlib.AbstractAsyncContextManager[WorldSession]:
        """Lease a reset scalar world until the context exits."""
        return lease_session(self, request)

    def scalar_hint(self, task_dir):
        return self.pool_for(task_dir).spec.num_envs == 1

    def pool_for(self, task_dir: Any) -> WarmWorldPool:
        try:
            return self.pools[task_key(task_dir)]
        except KeyError:
            raise RolloutError(
                f"no warm pool serves task {task_dir!r}; tasks: {sorted(self.pools)}"
            ) from None

    def capacity_plan(self) -> dict[str, Any]:
        count = len(self.pools)
        swap = count > self.size
        plan = {"total_tasks": count, "max_resident_workers": self.size, "will_evict": swap}
        if swap:
            plan["warning"] = (
                f"{count} tasks share {self.size} resident slots. Idle workers will be "
                "evicted and reloaded on demand. Use --shard to reduce swaps."
            )
        return plan

    def ready_for(self, request: Any) -> bool:
        pool = self.pool_for(request.task_dir)
        return any(p is pool for p, _ in self._idle.values())

    async def start(self) -> "MultiTaskWorldPool":
        async with self._start_lock:
            if self._closed:
                raise RolloutError("pool is closed")
            if self._started:
                return self
            self._policy_lease = await reserve_policy(
                self.gpu_pool, self.reserve_policy_gb, "multitask-policy"
            )
            self._started = True
            if self.eager:
                try:
                    for pool in self.pools.values():
                        if self.live_workers >= self.size:
                            break
                        if not pool.cold:
                            slot = await self._checkout(pool)
                            self._idle[id(slot)] = (pool, slot)
                except BaseException:
                    await self.close()
                    raise
        return self

    async def close(self) -> None:
        self._closed = True
        await wait_cleanup(asyncio.create_task(self._shutdown()))

    async def _shutdown(self) -> None:
        self._changed.set()
        async with self._admission:
            self._idle.clear()
            self.prefetch_queue.clear()
            lease, self._policy_lease = self._policy_lease, None
        await self._boots_done.wait()
        await asyncio.gather(*(p.close() for p in self.pools.values()))
        if self.live:
            await self.live.close()
        await self.gpu_pool.release_job_lease(lease)

    async def __aenter__(self) -> "MultiTaskWorldPool":
        return await self.start()

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    async def prefetch(self, task_id, seed, options=None, *, queue: bool = False) -> bool:
        """True if scheduled or accepted into the bounded queue, False if dropped."""
        counts = await self.prefetch_batch([(task_id, seed)], options, queue=queue)
        return not counts["skipped"]

    def abort_all(self) -> int:
        return sum(pool.abort_all() for pool in self.pools.values())

    def _slots(self, pool):
        return (s for owner, s in self._idle.values() if owner is pool)

    def drain_intents(self):
        if not (self._closed or self._waiters or self.foreground.queued):
            self.prefetch_queue.drain(self._slots)

    async def prefetch_batch(
        self, targets, options=None, *, queue=False, ttl_s=300, replace=False, batch_id=None
    ):
        """Preserve replicas of requests or (task, seed[, reset_options]) targets.

        Each explicit options mapping replaces the shared default, including {}.
        Resolve and copy every target before replacing any pending work.
        """
        items = []
        for target in targets:
            task, key = ResetKey.target(target, options)
            items.append((self.pool_for(task), key))
        async with self._admission:
            if self._closed:
                raise RolloutError("pool is closed")
            slots = None if self._waiters or self.foreground.queued else self._slots
            counts = self.prefetch_queue.submit(
                items,
                slots,
                capacity=self.size,
                queue=queue,
                ttl_s=ttl_s,
                replace=replace,
                batch_id=batch_id,
            )
            return dict(
                **counts, hits=sum(p.counters.prefetched_resets for p in self.pools.values())
            )

    async def _discard(self, pool: WarmWorldPool, slot: WorkerSlot) -> None:
        if slot.retired:
            return
        for sibling in slot.siblings:
            self._idle.pop(id(sibling), None)
        try:
            await pool.teardown(slot)
        finally:
            if slot.group.closed:
                self._resident[pool] -= 1
            self._changed.set()

    def _next_waiter(self) -> int | None:
        """FIFO within each tier. Skip replica-capped tasks until a worker returns.

        After one pool's worth of overtakes, let the oldest eligible request
        drain capacity, even if smaller requests would still fit.
        """
        warm = {owner for owner, _ in self._idle.values()}
        # An aged ticket cannot use its priority while it is off-loop sampling.
        if self._probing:
            for ticket, pool in self._waiters.items():
                if pool in warm and ticket not in self._probing:
                    return ticket
        first = fit = None
        room = self._resident.total() < self.size
        for ticket, pool in self._waiters.items():
            if pool in warm:
                return ticket
            if self._resident[pool] >= pool.size:
                continue
            if first is None:
                first = ticket
                if self._bypasses[ticket] >= self.size:
                    return ticket
            if room and fit is None:
                need = pool.vram_per_worker_gb
                target = pool.decision.target_vram_utilization if pool.decision else 1.0
                if not need or sum(
                    self.gpu_pool.free_gb(i) - (1 - target) * d.total_vram_gb >= need - 1e-9
                    for i, d in self.gpu_pool.devices.items()
                ) >= max(1, pool.spec.gpus):
                    fit = ticket
        return fit or first

    def _reserve(self, pool, worker_id, probe: AdmissionOutcome) -> AdmissionOutcome:
        """Commit a fresh probe without suspending between capacity checks and reserve."""
        need = self.live.boot_vram(pool) if self.live else pool.vram_per_worker_gb
        count = max(1, pool.spec.gpus) if need else 0
        target = pool.decision.target_vram_utilization if pool.decision else 1.0
        devices = self.gpu_pool.devices
        if count > len(devices):
            return AdmissionOutcome(
                "impossible_request",
                dict(dimension="gpu_count", required=count, available=len(devices)),
            )
        available = {}
        possible = set()
        for i, d in devices.items():
            if (
                d.total_vram_gb * target - d.reserved_vram_gb - self.reserve_policy_gb
                >= need - 1e-9
            ):
                possible.add(i)
            free = self.gpu_pool.free_gb(i) - (1 - target) * d.total_vram_gb
            available[i] = min(probe.free[i], free) if probe.free is not None else free
        if len(possible) < count:
            return AdmissionOutcome(
                "impossible_request",
                dict(
                    dimension="vram",
                    required_gb=need,
                    available_gb=max(available.values(), default=0),
                ),
            )
        if probe.status != "admitted":
            if probe.status == "insufficient_capacity":
                return AdmissionOutcome(probe.status, probe.capacity, free=available)
            return probe
        if count:
            capacity = sorted(available.values(), reverse=True)[count - 1]
            if capacity + 1e-9 < need:
                return AdmissionOutcome(
                    "insufficient_capacity",
                    dict(dimension="vram", required_gb=need, available_gb=capacity),
                    free=available,
                )
        if self._resident.total() >= self.size:
            return AdmissionOutcome("insufficient_capacity", dict(dimension="workers"))
        lease = self.gpu_pool.try_acquire(
            worker_id,
            GpuRequest("agent", count, need),
            target_utilization=target,
            available_gb=probe.free,
        )
        if lease is None:
            return AdmissionOutcome("insufficient_capacity", dict(dimension="placement"))
        if self.live:
            self.live.reserve(pool, lease)
        return AdmissionOutcome("admitted", lease=lease)

    def _victim(self, pool: WarmWorldPool, result: AdmissionOutcome):
        if (
            self._evicting
            or result.status != "insufficient_capacity"
            or result.capacity["dimension"] == "placement"
        ):
            return None
        # Count one lease per fully idle process, even with multiple independent lanes.
        groups = {s.lease.lease_id: (owner, s) for owner, s in self._idle.values()}
        idle = [
            (owner, slot)
            for owner, slot in groups.values()
            if all(id(s) in self._idle for s in slot.siblings)
        ]
        capacity = result.capacity
        if capacity["dimension"] == "ram":
            reclaim = sum(self.live.budget(owner).ram_gb for owner, _ in idle)
            if capacity["available_gb"] + reclaim < capacity["required_gb"]:
                return None
        constrained = set()
        if result.free is not None:
            # Keep the LRU intact if even evicting every idle worker cannot make room.
            need = self.live.boot_vram(pool) if self.live else pool.vram_per_worker_gb
            after = result.free.copy()
            for _, slot in idle:
                for i in slot.lease.gpu_indices:
                    after[i] += slot.lease.vram_gb
            count = max(1, pool.spec.gpus) if need else 0
            fits = {i for i, free in after.items() if free + 1e-9 >= need}
            if len(fits) < count:
                return None
            if sum(result.free[i] + 1e-9 >= need for i in fits) < count:
                constrained = {i for i in fits if result.free[i] + 1e-9 < need}
        for owner, slot in idle:
            if constrained and not constrained.intersection(slot.lease.gpu_indices):
                continue
            owner.counters.evictions += 1
            self._evicting = True
            return owner, slot
        return None

    async def warmup(self, targets):
        """Fill deficits only. Never queue for leases, evict, or check out an idle worker."""
        await self.start()

        async def fill():
            started = 0
            while True:
                for task, count in targets.items():
                    pool = self.pool_for(task)
                    if pool.cold or self._resident[pool] >= min(count, pool.size):
                        continue
                    if any(c.blocked for c in pool.boot_circuits):
                        continue
                    probe = (
                        await self.live.available(pool)
                        if self.live
                        else AdmissionOutcome("admitted")
                    )
                    async with self._admission:
                        if (
                            self._closed
                            or self._waiters
                            or self._owner
                            or self._resident.total() >= self.size
                            or self._booting >= self.max_parallel_boots
                        ):
                            return started
                        if self._resident[pool] >= min(count, pool.size) or (
                            self.live and probe.version != self.live.version
                        ):
                            continue
                        self._seq += 1
                        worker_id = f"{pool.spec.name}-w{self._seq}"
                        result = self._reserve(pool, worker_id, probe)
                        if self.live:
                            self.live.limit = result.capacity
                        if result.status == "admitted":
                            lease = result.lease
                            self._resident[pool] += 1
                            break
                else:
                    return started
                current = asyncio.current_task()
                self._warming.add(current)
                try:
                    slot = await self._boot(pool, worker_id, lease)
                except asyncio.CancelledError:
                    # The regular checkout path can preempt speculative work.
                    if current in self._warming:
                        raise
                    return started
                finally:
                    self._warming.discard(current)
                self._idle[id(slot)] = (pool, slot)
                self.drain_intents()
                started += 1

        async with asyncio.TaskGroup() as group:
            jobs = [
                group.create_task(fill()) for _ in range(min(self.size, self.max_parallel_boots))
            ]
        return sum(job.result() for job in jobs)

    async def _checkout(self, pool: WarmWorldPool, episode=None, vector_request=None) -> WorkerSlot:
        key = ResetKey.request(episode)
        deadline = (
            time.monotonic() + pool.lease_timeout_s if pool.lease_timeout_s is not None else None
        )
        self._seq += 1
        ticket = self._seq
        worker_id = f"{pool.spec.name}-w{ticket}"
        self._waiters[ticket] = pool
        probe = None
        committed = False
        try:
            while True:
                discard = None
                sample = False
                async with self._admission:
                    if self._closed:
                        raise RolloutError("pool is closed")
                    pool.check_boot()
                    self._changed.clear()
                    if self._warming and not any(owner is pool for owner, _ in self._idle.values()):
                        for job in list(self._warming):
                            self._warming.remove(job)
                            job.cancel()
                    if self._next_waiter() == ticket:
                        candidates = [s for owner, s in self._idle.values() if owner is pool]
                        if candidates:
                            caps = candidates[0].worker.capabilities
                            if vector_request and caps.vectorized:
                                key = ResetKey.request(vector_request(caps.num_envs))
                            self.prefetch_queue.expire()
                            slot = WorkerSlot.select(candidates, key)
                            self.prefetch_queue.checkout(pool, slot, key)
                            del self._idle[id(slot)]
                            slot.checkout_boot_ms = 0.0
                            return slot
                        if self._booting < self.max_parallel_boots:
                            if self.live and (probe is None or probe.version != self.live.version):
                                sample = True
                            else:
                                result = self._reserve(
                                    pool, worker_id, probe or AdmissionOutcome("admitted")
                                )
                                probe = None
                                if self.live:
                                    self.live.limit = result.capacity
                                if result.status == "admitted":
                                    lease = result.lease
                                    self._resident[pool] += 1
                                    committed = True
                                    break
                                if result.status != "insufficient_capacity":
                                    raise CapacityError(result.capacity)
                                discard = self._victim(pool, result)
                                if self.live and not (
                                    discard or self._owner or self._booting or self._evicting
                                ):
                                    raise CapacityError(result.capacity)
                if sample:
                    self._probing.add(ticket)
                    try:
                        probe = await self.live.available(pool)
                    finally:
                        self._probing.remove(ticket)
                    continue
                probe = None
                if discard:
                    try:
                        await self._discard(*discard)
                    finally:
                        self._evicting = False
                    continue
                # Other users of the shared GPU pool may release leases without signalling.
                remaining = 1.0 if deadline is None else deadline - time.monotonic()
                if remaining <= 0:
                    raise GpuAdmissionTimeout(f"{worker_id}: timed out waiting for a worker slot")
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(min(1.0, remaining)):
                        await self._changed.wait()
        finally:
            for older in self._waiters:
                if older == ticket:
                    break
                self._bypasses[older] += 1
            del self._waiters[ticket]
            self._bypasses.pop(ticket, None)
            if not committed:
                self.drain_intents()
            self._changed.set()
        slot = await self._boot(pool, worker_id, lease)
        caps = slot.worker.capabilities
        if vector_request and caps.vectorized:
            key = ResetKey.request(vector_request(caps.num_envs))
        self.prefetch_queue.checkout(pool, slot, key)
        self.drain_intents()
        return slot

    async def _boot(self, pool, worker_id, lease):
        # No suspension between admission, lease reservation and increment.
        self._booting += 1
        self._boots_done.clear()
        started = time.monotonic()
        if self._restart_due[pool]:
            self._restart_due[pool] -= 1
            pool.counters.restarts += 1
        try:
            slot = await pool.start_worker(worker_id, lease)
            slot.checkout_boot_ms = (time.monotonic() - started) * 1000
        except BaseException:
            self._resident[pool] -= 1
            self._changed.set()
            # Cancellation before start_worker takes ownership leaves both leases held.
            if self.live and self.live.rollback_unbound(lease):
                await self.gpu_pool.release(lease)
            raise
        finally:
            self._booting -= 1
            if not self._booting:
                self._boots_done.set()
            self._changed.set()
        if self._closed:
            await self._discard(pool, slot)
            raise RolloutError("pool is closed")
        for sibling in slot.siblings[1:]:
            self._idle[id(sibling)] = (pool, sibling)
        self._changed.set()
        return slot

    async def acquire(self, request: Any, *, vector_request=None) -> WorkerSlot:
        """Route a request or task path without changing its sampling identity."""
        if request is None:
            raise RolloutError("MultiTaskWorldPool.acquire needs the request it routes")
        pool = self.pool_for(getattr(request, "task_dir", request))
        await self.start()
        slot = await self._checkout(pool, request, vector_request)
        self._owner[id(slot)] = pool
        pool.counters.acquires += 1
        if slot.episodes:
            pool.counters.reuses += 1
        return pool.checkout_slot(slot)

    async def release(self, slot: WorkerSlot, *, broken: bool = False) -> None:
        pool = self._owner.pop(id(slot))
        slot.episodes += 1
        if self._closed or slot.retired:
            return
        if pool.cold or broken:
            if broken and not pool.cold:
                self._restart_due[pool] += 1
            await self._discard(pool, slot)
        else:
            self._idle[id(slot)] = (pool, slot)
            self.drain_intents()
            self._changed.set()

    def summary(self) -> dict[str, Any]:
        per_task = {k: p.summary() for k, p in self.pools.items()}
        totals = {
            name: sum(int(t.get(name, 0)) for t in per_task.values())
            for name in (
                "boots",
                "restarts",
                "evictions",
                "boot_failures",
                "acquires",
                "reuses",
                "teardowns",
                "prefetched_resets",
                "prefetch_pending",
                "prefetch_failures",
            )
        }
        return {
            "mode": self.mode,
            "lifecycle": self.lifecycle,
            "size": self.size,
            "tasks": len(self.pools),
            **self.prefetch_queue.summary(),
            "prefetch_hits": totals["prefetched_resets"],
            **(self.live.summary() if self.live else {}),
            "max_parallel_boots": self.max_parallel_boots,
            "max_parallel_resets": self.reset_limiter.limit,
            "reset_wait_ms": sum(t["reset_wait_ms"] for t in per_task.values()),
            "booting": self._booting,
            "resident_workers": self.live_workers,
            **self.capacity_plan(),
            "started_tasks": sum(1 for p in self.pools.values() if p.started),
            "boot_sec_total": round(sum(t["boot_sec_total"] for t in per_task.values()), 3),
            "reset_saved_sec": sum(t["reset_saved_sec"] for t in per_task.values()),
            **totals,
            "per_task": per_task,
        }


__all__ = [
    "MultiTaskWorldPool",
    "PoolCounters",
    "WarmWorldPool",
    "Lifecycle",
    "MIN_PROBE_VRAM_GB",
    "VramCalibration",
    "VramReader",
    "WorkerFactory",
    "WorkerSlot",
    "WorkerSpec",
    "default_vram_reader",
    "packing_plan",
    "reserve_policy",
    "subprocess_worker_factory",
    "task_key",
]
