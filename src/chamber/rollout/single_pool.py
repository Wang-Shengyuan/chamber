"""`WarmWorldPool`: VRAM-aware packing of simulator workers, warm in `rl`, fresh in `eval`.

Placement is pure arithmetic over `chamber.gpu.pool.GpuPool` leases: every worker holds a
shared lease of `WorkerSpec.vram_gb + per_worker_headroom_gb` on one GPU, placed
best-fit (`pack`). The VRAM figure comes from the task
(`[metadata.chamber].resources.vram_gb`, read through `chamber.spec`) or the caller.

* `rl` mode: `start()` boots `size` workers once; `acquire()` hands out an idle warm
  worker, the caller `reset(seed)`s it (milliseconds), and `release()` puts it back.
  A crashed worker is replaced (counted in `restarts`); a replacement that fails to boot
  shrinks the pool (`boot_failures`), and only a pool left with no live worker fails.
  An engine without `capabilities.warm_reset` always gets fresh workers (`cold_sandbox`).
* `eval` mode: every `acquire()` boots a fresh worker on its own lease and `release()`
  tears it down, so no state can leak from one episode into the next.

Workers declaring `capabilities.vectorized` (with `reset_batch`/`step_batch`) sit in the
same pool; the scheduler drives them in lockstep.

* `WorkerSpec.from_task(task_dir)` is a complete recipe: the `chamber.rollout.task_worker`
  command for the task (engine Python, optional `bwrap` sandbox: `chamber.rollout.launch`)
  plus its VRAM demand and the engine's declared `max_envs`.
* `WarmWorldPool.auto_size(...)` sizes a pool with `chamber.rollout.packing.auto_pack_plan`
  (fill GPUs to `target_vram_utilization`, leaving the collocated policy its share).
  With `calibrate_vram=True` the declared `vram_gb` is only the opening guess: `start()`
  boots one probe worker, resets it, measures what it really allocated on its GPU
  (`vram_reader`, default `nvidia-smi`), re-plans the pool with that figure and keeps the
  probe as worker #1 (`boots == size`); `summary()["vram_calibration"]` records it.
"""

import asyncio
import contextlib
import dataclasses
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from chamber.gpu.pool import GpuDevice, GpuLease, GpuPool
from chamber.rollout.admission import LiveAdmission
from chamber.rollout.lease import WorldSession, lease_session
from chamber.rollout.packing import (
    PackingDecision,
    auto_pack_plan,
    require_workers,
    sub_pool,
)
from chamber.rollout.prefetch import Intent, PrefetchQueue, PreparedWorker, ResetKey, ResetLimiter
from chamber.rollout.protocol import (
    ROLLOUT_MODES,
    RolloutError,
    RolloutMode,
    RolloutRequest,
    TopologyMode,
)
from chamber.rollout.wire import WorkerCrashedError, breaks_world
from chamber.rollout.worker_group import (
    PoolCounters,
    WorkerGroup,
    WorkerSlot,
    WorkerTelemetry,
    wait_cleanup,
)
from chamber.rollout.worker_spec import (
    WorkerFactory,
    WorkerSpec,
    task_key,
)

Lifecycle = Literal["warm_reset", "cold_sandbox"]


@dataclass
class BootCircuit:
    """Stop repeating one failed launch until the next run. A successful boot disables it."""

    min_tasks: int = 1
    succeeded: bool = False
    cause: str = ""
    consecutive: int = 0
    tasks: set[str] = field(default_factory=set)

    @property
    def blocked(self) -> bool:
        return not self.succeeded and self.consecutive >= 3 and len(self.tasks) >= self.min_tasks

    def failed(self, spec: WorkerSpec, worker_id: str, error: Exception) -> None:
        if self.succeeded or self.blocked:
            return
        cause = ""
        if isinstance(error, WorkerCrashedError):
            # The worker ID and log path vary on every attempt. A bare EOF without
            # a diagnostic is insufficient evidence to suppress sibling tasks.
            cause = error.boot_cause or ""
            if not cause and self.min_tasks == 1:
                cause = str(error).removeprefix(f"{worker_id}: ").partition(" (see ")[0]
            cause = " ".join(cause.replace(worker_id, "<worker>").split())
        if cause != self.cause:
            self.cause, self.consecutive = cause, 0
            self.tasks.clear()
        if cause:
            self.consecutive += 1
            self.tasks.add(spec.task_dir or spec.name)


class BootGate:
    """Share across task pools. Acquire multi-GPU leases in a fixed order."""

    def __init__(self, limit: int | None):
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("max_parallel_boots_per_gpu must be positive")
        self.limit = limit
        self._gates = {}

    @contextlib.asynccontextmanager
    async def hold(self, lease):
        async with contextlib.AsyncExitStack() as stack:
            if self.limit:
                for gpu in sorted(set(lease.gpu_indices)):
                    if gpu not in self._gates:
                        self._gates[gpu] = asyncio.Semaphore(self.limit)
                    await stack.enter_async_context(self._gates[gpu])
            yield


#: `reader(host GPU index) -> used VRAM in GB` (None: no reading).
VramReader = Callable[[int], float | None]
#: The smallest per-worker demand a probe may report (CPU / OSMesa worlds allocate ~0 GB).
MIN_PROBE_VRAM_GB = 0.25
# Allow the process owner to reap helpers and drain inherited pipes after SIGKILL.
_REAP_GRACE_S = 10.0


async def _rollback(cause: BaseException, cleanup: Awaitable[None]) -> None:
    """Preserve cancellation even if cleanup also reports an unconfirmed exit."""
    try:
        await cleanup
    except Exception as exc:
        if not isinstance(cause, Exception):
            raise cause from exc
        raise


def default_vram_reader(index: int) -> float | None:
    """GPU `index`'s live used VRAM (`nvidia-smi`), None without a reading."""
    from chamber.gpu.vram_monitor import gpu_used_gb

    return gpu_used_gb(index)


@dataclass
class VramCalibration:
    """The single-probe VRAM measurement of a pool (`WarmWorldPool.auto_size(calibrate_vram)`).

    `measured_vram_gb = max(after_gb - before_gb, min_probe_vram_gb)` around the probe's
    boot and first `reset`; `fallback_reason` is set when the static plan was kept."""

    reader: VramReader
    target_vram_utilization: float
    max_workers: int | None
    static_vram_gb: float
    planned_workers_before: int
    min_probe_vram_gb: float = MIN_PROBE_VRAM_GB
    measured_vram_gb: float | None = None
    planned_workers_after: int | None = None
    probe_gpu: int | None = None
    before_gb: float | None = None
    after_gb: float | None = None
    fallback_reason: str | None = None

    def fall_back(self, reason: str) -> None:
        self.fallback_reason = reason
        self.planned_workers_after = self.planned_workers_before

    def to_dict(self) -> dict[str, Any]:
        def r(v: float | None) -> float | None:
            return None if v is None else round(v, 3)

        out = {
            "enabled": True,
            "static_vram_gb": r(self.static_vram_gb),
            "measured_vram_gb": r(self.measured_vram_gb),
            "planned_workers_before": self.planned_workers_before,
            "planned_workers_after": self.planned_workers_after,
            "probe_gpu": self.probe_gpu,
            "before_gb": r(self.before_gb),
            "after_gb": r(self.after_gb),
            "min_probe_vram_gb": self.min_probe_vram_gb,
        }
        if self.fallback_reason is not None:
            out["fallback_reason"] = self.fallback_reason
        return out


async def _read_vram(reader: VramReader, gpu: int) -> float | None:
    """One reading off the event loop; a failing reader counts as no reading."""
    try:
        value = await asyncio.to_thread(reader, gpu)
    except Exception:  # noqa: BLE001 - calibration falls back, never fails the pool
        return None
    return None if value is None else float(value)


def packing_plan(
    devices: Sequence[GpuDevice],
    vram_gb: float,
    *,
    per_worker_headroom_gb: float = 0.0,
    reserved_gb: Mapping[int, float] | None = None,
) -> dict[int, int]:
    """How many workers of `vram_gb` fit on each device (after `reserved_gb`, e.g. a policy)."""
    need = vram_gb + per_worker_headroom_gb
    reserved = reserved_gb or {}
    plan = {}
    for d in devices:
        free = d.capacity_gb - reserved.get(d.index, 0.0)
        plan[d.index] = int(free // need) if need > 0 else 0
    return plan


class WarmWorldPool:
    def __init__(
        self,
        spec: WorkerSpec,
        factory: WorkerFactory,
        gpu_pool: GpuPool,
        *,
        mode: RolloutMode = "rl",
        size: int = 1,
        per_worker_headroom_gb: float = 0.0,
        lease_timeout_s: float | None = None,
        lifecycle: Lifecycle | None = None,
        reserve_policy_gb: float = 0.0,
        decision: PackingDecision | None = None,
        max_parallel_resets: int | None = None,
        max_parallel_boots_per_gpu: int | None = None,
        boot_gate: BootGate | None = None,
        limiter: ResetLimiter | None = None,
        live: LiveAdmission | None = None,
        prefetch_queue: PrefetchQueue | None = None,
    ) -> None:
        if mode not in ROLLOUT_MODES:
            raise ValueError(f"mode must be one of {ROLLOUT_MODES}, got {mode!r}")
        if mode == "eval" and lifecycle == "warm_reset":
            raise ValueError("eval mode always isolates episodes (lifecycle='cold_sandbox')")
        if size < 1:
            raise ValueError(f"size must be >= 1, got {size}")
        spec = spec.for_pool(gpu_pool)
        self.spec = spec
        self.factory = factory
        self.gpu_pool = gpu_pool
        self.mode: RolloutMode = mode
        # Fresh workers in eval, and for engines that cannot reset a world in place.
        warm = mode != "eval" and spec.warm_reset
        default: Lifecycle = "warm_reset" if warm else "cold_sandbox"
        self.lifecycle: Lifecycle = lifecycle or default
        self.size = size
        # A CPU-only worker leases no GPU memory at all (not even headroom).
        self.per_worker_headroom_gb = per_worker_headroom_gb if spec.vram_gb > 0 else 0.0
        self.lease_timeout_s = lease_timeout_s
        self.reserve_policy_gb = reserve_policy_gb
        self.decision = decision
        self._policy_lease: GpuLease | None = None
        self.calibration: VramCalibration | None = None
        self.live = live
        self._teardowns: set[asyncio.Task] = set()
        self._unreaped_boots: dict[str, tuple[WorkerGroup, GpuLease]] = {}
        self._owns_queue = prefetch_queue is None
        self.prefetch_queue = prefetch_queue or PrefetchQueue(self._drain_intents)
        self._waiting = 0
        self.counters = PoolCounters()
        self.reset_limiter = limiter or ResetLimiter(max_parallel_resets)
        self.boot_gate = boot_gate or BootGate(max_parallel_boots_per_gpu)
        self.boot_circuits = [BootCircuit()]
        self._prefetch_used = False
        self._idle: asyncio.Queue[WorkerSlot | None] = asyncio.Queue()
        self._live: dict[str, WorkerSlot] = {}
        self._seq = 0
        self._replacing = 0  # Replacement boots in flight.
        self._dead: RolloutError | None = None  # Set once no worker can be replaced.
        self._started = False
        self._closed = False
        # With cold sandboxes, `size` bounds how many fresh workers exist at once.
        self._eval_slots = asyncio.Semaphore(size)

    # ------------------------------------------------------------------ lifecycle

    @property
    def cold(self) -> bool:
        """One fresh worker per episode (always in `eval`; a naive baseline in `rl`)."""
        return self.lifecycle == "cold_sandbox"

    @property
    def vram_per_worker_gb(self) -> float:
        return self.spec.vram_gb + self.per_worker_headroom_gb

    @property
    def live_workers(self) -> int:
        return len(self._live)

    @classmethod
    def auto_size(
        cls,
        spec: WorkerSpec,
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
        max_workers: int | None = None,
        calibrate_vram: bool = False,
        vram_reader: VramReader | None = None,
        min_probe_vram_gb: float = MIN_PROBE_VRAM_GB,
        **kwargs: Any,
    ) -> "WarmWorldPool":
        """A pool sized by `auto_pack_plan` (see `chamber.rollout.packing`).

        Workers are placed on the plan's simulator GPUs only; in `collocated` topology the
        pool holds a job lease of `policy_reserved_gb` on each of them while it runs, so
        workers can never eat the policy's memory. An empty `gpu_pool` (no GPU on this
        host) plans CPU-only workers.

        `calibrate_vram=True` re-plans at `start()` from one probe worker's measured VRAM
        (`vram_reader(gpu) -> used GB`, default `nvidia-smi`; floor `min_probe_vram_gb`,
        cap `max_workers`). CPU-only workers, cold lifecycles and missing readings keep
        this static plan (`summary()["vram_calibration"]["fallback_reason"]`).
        """
        spec = spec.for_pool(gpu_pool)
        decision = auto_pack_plan(
            gpu_pool,
            spec,
            topology=topology,
            target_vram_utilization=target_vram_utilization,
            policy_reserved_gb=policy_reserved_gb,
            per_worker_headroom_gb=per_worker_headroom_gb,
            sim_gpus=sim_gpus,
            policy_gpus=policy_gpus,
            max_workers=max_workers,
        )
        require_workers(decision)
        pool = cls(
            spec.with_num_envs(decision.num_envs),
            factory,
            sub_pool(gpu_pool, decision.sim_gpus) if spec.vram_gb > 0 else gpu_pool,
            mode=mode,
            size=decision.total_workers,
            per_worker_headroom_gb=per_worker_headroom_gb if spec.vram_gb > 0 else 0.0,
            reserve_policy_gb=decision.policy_reserved_gb,
            decision=decision,
            **kwargs,
        )
        if calibrate_vram:
            cal = VramCalibration(
                reader=vram_reader or default_vram_reader,
                target_vram_utilization=target_vram_utilization,
                max_workers=max_workers,
                static_vram_gb=pool.spec.vram_gb,
                planned_workers_before=decision.total_workers,
                min_probe_vram_gb=float(min_probe_vram_gb),
            )
            if pool.spec.vram_gb <= 0 or not pool.gpu_pool.devices:
                cal.fall_back("CPU-only worker (no GPU VRAM to measure): static plan")
            elif pool.cold:
                cal.fall_back("cold lifecycle (no warm worker to keep as the probe): static plan")
            pool.calibration = cal
        return pool

    def ready_for(self, request: Any = None) -> bool:
        """Whether `acquire()` would return without waiting for a busy worker."""
        return self.cold or not self._started or not self._idle.empty()

    def plan(self) -> dict[int, int]:
        return packing_plan(
            list(self.gpu_pool.devices.values()),
            self.spec.vram_gb,
            per_worker_headroom_gb=self.per_worker_headroom_gb,
        )

    def check_boot(self) -> None:
        for circuit in self.boot_circuits:
            if circuit.blocked:
                raise WorkerCrashedError(
                    f"{self.spec.name}: worker boot skipped after {circuit.consecutive} "
                    f"identical boot failures: {circuit.cause}"
                )

    async def _boot(self) -> WorkerSlot:
        self.check_boot()
        return await self.start_worker(*await self._lease())

    async def _lease(self) -> tuple[str, GpuLease]:
        """A new worker id and its GPU lease (nothing booted yet)."""
        self._seq += 1
        worker_id = f"{self.spec.name}-w{self._seq}"
        gpus = self.spec.gpus if self.vram_per_worker_gb > 0 else 0
        lease = await self.gpu_pool.acquire(
            worker_id, "agent", gpus, self.vram_per_worker_gb, self.lease_timeout_s
        )
        return worker_id, lease

    async def start_worker(self, worker_id: str, lease: GpuLease) -> WorkerSlot:
        """Boot `worker_id` on its held `lease` (released if the boot fails)."""
        self._started = True
        worker = None
        attempted = False
        try:
            async with self.boot_gate.hold(lease):
                if self._closed:
                    raise RolloutError("pool is closed")
                # A concurrent failure can trip the circuit while we wait for the GPU.
                self.check_boot()
                attempted = True
                worker = self.factory(self.spec, lease, worker_id)
                if self.live:
                    self.live.bind(self, worker, lease)
                t0 = time.monotonic()
                await worker.start()
                if self._closed:
                    raise RolloutError("pool is closed")
                boot = worker.boot_sec or (time.monotonic() - t0)
            group = WorkerGroup.create(worker, lease, self.cold)
        except BaseException as exc:
            if attempted and isinstance(exc, Exception):
                self.counters.boot_failures += 1
                for circuit in self.boot_circuits:
                    circuit.failed(self.spec, worker_id, exc)
            failed = WorkerGroup(worker) if worker is not None else None
            await _rollback(exc, self._cleanup(failed, lease))
            raise
        slot = group.slots[0]
        self._live[worker_id] = slot
        self.counters.boots += 1
        for circuit in self.boot_circuits:
            circuit.succeeded = True
        self.counters.boot_sec_total += boot
        self.counters.boot_secs.append(boot)
        self.counters.peak_live_workers = max(self.counters.peak_live_workers, len(self._live))
        self._update_reserved_peak()
        return slot

    def _update_reserved_peak(self) -> None:
        reserved = sum(s.lease.total_vram_gb for s in self._live.values())
        self.counters.peak_reserved_vram_gb = max(self.counters.peak_reserved_vram_gb, reserved)

    async def _calibrate(self, cal: VramCalibration) -> WorkerSlot | None:
        """Boot the probe worker, measure its VRAM and re-plan `size` (module docstring).

        Returns the probe (kept as worker #1, its lease resized to the measured demand),
        or None when it was torn down (its first `reset` failed). Any missing reading
        keeps the static plan and spec."""
        worker_id, lease = await self._lease()
        if not lease.gpu_indices:
            cal.fall_back("the probe got no GPU lease: static plan")
            return await self.start_worker(worker_id, lease)
        gpu = cal.probe_gpu = lease.gpu_indices[0]
        # Until start_worker takes ownership, no group or live entry can release it.
        try:
            before = cal.before_gb = await _read_vram(cal.reader, gpu)
        except BaseException as exc:
            await _rollback(exc, self._cleanup(None, lease))
            raise
        slot = await self.start_worker(worker_id, lease)
        if before is None:
            cal.fall_back(f"vram_reader gave no reading of GPU {gpu}: static plan")
            return slot
        bounds = self.spec.options.get("allowed_init_range") or self.spec.options.get(
            "allowed_seed_range"
        )
        seed = self.spec.options.get("init_state_idx", bounds[0] if bounds else 0)
        try:
            if getattr(slot.worker.capabilities, "vectorized", False):
                await slot.worker.reset_batch([seed] * self.spec.num_envs)
            else:
                await slot.worker.reset(seed)
        except Exception as exc:  # noqa: BLE001 - a broken probe is replaced by a fresh boot
            cal.fall_back(
                f"the probe's reset({seed}) failed ({type(exc).__name__}: {exc}): static plan"
            )
            await self.teardown(slot)
            return None
        after = cal.after_gb = await _read_vram(cal.reader, gpu)
        if after is None:
            cal.fall_back(f"vram_reader gave no reading of GPU {gpu} after the probe: static plan")
            return slot
        measured = cal.measured_vram_gb = max(after - before, cal.min_probe_vram_gb)
        self.spec = dataclasses.replace(self.spec, vram_gb=measured)
        # The probe's lease now holds what it really uses; later boots lease the same.
        slot.lease = await self.gpu_pool.resize(slot.lease, self.vram_per_worker_gb)
        for sibling in slot.siblings:
            sibling.lease = slot.lease
        self._update_reserved_peak()
        self.decision = self._calibrated_plan(cal, slot.lease)
        self.size = cal.planned_workers_after = max(1, self.decision.total_workers)
        return slot

    def _calibrated_plan(self, cal: VramCalibration, probe: GpuLease) -> PackingDecision:
        """`auto_pack_plan` of the measured spec over the pool as if the probe were unplaced.

        The probe then fills one of the planned slots, so the plan counts it."""
        devices = []
        for i, d in self.gpu_pool.devices.items():
            free = self.gpu_pool.free_gb(i) + (probe.vram_gb if i in probe.gpu_indices else 0.0)
            devices.append(dataclasses.replace(d, reserved_vram_gb=d.total_vram_gb - free))
        # Plan exactly `num_envs` envs per worker at the measured cost (no env rescaling).
        measured = dataclasses.replace(self.spec, max_envs=1, vram_per_env_gb=0.0)
        plan = auto_pack_plan(
            devices,
            measured,
            topology="collocated",  # The pool already holds only the simulator GPUs.
            target_vram_utilization=cal.target_vram_utilization,
            policy_reserved_gb=self.reserve_policy_gb,
            per_worker_headroom_gb=self.per_worker_headroom_gb,
            max_workers=cal.max_workers,
        )
        notes = plan.notes
        if plan.total_workers < 1:
            notes += (f"measured {cal.measured_vram_gb:.2f} GB/worker: only the probe fits",)
        static = self.decision
        return dataclasses.replace(
            plan,
            topology=static.topology if static else plan.topology,
            policy_gpus=static.policy_gpus if static else plan.policy_gpus,
            notes=(*notes, f"calibrated from a probe: {cal.measured_vram_gb:.3f} GB/worker"),
        )

    @property
    def started(self):
        return self._started

    def telemetry(self, worker_id: str, lease_id: str) -> WorkerTelemetry | None:
        slot = self._live.get(worker_id)
        if slot and not slot.retired and slot.lease.lease_id == lease_id:
            return slot.group.telemetry(lease_id)
        return None

    async def resize_worker(self, sample: WorkerTelemetry, target: float) -> GpuLease | None:
        if self.telemetry(sample.worker_id, sample.lease_id) != sample:
            return None
        slot = self._live[sample.worker_id]
        lease = await self.gpu_pool.resize(slot.lease, target)
        for sibling in slot.siblings:
            sibling.lease = lease
        self._update_reserved_peak()
        return lease

    def abort_all(self) -> int:
        return sum(s.group.abort() for s in self._live.values())

    async def _cleanup(self, group: WorkerGroup | None, lease: GpuLease):
        async def finish():
            if group:
                grace = getattr(group.process, "close_timeout_s", 30.0)
                abort = asyncio.get_running_loop().call_later(grace, group.abort)
                try:
                    async with asyncio.timeout(grace + _REAP_GRACE_S):
                        await group.close()
                except BaseException:
                    # A failed boot has no live slot. Keep its lease and process together
                    # for shutdown to retry, just as for a retired registered group.
                    if not group.slots:
                        self._unreaped_boots[lease.lease_id] = (group, lease)
                    group.cleanup = None
                    raise
                finally:
                    abort.cancel()
                self._unreaped_boots.pop(lease.lease_id, None)
            await self.gpu_pool.release(lease)
            if self.live:
                self.live.release(lease)
            if group and self._live.pop(group.process.worker_id, None):
                self.counters.teardowns += 1

        if group and group.cleanup:
            return await wait_cleanup(group.cleanup)
        task = asyncio.create_task(finish())
        if group:
            group.retired = True
            group.cleanup = task
        self._teardowns.add(task)
        task.add_done_callback(self._teardowns.discard)
        await wait_cleanup(task)

    async def teardown(self, slot: WorkerSlot):
        await self._cleanup(slot.group, slot.lease)

    async def start(self) -> "WarmWorldPool":
        """Warm pools boot all `size` workers concurrently; cold ones have nothing to prewarm."""
        if self._closed:
            raise RolloutError("pool is closed")
        if self._dead:
            raise self._dead
        if self._started:
            return self
        self._started = True
        try:
            await self._start()
        except BaseException as exc:
            # Failed boots clean up their own lease. All successful boots (including
            # the probe) are in _live even when the caller cancels gather.
            await _rollback(exc, self.close())
            raise
        return self

    async def _start(self) -> None:
        probe: WorkerSlot | None = None
        cal = self.calibration
        if cal is not None and cal.fallback_reason is None and not self.cold:
            # Before the policy's job lease: the re-plan reserves the policy's share itself.
            try:
                probe = await self._calibrate(cal)
            except Exception as exc:
                raise RolloutError(f"the VRAM probe worker failed to boot: {exc!r}") from exc
        self._policy_lease = await reserve_policy(
            self.gpu_pool, self.reserve_policy_gb, f"{self.spec.name}-policy"
        )
        if self._closed:
            raise RolloutError("pool is closed")
        if self.cold:
            return
        slots = await asyncio.gather(
            *(self._boot() for _ in range(self.size - (probe is not None))),
            return_exceptions=True,
        )
        errors = [s for s in slots if isinstance(s, BaseException)]
        for error in errors:
            if not isinstance(error, Exception):
                raise error
        if errors:
            raise RolloutError(
                f"{len(errors)}/{self.size} workers failed to boot: {errors[0]!r}"
            ) from errors[0]
        if self._closed:
            raise RolloutError("pool is closed")
        # Publish the entire warm pool in one event-loop turn, never a partial boot.
        for slot in self._live.values():
            for sibling in slot.siblings:
                self._idle.put_nowait(sibling)
        self._drain_intents()

    async def close(self) -> None:
        self._closed = True
        if self._owns_queue:
            self.prefetch_queue.clear()
        await wait_cleanup(asyncio.create_task(self._shutdown()))

    async def _shutdown(self) -> None:
        results = await asyncio.gather(
            *(self.teardown(s) for s in list(self._live.values())),
            *(self._cleanup(group, lease) for group, lease in self._unreaped_boots.values()),
            *self._teardowns,
            return_exceptions=True,
        )
        while not self._idle.empty():
            self._idle.get_nowait()
        self._idle.put_nowait(None)  # Wake any blocked acquire() callers.
        await self._release_policy()
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def _release_policy(self) -> None:
        lease, self._policy_lease = self._policy_lease, None
        if lease is not None:
            await wait_cleanup(asyncio.create_task(self.gpu_pool.release_job_lease(lease)))

    async def __aenter__(self) -> "WarmWorldPool":
        return await self.start()

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    # ------------------------------------------------------------------ checkout

    def _wrap(self, slot):
        if not isinstance(slot.worker, PreparedWorker):
            slot.worker = PreparedWorker(slot.worker, self.counters, self.reset_limiter)
        return slot.worker

    def checkout_slot(self, slot: WorkerSlot) -> WorkerSlot:
        if self.reset_limiter.limit is not None:
            self._wrap(slot)
        return slot

    @staticmethod
    def _supports(slot, key):
        caps = slot.worker.capabilities
        return (
            not slot.retired
            and caps.warm_reset
            and caps.replayable
            and len(key.seeds) <= (caps.num_envs if caps.vectorized else 1)
        )

    def can_prefetch(self, key: ResetKey) -> bool:
        if self.cold or self._closed or self._dead or not self.spec.warm_reset:
            return False
        if not self._live:
            return len(key.seeds) <= self.spec.num_envs
        return any(self._supports(s, key) for s in self._live.values())

    def prepare(self, slots, item: Intent) -> bool:
        if self._closed:
            return False
        for slot in slots:
            if self._supports(slot, item.key) and self._wrap(slot).prepare(item):
                return True
        return False

    def _available(self):
        # Drain and restore synchronously so no waiter can steal a selected lane.
        return [
            s
            for _ in range(self._idle.qsize())
            if (s := self._idle.get_nowait()) is not None and not s.retired
        ]

    def _idle_slots(self, _pool):
        slots = self._available()
        for slot in slots:
            self._idle.put_nowait(slot)
        return slots

    def _drain_intents(self):
        if (
            self._owns_queue
            and not (self._waiting or self._closed or self._dead)
            and self.prefetch_queue.items
        ):
            self.prefetch_queue.drain(self._idle_slots)

    async def prefetch(self, task_id, seed, options=None, *, queue: bool = False) -> bool:
        """True if scheduled or queued, False if dropped. A seed sequence selects a batch."""
        if self._closed or self.cold or self._dead:
            return False
        if (
            self.spec.task_dir
            and task_id != self.spec.name
            and task_key(task_id) != task_key(self.spec.task_dir)
        ):
            return False
        key = ResetKey.of(seed, options)
        await self.start()
        if self._closed or self._dead:
            return False
        self._prefetch_used = True
        counts = self.prefetch_queue.submit(
            [(self, key)],
            None if self._waiting else self._idle_slots,
            capacity=self.size,
            queue=queue,
        )
        return not counts["skipped"]

    def lease_session(
        self, request: RolloutRequest
    ) -> contextlib.AbstractAsyncContextManager[WorldSession]:
        """Lease a reset scalar world until the context exits."""
        return lease_session(self, request)

    def scalar_hint(self, task_dir):
        return self.spec.num_envs == 1

    async def acquire(self, request: Any = None, *, vector_request=None) -> WorkerSlot:
        """An idle warm worker (`rl`) or a fresh one (`eval`).

        A `request` for another task than the spec's `task_dir` is refused (route mixed
        workloads through `MultiTaskWorldPool`)."""
        if self._closed:
            raise RolloutError("pool is closed")
        if self._dead is not None:
            raise self._dead
        task = getattr(request, "task_dir", None)
        if (
            self.spec.task_dir
            and task is not None
            and task_key(task) != task_key(self.spec.task_dir)
        ):
            raise RolloutError(f"{self.spec.name} serves {self.spec.task_dir}, not {task}")
        if not self._started:
            await self.start()
        self.counters.acquires += 1
        if self.cold:
            await self._eval_slots.acquire()
            try:
                return self.checkout_slot(await self._boot())
            except BaseException:
                self._eval_slots.release()
                raise
        key = ResetKey.request(request)
        self._waiting += 1
        try:
            slot = await self._idle.get()
            while slot is not None and slot.retired:
                slot = await self._idle.get()
            if slot is None:
                self._idle.put_nowait(None)  # Cascade wake-up to any other waiters.
                raise self._dead or RolloutError("pool is closed")
            if self._prefetch_used and request is not None and not self._closed and not self._dead:
                candidates = [slot, *self._available()]
                if vector_request and slot.worker.capabilities.vectorized:
                    key = ResetKey.request(vector_request(slot.worker.capabilities.num_envs))
                self.prefetch_queue.expire()
                slot = WorkerSlot.select(candidates, key)
                self.prefetch_queue.checkout(self, slot, key)
                for other in candidates:
                    if other is not slot:
                        self._idle.put_nowait(other)
        finally:
            self._waiting -= 1
            self._drain_intents()
        if slot.episodes > 0:
            self.counters.reuses += 1
        return self.checkout_slot(slot)

    async def release(self, slot: WorkerSlot, *, broken: bool = False) -> None:
        slot.episodes += 1
        if self.cold:
            try:
                await self.teardown(slot)
            finally:
                self._eval_slots.release()
            return
        if slot.retired:
            return
        if self._closed:
            await self.teardown(slot)
            return
        if broken:
            await self._replace(slot)
            return
        self._idle.put_nowait(slot)
        self._drain_intents()

    async def _replace(self, broken: WorkerSlot) -> None:
        """Retire and replace one group; a failed boot shrinks the pool.

        Raises `RolloutError` only when no live worker remains (nothing could ever serve
        the next `acquire()`); otherwise the survivors keep serving."""
        # Count the entire transition, including cancellation while draining teardown.
        self._replacing += 1
        booting = False
        try:
            await self.teardown(broken)
            if self._closed:
                return
            self.counters.restarts += 1
            booting = True
            slot = await self._boot()
        except BaseException as exc:
            self.size = max(0, self.size - 1)
            viable = any(not s.retired for s in self._live.values())
            if not self._closed and not viable and self._replacing == 1:
                self._dead = RolloutError(
                    f"{self.spec.name}: replacement worker failed to boot and no live worker "
                    f"remains: {type(exc).__name__}: {exc}"
                )
                self._idle.put_nowait(None)  # Wake any direct acquire() waiters.
                if self._owns_queue:
                    self.prefetch_queue.clear()
                await self._release_policy()
            if not booting or not isinstance(exc, Exception):
                raise
            if self._dead:
                raise self._dead from exc
            return
        finally:
            self._replacing -= 1
        for sibling in slot.siblings:
            self._idle.put_nowait(sibling)
        self._drain_intents()

    @contextlib.asynccontextmanager
    async def checkout(self) -> AsyncIterator[WorkerSlot]:
        slot = await self.acquire()
        broken = False
        try:
            yield slot
        except BaseException as exc:
            broken = breaks_world(exc)
            raise
        finally:
            await self.release(slot, broken=broken)

    def summary(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "lifecycle": self.lifecycle,
            "size": self.size,
            "worker": self.spec.name,
            "max_parallel_resets": self.reset_limiter.limit,
            "vram_per_worker_gb": self.vram_per_worker_gb,
            "num_envs": self.spec.num_envs,
            "plan": self.plan(),
            **({"decision": self.decision.to_dict()} if self.decision is not None else {}),
            **(
                {"vram_calibration": self.calibration.to_dict()}
                if self.calibration is not None
                else {}
            ),
            **self.counters.to_dict(),
            **(self.prefetch_queue.summary() if self._owns_queue else {}),
        }


async def reserve_policy(gpu_pool: GpuPool, vram_gb: float, job_id: str) -> GpuLease | None:
    """A shared job lease of `vram_gb` on every GPU of `gpu_pool` (the collocated policy)."""
    if vram_gb <= 0 or not gpu_pool.devices:
        return None
    return await gpu_pool.acquire_job_lease(job_id, len(gpu_pool.devices), vram_gb)
