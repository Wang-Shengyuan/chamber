"""Process ownership, lane selection and cancellation-safe cleanup."""

import asyncio
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from chamber.gpu.pool import GpuLease
from chamber.rollout.prefetch import PreparedWorker, ResetKey
from chamber.rollout.protocol import WorldWorker


@dataclass(frozen=True)
class WorkerTelemetry:
    worker_id: str
    lease_id: str
    pid: int | None
    reset_generation: int
    reset_completed: bool


@runtime_checkable
class MeasuredWorker(Protocol):
    pid: int | None
    reset_generation: int
    reset_completed: bool


@runtime_checkable
class AbortableWorker(Protocol):
    def abort(self) -> bool: ...


@dataclass(frozen=True)
class CheckoutResult:
    worker: WorldWorker
    boot_ms: float | None
    worker_id: str


async def wait_cleanup(task: asyncio.Future):
    """Delay caller cancellation through any number of interrupts."""
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    result = task.result()
    if cancelled:
        raise asyncio.CancelledError
    return result


@dataclass
class PoolCounters:
    boots: int = 0
    boot_sec_total: float = 0.0
    restarts: int = 0
    evictions: int = 0
    boot_failures: int = 0
    acquires: int = 0
    reuses: int = 0
    prefetched_resets: int = 0
    prefetch_pending: int = 0
    prefetch_failures: int = 0
    reset_wait_ms: float = 0.0
    reset_saved_sec: float = 0.0
    teardowns: int = 0
    peak_live_workers: int = 0
    peak_reserved_vram_gb: float = 0.0
    boot_secs: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "boots": self.boots,
            "boot_sec_total": round(self.boot_sec_total, 3),
            "boot_sec_mean": round(self.boot_sec_total / self.boots, 3) if self.boots else 0.0,
            "restarts": self.restarts,
            "evictions": self.evictions,
            "boot_failures": self.boot_failures,
            "acquires": self.acquires,
            "reuses": self.reuses,
            "prefetched_resets": self.prefetched_resets,
            "prefetch_pending": self.prefetch_pending,
            "prefetch_failures": self.prefetch_failures,
            "reset_wait_ms": round(self.reset_wait_ms, 3),
            "reset_saved_sec": round(self.reset_saved_sec, 6),
            "teardowns": self.teardowns,
            "peak_live_workers": self.peak_live_workers,
            "peak_reserved_vram_gb": round(self.peak_reserved_vram_gb, 3),
        }


@dataclass
class WorkerGroup:
    process: WorldWorker
    slots: list["WorkerSlot"] = field(default_factory=list)
    retired: bool = False
    closed: bool = False
    cleanup: asyncio.Task | None = None

    def telemetry(self, lease_id: str) -> WorkerTelemetry:
        p = self.process
        if isinstance(p, MeasuredWorker):
            return WorkerTelemetry(
                p.worker_id, lease_id, p.pid, p.reset_generation, p.reset_completed
            )
        return WorkerTelemetry(p.worker_id, lease_id, None, 0, False)

    def abort(self) -> bool:
        return isinstance(self.process, AbortableWorker) and self.process.abort()

    async def close(self):
        for slot in self.slots:
            if isinstance(slot.worker, PreparedWorker):
                await slot.worker.drain()
        await self.process.close()
        self.closed = True

    @classmethod
    def create(cls, process, lease, cold):
        group = cls(process)
        if process.capabilities.independent_lanes:
            from chamber.rollout.wire import LaneWorker

            count = 1 if cold else process.capabilities.num_envs
            group.slots = [
                WorkerSlot(LaneWorker(process, i), lease, group=group) for i in range(count)
            ]
        else:
            group.slots = [WorkerSlot(process, lease, group=group)]
        return group


@dataclass
class WorkerSlot:
    worker: WorldWorker
    lease: GpuLease
    episodes: int = 0
    consecutive_call_errors: int = 0
    checkout_boot_ms: float | None = None
    group: WorkerGroup | None = field(default=None, repr=False, compare=False)

    @property
    def siblings(self):
        return self.group.slots if self.group else [self]

    @property
    def retired(self):
        return self.group is not None and self.group.retired

    def matches(self, request):
        if not isinstance(self.worker, PreparedWorker) or self.worker.pending is None:
            return False
        item = self.worker.intent
        return item is not None and not item.revoked and item.key == ResetKey.request(request)

    def checkout_result(self, worker=None, *, joined=False):
        worker = worker or self.worker
        return CheckoutResult(worker, 0.0 if joined else self.checkout_boot_ms, worker.worker_id)

    @staticmethod
    def select(candidates, request):
        """Prefer an exact match, then a free slot without speculative work."""
        free = None
        for slot in candidates:
            if slot.matches(request):
                return slot
            if free is None and not (
                isinstance(slot.worker, PreparedWorker) and slot.worker.pending is not None
            ):
                free = slot
        return free or candidates[0]

    @property
    def gpu_index(self) -> int | None:
        return self.lease.gpu_indices[0] if self.lease.gpu_indices else None
