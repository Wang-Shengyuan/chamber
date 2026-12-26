"""`GpuLeaseBroker`: the process-wide hand-off between `GpuSlotPlugin` and environments.

Harbor runs every trial of a job in one process, so the plugin (which sees
`TrialEvent`s) and the environment (which builds the sandbox) meet here. Leases
are keyed by `(trial_name, role)`; an environment derives its trial name from
`trial_paths.trial_dir.name` (Harbor's `trials_dir / trial_name`).

The broker also holds the *active* pool (set by the plugin for the duration of
a job). An environment that finds no published lease for its role (e.g. a
separate GPU verifier the plugin did not reserve) acquires its own lease from
that pool in `start()` and releases it in `stop()` (`EnvironmentGpuSlot`).
Without an active pool nothing is scheduled and environments fall back to
explicit `pinned_gpu_ids`.
"""

import threading
from collections.abc import Callable
from dataclasses import dataclass

from chamber.gpu.pool import GpuLease, GpuPool, GpuRequest, Role

Key = tuple[str, Role]


class GpuLeaseBroker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._leases: dict[Key, GpuLease] = {}
        self._pool: GpuPool | None = None
        self._pool_factory: Callable[[], GpuPool] | None = None

    # ------------------------------------------------------------------ pool

    def set_pool(self, pool: GpuPool | None) -> None:
        with self._lock:
            self._pool = pool
            if pool is None:
                self._pool_factory = None

    def set_pool_factory(self, factory: Callable[[], GpuPool] | None) -> None:
        """Lazy pool construction (e.g. `nvidia-smi` discovery on first GPU request)."""
        with self._lock:
            self._pool_factory = factory

    @property
    def pool_or_none(self) -> GpuPool | None:
        """The pool if it was already built (never triggers discovery)."""
        with self._lock:
            return self._pool

    def active_pool(self) -> GpuPool | None:
        """The active pool, built from the factory on first use; None if none is active."""
        with self._lock:
            if self._pool is None and self._pool_factory is not None:
                self._pool = self._pool_factory()
            return self._pool

    # ------------------------------------------------------------------ leases

    def publish(self, trial_name: str, lease: GpuLease) -> None:
        with self._lock:
            self._leases[(trial_name, lease.role)] = lease

    def lookup(self, trial_name: str, role: Role) -> GpuLease | None:
        with self._lock:
            return self._leases.get((trial_name, role))

    def withdraw(self, trial_name: str, role: Role | None = None) -> list[GpuLease]:
        roles: tuple[Role, ...] = (role,) if role else ("agent", "verifier")
        with self._lock:
            return [
                lease
                for r in roles
                if (lease := self._leases.pop((trial_name, r), None)) is not None
            ]

    def published(self) -> dict[Key, GpuLease]:
        with self._lock:
            return dict(self._leases)

    def reset(self) -> None:
        with self._lock:
            self._leases.clear()
            self._pool = None
            self._pool_factory = None


_BROKER = GpuLeaseBroker()


def get_broker() -> GpuLeaseBroker:
    return _BROKER


@dataclass
class EnvironmentGpuSlot:
    """The GPU lease one environment runs under.

    `owned` is True when the environment acquired the lease itself (and so must
    release it in `stop()`); a lease published by `GpuSlotPlugin` is released by
    the plugin at `TrialEvent.END` / `CANCEL`.
    """

    lease: GpuLease
    owned: bool
    pool: GpuPool | None = None

    @property
    def gpu_ids(self) -> list[int]:
        return list(self.lease.gpu_indices)

    def env(self) -> dict[str, str]:
        """`CHAMBER_HOST_GPU` (+ UUIDs) for the sandbox env."""
        out = {"CHAMBER_HOST_GPU": ",".join(str(i) for i in self.lease.gpu_indices)}
        uuids = [u for u in self.lease.gpu_uuids if u]
        if uuids:
            out["CHAMBER_HOST_GPU_UUIDS"] = ",".join(uuids)
        out["CHAMBER_GPU_LEASE"] = self.lease.lease_id
        return out

    def stamp(self) -> dict[str, object]:
        return {**self.lease.stamp(), "owned_by": "environment" if self.owned else "plugin"}

    def release(self) -> bool:
        """Release an environment-owned lease (idempotent; safe from sync code)."""
        if not self.owned or self.pool is None:
            return False
        pool, self.pool = self.pool, None
        return pool.release_nowait(self.lease)


async def acquire_environment_slot(
    trial_name: str,
    request: GpuRequest,
    *,
    broker: GpuLeaseBroker | None = None,
    timeout_s: float | None = None,
) -> EnvironmentGpuSlot | None:
    """The published lease for `(trial_name, role)`, else a fresh one from the active pool.

    Returns None when the role needs no GPU or no pool is active.
    """
    broker = broker or get_broker()
    published = broker.lookup(trial_name, request.role)
    if published is not None and not published.empty:
        return EnvironmentGpuSlot(published, owned=False)
    if request.empty:
        return None
    pool = broker.active_pool()
    if pool is None:
        return None
    lease = await pool.acquire(
        trial_name, request.role, request.gpus, request.vram_gb, timeout_s=timeout_s
    )
    return EnvironmentGpuSlot(lease, owned=True, pool=pool)


__all__ = [
    "EnvironmentGpuSlot",
    "GpuLeaseBroker",
    "acquire_environment_slot",
    "get_broker",
]
