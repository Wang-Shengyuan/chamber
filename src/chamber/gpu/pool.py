"""`GpuPool`: VRAM-aware GPU admission control for concurrent trials.

The pool models a fixed set of host GPUs. Each `GpuDevice` has a capacity of
`total_vram_gb - reserved_vram_gb`, where `reserved_vram_gb` covers memory
other users already hold on a shared box (from `nvidia-smi` at discovery) plus
a headroom margin. A request is `gpus` devices with `vram_gb` *per device*;
`vram_gb == 0` with `gpus > 0` means the devices are taken exclusively.

`acquire()` places a request on GPUs with enough free VRAM (`spread`: most
free VRAM first; `pack`: best fit), or waits on an `asyncio.Condition` until a
`release()` frees enough. `acquire_many()` grants several role requests of one
trial atomically (all or nothing), so an agent lease can never sit waiting for
its own verifier's lease. Requests that can never fit fail immediately instead
of waiting forever.

Job-scoped leases (`acquire_job_lease()` / `release_job_lease()`, role
`policy`) are held across every trial of a job, e.g. by the managed policy
server of `chamber run --policy-model/--policy-serve-cmd`. A shared job lease
deducts its VRAM from the device the moment it is granted, so trial admission
already accounts for memory the policy has not allocated yet (no `nvidia-smi`
race while the model loads); an exclusive one removes its GPU(s) from trial
placement. "Can this request ever fit?" is answered against a pool that still
holds the job leases, so a trial that cannot fit beside the policy fails fast.

The pool's bookkeeping is guarded by a `threading.Lock`, so `snapshot()`,
`stats()` and `active_leases()` are safe from any thread; acquiring and
waking waiters happens on the event loop that owns the pool's condition.
"""

import asyncio
import contextlib
import dataclasses
import os
import shutil
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from chamber.sdk.subprocess_env import subprocess_env

Role = Literal["agent", "verifier", "policy"]
Scope = Literal["trial", "job"]
Placement = Literal["spread", "pack"]

GPU_IDS_ENV = "CHAMBER_GPU_IDS"
NVIDIA_SMI_QUERY = [
    "nvidia-smi",
    "--query-gpu=index,uuid,memory.total,memory.used",
    "--format=csv,noheader,nounits",
]
_EPS = 1e-9


class GpuPoolError(RuntimeError):
    """Base class for pool errors."""


class GpuRequestError(GpuPoolError, ValueError):
    """A request that this pool can never satisfy."""


class GpuAdmissionTimeout(GpuPoolError, TimeoutError):
    """No placement became available within `timeout_s`."""


class GpuDiscoveryError(GpuPoolError):
    """`nvidia-smi` is missing or its output could not be used."""


@dataclass(frozen=True)
class GpuDevice:
    index: int
    uuid: str | None
    total_vram_gb: float
    reserved_vram_gb: float = 0.0

    @property
    def capacity_gb(self) -> float:
        return max(0.0, self.total_vram_gb - self.reserved_vram_gb)


@dataclass(frozen=True)
class GpuRequest:
    role: Role
    gpus: int
    vram_gb: float = 0.0

    @property
    def empty(self) -> bool:
        return self.gpus == 0 and self.vram_gb == 0

    @property
    def exclusive(self) -> bool:
        return self.gpus > 0 and self.vram_gb == 0


@dataclass(frozen=True)
class GpuLease:
    lease_id: str
    trial_id: str
    role: Role
    gpu_indices: tuple[int, ...]
    vram_gb: float  # Per GPU; the device's whole capacity for exclusive requests.
    gpu_uuids: tuple[str | None, ...] = ()
    exclusive: bool = False
    granted_at: float = 0.0
    wait_s: float = 0.0
    scope: Scope = "trial"

    @property
    def empty(self) -> bool:
        return not self.gpu_indices

    @property
    def total_vram_gb(self) -> float:
        return self.vram_gb * len(self.gpu_indices)

    def stamp(self) -> dict[str, object]:
        return {
            "lease_id": self.lease_id,
            "trial_id": self.trial_id,
            "role": self.role,
            "gpu_indices": list(self.gpu_indices),
            "gpu_uuids": list(self.gpu_uuids),
            "vram_gb_per_gpu": self.vram_gb,
            "exclusive": self.exclusive,
            "scope": self.scope,
            "wait_s": round(self.wait_s, 3),
        }


@dataclass
class PoolStats:
    leases_granted: int = 0
    leases_released: int = 0
    empty_leases: int = 0
    peak_active_leases: int = 0
    peak_gpus_in_use: int = 0
    peak_vram_gb: float = 0.0
    wait_times_s: list[float] = field(default_factory=list)
    job_leases: list[dict[str, object]] = field(default_factory=list)

    def summary(self, active: int) -> dict[str, object]:
        waits = self.wait_times_s
        return {
            "leases_granted": self.leases_granted,
            "leases_released": self.leases_released,
            "empty_leases": self.empty_leases,
            "leaked_leases": active,
            "peak_active_leases": self.peak_active_leases,
            "peak_gpus_in_use": self.peak_gpus_in_use,
            "peak_vram_gb": round(self.peak_vram_gb, 3),
            "waited": sum(1 for w in waits if w > 0.01),
            "wait_s_mean": round(sum(waits) / len(waits), 3) if waits else 0.0,
            "wait_s_max": round(max(waits), 3) if waits else 0.0,
            "job_leases": [dict(j) for j in self.job_leases],
        }


def parse_gpu_ids(raw: str | Iterable[int] | None) -> list[int] | None:
    """`"5,7"` / `[5, 7]` -> `[5, 7]`; empty or None -> None."""
    if raw is None:
        return None
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.replace(" ", ",").split(",") if p.strip()]
        if not parts:
            return None
        try:
            ids = [int(p) for p in parts]
        except ValueError as exc:
            raise ValueError(f"GPU ids must be integers, got {raw!r}") from exc
    else:
        ids = [int(i) for i in raw]
    if any(i < 0 for i in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"GPU ids must be distinct non-negative integers, got {ids}")
    return ids or None


def parse_nvidia_smi(text: str) -> list[tuple[int, str | None, float, float]]:
    """Rows of `(index, uuid, total_gb, used_gb)` from the csv query (MiB -> GB)."""
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 4:
            raise GpuDiscoveryError(f"Unexpected nvidia-smi line: {line!r}")
        try:
            index = int(cols[0])
            total = float(cols[2]) / 1024
            used = float(cols[3]) / 1024
        except ValueError as exc:
            raise GpuDiscoveryError(f"Unexpected nvidia-smi line: {line!r}") from exc
        rows.append((index, cols[1] or None, total, used))
    return rows


def _run_nvidia_smi() -> str:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        raise GpuDiscoveryError("nvidia-smi not found; pass explicit GPU devices to GpuPool")
    try:
        proc = subprocess.run(
            [exe, *NVIDIA_SMI_QUERY[1:]],
            capture_output=True,
            text=True,
            timeout=30,
            env=subprocess_env(),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GpuDiscoveryError(f"nvidia-smi failed: {exc}") from exc
    if proc.returncode != 0:
        raise GpuDiscoveryError(f"nvidia-smi failed (rc={proc.returncode}): {proc.stderr}")
    return proc.stdout


def discover_devices(
    gpu_ids: Sequence[int] | str | None = None,
    *,
    headroom_gb: float = 1.0,
    max_vram_per_gpu_gb: float | None = None,
    query: Callable[[], str] = _run_nvidia_smi,
) -> list[GpuDevice]:
    """Live GPUs from `nvidia-smi`, honoring memory other users already hold.

    `gpu_ids` (else `$CHAMBER_GPU_IDS`) restricts the pool to those host
    indices. `max_vram_per_gpu_gb` caps what Chamber may use per card on a
    shared box.
    """
    ids = parse_gpu_ids(gpu_ids if gpu_ids is not None else os.environ.get(GPU_IDS_ENV))
    rows = {row[0]: row for row in parse_nvidia_smi(query())}
    if ids is None:
        ids = sorted(rows)
    missing = [i for i in ids if i not in rows]
    if missing:
        raise GpuDiscoveryError(f"GPU(s) {missing} not present; nvidia-smi lists {sorted(rows)}")
    devices = []
    for i in ids:
        index, gpu_uuid, total, used = rows[i]
        reserved = used + headroom_gb
        if max_vram_per_gpu_gb is not None:
            reserved = max(reserved, total - max_vram_per_gpu_gb)
        devices.append(GpuDevice(index, gpu_uuid, round(total, 3), round(min(reserved, total), 3)))
    return devices


class GpuPool:
    def __init__(
        self,
        devices: Iterable[GpuDevice],
        *,
        placement: Placement = "spread",
    ) -> None:
        self.devices: dict[int, GpuDevice] = {}
        for device in devices:
            if device.index in self.devices:
                raise ValueError(f"Duplicate GPU index {device.index}")
            self.devices[device.index] = device
        if placement not in ("spread", "pack"):
            raise ValueError(f"placement must be 'spread' or 'pack', got {placement!r}")
        self.placement: Placement = placement
        self._used: dict[int, float] = dict.fromkeys(self.devices, 0.0)
        self._holders: dict[int, set[str]] = {i: set() for i in self.devices}
        self._exclusive: set[int] = set()
        self._leases: dict[str, GpuLease] = {}
        self._state = threading.Lock()
        self._cond: asyncio.Condition | None = None
        self._cond_loop: asyncio.AbstractEventLoop | None = None
        self.stats = PoolStats()

    @classmethod
    def discover(
        cls,
        gpu_ids: Sequence[int] | str | None = None,
        *,
        headroom_gb: float = 1.0,
        max_vram_per_gpu_gb: float | None = None,
        placement: Placement = "spread",
        query: Callable[[], str] = _run_nvidia_smi,
    ) -> "GpuPool":
        return cls(
            discover_devices(
                gpu_ids,
                headroom_gb=headroom_gb,
                max_vram_per_gpu_gb=max_vram_per_gpu_gb,
                query=query,
            ),
            placement=placement,
        )

    # ------------------------------------------------------------------ introspection

    def free_gb(self, index: int) -> float:
        with self._state:
            return self._free(index)

    def _free(self, index: int) -> float:
        if index in self._exclusive:
            return 0.0
        return self.devices[index].capacity_gb - self._used[index]

    def active_leases(self) -> list[GpuLease]:
        with self._state:
            return list(self._leases.values())

    def get(self, lease_id: str) -> GpuLease | None:
        with self._state:
            return self._leases.get(lease_id)

    def snapshot(self) -> dict[int, dict[str, object]]:
        with self._state:
            return {
                i: {
                    "uuid": d.uuid,
                    "capacity_gb": round(d.capacity_gb, 3),
                    "used_gb": round(self._used[i], 3),
                    "exclusive": i in self._exclusive,
                    "holders": sorted(self._holders[i]),
                }
                for i, d in self.devices.items()
            }

    def summary(self) -> dict[str, object]:
        with self._state:
            out = self.stats.summary(active=len(self._leases))
            out["devices"] = {
                i: {"uuid": d.uuid, "capacity_gb": round(d.capacity_gb, 3)}
                for i, d in self.devices.items()
            }
            out["placement"] = self.placement
            return out

    # ------------------------------------------------------------------ placement

    def _validate(self, req: GpuRequest) -> None:
        if req.gpus < 0 or req.vram_gb < 0:
            raise GpuRequestError(f"Negative GPU request: {req}")
        if req.vram_gb > 0 and req.gpus == 0:
            raise GpuRequestError(f"vram_gb={req.vram_gb} needs gpus >= 1")
        if req.empty:
            return
        if req.gpus > len(self.devices):
            raise GpuRequestError(
                f"{req.role} needs {req.gpus} GPU(s); the pool has {len(self.devices)} "
                f"({sorted(self.devices)})"
            )
        fits = [d for d in self.devices.values() if d.capacity_gb + _EPS >= req.vram_gb]
        if len(fits) < req.gpus:
            caps = {i: round(d.capacity_gb, 2) for i, d in self.devices.items()}
            raise GpuRequestError(
                f"{req.role} needs {req.gpus} GPU(s) x {req.vram_gb} GB; usable capacity "
                f"per GPU is {caps} GB"
            )

    def _place_one(
        self, req: GpuRequest, used: dict[int, float], excl: set[int], holders: dict[int, set[str]]
    ) -> tuple[int, ...] | None:
        def free(i: int) -> float:
            return 0.0 if i in excl else self.devices[i].capacity_gb - used[i]

        if req.exclusive:
            candidates = [i for i in self.devices if i not in excl and not holders[i]]
            candidates.sort(key=lambda i: (-self.devices[i].capacity_gb, i))
        else:
            candidates = [i for i in self.devices if free(i) + _EPS >= req.vram_gb]
            if self.placement == "pack":
                candidates.sort(key=lambda i: (free(i), i))
            else:
                candidates.sort(key=lambda i: (-free(i), i))
        if len(candidates) < req.gpus:
            return None
        return tuple(sorted(candidates[: req.gpus]))

    def _try_place(self, reqs: Sequence[GpuRequest]) -> list[tuple[int, ...]] | None:
        """Placement for every request together, or None. Caller holds `_state`."""
        used = dict(self._used)
        excl = set(self._exclusive)
        holders = {i: set(h) for i, h in self._holders.items()}
        placed: list[tuple[int, ...]] = []
        for n, req in enumerate(reqs):
            if req.empty:
                placed.append(())
                continue
            indices = self._place_one(req, used, excl, holders)
            if indices is None:
                return None
            for i in indices:
                holders[i].add(f"pending-{n}")
                if req.exclusive:
                    excl.add(i)
                else:
                    used[i] += req.vram_gb
            placed.append(indices)
        return placed

    def _commit(
        self, trial_id: str, reqs: Sequence[GpuRequest], placed: list[tuple[int, ...]], wait: float
    ) -> list[GpuLease]:
        leases = []
        now = time.monotonic()
        for req, indices in zip(reqs, placed, strict=True):
            lease_id = uuid.uuid4().hex[:12]
            if req.empty:
                self.stats.empty_leases += 1
                leases.append(
                    GpuLease(lease_id, trial_id, req.role, (), 0.0, granted_at=now, wait_s=wait)
                )
                continue
            vram = req.vram_gb
            if req.exclusive:
                vram = min(self.devices[i].capacity_gb for i in indices)
            for i in indices:
                self._holders[i].add(lease_id)
                if req.exclusive:
                    self._exclusive.add(i)
                else:
                    self._used[i] += vram
            lease = GpuLease(
                lease_id=lease_id,
                trial_id=trial_id,
                role=req.role,
                gpu_indices=indices,
                vram_gb=vram,
                gpu_uuids=tuple(self.devices[i].uuid for i in indices),
                exclusive=req.exclusive,
                granted_at=now,
                wait_s=wait,
            )
            self._leases[lease_id] = lease
            self.stats.leases_granted += 1
            self.stats.wait_times_s.append(wait)
            leases.append(lease)
        self._update_peaks()
        return leases

    def _update_peaks(self) -> None:
        in_use = [i for i, h in self._holders.items() if h]
        vram = sum(lease.total_vram_gb for lease in self._leases.values())
        s = self.stats
        s.peak_active_leases = max(s.peak_active_leases, len(self._leases))
        s.peak_gpus_in_use = max(s.peak_gpus_in_use, len(in_use))
        s.peak_vram_gb = max(s.peak_vram_gb, vram)

    # ------------------------------------------------------------------ acquire / release

    def _condition(self) -> asyncio.Condition:
        loop = asyncio.get_running_loop()
        if self._cond is None or self._cond_loop is not loop:
            self._cond = asyncio.Condition()
            self._cond_loop = loop
        return self._cond

    def try_acquire(
        self,
        trial_id: str,
        request: GpuRequest,
        *,
        target_utilization: float = 1.0,
        available_gb: dict[int, float] | None = None,
    ) -> GpuLease | None:
        """Atomically lease within a utilization target, or let the caller evict and retry."""
        if not 0 < target_utilization <= 1:
            raise ValueError("target_utilization must be in (0, 1]")
        self._validate(request)
        with self._state:
            used = {
                i: self._used[i] + (1 - target_utilization) * d.total_vram_gb
                for i, d in self.devices.items()
            }
            if available_gb is not None:
                for i, device in self.devices.items():
                    used[i] = max(used[i], device.capacity_gb - available_gb[i])
            indices = self._place_one(request, used, self._exclusive, self._holders)
            if indices is None:
                return None
            return self._commit(trial_id, [request], [indices], 0.0)[0]

    async def acquire(
        self,
        trial_id: str,
        role: Role,
        gpus: int,
        vram_gb: float = 0.0,
        timeout_s: float | None = None,
    ) -> GpuLease:
        [lease] = await self.acquire_many(trial_id, [GpuRequest(role, gpus, vram_gb)], timeout_s)
        return lease

    async def acquire_many(
        self,
        trial_id: str,
        requests: Sequence[GpuRequest],
        timeout_s: float | None = None,
    ) -> list[GpuLease]:
        """Grant every request together (all or nothing), waiting until they fit."""
        reqs = list(requests)
        for req in reqs:
            self._validate(req)
        start = time.monotonic()
        if all(req.empty for req in reqs):
            with self._state:
                return self._commit(trial_id, reqs, [()] * len(reqs), 0.0)
        with self._state:
            placed = self._try_place(reqs)
            if placed is not None:
                return self._commit(trial_id, reqs, placed, 0.0)
        # Every request fits an empty pool on its own, but together (or beside the
        # job-scoped leases, which no trial will ever release) they may not.
        with self._state:
            possible = self._fits_beside_job_leases(reqs)
        if not possible:
            job = [lease.stamp() for lease in self._leases.values() if lease.scope == "job"]
            raise GpuRequestError(
                f"{trial_id}: requests {reqs} cannot fit this pool together"
                + (f" beside the job-level lease(s) {job}" if job else "")
            )
        cond = self._condition()
        result: list[GpuLease] = []

        def ready() -> bool:
            with self._state:
                placed = self._try_place(reqs)
                if placed is None:
                    return False
                result.extend(self._commit(trial_id, reqs, placed, time.monotonic() - start))
                return True

        try:
            async with cond:
                await asyncio.wait_for(cond.wait_for(ready), timeout=timeout_s)
        except TimeoutError as exc:
            if result:  # Granted at the deadline: honor it.
                return result
            raise GpuAdmissionTimeout(
                f"{trial_id}: no GPU placement for {reqs} within {timeout_s}s"
            ) from exc
        except BaseException:
            # Cancelled after the grant but before returning: give it back.
            for lease in result:
                self.release_nowait(lease)
            raise
        return result

    def _fits_beside_job_leases(self, reqs: Sequence[GpuRequest]) -> bool:
        """Whether `reqs` fit a pool holding only the job-scoped leases. Caller holds `_state`."""
        saved = (self._used, self._exclusive, self._holders)
        used = dict.fromkeys(self.devices, 0.0)
        excl: set[int] = set()
        holders: dict[int, set[str]] = {i: set() for i in self.devices}
        for lease in self._leases.values():
            if lease.scope != "job":
                continue
            for i in lease.gpu_indices:
                holders[i].add(lease.lease_id)
                if lease.exclusive:
                    excl.add(i)
                else:
                    used[i] += lease.vram_gb
        self._used, self._exclusive, self._holders = used, excl, holders
        try:
            return self._try_place(reqs) is not None
        finally:
            self._used, self._exclusive, self._holders = saved

    # ------------------------------------------------------------------ job-scoped leases

    async def acquire_job_lease(
        self,
        job_id: str,
        gpus: int,
        vram_gb: float = 0.0,
        *,
        exclusive: bool = False,
        role: Role = "policy",
        timeout_s: float | None = None,
    ) -> GpuLease:
        """A lease held for a whole job (e.g. a managed policy server), not one trial.

        `exclusive=True` takes `gpus` whole devices (trials are placed on the
        others); otherwise `vram_gb` per GPU is deducted from shared devices
        immediately, before the holder has allocated anything.
        """
        if gpus < 1:
            raise GpuRequestError(f"job lease {job_id!r} needs gpus >= 1, got {gpus}")
        if not exclusive and vram_gb <= 0:
            raise GpuRequestError(
                f"shared job lease {job_id!r} needs vram_gb > 0 (or exclusive=True)"
            )
        req = GpuRequest(role, gpus, 0.0 if exclusive else float(vram_gb))
        [lease] = await self.acquire_many(job_id, [req], timeout_s=timeout_s)
        with self._state:
            lease = dataclasses.replace(lease, scope="job")
            self._leases[lease.lease_id] = lease
            self.stats.job_leases.append(
                {**lease.stamp(), "granted_at": time.time(), "released_at": None}
            )
        return lease

    async def release_job_lease(self, lease: "str | GpuLease | None") -> bool:
        """Release a job-scoped lease (idempotent) and record when it was released."""
        if lease is None:
            return False
        lease_id = lease if isinstance(lease, str) else lease.lease_id
        released = await self.release(lease_id)
        if released:
            with self._state:
                for entry in self.stats.job_leases:
                    if entry["lease_id"] == lease_id and entry["released_at"] is None:
                        entry["released_at"] = time.time()
        return released

    def job_leases(self) -> list[GpuLease]:
        with self._state:
            return [lease for lease in self._leases.values() if lease.scope == "job"]

    def _release_locked(self, lease_id: str) -> GpuLease | None:
        with self._state:
            lease = self._leases.pop(lease_id, None)
            if lease is None:
                return None
            for i in lease.gpu_indices:
                self._holders[i].discard(lease_id)
                if lease.exclusive:
                    self._exclusive.discard(i)
                else:
                    self._used[i] = max(0.0, self._used[i] - lease.vram_gb)
            self.stats.leases_released += 1
            return lease

    async def release(self, lease: "str | GpuLease | None") -> bool:
        """Return a lease to the pool (idempotent) and wake waiters. True if it was held."""
        if lease is None:
            return False
        lease_id = lease if isinstance(lease, str) else lease.lease_id
        released = self._release_locked(lease_id) is not None
        if released:
            await self._notify()
        return released

    def release_nowait(self, lease: "str | GpuLease | None") -> bool:
        """`release()` for sync/other-thread callers; waiters are woken on their loop."""
        if lease is None:
            return False
        lease_id = lease if isinstance(lease, str) else lease.lease_id
        released = self._release_locked(lease_id) is not None
        loop = self._cond_loop
        if released and loop is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                running = asyncio.get_running_loop()
                if running is loop:
                    loop.create_task(self._notify())
                    return released
            with contextlib.suppress(RuntimeError):
                asyncio.run_coroutine_threadsafe(self._notify(), loop)
        return released

    async def resize(self, lease: "str | GpuLease", vram_gb: float) -> GpuLease:
        """The held shared `lease` with `vram_gb` per GPU instead (same id, same GPUs).

        Records what its holder measured it really uses: growing it may leave a GPU with
        less free VRAM than zero (the memory is already allocated; new requests then wait),
        shrinking it wakes waiters. Exclusive and released leases are refused."""
        lease_id = lease if isinstance(lease, str) else lease.lease_id
        if vram_gb < 0:
            raise GpuRequestError(f"vram_gb must be >= 0, got {vram_gb}")
        with self._state:
            held = self._leases.get(lease_id)
            if held is None:
                raise GpuPoolError(f"lease {lease_id} is not held")
            if held.exclusive or held.empty:
                raise GpuRequestError(f"lease {lease_id} is exclusive or empty: not resizable")
            for i in held.gpu_indices:
                self._used[i] = max(0.0, self._used[i] + vram_gb - held.vram_gb)
            resized = dataclasses.replace(held, vram_gb=vram_gb)
            self._leases[lease_id] = resized
            self._update_peaks()
        if vram_gb < held.vram_gb:
            await self._notify()
        return resized

    async def _notify(self) -> None:
        cond = self._cond
        if cond is None or self._cond_loop is not asyncio.get_running_loop():
            return
        async with cond:
            cond.notify_all()


__all__ = [
    "GPU_IDS_ENV",
    "GpuAdmissionTimeout",
    "GpuDevice",
    "GpuDiscoveryError",
    "GpuLease",
    "GpuPool",
    "GpuPoolError",
    "GpuRequest",
    "GpuRequestError",
    "Placement",
    "PoolStats",
    "Role",
    "Scope",
    "discover_devices",
    "parse_gpu_ids",
    "parse_nvidia_smi",
]
