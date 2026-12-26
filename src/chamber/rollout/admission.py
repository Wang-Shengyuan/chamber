"""Linux worker attribution and pre-boot admission. All sizes in GiB."""

import asyncio
import contextlib
import ctypes as c
import math
import os
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NamedTuple

from chamber.gpu.pool import GpuLease
from chamber.rollout.packing import available_ram_gb
from chamber.rollout.worker_group import WorkerTelemetry


class CapacityError(RuntimeError):
    def __init__(self, capacity):
        self.capacity = capacity
        super().__init__(capacity["dimension"])


class _Process(c.Structure):
    _fields_ = [
        ("pid", c.c_uint),
        ("used", c.c_uint64),
        ("gpu_instance", c.c_uint),
        ("compute_instance", c.c_uint),
    ]


def _check(status):
    if status:
        raise OSError(f"NVML status {status}")


def _allocations(query, handle):
    size = 32
    while True:
        procs = (_Process * size)()
        count = c.c_uint(size)
        status = query(handle, c.byref(count), procs)
        if status != 7:  # NVML_ERROR_INSUFFICIENT_SIZE
            _check(status)
            return {
                p.pid: p.used / 2**30 if p.used != 2**64 - 1 else None for p in procs[: count.value]
            }
        size = max(2 * size, count.value)


def _pid_namespace(entry):
    try:
        return os.readlink(entry / "ns/pid")
    except OSError:
        return None


def _root_ids(proc, roots, parents):
    """Return procfs PID -> local worker PID, and whether procfs uses host IDs."""
    # Linux PROC_PID_INIT_INO. NSpid starts at the procfs mount's namespace,
    # which need not be the host. Even numeric matches can be unrelated there.
    initial = "pid:[4026531836]"
    own = _pid_namespace(proc / "self")
    if own == initial or _pid_namespace(proc / "1") != initial:
        return {pid: pid for pid in roots}, own == initial

    # Host procfs mounted inside a PID namespace. Different containers can
    # have the same inner PID, so also require the launcher's namespace.
    mapped = {}
    for pid in parents:
        entry = proc / str(pid)
        if own and _pid_namespace(entry) == own:
            with contextlib.suppress(OSError, IndexError, ValueError):
                for line in (entry / "status").read_bytes().splitlines():
                    if line.startswith(b"NSpid:"):
                        ids = list(map(int, line.split()[1:]))
                        if len(ids) > 1 and ids[0] == pid and ids[-1] in roots:
                            mapped[pid] = ids[-1]
                        break
    return mapped, True


def _trees(roots, proc=Path("/proc")):
    """Map each worker descendant to its root, ignoring unrelated /proc races."""
    parents, rss = {}, {}
    page = os.sysconf("SC_PAGE_SIZE") / 2**30
    if roots:
        for entry in proc.iterdir():
            if not entry.name.isdecimal():
                continue
            with contextlib.suppress(OSError, IndexError, ValueError):
                stat = (entry / "stat").read_bytes().rsplit(b")", 1)[1].split()
                pid = int(entry.name)
                parents[pid], rss[pid] = int(stat[1]), int(stat[21]) * page
    mapped, host = _root_ids(proc, roots, parents)
    trees = {pid: set() for pid in roots}
    for pid in parents:
        ancestor = pid
        seen = set()
        while ancestor in parents and ancestor not in seen:
            if ancestor in mapped:
                trees[mapped[ancestor]].add(pid)
                break
            seen.add(ancestor)
            ancestor = parents[ancestor]
    return trees, rss, host


class _Device(NamedTuple):
    used: float
    allocations: dict[int, float | None]

    def isolated_pid(self, baseline, previous):
        """Only accept one persistent allocation explaining the entire change."""
        if len(self.allocations) != 1:
            return None
        pid, size = next(iter(self.allocations.items()))
        if size is None or previous not in (None, pid) or self.used != baseline + size:
            return None
        return pid


class _Sample(NamedTuple):
    ram: float
    free: dict[int, float]
    usage: dict[int, tuple[float, dict[int, float]]]
    unmapped: dict[int, _Device] | None = None


def snapshot(devices, roots, *, proc=Path("/proc")):
    trees, rss, host = _trees(roots, proc)
    free, allocations, unmapped = {}, {}, {}
    if devices:
        lib = c.CDLL("libnvidia-ml.so.1")
        _check(lib.nvmlInit_v2())
        try:
            for i in devices:
                handle = c.c_void_p()
                _check(lib.nvmlDeviceGetHandleByIndex_v2(i, c.byref(handle)))
                # Graphics and compute lists can contain the same PID.
                by_pid = {}
                for kind in ("Graphics", "Compute"):
                    query = getattr(lib, f"nvmlDeviceGet{kind}RunningProcesses_v3")
                    for pid, size in _allocations(query, handle).items():
                        prior = by_pid.get(pid, 0)
                        by_pid[pid] = None if size is None or prior is None else max(size, prior)
                mem = (c.c_uint64 * 3)()
                _check(lib.nvmlDeviceGetMemoryInfo(handle, c.byref(mem)))
                free[i] = mem[1] / 2**30
                visible = not roots or by_pid.keys() <= rss.keys()
                if host and visible and None not in by_pid.values():
                    allocations[i] = by_pid
                else:
                    unmapped[i] = _Device((mem[0] - mem[1]) / 2**30, by_pid)
        finally:
            lib.nvmlShutdown()
    usage = {
        root: (
            sum(rss[p] for p in tree),
            {i: sum(by_pid.get(p, 0) for p in tree) for i, by_pid in allocations.items()},
        )
        for root, tree in trees.items()
    }
    return _Sample(available_ram_gb(), free, usage, unmapped)


@dataclass
class Budget:
    declared_gb: float
    ram_gb: float
    peak_vram_gb: float = 0
    peak_rss_gb: float = 0
    calibrated_gb: float | None = None
    calibration_status: str = "pending"

    @property
    def vram(self):
        return self.calibrated_gb or self.declared_gb

    def observe(self, rss, vram, *, ready):
        self.peak_rss_gb = max(self.peak_rss_gb, rss)
        self.ram_gb = max(self.ram_gb, rss * 1.15)
        self.peak_vram_gb = max(self.peak_vram_gb, vram)
        # Only successful, attributed resets can lower a declaration. Keep
        # at least 256 MiB extra and never lower a calibrated high-water mark.
        peak = self.peak_vram_gb
        if self.declared_gb and (vram > self.vram or (ready and vram >= 0.25)):
            self.calibrated_gb = max(self.calibrated_gb or 0, 1.15 * peak, peak + 0.25)


@dataclass(frozen=True)
class AdmissionOutcome:
    status: Literal[
        "admitted", "telemetry_unavailable", "insufficient_capacity", "impossible_request"
    ]
    capacity: dict[str, Any] | None = None
    free: dict[int, float] | None = None
    version: int = 0
    lease: GpuLease | None = None


class LiveAdmission:
    """Track workers from before start() through close(), including in-flight boots."""

    def __init__(self, ram_gb, calibrate=False, reader=snapshot, *, vram_headroom_gb: float = 1.0):
        if not math.isfinite(ram_gb) or ram_gb <= 0:
            raise ValueError("per_episode_ram_gb must be finite and positive")
        if not math.isfinite(vram_headroom_gb) or vram_headroom_gb < 0:
            raise ValueError("vram_headroom_gb must be finite and nonnegative")
        self.vram_headroom_gb = vram_headroom_gb
        self.ram_gb, self.calibrate, self.reader = ram_gb, calibrate, reader
        self.workers = {}
        self.version = 0
        self.budgets = {}
        self.limit = None
        self.monitor = None
        self.lock = asyncio.Lock()
        self._probes = {}
        self._unmapped = {}

    def budget(self, pool):
        return self.budgets.setdefault(pool, Budget(pool.vram_per_worker_gb, self.ram_gb))

    def boot_vram(self, pool):
        """An isolated upper bound cannot authorize sharing at a reduced budget."""
        budget = self.budget(pool)
        return max(budget.declared_gb, budget.vram) if self._unmapped else budget.vram

    def reserve(self, pool, lease):
        """Charge the full budget before leaving the admission lock."""
        self.version += 1
        self.workers[lease.lease_id] = (pool, None, lease)

    def bind(self, pool, worker, lease):
        self.version += 1
        self.workers[lease.lease_id] = (pool, worker, lease)
        if self.calibrate and self.monitor is None:
            self.monitor = asyncio.create_task(self._monitor(pool.gpu_pool))

    def rollback_unbound(self, lease: GpuLease) -> bool:
        current = self.workers.get(lease.lease_id)
        return current is not None and current[1] is None and self.release(lease)

    def release(self, lease: GpuLease) -> bool:
        if self.workers.pop(lease.lease_id, None) is None:
            return False
        for gpu in lease.gpu_indices:
            self._probes.pop(gpu, None)
        self.version += 1
        return True

    async def _monitor(self, gpus):
        while True:
            with contextlib.suppress(CapacityError):
                await self.sample(gpus)
            await asyncio.sleep(0.5)

    async def close(self):
        if self.monitor:
            self.monitor.cancel()
            await asyncio.gather(self.monitor, return_exceptions=True)
        if self.workers:
            raise RuntimeError("worker accounting still active during admission shutdown")

    def _identities(self) -> dict[str, WorkerTelemetry]:
        result = {}
        for key, (pool, worker, _) in self.workers.items():
            if worker is not None and (sample := pool.telemetry(worker.worker_id, key)):
                result[key] = sample
        return result

    def _probe_bounds(self, gpus):
        """An isolated card's entire usage bounds the worker. Never credit an inferred PID."""
        holders = Counter(i for lease in gpus.active_leases() for i in lease.gpu_indices)
        bounds = {}
        for i in self._probes.keys() - self._unmapped.keys():
            del self._probes[i]
        for i, device in self._unmapped.items():
            used, allocations = device
            if not holders[i] and not allocations:
                self._probes[i] = (used, None)
                bounds[i] = (0, "unmapped_no_process")
                continue
            baseline, previous = self._probes.get(i, (None, None))
            if holders[i] != 1 or len(allocations) > 1:
                reason = "unmapped_shared_gpu"
            elif baseline is None:
                reason = "unmapped_no_clean_baseline"
            elif not allocations and previous is None and used == baseline:
                bounds[i] = (0, "unmapped_no_process")
                continue
            elif (pid := device.isolated_pid(baseline, previous)) is not None:
                self._probes[i] = (baseline, pid)
                bounds[i] = (
                    (used, "isolated_device_bound")
                    if used - baseline >= 0.25
                    else (0, "below_threshold")
                )
                continue
            else:
                reason = "unmapped_inconsistent"
            # Any noise invalidates this probe until another idle sample.
            self._probes.pop(i, None)
            bounds[i] = (0, reason)
        return bounds

    async def _calibrate(self, samples, usage, gpus):
        ready = set()
        unmapped = self._unmapped
        bounds = self._probe_bounds(gpus) if unmapped or self._probes else {}
        fallback = {}
        for key, sample in samples.items():
            if key not in self.workers:
                continue
            pool, _, lease = self.workers[key]
            if sample != pool.telemetry(sample.worker_id, key):
                continue
            rss, used = usage.get(sample.pid, (0, {}))
            vram = max((used.get(i, 0) for i in lease.gpu_indices), default=0)
            budget = self.budget(pool)
            status = "pid" if vram else "no_pid_match"
            if not unmapped.keys().isdisjoint(lease.gpu_indices):
                if len(lease.gpu_indices) == 1 and rss:
                    vram, status = bounds[lease.gpu_indices[0]]
                if not vram or len(lease.gpu_indices) > 1:
                    fallback[pool] = status if len(lease.gpu_indices) == 1 else "multi_gpu"
            elif lease.gpu_indices and sample.reset_completed and not vram:
                fallback[pool] = status
            if sample.reset_completed and len(lease.gpu_indices) == 1 and vram >= 0.25:
                ready.add(key)
            budget.observe(rss, vram, ready=key in ready)
            if vram and not sample.reset_completed:
                status = "awaiting_reset"
            elif vram and key not in ready:
                status = "multi_gpu" if len(lease.gpu_indices) > 1 else "below_threshold"
            budget.calibration_status = status

        for pool, reason in fallback.items():
            budget = self.budget(pool)
            budget.calibration_status = reason
            if budget.vram < budget.declared_gb:
                budget.calibrated_gb = None

        for key, sample in samples.items():
            current = self.workers.get(key)
            if current is None:
                continue
            pool, worker, lease = current
            target = self.budget(pool).vram
            if lease.empty or lease.exclusive or target == lease.vram_gb:
                continue
            if target < lease.vram_gb and key not in ready:
                continue
            resized = await pool.resize_worker(sample, target)
            if resized and self.workers.get(key) is current:
                self.version += 1
                self.workers[key] = (pool, worker, resized)

    async def sample(self, gpus):
        async with self.lock:
            before = self._identities()
            roots = {sample.pid for sample in before.values()} - {None}
            start = time.monotonic()
            try:
                reading = await asyncio.wait_for(
                    asyncio.to_thread(self.reader, tuple(gpus.devices), roots), 5
                )
                ram, free, usage, unmapped = _Sample(*reading)
                if (
                    ram is None
                    or not math.isfinite(ram)
                    or time.monotonic() - start > 5
                    or any(i not in free or not math.isfinite(free[i]) for i in gpus.devices)
                ):
                    raise OSError("incomplete telemetry")
            except (OSError, AttributeError, TimeoutError) as exc:
                self._probes.clear()
                raise CapacityError({"dimension": "telemetry"}) from exc
            ram *= 0.85
            free = {i: value - self.vram_headroom_gb for i, value in free.items()}
            self._unmapped = unmapped or {}
            if self.calibrate:
                await self._calibrate(before, usage, gpus)
            after = self._identities()
            for key, (pool, _, lease) in self.workers.items():
                sample = before.get(key)
                rss, used = (
                    usage.get(sample.pid, (0, {}))
                    if sample and sample == after.get(key)
                    else (0, {})
                )
                budget = self.budget(pool)
                ram -= max(0, budget.ram_gb - rss)
                for i in lease.gpu_indices:
                    reserved = max(lease.vram_gb, budget.vram)
                    if i in self._unmapped:
                        reserved = max(reserved, budget.declared_gb)
                    free[i] -= max(0, reserved - used.get(i, 0))
            return ram, free

    async def available(self, pool) -> AdmissionOutcome:
        try:
            ram, free = await self.sample(pool.gpu_pool)
        except CapacityError as exc:
            return AdmissionOutcome("telemetry_unavailable", exc.capacity, version=self.version)
        budget = self.budget(pool)
        if ram < budget.ram_gb:
            return AdmissionOutcome(
                "insufficient_capacity",
                dict(dimension="ram", available_gb=ram, required_gb=budget.ram_gb),
                free=free,
                version=self.version,
            )
        return AdmissionOutcome("admitted", free=free, version=self.version)

    def summary(self):
        return {
            "calibrate_vram": self.calibrate,
            "capacity": self.limit,
            "worker_budgets": {
                p.spec.name: {**vars(b), "vram_gb": b.vram, "boot_vram_gb": self.boot_vram(p)}
                for p, b in self.budgets.items()
            },
        }
