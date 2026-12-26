"""`auto_pack_plan`: fill GPUs with simulator workers up to a VRAM target, without OOM.

Pure arithmetic over the `GpuPool`'s live free VRAM (which already deducts other users'
memory found at discovery and every held lease) and the worker's declared demand:

* Per GPU, the budget is `target_vram_utilization * total - in use - policy_reserved_gb`
  (`policy_reserved_gb` only in `collocated` topology, where the policy shares every
  simulator GPU; in `disaggregated` topology the policy GPUs take no workers at all).
* A single-env worker needs `vram_gb + per_worker_headroom_gb`; a GPU takes
  `floor(budget / need)` of them.
* A vectorized worker (`spec.max_envs > 1`) costs `vram_gb` for its first env plus
  `vram_per_env_gb` per extra env. `num_envs` is the largest count every simulator GPU
  can host in one worker; when the per-env cost is unknown it stays the spec's own
  `num_envs` (never a silent jump to `max_envs`, which could OOM). Then as many such
  workers as fit are placed per GPU.
* CPU-only workers (no VRAM demand) are not GPU-bound: `cpu_workers` of them (default
  `default_cpu_workers()`, half the host's cores).

`PackingDecision` records the result: workers per GPU, total lanes (workers x envs),
planned VRAM and estimated utilization per GPU, and the headroom left.
"""

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from chamber.gpu.pool import GpuDevice, GpuPool
from chamber.rollout.protocol import TOPOLOGY_MODES, RolloutError, TopologyMode


@dataclass(frozen=True)
class PackingDecision:
    topology: str
    sim_gpus: tuple[int, ...]
    policy_gpus: tuple[int, ...]
    workers_per_gpu: dict[int, int]
    num_envs: int
    total_workers: int
    total_lanes: int
    vram_per_worker_gb: float
    budget_gb: dict[int, float]
    planned_vram_gb: dict[int, float]
    estimated_vram_utilization_pct: float
    per_gpu_utilization_pct: dict[int, float]
    reserved_headroom_gb: float
    target_vram_utilization: float
    policy_reserved_gb: float
    notes: tuple[str, ...] = field(default_factory=tuple)
    per_worker_headroom_gb: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["notes"] = list(self.notes)
        return out


def default_cpu_workers() -> int:
    """CPU-only workers a host runs by default: half its cores (at least one)."""
    return max(1, (os.cpu_count() or 2) // 2)


def available_ram_gb() -> float | None:
    """Available host RAM in GiB, bounded by the remaining cgroup v2 allowance."""
    limits = []
    try:
        limit = int(Path("/sys/fs/cgroup/memory.max").read_text())
        current = int(Path("/sys/fs/cgroup/memory.current").read_text())
        limits.append(max(0, limit - current))
    except ValueError:  # Unlimited ("max") cgroup.
        pass
    except OSError:
        try:
            root = Path("/sys/fs/cgroup/memory")
            limit = int((root / "memory.limit_in_bytes").read_text())
            current = int((root / "memory.usage_in_bytes").read_text())
            if limit < 2**60:
                limits.append(max(0, limit - current))
        except (OSError, ValueError):
            pass
    try:
        lines = Path("/proc/meminfo").read_text().splitlines()
        available = next(line for line in lines if line.startswith("MemAvailable:"))
        limits.append(int(available.split()[1]) * 1024)
    except (OSError, ValueError, StopIteration, IndexError):
        try:
            pages = os.sysconf("SC_AVPHYS_PAGES")
            if pages >= 0:
                limits.append(pages * os.sysconf("SC_PAGE_SIZE"))
        except (AttributeError, OSError, ValueError):
            pass
    return min(limits) / 2**30 if limits else None


def host_worker_limit(per_episode_ram_gb: float) -> int:
    """Leave 15% of available RAM free for the OS and transient allocations."""
    if not math.isfinite(per_episode_ram_gb) or per_episode_ram_gb <= 0:
        raise ValueError("per_episode_ram_gb must be finite and positive")
    available = available_ram_gb()
    if available is None:
        return 1
    workers = int(0.85 * available / per_episode_ram_gb)
    if not workers:
        raise RolloutError(
            f"Insufficient RAM: {available:.2f} GiB available, "
            f"{per_episode_ram_gb:g} GiB per episode plus 15% headroom"
        )
    return min(default_cpu_workers(), workers)


def _devices(pool: GpuPool | Sequence[GpuDevice]) -> tuple[list[GpuDevice], dict[int, float]]:
    """Devices and their live free VRAM (a bare device list counts as an empty pool)."""
    if isinstance(pool, GpuPool):
        devices = list(pool.devices.values())
        return devices, {d.index: pool.free_gb(d.index) for d in devices}
    devices = list(pool)
    return devices, {d.index: d.capacity_gb for d in devices}


def split_gpus(
    indices: Sequence[int],
    topology: TopologyMode,
    sim_gpus: Sequence[int] | None = None,
    policy_gpus: Sequence[int] | None = None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """`(simulator GPUs, policy GPUs)`; collocated shares them, disaggregated splits them."""
    if topology not in TOPOLOGY_MODES:
        raise ValueError(f"topology must be one of {TOPOLOGY_MODES}, got {topology!r}")
    known = list(indices)
    for name, ids in (("sim_gpus", sim_gpus), ("policy_gpus", policy_gpus)):
        unknown = sorted(set(ids or ()) - set(known))
        if unknown:
            raise ValueError(f"{name} {unknown} are not in the pool ({known})")
    if topology == "collocated":
        sim = tuple(sim_gpus) if sim_gpus else tuple(known)
        return sim, tuple(policy_gpus) if policy_gpus else sim
    if policy_gpus:
        policy = tuple(policy_gpus)
        sim = tuple(sim_gpus) if sim_gpus else tuple(i for i in known if i not in policy)
    elif sim_gpus:
        sim = tuple(sim_gpus)
        policy = tuple(i for i in known if i not in sim)
    else:
        if len(known) < 2:
            raise ValueError("disaggregated topology needs >= 2 GPUs (or explicit sim/policy GPUs)")
        policy, sim = (known[-1],), tuple(known[:-1])
    if set(sim) & set(policy):
        raise ValueError(f"disaggregated sim GPUs {sim} and policy GPUs {policy} overlap")
    if not sim:
        raise ValueError("disaggregated topology left no simulator GPU")
    return sim, policy


def auto_pack_plan(
    gpu_pool: GpuPool | Sequence[GpuDevice],
    spec: Any,
    *,
    topology: TopologyMode = "collocated",
    target_vram_utilization: float = 0.85,
    policy_reserved_gb: float = 0.0,
    per_worker_headroom_gb: float = 0.5,
    sim_gpus: Sequence[int] | None = None,
    policy_gpus: Sequence[int] | None = None,
    max_workers: int | None = None,
    budget_fraction: float = 1.0,
    cpu_workers: int | None = None,
) -> PackingDecision:
    """How many workers of `spec` (a `WorkerSpec`) to boot where (see the module docstring).

    `budget_fraction` scales the available budget on each GPU.
    """
    if not 0.0 < target_vram_utilization <= 1.0:
        raise ValueError(
            f"target_vram_utilization must be in (0, 1], got {target_vram_utilization}"
        )
    if not 0.0 < budget_fraction <= 1.0:
        raise ValueError(f"budget_fraction must be in (0, 1], got {budget_fraction}")
    devices, free = _devices(gpu_pool)
    by_index = {d.index: d for d in devices}
    sim, policy = split_gpus(list(by_index), topology, sim_gpus, policy_gpus)
    reserve = float(policy_reserved_gb) if topology == "collocated" else 0.0
    notes: list[str] = []

    budget: dict[int, float] = {}
    for i in sim:
        total = by_index[i].total_vram_gb
        in_use = total - free[i]
        budget[i] = max(0.0, (target_vram_utilization * total - in_use - reserve) * budget_fraction)

    max_envs = max(1, int(getattr(spec, "max_envs", 1) or 1))
    per_env = float(getattr(spec, "vram_per_env_gb", 0.0) or 0.0)
    base = float(spec.vram_gb) - per_env * (max(1, int(getattr(spec, "num_envs", 1))) - 1)
    need_base = base + per_worker_headroom_gb
    num_envs = max(1, int(getattr(spec, "num_envs", 1) or 1))

    workers: dict[int, int] = {}
    if spec.vram_gb <= 0:
        count = cpu_workers or max_workers or default_cpu_workers()
        notes.append(f"CPU-only worker: {count} worker(s), not GPU-bound")
        need = 0.0
    else:
        if max_envs > 1:
            if per_env > 0:
                fits = [
                    1 + math.floor((budget[i] - need_base) / per_env)
                    for i in sim
                    if budget[i] >= need_base
                ]
                num_envs = max(1, min(max_envs, min(fits))) if fits else 1
            else:
                notes.append(
                    f"vram_per_env_gb unknown: keeping num_envs={num_envs} "
                    "(pass vram_per_env_gb or --num-envs to scale)"
                )
        need = need_base + per_env * (num_envs - 1)
        workers = {i: int(budget[i] // need) if need > 0 else 0 for i in sim}
        count = sum(workers.values())
        if max_workers is not None and count > max_workers:
            while count > max_workers:
                top = max(workers, key=lambda i: (workers[i], -i))
                workers[top] -= 1
                count -= 1
        if count == 0:
            notes.append(
                f"nothing fits: a worker needs {need:.2f} GB, budgets are "
                f"{ {i: round(b, 2) for i, b in budget.items()} } GB"
            )
    planned = {i: round(workers.get(i, 0) * need, 3) for i in sim}
    per_gpu = {}
    used_total = cap_total = 0.0
    for i in sim:
        total = by_index[i].total_vram_gb
        used = total - free[i] + planned[i] + reserve
        per_gpu[i] = round(100.0 * used / total, 2) if total > 0 else 0.0
        used_total += used
        cap_total += total
    headroom = sum(max(0.0, budget[i] - planned[i]) for i in sim) + per_worker_headroom_gb * sum(
        workers.values()
    )
    return PackingDecision(
        topology=topology,
        sim_gpus=tuple(sim),
        policy_gpus=tuple(policy),
        workers_per_gpu=workers,
        num_envs=num_envs,
        total_workers=count,
        total_lanes=count * num_envs,
        vram_per_worker_gb=round(need, 3),
        budget_gb={i: round(b, 3) for i, b in budget.items()},
        planned_vram_gb=planned,
        estimated_vram_utilization_pct=round(100.0 * used_total / cap_total, 2)
        if cap_total
        else 0.0,
        per_gpu_utilization_pct=per_gpu,
        reserved_headroom_gb=round(headroom, 3),
        target_vram_utilization=target_vram_utilization,
        policy_reserved_gb=reserve,
        notes=tuple(notes),
        per_worker_headroom_gb=per_worker_headroom_gb if need else 0.0,
    )


def sub_pool(gpu_pool: GpuPool, indices: Sequence[int]) -> GpuPool:
    """A pool over `indices` of `gpu_pool` (its live use as reserved memory), or itself."""
    if set(indices) == set(gpu_pool.devices):
        return gpu_pool
    from dataclasses import replace

    devices = []
    for i in indices:
        d = gpu_pool.devices[i]
        in_use = d.capacity_gb - gpu_pool.free_gb(i)
        devices.append(replace(d, reserved_vram_gb=d.reserved_vram_gb + in_use))
    return GpuPool(devices, placement=gpu_pool.placement)


def require_workers(decision: PackingDecision) -> None:
    if decision.total_workers < 1:
        raise RolloutError("auto_pack_plan: " + "; ".join(decision.notes or ("no worker fits",)))


def decisions_summary(decisions: Mapping[str, PackingDecision]) -> dict[str, Any]:
    return {k: d.to_dict() for k, d in decisions.items()}


__all__ = [
    "PackingDecision",
    "auto_pack_plan",
    "available_ram_gb",
    "decisions_summary",
    "default_cpu_workers",
    "host_worker_limit",
    "require_workers",
    "split_gpus",
    "sub_pool",
]
