"""Validated settings shared by the rollout CLI, server and worker pool."""

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass(frozen=True, kw_only=True)
class ResourceLimits:
    workers: int | Literal["auto"] | None = "auto"
    auto_worker_cap: int | None = None
    max_queue: int | None = None
    lease_timeout_s: float = 900
    per_episode_ram_gb: float = 4.0
    max_parallel_boots: int = 4
    max_parallel_boots_per_gpu: int | None = None
    max_parallel_resets: int | None = None
    max_parallel_harness_starts: int | None = None
    calibrate_vram: bool = False
    scalar: bool = False

    def __post_init__(self):
        if self.workers not in ("auto", None) and (
            type(self.workers) is not int or self.workers < 1
        ):
            raise ValueError("workers must be auto or a positive integer")
        for name in (
            "auto_worker_cap",
            "max_parallel_boots",
            "max_parallel_boots_per_gpu",
            "max_parallel_resets",
            "max_parallel_harness_starts",
        ):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be positive")
        for name in ("per_episode_ram_gb", "lease_timeout_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.max_queue is not None and self.max_queue < 0:
            raise ValueError("max_queue must be nonnegative")


@dataclass(frozen=True, kw_only=True)
class IsolationConfig:
    sandbox: Literal["local", "oci"] = "local"
    private_shm: bool = False
    strict: bool = False
    callback_allowlist: tuple[str, ...] = ()

    def __post_init__(self):
        if self.sandbox not in ("local", "oci"):
            raise ValueError("serve-rollout sandbox must be local or oci")
        if self.private_shm and self.sandbox != "local":
            raise ValueError("--private-shm requires --sandbox local")


@dataclass(frozen=True)
class ServerConfig:
    host: str
    port: int
    gpu_ids: tuple[int, ...]
    registry: Path
    auth_token: str | None = field(default=None, repr=False)
    limits: ResourceLimits = ResourceLimits()
    isolation: IsolationConfig = IsolationConfig()
    shards: int = 1
    shard_weights: tuple[float, ...] | None = None

    def __post_init__(self):
        if type(self.shards) is not int or self.shards < 1:
            raise ValueError("shards must be a positive integer")
        if self.shard_weights is not None and (
            len(self.shard_weights) != self.shards
            or any(not math.isfinite(w) or w <= 0 for w in self.shard_weights)
        ):
            raise ValueError("expected one finite positive weight per shard")
        if self.shards > 1:
            if not 1 <= self.port <= 65536 - self.shards:
                raise ValueError("shard ports must be in 1..65535")
            if self.gpu_ids and len(set(self.gpu_ids)) < self.shards:
                raise ValueError("each shard needs a distinct GPU")
            for name in ("workers", "max_parallel_resets", "max_parallel_harness_starts"):
                value = getattr(self.limits, name)
                if isinstance(value, int) and value < self.shards:
                    raise ValueError(f"{name} must be at least the number of shards")

    @property
    def urls(self):
        host = f"[{self.host}]" if ":" in self.host else self.host
        return tuple(f"http://{host}:{self.port + i}" for i in range(self.shards))
