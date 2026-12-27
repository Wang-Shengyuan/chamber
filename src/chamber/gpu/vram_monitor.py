"""`VramMonitor`: live GPU memory / utilization sampling for rollout runs (stdlib only).

A daemon thread runs `nvidia-smi --query-gpu=index,memory.used,memory.total,
utilization.gpu` every `interval_s` and keeps per-GPU samples of the watched indices::

    with VramMonitor([0, 1], interval_s=0.25) as mon:
        ...                       # the rollout
    stats = mon.stats()           # VramStats: peak / mean VRAM, utilization, per GPU

`peak_vram_gb` / `mean_vram_gb` are over the *sum* of the watched GPUs per sample (what the
run held at once); `peak_vram_util_pct` is the fullest single GPU; `mean_gpu_util_pct` is
the mean SM utilization over every GPU and sample. Without `nvidia-smi` (or when a query
fails) the monitor records nothing and reports `available = False`; it never raises into
the run. Tests inject `query` (a zero-argument callable returning the csv text).
"""

import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from typing import Any

from chamber.sdk.subprocess_env import subprocess_env

VRAM_QUERY = [
    "nvidia-smi",
    "--query-gpu=index,memory.used,memory.total,utilization.gpu",
    "--format=csv,noheader,nounits",
]


@dataclass(frozen=True)
class GpuSample:
    index: int
    used_gb: float
    total_gb: float
    util_pct: float


def parse_vram_query(text: str) -> list[GpuSample]:
    """Rows of the csv query (MiB -> GB); malformed or `[N/A]` fields become 0."""
    out = []
    for line in text.splitlines():
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 4 or not cols[0].isdigit():
            continue

        def num(raw: str) -> float:
            try:
                return float(raw)
            except ValueError:
                return 0.0

        out.append(GpuSample(int(cols[0]), num(cols[1]) / 1024, num(cols[2]) / 1024, num(cols[3])))
    return out


def run_vram_query() -> str:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        raise FileNotFoundError("nvidia-smi not found")
    proc = subprocess.run(
        [exe, *VRAM_QUERY[1:]], capture_output=True, text=True, timeout=10, env=subprocess_env()
    )
    if proc.returncode != 0:
        raise RuntimeError(f"nvidia-smi failed (rc={proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout


def gpu_used_gb(index: int, *, query: Callable[[], str] | None = None) -> float | None:
    """GPU `index`'s live used VRAM in GB (`nvidia-smi`), or None when it can't be read."""
    try:
        rows = parse_vram_query((query or run_vram_query)())
    except Exception:  # noqa: BLE001 - a missing reading is the caller's fallback
        return None
    return next((r.used_gb for r in rows if r.index == int(index)), None)


@dataclass
class GpuVramStats:
    total_gb: float = 0.0
    peak_vram_gb: float = 0.0
    mean_vram_gb: float = 0.0
    peak_vram_util_pct: float = 0.0
    mean_gpu_util_pct: float = 0.0
    peak_gpu_util_pct: float = 0.0


@dataclass
class VramStats:
    available: bool = False
    samples: int = 0
    interval_s: float = 0.0
    duration_s: float = 0.0
    gpus: list[int] = field(default_factory=list)
    peak_vram_gb: float = 0.0
    mean_vram_gb: float = 0.0
    peak_vram_util_pct: float = 0.0
    mean_gpu_util_pct: float = 0.0
    per_gpu: dict[int, GpuVramStats] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class VramMonitor:
    """Background `nvidia-smi` sampler (a context manager, sync or async)."""

    def __init__(
        self,
        gpu_indices: Iterable[int] | None = None,
        *,
        interval_s: float = 0.25,
        query: Callable[[], str] | None = None,
    ) -> None:
        if interval_s <= 0:
            raise ValueError(f"interval_s must be > 0, got {interval_s}")
        self.gpu_indices = None if gpu_indices is None else sorted(set(int(i) for i in gpu_indices))
        self.interval_s = float(interval_s)
        self.query = query or run_vram_query
        self._rows: list[list[GpuSample]] = []
        self._error: str | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._t0 = self._t1 = 0.0

    # ------------------------------------------------------------------ sampling

    def sample(self) -> list[GpuSample] | None:
        """Take one sample now (also what the thread does every `interval_s`)."""
        try:
            rows = parse_vram_query(self.query())
        except Exception as exc:  # noqa: BLE001 - telemetry never breaks the run
            with self._lock:
                self._error = f"{type(exc).__name__}: {exc}"
            return None
        if self.gpu_indices is not None:
            rows = [r for r in rows if r.index in self.gpu_indices]
        if rows:
            with self._lock:
                self._rows.append(rows)
        return rows

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.interval_s)

    def start(self) -> "VramMonitor":
        if self._thread is None:
            self._t0 = time.monotonic()
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="chamber-vram", daemon=True)
            self._thread.start()
        return self

    def stop(self) -> "VramStats":
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=max(5.0, 4 * self.interval_s))
            self._thread = None
            self.sample()  # One closing sample: short runs still report their peak.
            self._t1 = time.monotonic()
        return self.stats()

    def __enter__(self) -> "VramMonitor":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    async def __aenter__(self) -> "VramMonitor":
        return self.start()

    async def __aexit__(self, *exc: object) -> None:
        self.stop()

    # ------------------------------------------------------------------ stats

    def stats(self) -> VramStats:
        with self._lock:
            rows = [list(r) for r in self._rows]
            error = self._error
        if not rows:
            return VramStats(
                interval_s=self.interval_s, gpus=list(self.gpu_indices or []), error=error
            )
        totals = [sum(s.used_gb for s in row) for row in rows]
        per: dict[int, list[GpuSample]] = {}
        for row in rows:
            for s in row:
                per.setdefault(s.index, []).append(s)
        per_gpu = {
            i: GpuVramStats(
                total_gb=round(max(s.total_gb for s in ss), 3),
                peak_vram_gb=round(max(s.used_gb for s in ss), 3),
                mean_vram_gb=round(sum(s.used_gb for s in ss) / len(ss), 3),
                peak_vram_util_pct=round(
                    max(100.0 * s.used_gb / s.total_gb if s.total_gb else 0.0 for s in ss), 2
                ),
                mean_gpu_util_pct=round(sum(s.util_pct for s in ss) / len(ss), 2),
                peak_gpu_util_pct=round(max(s.util_pct for s in ss), 2),
            )
            for i, ss in sorted(per.items())
        }
        utils = [s.util_pct for row in rows for s in row]
        end = self._t1 or time.monotonic()
        return VramStats(
            available=True,
            samples=len(rows),
            interval_s=self.interval_s,
            duration_s=round(end - self._t0, 3) if self._t0 else 0.0,
            gpus=sorted(per),
            peak_vram_gb=round(max(totals), 3),
            mean_vram_gb=round(sum(totals) / len(totals), 3),
            peak_vram_util_pct=max(g.peak_vram_util_pct for g in per_gpu.values()),
            mean_gpu_util_pct=round(sum(utils) / len(utils), 2),
            per_gpu=per_gpu,
            error=error,
        )


__all__ = [
    "VRAM_QUERY",
    "GpuSample",
    "GpuVramStats",
    "VramMonitor",
    "VramStats",
    "gpu_used_gb",
    "parse_vram_query",
    "run_vram_query",
]
