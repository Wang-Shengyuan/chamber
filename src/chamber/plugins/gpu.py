"""`GpuSlotPlugin`: VRAM admission control for a Harbor job.

Attach with `harbor run --plugin gpu` (entry point) or
`chamber run --gpu-ids ...` (auto-attached when a task requests GPUs).

* `TrialEvent.ENVIRONMENT_START` fires right before Harbor starts the agent
  environment. The hook reads the task's GPU demand (`chamber.gpu.demand`),
  waits on the shared `GpuPool` until it fits, and publishes the lease to the
  `GpuLeaseBroker`; the environment's `start()` pins exactly those devices.
  Waiting here is the admission control: a trial that does not fit does not
  start its sandbox.
* With `reserve_verifier=True` (default) a separate GPU verifier's lease is
  granted together with the agent's (all or nothing). Reserving it up front
  means a trial can never hold its agent GPU while waiting for its own
  verifier GPU, which would deadlock a full pool. With `reserve_verifier=False`
  the verifier environment acquires its own lease in `start()` and releases it
  in `stop()`.
* `TrialEvent.END` and `TrialEvent.CANCEL` release the trial's leases
  (idempotent). Harbor emits `END` from a `finally`, so crashes and timeouts
  release too; `on_job_end` sweeps anything left and reports it as leaked.
* `on_job_end` writes `chamber-gpu-scheduler.json` to the job dir: leases
  granted, peak concurrent trials / GPUs / VRAM, wait times, leaked leases.
"""

import contextlib
import json
import logging
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from harbor.models.job.plugin import BaseJobPlugin
from harbor.trial.hooks import TrialHookEvent

from chamber.gpu.broker import GpuLeaseBroker, get_broker
from chamber.gpu.demand import TaskGpuDemand, task_gpu_demand
from chamber.gpu.pool import GpuLease, GpuPool, GpuRequest, Placement, parse_gpu_ids

if TYPE_CHECKING:
    from harbor.job import Job
    from harbor.models.job.result import JobResult

logger = logging.getLogger(__name__)

SUMMARY_FILE = "chamber-gpu-scheduler.json"
TRIAL_LEASE_FILE = "chamber-gpu-lease.json"
NO_DEMAND = TaskGpuDemand(GpuRequest("agent", 0), GpuRequest("verifier", 0))


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


class GpuSlotPlugin(BaseJobPlugin):
    def __init__(
        self,
        gpu_ids: str | list[int] | None = None,
        headroom_gb: float = 1.0,
        max_vram_per_gpu_gb: float | None = None,
        placement: Placement = "spread",
        admission_timeout_s: float | None = None,
        reserve_verifier: bool = True,
        pool: GpuPool | None = None,
        broker: GpuLeaseBroker | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.gpu_ids = parse_gpu_ids(gpu_ids)
        self.headroom_gb = float(headroom_gb)
        self.max_vram_per_gpu_gb = (
            float(max_vram_per_gpu_gb) if max_vram_per_gpu_gb is not None else None
        )
        self.placement: Placement = placement
        self.admission_timeout_s = (
            float(admission_timeout_s) if admission_timeout_s is not None else None
        )
        self.reserve_verifier = _as_bool(reserve_verifier)
        self.broker = broker or get_broker()
        self._pool = pool
        self._job_dir: Path | None = None
        self._demands: dict[Path, TaskGpuDemand] = {}
        self._held: dict[str, list[GpuLease]] = {}
        self._lock = threading.Lock()
        self._trials: dict[str, dict[str, Any]] = {}
        self._active_trials = 0
        self.peak_concurrent_trials = 0
        self.summary: dict[str, Any] | None = None

    # ------------------------------------------------------------------ pool

    def _make_pool(self) -> GpuPool:
        return GpuPool.discover(
            self.gpu_ids,
            headroom_gb=self.headroom_gb,
            max_vram_per_gpu_gb=self.max_vram_per_gpu_gb,
            placement=self.placement,
        )

    @property
    def pool(self) -> GpuPool:
        pool = self.broker.active_pool()
        if pool is None:
            pool = self._pool = self._make_pool()
            self.broker.set_pool(pool)
        return pool

    # ------------------------------------------------------------------ job hooks

    async def on_job_start(self, job: "Job") -> None:
        self._job_dir = Path(job.job_dir)
        if self._pool is not None:
            self.broker.set_pool(self._pool)
        elif self.gpu_ids is not None:
            # Explicit ids: discover now so a bad --gpu-ids fails before any trial.
            self._pool = self._make_pool()
            self.broker.set_pool(self._pool)
        else:
            self.broker.set_pool(None)
            self.broker.set_pool_factory(self._make_pool)
        job.on_environment_started(self.on_environment_start)
        job.on_trial_ended(self.on_trial_end)
        job.on_trial_cancelled(self.on_trial_end)

    async def on_job_end(self, job_result: "JobResult | None" = None) -> None:
        pool = self.broker.pool_or_none
        leaked: list[dict[str, object]] = []
        if pool is not None:
            leaked = [lease.stamp() for lease in pool.active_leases()]
            for lease in pool.active_leases():
                await pool.release(lease)
        for trial_name in list(self._held):
            self.broker.withdraw(trial_name)
        self._held.clear()
        summary: dict[str, Any] = {"pool": None}
        if pool is not None:
            summary = pool.summary()
            summary["leaked_leases"] = len(leaked)
        summary |= {
            "leaked": leaked,
            "peak_concurrent_trials": self.peak_concurrent_trials,
            "reserve_verifier": self.reserve_verifier,
            "trials": self._trials,
        }
        self.summary = summary
        if self._job_dir is not None:
            with contextlib.suppress(OSError):
                (self._job_dir / SUMMARY_FILE).write_text(
                    json.dumps(summary, indent=2, default=str) + "\n"
                )
        if leaked:
            logger.warning("GpuSlotPlugin swept %d leaked GPU lease(s): %s", len(leaked), leaked)
        self.broker.set_pool(None)

    # ------------------------------------------------------------------ trial hooks

    def _demand(self, event: TrialHookEvent) -> TaskGpuDemand:
        try:
            task_dir = Path(event.config.task.get_local_path()).resolve()
        except Exception:  # noqa: BLE001 - non-local tasks without a local copy
            return NO_DEMAND
        if task_dir not in self._demands:
            try:
                self._demands[task_dir] = task_gpu_demand(task_dir)
            except FileNotFoundError:
                self._demands[task_dir] = NO_DEMAND
        return self._demands[task_dir]

    async def on_environment_start(self, event: TrialHookEvent) -> None:
        demand = self._demand(event)
        requests = [demand.agent] if not demand.agent.empty else []
        if self.reserve_verifier and not demand.verifier.empty:
            requests.append(demand.verifier)
        if not requests:
            return
        trial = event.trial_name
        leases = await self.pool.acquire_many(trial, requests, timeout_s=self.admission_timeout_s)
        with self._lock:
            self._held[trial] = leases
            self._active_trials += 1
            self.peak_concurrent_trials = max(self.peak_concurrent_trials, self._active_trials)
            self._trials[trial] = {
                "leases": [lease.stamp() for lease in leases],
                "granted_at": time.time(),
            }
        for lease in leases:
            self.broker.publish(trial, lease)
        trial_dir = Path(event.config.trials_dir) / trial
        with contextlib.suppress(OSError):
            (trial_dir / TRIAL_LEASE_FILE).write_text(
                json.dumps([lease.stamp() for lease in leases], indent=2) + "\n"
            )

    async def on_trial_end(self, event: TrialHookEvent) -> None:
        trial = event.trial_name
        self.broker.withdraw(trial)
        with self._lock:
            leases = self._held.pop(trial, None)
            if leases is not None:
                self._active_trials -= 1
                self._trials.setdefault(trial, {})["released_at"] = time.time()
        pool = self.broker.pool_or_none
        if not leases or pool is None:
            return
        for lease in leases:
            await pool.release(lease)


__all__ = ["SUMMARY_FILE", "TRIAL_LEASE_FILE", "GpuSlotPlugin"]
