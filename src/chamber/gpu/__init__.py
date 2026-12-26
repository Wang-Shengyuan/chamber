"""`chamber.gpu`: VRAM-aware GPU admission control and device pinning.

* `GpuPool` places per-trial GPU requests on host GPUs by free VRAM and makes
  trials wait (asyncio) until their request fits.
* `GpuLeaseBroker` hands leases from `chamber.plugins.gpu.GpuSlotPlugin` to the
  sandbox environments, which pin exactly the leased devices.
* `VramMonitor` (`chamber.gpu.vram_monitor`) samples live VRAM / SM utilization of the
  GPUs a run uses (`nvidia-smi`, background thread; stdlib only).
* `chamber.gpu.demand` reads what a task asks for from `[environment].gpus` and
  `[metadata.chamber].resources` (it parses Harbor's `TaskConfig`).

Names are imported lazily (PEP 562): `chamber.gpu.pool`, `chamber.gpu.broker` and
`chamber.gpu.vram_monitor` are stdlib-only and load no Harbor module; only
`chamber.gpu.demand` does.
"""

from importlib import import_module
from typing import Any

_EXPORTS = {
    "EnvironmentGpuSlot": "chamber.gpu.broker",
    "GpuLeaseBroker": "chamber.gpu.broker",
    "acquire_environment_slot": "chamber.gpu.broker",
    "get_broker": "chamber.gpu.broker",
    "TaskGpuDemand": "chamber.gpu.demand",
    "demand_from_config": "chamber.gpu.demand",
    "role_request": "chamber.gpu.demand",
    "task_gpu_demand": "chamber.gpu.demand",
    "GPU_IDS_ENV": "chamber.gpu.pool",
    "GpuAdmissionTimeout": "chamber.gpu.pool",
    "GpuDevice": "chamber.gpu.pool",
    "GpuDiscoveryError": "chamber.gpu.pool",
    "GpuLease": "chamber.gpu.pool",
    "GpuPool": "chamber.gpu.pool",
    "GpuPoolError": "chamber.gpu.pool",
    "GpuRequest": "chamber.gpu.pool",
    "GpuRequestError": "chamber.gpu.pool",
    "discover_devices": "chamber.gpu.pool",
    "parse_gpu_ids": "chamber.gpu.pool",
    "VramMonitor": "chamber.gpu.vram_monitor",
    "VramStats": "chamber.gpu.vram_monitor",
}


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module), name)


def __dir__() -> list[str]:
    return sorted([*globals(), *_EXPORTS])


__all__ = sorted(_EXPORTS)
