"""What a task asks of the GPU pool, per role.

Agent: `max([environment].gpus, [metadata.chamber].resources.gpus)` GPUs with
`resources.vram_gb` per GPU. Verifier (only when the task has a separate
verifier): `max(verifier environment gpus, resources.verifier_gpus)` with
`resources.verifier_vram_gb`. `vram_gb == 0` with GPUs requested means the
GPUs are taken exclusively.
"""

from dataclasses import dataclass
from pathlib import Path

from harbor.models.task.config import TaskConfig, VerifierEnvironmentMode
from harbor.models.task.paths import TaskPaths
from harbor.models.task.verifier_mode import (
    resolve_effective_verifier_env_config,
    resolve_step_verifier_mode,
    resolve_task_verifier_mode,
)

from chamber.gpu.pool import GpuRequest, Role
from chamber.spec.schema import ChamberMetaMissingError, ResourcesSpec, parse_chamber_meta


@dataclass(frozen=True)
class TaskGpuDemand:
    agent: GpuRequest
    verifier: GpuRequest

    @property
    def any(self) -> bool:
        return not (self.agent.empty and self.verifier.empty)

    def requests(self) -> list[GpuRequest]:
        return [r for r in (self.agent, self.verifier) if not r.empty]


def _has_separate_verifier(config: TaskConfig) -> bool:
    if config.steps:
        return any(
            resolve_step_verifier_mode(config, step) == VerifierEnvironmentMode.SEPARATE
            for step in config.steps
        )
    return resolve_task_verifier_mode(config) == VerifierEnvironmentMode.SEPARATE


def _chamber_resources(config: TaskConfig) -> ResourcesSpec | None:
    try:
        return parse_chamber_meta(config.metadata).resources
    except ChamberMetaMissingError:
        return None


def demand_from_config(config: TaskConfig) -> TaskGpuDemand:
    res = _chamber_resources(config)
    agent_gpus = max(config.environment.gpus or 0, res.gpus if res else 0)
    agent = GpuRequest("agent", agent_gpus, res.vram_gb if res and agent_gpus else 0.0)
    verifier = GpuRequest("verifier", 0, 0.0)
    if _has_separate_verifier(config):
        steps = config.steps or [None]
        env_gpus = 0
        for step in steps:
            env_cfg = resolve_effective_verifier_env_config(config, step)
            if env_cfg is not None:
                env_gpus = max(env_gpus, env_cfg.gpus or 0)
        gpus = max(env_gpus, res.verifier_gpus if res else 0)
        verifier = GpuRequest("verifier", gpus, res.verifier_vram_gb if res and gpus else 0.0)
    return TaskGpuDemand(agent=agent, verifier=verifier)


def task_gpu_demand(task_dir: Path | str) -> TaskGpuDemand:
    paths = TaskPaths(Path(task_dir))
    config = TaskConfig.model_validate_toml(paths.config_path.read_text())
    return demand_from_config(config)


def role_request(task_dir: Path | str, role: Role, env_gpus: int) -> GpuRequest:
    """The GPU request of task `task_dir`'s `role` environment (`env_gpus`: Harbor's count).

    The caller knows its role (`chamber.environments.roles`); this module never guesses it
    from a directory layout.
    """
    task_dir = Path(task_dir)
    config_path = TaskPaths(task_dir).config_path
    if not config_path.is_file():
        return GpuRequest(role, env_gpus, 0.0)
    demand = task_gpu_demand(task_dir)
    req = demand.agent if role == "agent" else demand.verifier
    gpus = max(req.gpus, env_gpus)
    return GpuRequest(role, gpus, req.vram_gb if gpus else 0.0)


__all__ = [
    "TaskGpuDemand",
    "demand_from_config",
    "role_request",
    "task_gpu_demand",
]
