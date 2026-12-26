"""Harbor adapter of the `RuntimeSpec` lowering: `TaskConfig` in, `chamber.spec` IR out.

The IR, its lowering and `engine_lock` hashing live in the Harbor-free
`chamber.spec.runtime_spec` (re-exported here, so `chamber.format.runtime_spec` keeps its
public API). This module only adds what needs Harbor:

* `task_settings`: the `TaskSettings` a Harbor `TaskConfig` implies (effective network
  modes, verifier environment mode and resources),
* `lower(config, meta, engine)`: `chamber.spec.runtime_spec.lower` on those settings,
* `load_task` / `lower_task_dir` / `LowerResult`: lower a task directory and refresh its
  `engine_lock` in place.
"""

import copy
from dataclasses import dataclass
from pathlib import Path

from harbor.models.task.config import NetworkMode, TaskConfig
from harbor.models.task.paths import TaskPaths
from harbor.models.task.verifier_mode import resolve_task_verifier_mode

from chamber.spec import runtime_spec as _spec
from chamber.spec.resolve import ChamberTask, TaskInput, resolve_task
from chamber.spec.runtime_spec import (
    ASSET_ENV_PREFIX,
    ASSET_MOUNT_ROOT,
    ASSETS_DIR_ENV,
    BUILTIN_ENGINES,
    EVIDENCE_ENV,
    INPUT_DIR,
    INPUT_DIR_ENV,
    MCP_PROXY_CMD,
    MEDIA_ENV,
    RECORD_STEPS_ENV,
    RUNTIME_SPEC_V02,
    RUNTIME_SPEC_V03,
    RUNTIME_SPEC_V04,
    RUNTIME_SPEC_VERSION,
    TASK_WORLD_DIR,
    VERIFIER_LOGS_DIR,
    VERIFY_ASSET_MOUNT_ROOT,
    VERIFY_ASSETS_ENV,
    WORLD_HOST,
    WRITABLE_PATHS,
    BuildRuntime,
    EngineProfile,
    LoweringError,
    NetworkModeName,
    ProcessSpec,
    ResolvedAsset,
    ResolvedInput,
    RoleResources,
    RuntimeDeps,
    RuntimeResources,
    RuntimeSpec,
    TaskSettings,
    UnknownEngineError,
    VerifierModeName,
    WorldRuntime,
    asset_env_var,
    asset_mount_path,
    build_world_env,
    canonical_json,
    capture_payload,
    compute_engine_lock,
    effective_resources,
    expand_tracks,
    fill_task_digests,
    media_json,
    resolve_engine_profile,
    resolve_input,
    runtime_deps,
    runtime_payload,
    set_engine_lock,
    task_world_env,
    tracks_json,
    verify_asset_mount_path,
)
from chamber.spec.schema import ChamberMeta, ChamberMetaMissingError

# --------------------------------------------------------------------------- TaskConfig


def _network_mode(explicit: NetworkMode | None) -> NetworkModeName:
    # Chamber sandboxes are sealed unless the task explicitly opts in.
    return "no-network" if explicit is None else explicit.value


def _explicit_env_network(env) -> NetworkMode | None:
    if env is None or "network_mode" not in env.model_fields_set:
        return None
    return env.network_mode


def _verifier_mode(config: TaskConfig, meta: ChamberMeta | None) -> VerifierModeName:
    # chamber/0.4: a separate verifier unless the task explicitly says otherwise.
    explicit = "environment_mode" in config.verifier.model_fields_set
    if meta is not None and meta.is_v04 and not explicit:
        return "separate"
    return resolve_task_verifier_mode(config).value


def task_settings(config: TaskConfig, meta: ChamberMeta | None = None) -> TaskSettings:
    """The `TaskSettings` (what enters the `RuntimeSpec`) of a Harbor `TaskConfig`.

    Network modes are sealed (`no-network`) unless explicit; a chamber/0.4 `meta` also makes
    the verifier `separate` unless `[verifier].environment_mode` says otherwise.
    """
    verifier_env = config.verifier.environment
    return TaskSettings(
        agent_network_mode=_network_mode(
            config.agent.network_mode or _explicit_env_network(config.environment)
        ),
        verifier_network_mode=_network_mode(
            config.verifier.network_mode or _explicit_env_network(verifier_env)
        ),
        verifier_environment_mode=_verifier_mode(config, meta),
        verifier_cpus=verifier_env.cpus if verifier_env and verifier_env.cpus else None,
        verifier_memory_mb=(
            verifier_env.memory_mb if verifier_env and verifier_env.memory_mb else None
        ),
        task_name=config.task.name if meta is not None and meta.is_v04 and config.task else None,
        instruction=(
            config.task.description
            if meta is not None and meta.is_v04 and config.task and config.task.description
            else None
        ),
    )


def lower(config: TaskConfig, meta: ChamberMeta, engine: EngineProfile) -> RuntimeSpec:
    """Lower `(TaskConfig, ChamberMeta, EngineProfile)` into a `RuntimeSpec`."""
    return _spec.lower(task_settings(config, meta), meta, engine)


# --------------------------------------------------------------------------- task dirs


@dataclass(frozen=True)
class LowerResult:
    task_dir: Path
    config: TaskConfig
    meta: ChamberMeta
    runtime_spec: RuntimeSpec
    engine_lock: str
    previous_lock: str | None
    written: bool

    @property
    def lock_fresh(self) -> bool:
        return self.previous_lock == self.engine_lock


def load_task(task_dir: TaskInput) -> tuple[TaskConfig, ChamberMeta, str]:
    """Load `task.toml`; return `(TaskConfig, ChamberMeta, raw toml text)`."""
    task = resolve_task(task_dir)
    if not isinstance(task, ChamberTask):
        raise ChamberMetaMissingError("task.toml has no [metadata.chamber] table")
    config = TaskConfig.model_validate(copy.deepcopy(task.source.data))
    meta = task.meta
    if meta.is_v04:
        meta = fill_task_digests(meta, task.path)
    return config, meta, task.source.text


def lower_task_dir(
    task_dir: TaskInput,
    *,
    engine_profile: EngineProfile | None = None,
    registry: dict[str, EngineProfile] | None = None,
    write_lock: bool = True,
) -> LowerResult:
    """Load and validate a task, lower it, and (optionally) refresh `engine_lock`.

    The lock is written in place only when it changed; the rest of `task.toml`
    (comments, ordering) is preserved.
    """
    task = resolve_task(task_dir)
    task_dir = task.path
    config, meta, text = load_task(task)
    profile = engine_profile or resolve_engine_profile(meta.engine, registry)
    spec = lower(config, meta, profile)
    lock = compute_engine_lock(spec)
    written = False
    # chamber/0.4 never writes into the task source: its lock is computed when staging.
    if write_lock and meta.engine_lock != lock and not meta.is_v04:
        path = TaskPaths(task_dir).config_path
        path.write_text(set_engine_lock(text, lock))
        written = True
    return LowerResult(
        task_dir=task_dir,
        config=config,
        meta=meta,
        runtime_spec=spec,
        engine_lock=lock,
        previous_lock=meta.engine_lock,
        written=written,
    )


__all__ = [
    "ASSETS_DIR_ENV",
    "ASSET_ENV_PREFIX",
    "ASSET_MOUNT_ROOT",
    "BUILTIN_ENGINES",
    "EVIDENCE_ENV",
    "INPUT_DIR",
    "INPUT_DIR_ENV",
    "MCP_PROXY_CMD",
    "MEDIA_ENV",
    "RECORD_STEPS_ENV",
    "RUNTIME_SPEC_V02",
    "RUNTIME_SPEC_V03",
    "RUNTIME_SPEC_V04",
    "RUNTIME_SPEC_VERSION",
    "TASK_WORLD_DIR",
    "VERIFIER_LOGS_DIR",
    "VERIFY_ASSETS_ENV",
    "VERIFY_ASSET_MOUNT_ROOT",
    "WORLD_HOST",
    "WRITABLE_PATHS",
    "BuildRuntime",
    "EngineProfile",
    "LowerResult",
    "LoweringError",
    "NetworkModeName",
    "ProcessSpec",
    "ResolvedAsset",
    "ResolvedInput",
    "RoleResources",
    "RuntimeDeps",
    "RuntimeResources",
    "RuntimeSpec",
    "TaskSettings",
    "UnknownEngineError",
    "VerifierModeName",
    "WorldRuntime",
    "asset_env_var",
    "asset_mount_path",
    "build_world_env",
    "canonical_json",
    "capture_payload",
    "compute_engine_lock",
    "effective_resources",
    "expand_tracks",
    "fill_task_digests",
    "load_task",
    "lower",
    "lower_task_dir",
    "media_json",
    "resolve_engine_profile",
    "resolve_input",
    "runtime_deps",
    "runtime_payload",
    "set_engine_lock",
    "task_settings",
    "task_world_env",
    "tracks_json",
    "verify_asset_mount_path",
]
