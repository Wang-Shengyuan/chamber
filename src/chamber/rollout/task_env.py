"""`TaskLaunch`: everything a rollout needs to serve one task, lowered by `chamber.spec`.

The host (`WorkerSpec.from_task`), the worker process (`chamber.rollout.task_worker`) and
the build-task episode runner (`chamber.rollout.harness.run_build_episode`) all call
`load_task_launch(task_dir)`, so the world config, step budget, reward keys, build
deliverables, inputs and grader paths come from the one lowering every Harbor trial uses
(`chamber.spec.runtime_spec.lower`), never from a second parser. Only the mount points
differ: a rollout sees the task dir itself (or `/chamber/task` inside `bwrap`) instead of
the trial's `/chamber/task/world`, `/app/input` and `/tests` mounts.

* `kind = "world"`: the world config and step budget of the warm task worker.
* `kind = "build"`: the instruction, the agent-visible inputs (`input/` plus the
  store-backed `build.inputs`, resolved on this host; never `verify/` or `solution/`), the
  deliverables and the build media spec that `verify_env(..., output_dir=, input_dir=)`
  hands to `chamber.runtime.verify_runner`.
* An upstream EFE task dir (`chamber.rollout.external_efe`) lowers to a `kind = "world"`
  launch whose `worker_command` runs `chamber.rollout.workers.efe` in the task's own image.
* A native adapter task (`world.adapter` without `world.scene`,
  `chamber.rollout.adapters.task`) lowers to a `kind = "world"` launch (`external =
  "native"`) whose worker is `chamber.rollout.adapters.worker`.

Stdlib + `chamber.spec` (pydantic) only: it imports inside any engine venv.
"""

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chamber.spec.resolve import AdapterWorld, ExternalEFE, TaskInput, resolve_task
from chamber.spec.wire import STAGES_ENV, TASK_WORLD_DIR

ENGINE_VENV_PREFIX = "CHAMBER_ENGINE_VENV_"
ENGINE_VENV_ROOT_ENV = "CHAMBER_ENGINE_VENV_ROOT"


def venv_slug(name: str) -> str:
    """`CHAMBER_ENGINE_VENV_<SLUG>` suffix of an engine venv name (non-alphanumerics -> `_`)."""
    return "".join(c if c.isalnum() else "_" for c in name).upper()


@dataclass(frozen=True)
class TaskLaunch:
    """One lowered task (world or build), with paths as the rollout process sees them.

    Build-only fields: `instruction`, `input_dir` (the task's `input/`, when it exists),
    `inputs` (`(name, host path or None)` per `build.inputs` entry, as mounted at
    `/app/input/<name>`; None: a store input this host lacks), `output_dir` (the lowered
    `/app/output`), `deliverables` and `media` (`build.media` as JSON). `worker_command` /
    `worker_env` are set by external task adapters (`chamber.rollout.external_efe`) whose
    worker is not `chamber.rollout.task_worker`."""

    task_dir: Path
    engine_id: str
    kind: str
    max_steps: int
    world_config: dict[str, Any]
    reward_keys: tuple[str, ...]
    verify_entry: Path
    scene_config: Path | None
    stages: tuple[str, ...] = ()
    tracks: str | None = None
    gpus: int = 0
    vram_gb: float = 0.0
    profile: Any = field(default=None, compare=False, repr=False)
    instruction: str = ""
    input_dir: Path | None = None
    inputs: tuple[tuple[str, Path | None], ...] = ()
    output_dir: str | None = None
    deliverables: tuple[str, ...] = ()
    media: str | None = None
    verify_timeout_s: float = 600.0
    external: str | None = None
    worker_command: tuple[str, ...] = ()
    worker_env: Mapping[str, str] = field(default_factory=dict, compare=False)

    @property
    def world_dir(self) -> Path:
        return self.task_dir / "world"

    @property
    def capabilities(self) -> Any:
        """The engine manifest's `EngineCapabilities` (never the engine id)."""
        return self.profile.capabilities

    @property
    def venv_name(self) -> str:
        """The engine's host venv name (`[host] venv`, else the engine name)."""
        return self.profile.venv or self.profile.name

    def world_env(self) -> dict[str, str]:
        return {
            "CHAMBER_ENGINE": self.engine_id,
            "CHAMBER_TASK_WORLD_DIR": str(self.world_dir),
            "CHAMBER_WORLD_CONFIG": json.dumps(self.world_config, sort_keys=True),
            "CHAMBER_MAX_STEPS": str(self.max_steps),
        }

    def verify_env(
        self,
        artifacts_dir: str | Path,
        reward_path: str | Path,
        *,
        output_dir: str | Path | None = None,
        input_dir: str | Path | None = None,
    ) -> dict[str, str]:
        """`chamber.runtime.verify_runner`'s env for one graded episode of this task.

        Build tasks also take the episode's deliverables dir (`output_dir`) and the
        verifier's own pristine copy of the inputs (`input_dir`)."""
        env = {
            "CHAMBER_KIND": self.kind,
            "CHAMBER_REWARD_KEYS": ",".join(self.reward_keys),
            "CHAMBER_REWARD_PATH": str(reward_path),
            "CHAMBER_ARTIFACTS_DIR": str(artifacts_dir),
            "CHAMBER_VERIFY_ENTRY": str(self.verify_entry),
            "CHAMBER_TASK_WORLD_DIR": str(self.world_dir),
        }
        if self.scene_config is not None:
            env["CHAMBER_SCENE_CONFIG"] = str(self.scene_config)
        if self.stages:
            env[STAGES_ENV] = ",".join(self.stages)
        if self.tracks:
            env["CHAMBER_TRACKS"] = self.tracks
        if self.kind == "build":
            env |= self.build_env(output_dir=output_dir, input_dir=input_dir)
        return env

    def build_env(
        self, *, output_dir: str | Path | None, input_dir: str | Path | None
    ) -> dict[str, str]:
        """The lowered build env (`CHAMBER_BUILD_OUTPUT_DIR`, ...) at the given dirs."""
        env = {"CHAMBER_BUILD_DELIVERABLES": ",".join(self.deliverables)}
        if output_dir is not None:
            env["CHAMBER_OUTPUT_DIR"] = env["CHAMBER_BUILD_OUTPUT_DIR"] = str(output_dir)
        if input_dir is not None and (self.inputs or self.input_dir is not None):
            env["CHAMBER_INPUT_DIR"] = str(input_dir)
        if self.media:
            env["CHAMBER_BUILD_MEDIA"] = self.media
        return env


def _rebase(value: Any, world_dir: Path) -> Any:
    if isinstance(value, str) and value.startswith(TASK_WORLD_DIR):
        return str(world_dir) + value[len(TASK_WORLD_DIR) :]
    return value


def resolve_assets(
    declared: Mapping[str, str], explicit: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Asset paths: `explicit` > `$CHAMBER_ASSET_<NAME>` > asset store cache > trial mount.

    The store layout is `chamber.spec.runtime_spec.store_path`'s (the one host resolver
    `chamber.assets` re-exports)."""
    from chamber.spec.runtime_spec import ASSET_MOUNT_ROOT, asset_env_var, local_path

    explicit = explicit or {}
    prefix = ASSET_MOUNT_ROOT.rstrip("/") + "/"
    out: dict[str, str] = {}
    for name, path in declared.items():
        found = explicit.get(name) or os.environ.get(asset_env_var(name))
        if not found and path.startswith(prefix):
            parts = path[len(prefix) :].split("/")
            if len(parts) == 2 and parts[0] == name:
                cached = local_path(name, parts[1])
                found = str(cached) if cached is not None else None
        out[name] = found or path
    return out


def _store_input(name: str, version: str | None) -> Path | None:
    """A store-backed build input on this host: `$CHAMBER_ASSET_<NAME>`, else the store."""
    from chamber.spec.runtime_spec import asset_env_var, local_path

    explicit = os.environ.get(asset_env_var(name))
    if explicit:
        return Path(explicit) if Path(explicit).exists() else None
    return local_path(name, version) if version else None


def _build_inputs(spec: Any, root: Path) -> tuple[tuple[str, Path | None], ...]:
    """`(name, host path)` of each lowered `readonly_inputs` entry (`/app/input/<name>`)."""
    from chamber.spec.schema import INPUT_DIR

    prefix = INPUT_DIR.rstrip("/") + "/"
    out: list[tuple[str, Path | None]] = []
    for item in spec.readonly_inputs:
        name = item.mount_path[len(prefix) :] if item.mount_path.startswith(prefix) else item.name
        if item.source == "task" and item.host_path:
            out.append((name, root / item.host_path))
        else:
            out.append((name, _store_input(item.name, item.version)))
    return tuple(out)


def load_task_launch(
    task_dir: TaskInput,
    *,
    mount: str | Path | None = None,
    assets: Mapping[str, str] | None = None,
) -> TaskLaunch:
    """Lower `task_dir` (any chamber/0.x world or build task, a native adapter task, or an
    upstream EFE task).

    `mount` is where the worker will see the task dir (default: `task_dir` itself).
    """
    from chamber.rollout.adapters.task import load_native_task_launch
    from chamber.rollout.external_efe import load_efe_task_launch
    from chamber.spec.runtime_spec import (
        TaskSettings,
        fill_task_digests,
        lower,
        tracks_json,
    )

    resolved = resolve_task(task_dir)
    if isinstance(resolved, ExternalEFE):
        return load_efe_task_launch(resolved, mount=mount)
    if isinstance(resolved, AdapterWorld):
        return load_native_task_launch(resolved, mount=mount)
    source, data, meta = resolved.path, resolved.source.data, resolved.meta
    if meta.is_v04:
        meta = fill_task_digests(meta, source, strict=False)
    profile = resolved.profile
    task = data.get("task") or {}
    settings = TaskSettings(task_name=task.get("name"), instruction=task.get("description"))
    spec = lower(settings, meta, profile)
    root = Path(mount) if mount is not None else source
    res = resolved.resources
    common: dict[str, Any] = {
        "task_dir": root,
        "engine_id": spec.engine_id,
        "kind": spec.kind,
        "reward_keys": tuple(spec.verify.reward_keys),
        "verify_entry": root / spec.verify.entry,
        "stages": tuple(spec.verify.stages),
        "gpus": int(res.gpus),
        "vram_gb": float(res.vram_gb),
        "profile": profile,
        "instruction": resolved.instruction,
        "verify_timeout_s": resolved.verify_timeout_s,
    }
    if spec.build is not None:
        scene = spec.build.scene_config
        return TaskLaunch(
            **common,
            max_steps=0,
            world_config={},
            scene_config=root / scene if scene else None,
            input_dir=root / "input" if (source / "input").is_dir() else None,
            inputs=_build_inputs(spec, root),
            output_dir=spec.build.output_dir,
            deliverables=tuple(spec.build.deliverables),
            media=spec.process("main").env.get("CHAMBER_BUILD_MEDIA"),  # type: ignore[union-attr]
        )
    world = spec.process("world")
    if spec.world is None or world is None or "CHAMBER_WORLD_CONFIG" not in world.env:
        raise ValueError(f"{source}: {meta.engine} lowers no task world (no task_world engine)")
    world_dir = root / "world"
    config = {
        k: _rebase(v, world_dir) for k, v in json.loads(world.env["CHAMBER_WORLD_CONFIG"]).items()
    }
    if config.get("assets"):
        config["assets"] = resolve_assets(config["assets"], assets)
    scene = spec.world.scene_config
    return TaskLaunch(
        **common,
        max_steps=int(spec.world.max_steps),
        world_config=config,
        scene_config=root / scene if scene else None,
        tracks=tracks_json(spec.world.tracks) if spec.world.tracks else None,
    )


__all__ = [
    "ENGINE_VENV_PREFIX",
    "ENGINE_VENV_ROOT_ENV",
    "TaskLaunch",
    "load_task_launch",
    "resolve_assets",
    "venv_slug",
]
