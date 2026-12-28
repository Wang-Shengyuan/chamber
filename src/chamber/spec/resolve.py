"""Resolve one source snapshot. No engine discovery, adapter imports or Harbor required."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, ClassVar, Literal

from chamber.spec.dataset import (
    DATASET_FILE,
    ResolutionCache,
    TaskSource,
    read_source,
    resolution_cache,
    runtime_defaults,
)
from chamber.spec.engines import EngineProfile, resolve_engine_profile
from chamber.spec.schema import ChamberMeta, ResourcesSpec, parse_chamber_meta


@dataclass(frozen=True)
class ResolvedTask:
    kind: ClassVar[Literal["world", "build"]] = "world"
    source: TaskSource
    dataset: str
    runtime: dict[str, Any]

    @property
    def path(self) -> Path:
        return self.source.path

    @cached_property
    def instruction(self) -> str:
        md = self.path / "instruction.md"
        if md.is_file():
            return md.read_text(encoding="utf-8").strip()
        return str((self.source.data.get("task") or {}).get("description") or "").strip()

    @property
    def verify_timeout_s(self) -> float:
        return float((self.source.data.get("verifier") or {}).get("timeout_sec") or 600.0)

    @property
    def episode_timeout_s(self) -> float | None:
        timeout = self.runtime.get("episode_timeout_s")
        return float(timeout) if timeout is not None else None


@dataclass(frozen=True)
class ChamberTask(ResolvedTask):
    meta: ChamberMeta

    @property
    def is_v04_source(self) -> bool:
        return self.meta.is_v04 and not self.source.staged


class AdapterWorld(ChamberTask):
    """A native adapter owns the world, with no engine manifest."""


class EngineTask(ChamberTask):
    """Engine lookup is lazy so lint and staging can supply a custom registry."""

    @cached_property
    def profile(self) -> EngineProfile:
        return resolve_engine_profile(self.meta.engine)

    @cached_property
    def resources(self) -> ResourcesSpec:
        from chamber.spec.runtime_spec import effective_resources

        return effective_resources(self.meta, self.profile)


class EngineWorld(EngineTask):
    """A world with an engine and scene."""


class BuildTask(EngineTask):
    """An artifact-producing task."""

    kind = "build"


class ExternalEFE(ResolvedTask):
    """Upstream trajectory import, with no Chamber metadata."""


TaskInput = str | os.PathLike[str] | ResolvedTask


@contextmanager
def resolution_scope() -> Iterator[None]:
    """Share snapshots across path-based Harbor and CLI callbacks for one operation."""
    if resolution_cache.get() is not None:
        yield
        return
    token = resolution_cache.set(ResolutionCache())
    try:
        yield
    finally:
        resolution_cache.reset(token)


def resolve_task(task_dir: TaskInput | TaskSource) -> ResolvedTask:
    """Read defaults and runtime together, then classify the validated task exactly once."""
    if isinstance(task_dir, ResolvedTask):
        return task_dir
    if isinstance(task_dir, TaskSource):
        # A generated bundle before its final lock is written must not enter the path cache.
        return _classify(task_dir)
    path = Path(task_dir).resolve()
    cache = resolution_cache.get()
    if cache is not None and path in cache.tasks:
        return cache.tasks[path]
    task = _classify(read_source(path))
    if cache is not None:
        cache.tasks[path] = task
    return task


def _classify(source: TaskSource) -> ResolvedTask:
    name, runtime = runtime_defaults(source.manifest, source.root / DATASET_FILE)
    if source.external_efe:
        return ExternalEFE(source, name, runtime)
    meta = parse_chamber_meta(source.data.get("metadata") or {})
    if meta.kind == "build":
        return BuildTask(source, name, runtime, meta)
    if meta.is_native:
        for key in ("max_envs", "vram_per_env_gb"):
            value = getattr(meta.world, key)
            if value is not None:
                runtime[key] = value
    variant = AdapterWorld if meta.is_native else EngineWorld
    return variant(source, name, runtime, meta)
