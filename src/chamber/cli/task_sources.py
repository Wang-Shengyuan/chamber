"""Offline identity of tasks selected from local directories and sparse Hub checkouts."""

import hashlib
import json
import subprocess
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from pydantic import Field

from chamber.registry import (
    MARKER_FILE,
    CachedDatasetEntry,
    HubClient,
    HubError,
    dataset_cache_dirs,
    public_metadata,
    public_url,
)
from chamber.spec.dataset import DATASET_FILE, DatasetConfig, TaskSource, load_dataset, read_source
from chamber.spec.resolve import resolution_scope, resolve_task
from chamber.spec.schema import ChamberMetaMissingError


class _Checkout(CachedDatasetEntry):
    git_url: str = Field(min_length=1)
    commit: str = Field(pattern=r"^[0-9a-f]{40}([0-9a-f]{24})?$")

    @classmethod
    def read(cls, root: Path) -> "_Checkout | None":
        try:
            entry = cls.model_validate_json((root / MARKER_FILE).read_bytes())
        except (OSError, ValueError):
            return None
        return entry if root.name == entry.cache_key() else None


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _dataset_commit(root: Path) -> str | None:
    """Only an observed local HEAD is a revision. Registry pins are requests."""
    with suppress(OSError, subprocess.SubprocessError):
        return subprocess.check_output(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=root,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    return None


def _local_source(root: Path, ref: str | None, hub: HubClient | None) -> dict:
    info = {"kind": "local", "dataset": ref, "commit": _dataset_commit(root)}
    if ref and hub:
        with suppress(HubError):
            declared = hub.entry(ref)
            directory = hub.local_path(declared)
            if directory and directory.resolve() == root:
                info["requested_revision"] = declared.git_commit_id
    return info


def _snapshot(path: Path, checkout: _Checkout | None) -> tuple[TaskSource, dict]:
    """Share the resolved Hub worker settings with planning, without importing an adapter."""
    if checkout:
        with suppress(ChamberMetaMissingError):
            task = resolve_task(path)
            return task.source, task.runtime
    # Standalone and vanilla Harbor tasks must still be selectable for linting.
    source = read_source(path)
    return source, source.manifest.get("runtime", {})


@dataclass(frozen=True)
class _Task:
    path: Path
    source: TaskSource
    dataset: DatasetConfig | None
    sort_key: tuple[str, ...]
    info: dict


class TaskSelection(list[Path]):
    """Keep path-based callers working while carrying one snapshot through sharding."""

    def __init__(self, items: Iterable[_Task]):
        self.items = tuple(items)
        super().__init__(item.path for item in self.items)

    def shard(self, index: int, total: int) -> "TaskSelection":
        ordered = sorted(self.items, key=lambda item: item.sort_key)
        return TaskSelection(ordered[index::total])


@resolution_scope()
def unique_tasks(
    tasks: Iterable[Path],
    *,
    selectors: dict[Path, list[str]] | None = None,
    registry: str | Path | None = None,
) -> TaskSelection:
    """Keep the first execution path and every selector for each logical task."""
    if isinstance(tasks, TaskSelection):
        return tasks

    @cache
    def offline_registry() -> HubClient | None:
        with suppress(HubError):
            return HubClient.from_env(registry, offline=True)
        return None

    @cache
    def dataset_at(root: Path) -> DatasetConfig | None:
        manifest = root / DATASET_FILE
        return load_dataset(manifest) if manifest.is_file() else None

    caches = dataset_cache_dirs()
    read_checkout = cache(_Checkout.read)
    local_source = cache(_local_source)
    selected: dict[tuple[str, ...], _Task] = {}
    for task in dict.fromkeys(tasks):
        path = task.resolve()
        checkout = next((p for p in (path, *path.parents) if p.parent in caches), None)
        entry = read_checkout(checkout) if checkout else None
        source, runtime = _snapshot(path, entry)
        root = source.root
        dataset = dataset_at(root)
        ref = dataset.ref if dataset else None
        settings = _digest([source.data, ref, runtime, source.manifest.get("assets", [])])
        suite = entry or dataset
        via = list(
            dict.fromkeys(
                suite.ref if suite and name == suite.name else name
                for name in (selectors or {}).get(task, [])
            )
        )
        if entry and checkout:
            repo = public_url(entry.git_url)
            relative = path.relative_to(checkout).as_posix()
            identity = ("hub", repo, entry.commit, relative)
            key = (*identity, settings)
            info = {
                "kind": "hub",
                "dataset": ref or entry.ref,
                "checkout": entry.ref,
                "selected_by": via or [entry.ref],
                "repository": repo
                if repo.startswith(("https://", "http://", "ssh://", "git://"))
                else None,
                "requested_revision": entry.git_commit_id,
                "commit": entry.commit,
                "path": relative,
                "task_variant": _digest(key),
            }
        else:
            # Use the resolved path only to distinguish otherwise identical local copies.
            identity = ("local", path.as_posix())
            relative = path.relative_to(root).as_posix() if path != root else path.name
            key = ("local", ref or "", relative, settings, *reversed(root.parts))
            if checkout:
                info = {"kind": "unknown", "commit": None}
            else:
                info = {
                    **local_source(root, ref, offline_registry() if ref else None),
                    "selected_by": via or ([ref] if ref else []),
                    "task_variant": _digest(identity),
                }
        previous = selected.get(identity)
        if previous:
            if previous.sort_key != key:
                raise ValueError(
                    f"conflicting effective task configuration for {relative}: "
                    f"{previous.path} and {task}. Check inherited defaults and runtime options."
                )
            if "selected_by" in info:
                previous.info["selected_by"] = list(
                    dict.fromkeys([*previous.info["selected_by"], *info["selected_by"]])
                )
        else:
            selected[identity] = _Task(task, source, dataset, key, public_metadata(info))
    return TaskSelection(selected.values())


def task_sources(tasks: Iterable[Path]) -> dict[str, dict]:
    """Use the same keys as the plan and rollout details, including suite symlinks."""
    return {str(item.path): item.info for item in unique_tasks(tasks).items}
