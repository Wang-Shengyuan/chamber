"""Dataset manifests and single-level task inheritance (no Harbor dependency)."""

import copy
import fnmatch
import math
import os
import tomllib
from collections.abc import Iterable, Iterator, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from chamber.spec.compat.efe import is_efe
from chamber.spec.engines import ENGINE_PATTERN
from chamber.spec.schema import AssetRef

if TYPE_CHECKING:
    from chamber.spec.resolve import ResolvedTask

DATASET_FILE = "dataset.toml"
STAGED_HEADER = (
    "# Staged by Chamber from a chamber/0.4 task source; do not edit (regenerated on demand).\n"
)


@dataclass
class ResolutionCache:
    documents: dict[Path, tuple[str, dict]] = field(default_factory=dict)
    tasks: dict[Path, "ResolvedTask"] = field(default_factory=dict)
    file_digests: dict[tuple[Path, int, int, int, int], str] = field(default_factory=dict)


resolution_cache: ContextVar[ResolutionCache | None] = ContextVar("resolution_cache", default=None)


def _document(path: Path) -> tuple[str, dict]:
    cache = resolution_cache.get()
    if cache is not None and path in cache.documents:
        return cache.documents[path]
    text = path.read_bytes().decode("utf-8")  # Preserve CRLF for the staging digest.
    document = text, tomllib.loads(text)
    if cache is not None:
        cache.documents[path] = document
    return document


class DatasetError(LookupError):
    """A dataset is unknown, malformed or selects no task."""


def check_suite_directory(path: Path) -> None:
    if path.is_file():
        raise DatasetError(
            f"{path}: expected a directory, found a regular file. "
            "Check out the suite with POSIX symlinks enabled on Linux, macOS or WSL2."
        )


class DatasetConfig(BaseModel):
    """The `[dataset]` table of one `dataset.toml` (plus where it was found)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]*$")
    version: str = Field(default="1.0", min_length=1)
    description: str = ""
    kind: Literal["world", "build", "mixed"] = "world"
    engines: tuple[str, ...] = ()
    default_agent: str | None = None
    primary_metric: str = "success"
    metric_script: str | None = None
    tasks: tuple[str, ...] = ("*",)
    # Optional scoring scope, using the same name globs and required tags as task_dirs.
    official_tasks: tuple[str, ...] = ()
    official_tags: tuple[str, ...] = ()
    assets: tuple[AssetRef, ...] = ()  # Top-level `[[assets]]` of the dataset.toml.
    path: Path = Field(exclude=True)

    @field_validator("assets")
    @classmethod
    def _store_assets(cls, values: tuple[AssetRef, ...]) -> tuple[AssetRef, ...]:
        names = [(a.name, a.version) for a in values]
        if len(set(names)) != len(names):
            raise ValueError("dataset assets must be unique by name@version")
        if any(a.path is not None for a in values):
            raise ValueError("dataset assets are store assets: drop `path`")
        return values

    @field_validator("engines")
    @classmethod
    def _engine_ids(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        import re

        bad = [v for v in values if not re.match(ENGINE_PATTERN, v)]
        if bad:
            raise ValueError(f"engines must be engine ids (name@version); got {bad}")
        return values

    @field_validator("metric_script")
    @classmethod
    def _script(cls, value: str | None) -> str | None:
        if value is not None:
            path = Path(value)
            if not path.parts or path.is_absolute() or ".." in path.parts:
                raise ValueError("metric_script must be a relative path inside the dataset")
        return value

    @field_validator("tasks")
    @classmethod
    def _relative(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        bad = [v for v in values if v.startswith("/") or ".." in Path(v).parts]
        if bad or not values:
            raise ValueError(f"tasks must be non-empty globs relative to the dataset; got {bad}")
        return values

    @property
    def ref(self) -> str:
        return f"{self.name}@{self.version}"

    @property
    def dir(self) -> Path:
        return self.path.parent

    def all_task_dirs(self) -> list[Path]:
        """Every task dir the `tasks` patterns select, in pattern order (deduplicated)."""
        out: list[Path] = []
        for pattern in self.tasks:
            prefix = self.dir
            for part in Path(pattern).parts:
                if any(char in part for char in "*?["):
                    break
                prefix /= part
                check_suite_directory(prefix)
            matches = sorted(self.dir.glob(pattern))
            for match in matches:
                if (match / "task.toml").is_file() and match not in out:
                    out.append(match)
        return out

    def task_dirs(
        self, task_names: Sequence[str] | None = None, *, tags: Sequence[str] = ()
    ) -> list[Path]:
        """The selected task dirs, filtered by `task_names` globs (any match keeps a task)."""
        dirs = self.all_task_dirs()
        if task_names:
            dirs = [d for d in dirs if _matches(d, task_names)]
        return filter_tags(dirs, tags)

    def summary(self) -> dict[str, object]:
        data = self.model_dump(mode="json", exclude_none=False)
        if not data["assets"]:
            data.pop("assets")
        else:
            data["assets"] = [
                {k: v for k, v in a.items() if v not in (None, False)} for a in data["assets"]
            ]
        return {
            **data,
            "path": str(self.dir),
            "n_tasks": len(self.all_task_dirs()),
        }


def filter_tags(dirs: list[Path], tags: Sequence[str]) -> list[Path]:
    """Require all requested tags, including inherited dataset defaults."""
    if not tags:
        return dirs
    wanted = set(tags)
    return [
        d
        for d in dirs
        if wanted.issubset(
            read_source(d).data.get("metadata", {}).get("chamber", {}).get("tags", ())
        )
    ]


def _task_name(task_dir: Path) -> str | None:
    try:
        return _document(task_dir.resolve() / "task.toml")[1].get("task", {}).get("name")
    except (OSError, tomllib.TOMLDecodeError):
        return None


def _matches(task_dir: Path, patterns: Iterable[str]) -> bool:
    names = [task_dir.name, _task_name(task_dir) or ""]
    return any(fnmatch.fnmatchcase(n, p) for p in patterns for n in names if n)


def load_dataset(path: Path) -> DatasetConfig:
    """Parse one `dataset.toml`; raises `DatasetError`."""
    path = Path(path).resolve()
    try:
        _, data = _document(path)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise DatasetError(f"{path}: {exc}") from None
    table = data.get("dataset")
    if not isinstance(table, dict) or set(data) - {"dataset", "assets", "runtime", "defaults"}:
        raise DatasetError(
            f"{path}: needs exactly one [dataset] table (optional defaults/runtime/assets)"
        )
    chamber_defaults(data, path)
    if "assets" in table:
        raise DatasetError(f"{path}: declare assets as top-level [[assets]], not dataset.assets")
    try:
        return DatasetConfig(**table, assets=tuple(data.get("assets") or ()), path=path)
    except ValidationError as exc:
        raise DatasetError(f"{path}: {exc}") from None


def chamber_defaults(data: dict[str, Any], path: Path) -> dict[str, Any]:
    defaults = data.get("defaults", {})
    if (
        not isinstance(defaults, dict)
        or set(defaults) - {"chamber"}
        or not isinstance(defaults.get("chamber", {}), dict)
    ):
        raise DatasetError(f"{path}: expected [defaults.chamber]")
    return defaults.get("chamber", {})


def dataset_root(task_dir: Path, *, levels: int | None = None) -> Path:
    task = Path(task_dir).resolve()
    return next((p for p in task.parents[:levels] if (p / DATASET_FILE).is_file()), task)


def _merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def file_refs(table: dict[str, Any]) -> Iterator[tuple[dict[str, Any], str, str, str]]:
    """Mutable references to source files, excluding import strings and opaque kwargs."""
    for route in (
        "world.adapter",
        "world.scene.config",
        "world.scene.entry",
        "build.scene.config",
        "build.scene.entry",
        "verify.entry",
    ):
        parent = table
        *parts, key = route.split(".")
        for part in parts:
            parent = parent.get(part) if isinstance(parent, dict) else None
        value = parent.get(key) if isinstance(parent, dict) else None
        if not isinstance(value, str):
            continue
        if key == "adapter":
            path, sep, attr = value.partition(":")
            if sep and path.endswith(".py"):
                yield parent, key, path, ":" + attr
        else:
            yield parent, key, value, ""
    for key in ("world", "build", "verify"):
        section = table.get(key)
        if not isinstance(section, dict):
            continue
        container = section if key == "verify" else section.get("scene")
        if isinstance(container, dict) and isinstance(container.get("assets"), list):
            for asset in container["assets"]:
                if isinstance(asset, dict) and isinstance(asset.get("path"), str):
                    yield asset, "path", asset["path"], ""
    if isinstance(table.get("world"), str):
        yield table, "world", table["world"], ""


@dataclass(frozen=True)
class TaskSource:
    path: Path
    root: Path
    text: str
    data: dict[str, Any]
    manifest: dict[str, Any]
    external_efe: bool = False

    @property
    def staged(self) -> bool:
        return self.text.startswith(STAGED_HEADER)


def read_source(task_dir: Path) -> TaskSource:
    """Expand the nearest manifest, retaining the original TOML for lock edits."""
    task = Path(task_dir).resolve()
    text, raw = _document(task / "task.toml")
    data = copy.deepcopy(raw)
    root = dataset_root(task)
    manifest = root / DATASET_FILE
    info = _document(manifest)[1] if manifest.is_file() else {}
    source = TaskSource(task, root, text, data, info, is_efe(data))
    if root != task and not source.staged and not source.external_efe:
        _inherit(data, copy.deepcopy(chamber_defaults(info, manifest)), task, root)
    return source


def read_task(task_dir: Path) -> dict[str, Any]:
    return read_source(task_dir).data


def _inherit(data: dict, defaults: dict, task: Path, root: Path) -> None:
    manifest = root / DATASET_FILE
    if not defaults:
        return
    for parent, key, path, suffix in file_refs(defaults):
        if Path(path).is_absolute():
            continue  # Container paths are not local files.
        if not (root / path).resolve().is_relative_to(root):
            raise ValueError(f"{manifest}: {path!r} outside the dataset root")
        parent[key] = os.path.relpath(root / path, task) + suffix
    metadata = data.setdefault("metadata", {})
    overrides = metadata.get("chamber", {})
    if isinstance(overrides, dict):
        metadata["chamber"] = _merge(defaults, overrides)


def dataset_runtime(task_dir: Path) -> tuple[str, dict[str, Any]]:
    """Dataset name and validated worker defaults. Standalone tasks need no manifest."""
    path = dataset_root(task_dir) / DATASET_FILE
    data = _document(path)[1] if path.is_file() else {}
    return runtime_defaults(data, path)


def isolation_options(config):
    """Validate lane reset configuration without loading a simulator or rollout runtime."""
    fields = {"spacing_m", "reset_subtrees"}
    if not isinstance(config, dict) or config.keys() - fields:
        raise ValueError(f"expected a table with keys from {sorted(fields)}")
    spacing = config.get("spacing_m")
    if spacing is not None and (
        type(spacing) not in (int, float) or not math.isfinite(spacing) or spacing <= 0
    ):
        raise ValueError("spacing_m must be finite and positive")
    children = config.get("reset_subtrees", [])
    if not isinstance(children, list) or not all(
        isinstance(child, str) and child.isidentifier() for child in children
    ):
        raise ValueError("reset_subtrees must list direct child names")
    return spacing, tuple(children)


def runtime_defaults(data: dict[str, Any], path: Path) -> tuple[str, dict[str, Any]]:
    name = data.get("dataset", {}).get("name", path.parent.name)
    runtime = data.get("runtime", {})
    if not isinstance(runtime, dict):
        raise ValueError(f"{path}: [runtime] must be a table")
    if runtime.get("graphics", "none") not in ("none", "egl", "vulkan", "kit"):
        raise ValueError(f"{path}: runtime.graphics must be none, egl, vulkan or kit")
    for key in ("startup_timeout_s", "reset_timeout_s", "verify_timeout_s", "episode_timeout_s"):
        if key in runtime:
            value = runtime[key]
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{path}: runtime.{key} must be finite and > 0")
    if not isinstance(runtime.get("vector_kwargs", {}), dict):
        raise ValueError(f"{path}: runtime.vector_kwargs must be a table")
    if "isolation" in runtime:
        try:
            isolation_options(runtime["isolation"])
        except ValueError as exc:
            raise ValueError(f"{path}: runtime.isolation {exc}") from exc
    count = runtime.get("max_envs", 1)
    if type(count) is not int or count < 1:
        raise ValueError(f"{path}: runtime.max_envs must be a positive integer")
    cost = runtime.get("vram_per_env_gb", 0)
    if type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0:
        raise ValueError(f"{path}: runtime.vram_per_env_gb must be finite and >= 0")
    if not isinstance(runtime.get("warm_reset", True), bool):
        raise ValueError(f"{path}: runtime.warm_reset must be a boolean")
    paths = runtime.get("prepend_path", {})
    if not isinstance(paths, dict) or any(
        key not in ("PYTHONPATH", "LD_LIBRARY_PATH")
        or not isinstance(items, list)
        or any(not isinstance(item, str) or not item for item in items)
        for key, items in paths.items()
    ):
        raise ValueError(f"{path}: runtime.prepend_path requires lists of loader paths")
    required = runtime.get("required_env", [])
    if not isinstance(required, list) or not all(
        isinstance(key, str) and key.isascii() and key.isidentifier() for key in required
    ):
        raise ValueError(f"{path}: runtime.required_env must be a list of environment names")
    threads = runtime.get("cpu_threads", 1)
    if type(threads) is not int or threads < 1:
        raise ValueError(f"{path}: runtime.cpu_threads must be a positive integer")
    pace = runtime.get("render_pace_ms", 0)
    if type(pace) not in (int, float) or not math.isfinite(pace) or pace < 0:
        raise ValueError(f"{path}: runtime.render_pace_ms must be finite and >= 0")
    return name, copy.deepcopy(runtime)
