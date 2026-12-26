"""Benchmark datasets (suites): `benchmarks/<suite>/dataset.toml` + its task directories.

The Harbor-style evaluation unit above single tasks::

    [dataset]
    name = "3dcodebench"
    version = "1.0"
    description = "Image-to-3D parametric CAD / Blender reconstruction."
    kind = "build"
    engines = ["blender@4.2"]
    default_agent = "build"
    primary_metric = "success"
    tasks = ["*"]          # globs relative to the dataset dir, or an explicit ordered list

    [[assets]]             # optional: store assets shared by the suite (`chamber assets`)
    name = "objaverse-subset"
    version = "v1"
    source = "hf://org/repo@rev"   # or https://...; optional `subpath`, `sha256`
    optional = true

`DatasetRegistry` discovers every `*/dataset.toml` under its roots: `$CHAMBER_DATASETS_DIR`
(`:`-separated dirs), `./benchmarks` and the repository's `benchmarks/` (editable installs),
first root wins on a name clash. `resolve("name[@version]")` finds one dataset and
`DatasetConfig.task_dirs(task_names)` lists its task dirs in order, optionally filtered by
`-t / --task-name` globs (matched against the task dir name and the `[task].name`).

A dataset not found under the local roots (or not at the requested version) falls back to
the Chamber Hub registry (`chamber.registry`): `DatasetRegistry(registry=...)` (the
`--registry` value), else `$CHAMBER_REGISTRY`, else the public Hub. An empty string
disables the fallback. `resolve_dataset(ref, registry=...)` is the
one-call form.
"""

import os
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from chamber.registry import HubClient, HubError
from chamber.spec.dataset import DATASET_FILE, DatasetConfig, DatasetError, load_dataset

DATASETS_DIR_ENV = "CHAMBER_DATASETS_DIR"
REPO_BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"


def default_roots(environ: dict[str, str] | None = None) -> list[Path]:
    env = os.environ if environ is None else environ
    roots = [Path(p).expanduser() for p in env.get(DATASETS_DIR_ENV, "").split(":") if p.strip()]
    for candidate in (Path.cwd() / "benchmarks", REPO_BENCHMARKS):
        if candidate.is_dir() and candidate.resolve() not in [r.resolve() for r in roots]:
            roots.append(candidate)
    return roots


def hub_dataset(client: HubClient, ref: str) -> DatasetConfig:
    """Dataset `ref` of a hub registry, materialized locally (raises `DatasetError`).

    The resolved dir's `dataset.toml` is used when present; a dir without one (task dirs
    only) is a dataset of every task under it, named after the registry entry."""
    try:
        entry = client.entry(ref)
        root = client.resolve(ref)
    except HubError as exc:
        raise DatasetError(str(exc)) from None
    if (root / DATASET_FILE).is_file():
        return load_dataset(root / DATASET_FILE)
    try:
        return DatasetConfig(
            name=entry.name,
            version=entry.version,
            description=entry.description,
            tasks=("*",),
            path=(root / DATASET_FILE).resolve(),
        )
    except ValidationError as exc:
        raise DatasetError(f"{entry.ref}: {exc}") from None


class DatasetRegistry:
    """Datasets discovered under `roots` (default: `default_roots()`), by name.

    `registry` (a `registry.json` path, a dir holding one, or an `http(s)://` URL; default
    `$CHAMBER_REGISTRY` or the public Hub) is the fallback of `resolve`."""

    def __init__(
        self,
        roots: Sequence[Path] | None = None,
        *,
        registry: str | os.PathLike[str] | None = None,
        hub: HubClient | None = None,
    ) -> None:
        self.roots = [Path(r) for r in (default_roots() if roots is None else roots)]
        self._datasets: dict[str, DatasetConfig] | None = None
        self._registry = registry
        self._hub = hub
        self._hub_loaded = hub is not None

    @property
    def datasets(self) -> dict[str, DatasetConfig]:
        if self._datasets is None:
            found: dict[str, DatasetConfig] = {}
            for root in self.roots:
                if not root.is_dir():
                    continue
                for path in sorted(root.glob(f"*/{DATASET_FILE}")):
                    config = load_dataset(path)
                    found.setdefault(config.name, config)
            self._datasets = dict(sorted(found.items()))
        return self._datasets

    @property
    def hub(self) -> HubClient | None:
        """Load the catalog only on demand. An empty registry disables the Hub."""
        if not self._hub_loaded:
            try:
                self._hub = HubClient.from_env(self._registry)
            except HubError as exc:
                raise DatasetError(str(exc)) from None
            self._hub_loaded = True
        return self._hub

    def names(self) -> list[str]:
        return list(self.datasets)

    def resolve(self, ref: str) -> DatasetConfig:
        """`name` or `name@version`: local roots first, then the hub; raises `DatasetError`."""
        name, _, version = ref.partition("@")
        config = self.datasets.get(name)
        if config is not None and (not version or version == config.version):
            return config
        hub = self.hub
        if hub is not None:
            try:
                hub.entry(ref)
            except HubError as exc:
                if config is None:
                    known = ", ".join(self.datasets) or "none"
                    raise DatasetError(f"{exc}; local datasets: {known}") from None
            else:
                return hub_dataset(hub, ref)
        if config is None:
            known = ", ".join(self.datasets) or "none"
            raise DatasetError(f"unknown dataset {name!r}; known datasets: {known}")
        raise DatasetError(f"dataset {name!r} is version {config.version}, not {version}")

    def task_dirs(
        self, ref: str, task_names: Sequence[str] | None = None, *, tags: Sequence[str] = ()
    ) -> list[Path]:
        config = self.resolve(ref)
        dirs = config.task_dirs(task_names, tags=tags)
        if not dirs:
            wanted = list(task_names or [])
            raise DatasetError(f"dataset {config.ref} has no task matching {wanted}")
        return dirs


def resolve_dataset(
    ref: str,
    *,
    registry: str | os.PathLike[str] | None = None,
    roots: Sequence[Path] | None = None,
) -> DatasetConfig:
    """Dataset `ref`: `$CHAMBER_DATASETS_DIR` / `./benchmarks` first, then the hub registry."""
    return DatasetRegistry(roots, registry=registry).resolve(ref)


__all__ = [
    "DATASETS_DIR_ENV",
    "DATASET_FILE",
    "DatasetConfig",
    "DatasetError",
    "DatasetRegistry",
    "default_roots",
    "hub_dataset",
    "load_dataset",
    "resolve_dataset",
]
