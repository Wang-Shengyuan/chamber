"""Unified asset resolver and puller: `hf://`, `https://` and local asset sources.

A store asset (no task-local `path`) lives in the host's asset store at
`$CHAMBER_ASSETS_DIR/<name>/<version>` (default `~/.cache/chamber/assets/<name>/<version>`),
or wherever `$CHAMBER_ASSET_<NAME>` points. An asset may also say where to fetch it from:

```toml
[[metadata.chamber.world.scene.assets]]   # also build.scene.assets, verify.assets
name = "kitchen-objects"
version = "v1"
source = "hf://org/repo@rev"               # hf://datasets/org/repo@rev for a dataset repo
subpath = "objects"                        # optional: only this part of the repo
sha256 = "..."                             # optional: chamber.spec.digest.path_digest pin
optional = true                            # mount when present, skip when absent
```

A store-backed `build.inputs` entry (no `path`) takes the same `source` / `subpath` keys:

```toml
[metadata.chamber.build]
inputs = [{ name = "scene.blend", version = "v1", source = "hf://datasets/org/data@rev",
            subpath = "scenes/a.blend", sha256 = "..." }]
```

A dataset may declare shared assets in its `dataset.toml` (`[[assets]]`, same keys).
`chamber assets list` shows every declared asset and whether it is cached;
`chamber assets pull` downloads the ones with a `source` (Hugging Face through
`huggingface_hub.snapshot_download`, honouring `$HF_ENDPOINT`, e.g. a mirror such as
`https://hf-mirror.com`).
"""

import os
import shutil
import urllib.request
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from chamber.spec.dataset import read_task
from chamber.spec.digest import path_digest
from chamber.spec.runtime_spec import (
    DEFAULT_ASSETS_DIR,
    asset_env_var,
    assets_dir,
    cache_path,
    local_path,
    store_path,
)

HF_SCHEME = "hf://"
HF_REPO_TYPES = {"datasets": "dataset", "spaces": "space", "models": "model"}


class AssetError(RuntimeError):
    """An asset source is malformed, or fetching / checking it failed."""


@dataclass(frozen=True)
class HFSource:
    """`hf://[datasets/|spaces/]<org>/<repo>[@<rev>][/<subpath>]`."""

    repo_id: str
    revision: str | None = None
    repo_type: str = "model"
    subpath: str | None = None


def parse_hf(source: str) -> HFSource:
    if not source.startswith(HF_SCHEME):
        raise AssetError(f"{source!r} is not an hf:// source")
    rest = source[len(HF_SCHEME) :]
    parts = rest.split("/")
    repo_type = "model"
    if parts and parts[0] in HF_REPO_TYPES:
        repo_type = HF_REPO_TYPES[parts.pop(0)]
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise AssetError(f"{source!r}: expected hf://<org>/<repo>[@<rev>][/<subpath>]")
    org, repo, sub = parts[0], parts[1], parts[2:]
    revision = None
    if "@" in repo:
        repo, _, revision = repo.partition("@")
        if not repo or not revision:
            raise AssetError(f"{source!r}: empty repo or revision")
    if "@" in org:
        raise AssetError(f"{source!r}: '@' belongs after the repo name")
    subpath = "/".join(sub) or None
    if subpath is not None:
        _relative(subpath, source)
    return HFSource(f"{org}/{repo}", revision, repo_type, subpath)


def _relative(path: str, where: str) -> str:
    parts = PurePosixPath(path).parts
    if path.startswith("/") or not parts or ".." in parts:
        raise AssetError(f"{where}: subpath {path!r} must be relative")
    return path


@dataclass(frozen=True)
class AssetDecl:
    """One declared store asset (from a task.toml or a dataset.toml)."""

    name: str
    version: str
    source: str | None = None
    subpath: str | None = None
    sha256: str | None = None
    optional: bool = False
    origin: str = ""  # Where it is declared (e.g. `suite/task:world.scene.assets`).

    @classmethod
    def from_mapping(cls, data: Mapping, origin: str = "") -> "AssetDecl":
        try:
            return cls(
                name=str(data["name"]),
                version=str(data["version"]),
                source=data.get("source"),
                subpath=data.get("subpath"),
                sha256=data.get("sha256"),
                optional=bool(data.get("optional", False)),
                origin=origin,
            )
        except KeyError as exc:
            raise AssetError(f"{origin}: asset needs {exc.args[0]!r}") from None


# --------------------------------------------------------------------------- declarations


def _store_assets(entries: Iterable, origin: str) -> list[AssetDecl]:
    out = []
    for entry in entries or []:
        if not isinstance(entry, Mapping) or "version" not in entry:
            continue  # Plain task paths (`"input/x.png"`).
        path = entry.get("path")
        if path is not None and not str(path).startswith("/"):
            continue  # Ships in the task dir.
        out.append(AssetDecl.from_mapping(entry, origin))
    return out


def task_assets(task_dir: Path) -> list[AssetDecl]:
    """Store assets a task declares: scene assets, `verify.assets` and store-backed inputs."""
    task_dir = Path(task_dir)
    data = read_task(task_dir)
    meta = data.get("metadata", {}).get("chamber", {})
    label = data.get("task", {}).get("name") or task_dir.name
    found: list[AssetDecl] = []
    for kind in ("world", "build"):
        table = meta.get(kind) or {}
        scene = table.get("scene") or {}
        found += _store_assets(scene.get("assets"), f"{label}:{kind}.scene.assets")
    found += _store_assets((meta.get("verify") or {}).get("assets"), f"{label}:verify.assets")
    found += _store_assets((meta.get("build") or {}).get("inputs"), f"{label}:build.inputs")
    return found


def dataset_assets(config) -> list[AssetDecl]:
    """A dataset's own `[[assets]]` plus every asset its tasks declare (deduplicated)."""
    found = [
        AssetDecl.from_mapping(a.model_dump(), f"{config.name}:dataset.toml")
        for a in getattr(config, "assets", ())
    ]
    for task_dir in config.all_task_dirs():
        found += task_assets(task_dir)
    return unique(found)


def unique(decls: Iterable[AssetDecl]) -> list[AssetDecl]:
    """First declaration of each `name@version` wins (a later one may add a `source`)."""
    out: dict[tuple[str, str], AssetDecl] = {}
    for decl in decls:
        key = (decl.name, decl.version)
        if key not in out or (out[key].source is None and decl.source is not None):
            out[key] = decl
    return list(out.values())


# --------------------------------------------------------------------------- pulling


def _check_sha(decl: AssetDecl, path: Path) -> None:
    if decl.sha256 is None:
        return
    digest = path_digest(path)
    if digest != decl.sha256:
        raise AssetError(
            f"asset {decl.name}@{decl.version}: content sha256 {digest} != declared {decl.sha256}"
        )


def _pull_hf(decl: AssetDecl, dest: Path, environ: Mapping[str, str]) -> None:
    hf = parse_hf(decl.source or "")
    subpath = "/".join(p for p in (hf.subpath, decl.subpath) if p) or None
    try:
        from huggingface_hub import snapshot_download
    except ImportError:  # pragma: no cover - depends on the host
        raise AssetError("`pip install huggingface_hub` to pull hf:// assets") from None
    staging = dest.parent / f".{dest.name}.download"
    shutil.rmtree(staging, ignore_errors=True)
    kwargs = {
        "repo_id": hf.repo_id,
        "revision": hf.revision,
        "repo_type": hf.repo_type,
        "local_dir": str(staging),
    }
    if subpath:
        kwargs["allow_patterns"] = [subpath, f"{subpath}/**"]
    endpoint = environ.get("HF_ENDPOINT")
    if endpoint:
        kwargs["endpoint"] = endpoint
    try:
        snapshot_download(**kwargs)
        root = staging / subpath if subpath else staging
        if not root.exists():
            raise AssetError(f"asset {decl.name}: {decl.source} has no {subpath!r}")
        shutil.rmtree(staging / ".cache" / "huggingface", ignore_errors=True)
        if (staging / ".cache").is_dir() and not any((staging / ".cache").iterdir()):
            (staging / ".cache").rmdir()
        root.rename(dest)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _pull_https(decl: AssetDecl, dest: Path) -> None:
    tmp = dest.parent / f".{dest.name}.download"
    try:
        with urllib.request.urlopen(decl.source, timeout=60) as resp, tmp.open("wb") as f:  # noqa: S310
            shutil.copyfileobj(resp, f)
        tmp.rename(dest)
    finally:
        tmp.unlink(missing_ok=True)


def pull(decl: AssetDecl, environ: Mapping[str, str] | None = None, *, force: bool = False) -> Path:
    """Fetch `decl` into the asset store (no-op when already present); returns its path.

    An explicit `$CHAMBER_ASSET_<NAME>` override is the user's own copy: it is returned
    when present and never downloaded into or deleted (not even with `force`).
    """
    env = os.environ if environ is None else environ
    var = asset_env_var(decl.name)
    if env.get(var):
        explicit = store_path(decl.name, decl.version, env)
        if not explicit.exists():
            raise AssetError(f"asset {decl.name}@{decl.version}: ${var}={explicit} does not exist")
        return explicit
    if not force:
        existing = local_path(decl.name, decl.version, env)
        if existing is not None:
            return existing
    dest = cache_path(decl.name, decl.version, env)
    if decl.source is None:
        raise AssetError(
            f"asset {decl.name}@{decl.version} has no `source`: place it at {dest} or set ${var}"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_dir():
        shutil.rmtree(dest)
    elif dest.exists():
        dest.unlink()
    if decl.source.startswith(HF_SCHEME):
        _pull_hf(decl, dest, env)
    elif decl.source.startswith("https://"):
        _pull_https(decl, dest)
    else:
        raise AssetError(f"asset {decl.name}: unsupported source {decl.source!r}")
    try:
        _check_sha(decl, dest)
    except AssetError:
        shutil.rmtree(dest, ignore_errors=True) if dest.is_dir() else dest.unlink(missing_ok=True)
        raise
    return dest


__all__ = [
    "DEFAULT_ASSETS_DIR",
    "AssetDecl",
    "AssetError",
    "HFSource",
    "assets_dir",
    "cache_path",
    "dataset_assets",
    "local_path",
    "parse_hf",
    "pull",
    "store_path",
    "task_assets",
    "unique",
]
