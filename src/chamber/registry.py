"""Chamber Hub: benchmark datasets listed in a Harbor-compatible `registry.json`.

Benchmarks live outside the framework, in a hub repository (e.g. `chamber-hub/`) whose
`registry.json` lists them, so `chamber run -d <name>@<version>` works from anywhere::

    [                                   # Harbor's top-level list (or {"datasets": [...]})
      {"name": "pick-suite", "version": "1.0", "description": "...",
       "path": "pick-suite"},           # a dir next to registry.json: used in place
      {"name": "far-suite", "version": "2.0",
       "git_url": "https://github.com/org/chamber-hub.git",
       "git_commit_id": "3f2c...",      # optional commit / tag / branch pin
       "path": "benchmarks/far-suite"}  # sparse-checked-out subdir of that repo
    ]

* `HubRegistry.load(source)`: `source` is a `registry.json` file, a dir holding one, or an
  `http(s)://` URL (fetched with `urllib`, cached under `<cache>/registries/`; a cached
  copy is used when the URL is unreachable).
* `HubClient.resolve("name[@version]")` -> the local dataset dir (it holds `dataset.toml`
  and/or task dirs). An existing `<registry dir>/<path>` wins even with `git_url`
  (zero copy). Otherwise a git entry is fetched once into
  `<cache>/datasets/<name>@<version>-<hash12>/` (`git fetch --depth 1` of the pinned
  commit, sparse checkout of `path`); a later call is a cache hit with no git call.
* `$CHAMBER_REGISTRY` overrides the public Hub (empty disables it). `$CHAMBER_CACHE_DIR`
  sets the cache root (default `~/.cache/chamber`).

Harbor's `tasks` list (`RegistryTaskId`s) is kept on each entry for interoperability.
Stdlib + pydantic only (no Harbor): it imports anywhere `chamber.datasets` does.
"""

import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
import urllib.request
from collections.abc import Mapping, Sequence
from itertools import islice
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from chamber.spec.dataset import DATASET_FILE, DatasetError, check_suite_directory, load_dataset

REGISTRY_ENV = "CHAMBER_REGISTRY"
DEFAULT_REGISTRY = (
    "https://raw.githubusercontent.com/tsinghua-fib-lab/chamber-hub/main/registry.json"
)
CACHE_DIR_ENV = "CHAMBER_CACHE_DIR"
REGISTRY_FILE = "registry.json"
#: Written into a materialized git dataset once its checkout is complete.
MARKER_FILE = ".chamber-hub.json"
GIT_TIMEOUT_S = 600.0
HTTP_TIMEOUT_S = 30.0
# Explicit clients may materialize tasks outside $CHAMBER_CACHE_DIR. Never discover
# trusted caches by walking upwards looking for an arbitrary task-supplied marker.
_client_caches: set[Path] = set()


class HubError(LookupError):
    """A registry is unreadable, or a dataset is unknown or cannot be materialized."""


def public_url(value: str) -> str:
    """Remove URL credentials and signed parameters without changing the transport input."""
    if "://" not in value:
        return value
    try:
        url = urlsplit(value)
        host = url.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        if url.port is not None:
            host += f":{url.port}"
        return urlunsplit((url.scheme, host, url.path, "", ""))
    except ValueError:
        return "<invalid URL>"


def public_metadata(value: Any) -> Any:
    """Sanitize URL fields and URLs embedded in diagnostics before display or persistence."""
    if isinstance(value, str) and "://" in value:
        return re.sub(r"""[\w+.-]+://[^\s"<>]+""", lambda m: public_url(m.group()), value)
    if isinstance(value, dict):
        return {k: public_metadata(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [public_metadata(v) for v in value]
    return value


def build_registry(hub_root: Path, *, commit: str | None = None) -> list[dict[str, Any]]:
    """Build Harbor entries with canonical task paths and an optional public Git origin."""
    root = Path(hub_root).resolve()
    # Keep publication independent of the contributor's fork, SSH remote or checkout SHA.
    config = root / "registry.toml"
    origin = {}
    if config.is_file():
        try:
            settings = tomllib.loads(config.read_text())
            url = settings.get("git_url")
            if commit is None:
                commit = settings.get("commit")
        except (OSError, ValueError) as exc:
            raise HubError(f"{config}: {exc}") from exc
        if not isinstance(url, str) or not url.strip():
            raise HubError(f"{config}: expected a non-empty git_url")
        origin = {"git_url": public_url(url)}
    if commit is not None:
        if not isinstance(commit, str) or not re.fullmatch(
            r"[0-9a-fA-F]{7,40}|[0-9a-fA-F]{64}", commit
        ):
            raise HubError("commit must be a Git commit SHA")
        origin["git_commit_id"] = commit.lower()
    entries = []
    seen = set()
    for path in sorted(root.rglob(DATASET_FILE)):
        if any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        try:
            dataset = load_dataset(path)
            dirs = sorted({d.resolve().relative_to(root).as_posix() for d in dataset.task_dirs()})
            subpath = dataset.dir.relative_to(root).as_posix()
        except (DatasetError, ValueError) as exc:
            raise HubError(f"{path}: {exc}") from exc
        if dataset.ref in seen:
            raise HubError(f"{path}: duplicate dataset {dataset.ref}")
        seen.add(dataset.ref)
        entries.append(
            {
                "name": dataset.name,
                "version": dataset.version,
                "description": dataset.description,
                **origin,
                "path": subpath,
                "tasks": [{"name": Path(d).name, "path": d} for d in dirs],
            }
        )
    if not entries:
        raise HubError(f"{root}: no {DATASET_FILE} manifests found")
    return public_metadata(entries)


def write_registry(
    hub_root: Path, output: Path | None = None, *, check: bool = False, commit: str | None = None
) -> str:
    entries = build_registry(hub_root, commit=commit)
    target = output or hub_root / REGISTRY_FILE
    rendered = json.dumps(entries, indent=2, ensure_ascii=False) + "\n"
    if check:
        try:
            old = json.loads(target.read_text())
        except (ValueError, OSError) as exc:
            raise HubError(f"cannot check {target}: {exc}") from exc
        if old != entries:
            before = json.dumps(public_metadata(old), indent=2, ensure_ascii=False).splitlines()
            diff = difflib.unified_diff(
                before, rendered.splitlines(), str(target), "generated", n=1
            )
            raise HubError(f"{target} is stale:\n" + "\n".join(islice(diff, 16)))
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered)
    count = len({t["path"] for entry in entries for t in entry["tasks"]})
    return f"{target}: {len(entries)} datasets, {count} unique tasks"


def default_cache_dir(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    raw = env.get(CACHE_DIR_ENV)
    return Path(raw).expanduser() if raw else Path.home() / ".cache" / "chamber"


def dataset_cache_dirs() -> set[Path]:
    return _client_caches | {(default_cache_dir() / "datasets").resolve()}


def _is_url(source: str) -> bool:
    return source.lower().startswith(("http://", "https://"))


def _version_key(version: str) -> tuple[Any, ...]:
    """Sort key: numeric parts compare as numbers (`1.10` > `1.9`), others as text."""
    return tuple(
        (0, int(p), "") if p.isdigit() else (1, 0, p) for p in re.split(r"[.\-+]", version)
    )


class RegistryDatasetEntry(BaseModel):
    """One dataset of a `registry.json` (Harbor's `RegistryDataset` plus a Chamber suite)."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    name: str = Field(min_length=1)
    version: str = Field(default="1.0", min_length=1)
    description: str = ""
    path: str | None = None
    git_url: str | None = None
    git_commit_id: str | None = None
    tasks: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def ref(self) -> str:
        return f"{self.name}@{self.version}"

    def cache_key(self) -> str:
        """`<name>@<version>-<hash12>` of the git source (url, commit, path)."""
        raw = json.dumps([self.git_url, self.git_commit_id, self.path])
        return f"{self.ref}-{hashlib.sha256(raw.encode()).hexdigest()[:12]}"

    def cache_metadata(self, *, marker: bool = False) -> dict:
        """Preserve the original checkout lookup even when the stored URL is redacted."""
        omit = {"tasks", "description"} if marker else None
        data = public_metadata(self.model_dump(exclude=omit))
        public_key = RegistryDatasetEntry.model_validate(data).cache_key()
        if public_key != self.cache_key():
            data["cache_alias"] = [public_key, self.cache_key().rsplit("-", 1)[1]]
        return data


class CachedDatasetEntry(RegistryDatasetEntry):
    """Only on-disk cache records may refer to a pre-redaction cache key."""

    cache_alias: tuple[str, str] | None = Field(default=None, exclude=True)

    def cache_key(self) -> str:
        key = super().cache_key()
        if self.cache_alias:
            public_key, suffix = self.cache_alias
            if public_key == key and re.fullmatch("[0-9a-f]{12}", suffix):
                return f"{self.ref}-{suffix}"
        return key


class HubRegistry:
    """The datasets of one `registry.json` and where it came from."""

    def __init__(
        self, entries: Sequence[RegistryDatasetEntry], *, source: str, root: Path | None
    ) -> None:
        self.entries = list(entries)
        self.source = public_url(source)
        #: The dir of a local `registry.json` (None for a URL registry).
        self.root = root

    @classmethod
    def parse(
        cls, data: Any, *, source: str, root: Path | None = None, cached: bool = False
    ) -> "HubRegistry":
        """A Harbor top-level list, or `{"datasets": [...]}`."""
        source = public_url(source)
        items = data.get("datasets") if isinstance(data, dict) else data
        if not isinstance(items, list):
            raise HubError(f"{source}: expected a list of datasets or {{'datasets': [...]}}")
        try:
            model = CachedDatasetEntry if cached else RegistryDatasetEntry
            entries = [model.model_validate(item) for item in items]
        except ValidationError as exc:
            raise HubError(f"{source}: {exc.errors(include_input=False)}") from None
        return cls(entries, source=source, root=root)

    @classmethod
    def load(
        cls, source: str | os.PathLike[str], *, cache_dir: Path | None = None
    ) -> "HubRegistry":
        raw = os.fspath(source)
        if _is_url(raw):
            return cls.parse(_fetch_json(raw, cache_dir or default_cache_dir()), source=raw)
        path = Path(raw).expanduser()
        if path.is_dir():
            path = path / REGISTRY_FILE
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise HubError(f"cannot read registry {path}: {exc}") from None
        return cls.parse(data, source=str(path), root=path.resolve().parent)

    def names(self) -> list[str]:
        return sorted({e.name for e in self.entries})

    def find(self, ref: str) -> RegistryDatasetEntry:
        """`name` (its highest version) or `name@version`; raises `HubError`."""
        name, _, version = ref.partition("@")
        matches = [e for e in self.entries if e.name == name]
        if not matches:
            known = ", ".join(self.names()) or "none"
            raise HubError(f"unknown dataset {name!r} in registry {self.source}; known: {known}")
        if version:
            for entry in matches:
                if entry.version == version:
                    return entry
            have = ", ".join(e.version for e in matches)
            raise HubError(f"dataset {name!r} has no version {version} (have: {have})")
        return max(matches, key=lambda e: _version_key(e.version))


def _registry_cache_path(url: str, cache_dir: Path) -> Path:
    return cache_dir / "registries" / f"{hashlib.sha256(url.encode()).hexdigest()[:16]}.json"


def _fetch_json(url: str, cache_dir: Path) -> Any:
    """GET `url` as JSON; the last good copy (`<cache>/registries/<hash>.json`) is the
    fallback when the URL is unreachable."""
    cached = _registry_cache_path(url, cache_dir)
    try:
        with urllib.request.urlopen(url, timeout=HTTP_TIMEOUT_S) as resp:  # noqa: S310
            body = resp.read()
        data = json.loads(body)
    except (OSError, ValueError) as exc:
        try:
            return HubRegistry.parse(
                json.loads(cached.read_text()), source=url, cached=True
            ).entries
        except (OSError, ValueError):
            hint = (
                f"\nFor offline use, export {REGISTRY_ENV}=/path/to/local/chamber-hub"
                if url == DEFAULT_REGISTRY
                else ""
            )
            detail = type(exc).__name__ if public_url(url) != url else public_metadata(str(exc))
            raise HubError(f"cannot fetch registry {public_url(url)}: {detail}{hint}") from None
    cached.parent.mkdir(parents=True, exist_ok=True)
    entries = HubRegistry.parse(data, source=url).entries
    cached.write_text(json.dumps([e.cache_metadata() for e in entries]))
    return entries


def _git(args: Sequence[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    try:
        return subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            env=env,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise HubError(public_metadata(f"git {' '.join(args)}: {exc}")) from None


def _git_ok(args: Sequence[str], cwd: Path) -> str:
    out = _git(args, cwd)
    if out.returncode != 0:
        message = f"git {' '.join(args)} failed: {out.stderr.strip() or out.stdout.strip()}"
        raise HubError(public_metadata(message))
    return out.stdout.strip()


def _safe_subpath(path: str | None, where: str) -> str | None:
    if path is None or path in ("", "."):
        return None
    if not isinstance(path, str):
        raise HubError(f"{where}: expected a relative path, got {path!r}")
    parts = Path(path).parts
    if Path(path).is_absolute() or ".." in parts:
        raise HubError(f"{where}: path {path!r} must be relative, without '..'")
    return Path(path).as_posix()


def _suite_path(root: Path, subpath: str | None) -> Path:
    path = root / subpath if subpath else root
    try:
        check_suite_directory(path)
    except DatasetError as exc:
        raise HubError(str(exc)) from None
    return path


def git_checkout(entry: RegistryDatasetEntry, dest: Path) -> str:
    """Fetch `entry` into the fresh dir `dest` (sparse when `path` is set); its commit sha.

    `git fetch --depth 1 origin <git_commit_id | HEAD>`; a server that refuses a bare
    commit sha at depth 1 gets a full fetch, then the sha is checked out."""
    assert entry.git_url is not None
    sub = _safe_subpath(entry.path, entry.ref)
    dest.mkdir(parents=True)
    _git_ok(["init", "-q"], dest)
    _git_ok(["remote", "add", "origin", entry.git_url], dest)
    if sub is not None:
        # Suite manifests can link to tasks outside their own directory. Cone mode
        # also keeps files along each ancestor path (shared adapter and defaults).
        paths = {sub}
        for task in entry.tasks:
            path = _safe_subpath(task.get("path"), entry.ref)
            if path and not Path(path).is_relative_to(sub):
                paths.add(path)
        # `sparse-checkout set --cone` was added in Git 2.37; `init --cone` works on
        # Ubuntu 22.04 (Git 2.34) and newer Git versions alike.
        _git_ok(["sparse-checkout", "init", "--cone"], dest)
        _git_ok(["sparse-checkout", "set", "--", *sorted(paths)], dest)
    want = entry.git_commit_id or "HEAD"
    fetch = ["fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", want]
    if _git(fetch, dest).returncode == 0:
        target = "FETCH_HEAD"
    else:
        _git_ok(["fetch", "-q", "origin"], dest)
        target = want
    _git_ok(["-c", "advice.detachedHead=false", "checkout", "-q", target], dest)
    return _git_ok(["rev-parse", "HEAD"], dest)


class HubClient:
    """Resolves registry datasets to local dirs (see the module docstring)."""

    def __init__(
        self,
        registry: HubRegistry | str | os.PathLike[str],
        *,
        cache_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else default_cache_dir()
        self.registry = (
            registry
            if isinstance(registry, HubRegistry)
            else HubRegistry.load(registry, cache_dir=self.cache_dir)
        )
        if cache_dir is not None:
            _client_caches.add((self.cache_dir / "datasets").resolve())

    @classmethod
    def from_env(
        cls,
        registry: str | os.PathLike[str] | None = None,
        environ: Mapping[str, str] | None = None,
        *,
        offline: bool = False,
    ) -> "HubClient | None":
        """CLI > environment > public Hub. An explicit empty string disables the Hub."""
        env = os.environ if environ is None else environ
        source = registry if registry is not None else env.get(REGISTRY_ENV, DEFAULT_REGISTRY)
        if not source:
            return None
        if offline and _is_url(os.fspath(source)):
            path = _registry_cache_path(os.fspath(source), default_cache_dir(env))
            if not path.is_file():
                return None
            try:
                cached = HubRegistry.parse(
                    json.loads(path.read_text()), source=os.fspath(source), cached=True
                )
            except (OSError, ValueError) as exc:
                raise HubError(f"cannot read cached registry {path}: {exc}") from exc
            return cls(cached, cache_dir=default_cache_dir(env))
        return cls(source, cache_dir=env.get(CACHE_DIR_ENV) or None)

    def entry(self, ref: str) -> RegistryDatasetEntry:
        return self.registry.find(ref)

    def cache_path(self, entry: RegistryDatasetEntry) -> Path:
        """Where a git entry's checkout lives in the cache."""
        return self.cache_dir / "datasets" / entry.cache_key()

    def _in_place(self, entry: RegistryDatasetEntry) -> Path | None:
        root = self.registry.root
        if root is None or (entry.path is None and entry.git_url):
            return None
        path = _suite_path(root, _safe_subpath(entry.path, entry.ref))
        return path if path.is_dir() else None

    def local_path(self, entry: RegistryDatasetEntry) -> Path | None:
        """The dataset dir if it is available without any fetch, else None."""
        local = self._in_place(entry)
        if local is not None or entry.git_url is None:
            return local
        checkout = self.cache_path(entry)
        if not (checkout / MARKER_FILE).is_file():
            return None
        sub = _safe_subpath(entry.path, entry.ref)
        return _suite_path(checkout, sub)

    def resolve(self, ref: str) -> Path:
        """The local dir of dataset `ref`, fetching a git entry into the cache once."""
        return self.pull(self.entry(ref))

    def pull(self, entry: RegistryDatasetEntry, *, force: bool = False) -> Path:
        """Use a local dataset in place or materialize the git checkout in the cache."""
        found = self._in_place(entry) if force else self.local_path(entry)
        if found is not None:
            return found
        if entry.git_url is None:
            if self.registry.root is None:
                raise HubError(
                    f"{entry.ref}: a URL registry entry needs a git_url "
                    f"(registry {self.registry.source})"
                )
            raise HubError(f"{entry.ref}: {self.registry.root / (entry.path or '')} is not a dir")
        checkout = self.cache_path(entry)
        sub = _safe_subpath(entry.path, entry.ref)
        checkout.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{entry.name}-", dir=checkout.parent))
        try:
            work = staging / "repo"
            commit = git_checkout(entry, work)
            dataset = _suite_path(work, sub)
            if not dataset.is_dir():
                raise HubError(
                    f"{entry.ref}: {public_url(entry.git_url)} has no dir {entry.path!r}"
                )
            shutil.rmtree(work / ".git", ignore_errors=True)
            marker = {**entry.cache_metadata(marker=True), "commit": commit}
            (work / MARKER_FILE).write_text(json.dumps(marker, indent=2) + "\n")
            if checkout.exists():
                shutil.rmtree(checkout)
            work.rename(checkout)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        return checkout / sub if sub else checkout

    def rows(self) -> list[dict[str, Any]]:
        """One summary row per registry entry (`available`: usable without a fetch)."""
        out = []
        for entry in self.registry.entries:
            local = self.local_path(entry)
            out.append(
                {
                    "name": entry.name,
                    "version": entry.version,
                    "description": entry.description,
                    "source": "hub",
                    "registry": self.registry.source,
                    "git_url": entry.git_url,
                    "git_commit_id": entry.git_commit_id,
                    "subpath": entry.path,
                    "path": str(local) if local is not None else None,
                    "available": local is not None,
                }
            )
        return public_metadata(out)


__all__ = [
    "CACHE_DIR_ENV",
    "DEFAULT_REGISTRY",
    "MARKER_FILE",
    "REGISTRY_ENV",
    "REGISTRY_FILE",
    "HubClient",
    "HubError",
    "HubRegistry",
    "RegistryDatasetEntry",
    "build_registry",
    "default_cache_dir",
    "git_checkout",
    "write_registry",
]
