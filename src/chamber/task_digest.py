"""Portable checkpoint locks for task sources and grading code, without importing either."""

import ast
import hashlib
import json
from collections.abc import Iterable, Iterator
from functools import cache
from pathlib import Path

from chamber.spec import digest
from chamber.spec.dataset import DATASET_FILE, TaskSource, file_refs, resolution_cache
from chamber.spec.engines import ENGINES
from chamber.spec.schema import FORMAT_V04, GYMNASIUM_ADAPTER, normalize_v04

_PACKAGE = Path(__file__).resolve().parent
_CODE = {".py", ".sh", ".bash"}
_CONFIG = {".yaml", ".yml", ".json", ".toml", ".xml", ".urdf", ".mjcf"}
_SKIP = {
    "__pycache__", "assets", "mesh", "meshes", "weights", "videos", "cache", "caches", "venv",
    "checkpoints", "node_modules",
}  # fmt: skip


def _sources(directory: Path, assets: set[Path]) -> Iterator[Path]:
    """Walk only a task's code directories. Asset trees and binary files are never inputs."""
    if directory in assets or not directory.is_dir() or directory.is_symlink():
        return
    for parent, dirs, names in directory.walk():
        dirs[:] = [
            d
            for d in dirs
            if not d.startswith(".") and d.lower() not in _SKIP and parent / d not in assets
        ]
        for name in names:
            path = parent / name
            if path not in assets and (path.suffix in _CODE or path.suffix in _CONFIG):
                yield path


def _imports(path: Path, root: Path) -> set[Path]:
    """Follow explicit Python imports inside this dataset only. Never load a module."""
    try:
        tree = ast.parse(path.read_bytes())
    except (SyntaxError, ValueError):
        # Even a broken edit must produce a changed digest on resume.
        return set()
    files = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
            level = 0
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            names = [module, *(f"{module}.{alias.name}".strip(".") for alias in node.names)]
            level = node.level
        else:
            continue
        if level > len(path.relative_to(root).parts):
            continue
        bases = {path.parents[level - 1]} if level else {root, path.parent}
        for base in bases:
            for name in names:
                if not name:
                    continue
                target = base.joinpath(*name.split("."))
                files.add(target.with_suffix(".py"))
                while target != base:
                    files.add(target / "__init__.py")
                    target = target.parent
    return {p for p in files if p.is_file()}


class TaskDigests:
    """Scope expensive file reads, import discovery and shared metric locks to one plan."""

    def __init__(self) -> None:
        scope = resolution_cache.get()
        self._hashes = scope.file_digests if scope else {}
        self._imports = cache(_imports)
        self.metric_digest = cache(self._metric_digest)

    def _hash(self, path: Path) -> str:
        # Automatic scoring shares the CLI's resolution scope. Detect edits made
        # during a long rollout without rereading the bytes of unchanged files.
        stat = path.stat()
        key = path, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
        if key not in self._hashes:
            self._hashes[key] = digest.file_sha256(path)
        return self._hashes[key]

    def _files(self, root: Path, paths: Iterable[Path]) -> dict[str, str]:
        manifest = {}
        pending = list(paths)
        while pending:
            path = pending.pop()
            if not path.is_file():
                continue
            path = path.resolve()
            if not path.is_relative_to(root):
                continue
            name = path.relative_to(root).as_posix()
            if name in manifest:
                continue
            manifest[name] = self._hash(path)
            if path.suffix == ".py":
                pending.extend(self._imports(path, root))
        return manifest

    def _metric_digest(self, root: Path, script: str | None) -> str:
        root = root.resolve()
        return digest.manifest_sha256(self._files(root, [root / (script or "metric.py")]))

    def _adapters(self, source: TaskSource, meta: dict) -> dict[str, str]:
        """Resolve dataset and bundled adapters statically, without importing simulator code."""
        world = meta.get("world")
        if not isinstance(world, dict):
            return {}
        engine = ENGINES.get(meta.get("engine"))
        refs = [world.get("adapter"), world.get("entry")]
        if not any(refs) and engine:
            refs = [engine.default_adapter]
        files = {}
        for ref in refs:
            if not ref:
                continue
            if ref == GYMNASIUM_ADAPTER:
                ref = "chamber.rollout.adapters.gymnasium:GymnasiumAdapter"
            elif ref.startswith("kit:") and engine:
                ref = engine.kit.get(ref.rsplit("/", 1)[-1], "")
            module, sep, _ = ref.partition(":")
            if not sep or module == "pack":
                continue
            if module.endswith(".py"):
                files.update(self._files(source.root, [source.path / module]))
            elif all(part.isidentifier() for part in module.split(".")):
                path = Path(*module.split(".")).with_suffix(".py")
                if path.parts[0] == "chamber":
                    bundled = _PACKAGE / path.relative_to("chamber")
                    if bundled.is_file():
                        files[f"@{path.as_posix()}"] = self._hash(bundled)
                else:
                    files.update(self._files(source.root, [source.root / path, source.path / path]))
        return files

    def lock(self, source: TaskSource) -> dict[str, str]:
        task, root = source.path, source.root
        meta = source.data.get("metadata", {}).get("chamber", {})
        if meta.get("format") == FORMAT_V04:
            meta = normalize_v04(meta)
        verify = meta.get("verify", {})
        task_files = [
            root / DATASET_FILE,
            task / "task.toml",
            task / "instruction.md",
            task / "instruction.txt",
        ]
        refs = list(file_refs(meta))
        assets = {task / path for _, key, path, _ in refs if key == "path"}
        task_files.extend(_sources(task / "world", assets))
        task_files.extend(_sources(task / "scene", assets))
        graders = [*_sources(task / "verify", assets), *_sources(task / "tests", assets)]
        for path in task.iterdir():
            if path.suffix in _CODE and path.name != "metric.py":
                (graders if path.stem.startswith(("test", "verify")) else task_files).append(path)
            elif path.stem in ("scene", "physics") and path.suffix in _CONFIG:
                task_files.append(path)
        for parent, key, value, _ in refs:
            if key in ("path", "adapter") or Path(value).is_absolute():
                continue
            ref = Path(value.partition(":")[0])
            if parent is verify:
                graders.append(task / ref)
            elif ref.suffix in _CODE or ref.suffix in _CONFIG:
                task_files.append(task / ref)
        if rubric := verify.get("judge", {}).get("rubric"):
            graders.append(task / rubric)
        # An adapter owns both the environment and grade(). Lock its helpers on both sides.
        adapters = self._adapters(source, meta)
        files = self._files(root, task_files) | adapters
        # read_source already rebased inherited references relative to the task.
        effective = json.dumps(meta, sort_keys=True, default=str).encode()
        files["@effective"] = hashlib.sha256(effective).hexdigest()
        script = source.manifest.get("dataset", {}).get("metric_script")
        metric = self.metric_digest(root, script)
        grading = self._files(root, graders) | adapters
        grading["@metric"] = metric
        return {
            "task_digest": digest.manifest_sha256(files),
            "grader_digest": digest.manifest_sha256(grading),
            # Scoring can check this component without trusting paths from a run directory.
            "metric_digest": metric,
        }
