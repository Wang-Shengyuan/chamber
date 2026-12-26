"""On-demand staging of chamber/0.4 tasks: Harbor bundles compiled outside the source tree.

A chamber/0.4 task source holds only what its author writes (`task.toml`, `instruction.md`,
`world/` or `input/`, `verify/`, `solution/`). Harbor needs more: a complete `task.toml`
(network / verifier isolation, resources, `artifacts`), `environment/`, `tests/` and the
lowered `.chamber/runtime_spec.json` that the sandbox backends read. `compile_task` renders
all of it into another directory, leaving the source untouched:

* `stage_task(task_dir)`: a cached, content-hashed bundle under
  `$CHAMBER_CACHE_DIR/staged/<hash>/<task dir name>/` (default
  `/tmp/chamber-stage/<hash>/<task dir name>/`). The hash covers every source file, the
  Chamber version and the engine profile, so an edit restages and an unchanged task is
  reused. `chamber run` stages every chamber/0.4 task this way.
* `export_task(task_dir, out_dir)`: the same bundle at `<out_dir>/<task dir name>`, for
  publishing standalone Harbor tasks (`chamber export --harbor`). chamber/0.1-0.3 tasks are
  already Harbor bundles; they are exported as a verified-fresh copy.

The staged `task.toml` is the source table plus the implicit chamber/0.4 defaults made
explicit, the effective resources and the computed `engine_lock`; it lowers to the same
`RuntimeSpec` as the source (checked on every compile).
"""

import copy
import hashlib
import json
import os
import shutil
import tomllib
import uuid
from dataclasses import dataclass, replace
from pathlib import Path

import tomli_w

from chamber import __version__
from chamber.format.build import (
    _SKIP_NAMES,
    GENERATED_DIRS,
    build_task_dir,
    render_task_files,
)
from chamber.format.runtime_spec import (
    EngineProfile,
    LowerResult,
    lower_task_dir,
    resolve_engine_profile,
)
from chamber.spec.dataset import STAGED_HEADER, TaskSource, file_refs, read_task
from chamber.spec.digest import file_hash
from chamber.spec.resolve import (
    AdapterWorld,
    ChamberTask,
    TaskInput,
    resolution_scope,
    resolve_task,
)
from chamber.spec.schema import METADATA_KEY

CACHE_DIR_ENV = "CHAMBER_CACHE_DIR"
DEFAULT_STAGE_ROOT = Path("/tmp/chamber-stage")
STAMP = ".chamber/staged.json"


class StageError(ValueError):
    """The task cannot be staged (not a chamber/0.4 task, invalid, or generated dirs)."""


@dataclass(frozen=True)
class StagedTask:
    source: Path
    path: Path
    digest: str
    engine_lock: str
    cached: bool = False


def task_format(task_dir: Path) -> str | None:
    """`[metadata.chamber].format` of a task dir (None: no readable table)."""
    try:
        data = read_task(task_dir)
    except (OSError, tomllib.TOMLDecodeError):
        return None
    table = data.get("metadata", {}).get(METADATA_KEY)
    return table.get("format") if isinstance(table, dict) else None


def is_staged_bundle(task_dir: Path) -> bool:
    """A Harbor bundle compiled from a chamber/0.4 source (staged or `chamber export`ed).

    Its `task.toml` starts with `STAGED_HEADER`; it is run and linted as the Harbor task it
    is, never re-staged as a source.
    """
    try:
        with (Path(task_dir) / "task.toml").open(encoding="utf-8") as f:
            return f.read(len(STAGED_HEADER)) == STAGED_HEADER
    except (OSError, UnicodeDecodeError):
        return False


def is_v04_task(task_dir: Path) -> bool:
    """A chamber/0.4 task *source* (compiled bundles are plain Harbor tasks)."""
    try:
        task = resolve_task(task_dir)
    except (OSError, ValueError):
        return False
    return isinstance(task, ChamberTask) and task.is_v04_source


def _source(task_dir: TaskInput) -> ChamberTask:
    task = resolve_task(task_dir)
    if not isinstance(task, ChamberTask) or not task.is_v04_source:
        raise StageError(f"{task.path}: not a chamber/0.4 task source")
    return task


def stage_root(cache_dir: Path | str | None = None) -> Path:
    """Where staged bundles live: `cache_dir`, `$CHAMBER_CACHE_DIR/staged` or /tmp."""
    if cache_dir is not None:
        return Path(cache_dir)
    env = os.environ.get(CACHE_DIR_ENV)
    return Path(env) / "staged" if env else DEFAULT_STAGE_ROOT


def _source_files(task_dir: Path) -> list[Path]:
    files = []
    for path in sorted(task_dir.rglob("*")):
        rel = path.relative_to(task_dir)
        if any(part in _SKIP_NAMES for part in rel.parts) or path.suffix == ".pyc":
            continue
        if path.is_file():
            files.append(path)
    return files


def generated_dirs(task_dir: Path) -> list[str]:
    """Generated Harbor dirs present in a task source (must be none for chamber/0.4)."""
    return [name for name in GENERATED_DIRS if (Path(task_dir) / name).exists()]


def _bundle_source(task: ChamberTask) -> tuple[dict, dict[Path, Path]]:
    """Make shared file references portable without copying the surrounding dataset."""
    task_dir, root = task.path, task.source.root
    data = copy.deepcopy(task.source.data)
    shared = {}
    for parent, key, path, suffix in file_refs(data["metadata"][METADATA_KEY]):
        source = (task_dir / path).resolve()
        if Path(path).is_absolute() or source.is_relative_to(task_dir):
            continue
        if not source.is_relative_to(root):
            raise StageError(f"{path}: outside the dataset root")
        relative = source.relative_to(root)
        if (task_dir / relative).exists():
            raise StageError(f"shared {source} conflicts with task file {relative}")
        if source.is_dir():
            for file in _source_files(source):
                if not file.resolve().is_relative_to(root):
                    raise StageError(f"{file}: outside the dataset root")
                shared[file.relative_to(root)] = file
        else:
            shared[relative] = source
        parent[key] = relative.as_posix() + suffix
    return data, shared


def _materialize(task: ChamberTask, out_dir: Path) -> TaskSource:
    task_dir = task.path
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} already exists and is not empty")
    data, shared = _bundle_source(task)
    files = {p.relative_to(task_dir): p for p in _source_files(task_dir)}
    files.pop(Path("task.toml"), None)
    out_dir.mkdir(parents=True, exist_ok=True)
    for relative, source in (files | shared).items():
        dest = out_dir / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    text = STAGED_HEADER + tomli_w.dumps(data)
    (out_dir / "task.toml").write_text(text)
    instruction = out_dir / "instruction.md"
    if not instruction.is_file() and (description := data.get("task", {}).get("description")):
        instruction.write_text(description.strip() + "\n")
    return TaskSource(out_dir, out_dir, text, data, {})


def source_digest(task_dir: TaskInput, engine: EngineProfile | None = None) -> str:
    """SHA-256 over the source files (paths, exec bits, bytes), Chamber's version and the
    engine profile: the staging cache key."""
    task = _source(task_dir)
    task_dir = task.path
    h = hashlib.sha256(f"chamber {__version__}\0".encode())
    if engine is not None:
        h.update(json.dumps(engine.model_dump(mode="json"), sort_keys=True).encode())
    data, shared = _bundle_source(task)
    h.update(tomli_w.dumps(data).encode())
    for relative, path in shared.items():
        h.update(relative.as_posix().encode())
        h.update(file_hash(path).digest())
    for path in _source_files(task_dir):
        rel = path.relative_to(task_dir).as_posix()
        mode = "x" if os.access(path, os.X_OK) else "-"
        h.update(f"{rel}\0{mode}\0".encode())
        digest = (
            hashlib.sha256(task.source.text.encode()) if rel == "task.toml" else file_hash(path)
        )
        h.update(digest.digest())
    return h.hexdigest()


def harbor_task_toml(source_text: str | dict, lowered: LowerResult) -> str:
    """The staged `task.toml`: the source plus explicit isolation, resources and lock."""
    data = tomllib.loads(source_text) if isinstance(source_text, str) else source_text
    out = copy.deepcopy(data)
    spec = lowered.runtime_spec
    agent_res = spec.resources.agent
    environment = out.setdefault("environment", {})
    environment.setdefault("network_mode", spec.agent_network_mode)
    if agent_res.cpus is not None:
        environment.setdefault("cpus", agent_res.cpus)
    if agent_res.memory_mb is not None:
        environment.setdefault("memory_mb", agent_res.memory_mb)
    out.setdefault("agent", {}).setdefault("network_mode", spec.agent_network_mode)
    verifier = out.setdefault("verifier", {})
    verifier.setdefault("environment_mode", spec.verifier_environment_mode)
    verifier.setdefault("network_mode", spec.verifier_network_mode)
    if spec.build is not None and "artifacts" not in out:
        out["artifacts"] = [spec.build.output_dir.rstrip("/") + "/"]
    table = out["metadata"][METADATA_KEY]
    meta = lowered.meta
    from chamber.spec.runtime_spec import effective_resources

    resources = effective_resources(meta, resolve_engine_profile(meta.engine))
    table["resources"] = resources.model_dump(mode="json")
    table["engine_lock"] = lowered.engine_lock
    # Top-level keys first (TOML: scalars and arrays before tables).
    ordered = dict(sorted(out.items(), key=lambda kv: isinstance(kv[1], dict)))
    return STAGED_HEADER + tomli_w.dumps(ordered)


def compile_task(
    task_dir: TaskInput, out_dir: Path, *, registry: dict[str, EngineProfile] | None = None
) -> LowerResult:
    """Render the complete Harbor bundle of chamber/0.4 `task_dir` into empty `out_dir`."""
    task = _source(task_dir)
    task_dir = task.path
    present = generated_dirs(task_dir)
    if present:
        raise StageError(
            f"{task_dir}: generated dir(s) {present} in a chamber/0.4 task source; delete them "
            "(Chamber stages them on demand)"
        )
    out_dir = Path(out_dir).resolve()
    bundle = _materialize(task, out_dir)
    lowered = lower_task_dir(resolve_task(bundle), registry=registry, write_lock=False)
    (out_dir / "task.toml").write_text(harbor_task_toml(bundle.data, lowered))
    for rendered in render_task_files(out_dir, lowered.runtime_spec):
        dest = out_dir / rendered.path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(rendered.content)
        dest.chmod(rendered.mode)
    staged = lower_task_dir(out_dir, registry=registry, write_lock=False)
    if staged.engine_lock != lowered.engine_lock:  # pragma: no cover - defensive
        raise StageError(
            f"{task_dir}: the staged task lowers to {staged.engine_lock}, the source to "
            f"{lowered.engine_lock}"
        )
    return replace(lowered, task_dir=task_dir)


def stage_task(
    task_dir: TaskInput,
    cache_dir: Path | str | None = None,
    *,
    registry: dict[str, EngineProfile] | None = None,
) -> Path:
    """The staged Harbor bundle of a chamber/0.4 task (compiled on first use, then cached)."""
    return stage(task_dir, cache_dir, registry=registry).path


def stage(
    task_dir: TaskInput,
    cache_dir: Path | str | None = None,
    *,
    registry: dict[str, EngineProfile] | None = None,
) -> StagedTask:
    from chamber.format.runtime_spec import load_task

    task = _source(task_dir)
    task_dir = task.path
    load_task(task)  # Validate Harbor settings and required files even on a cache hit.
    engine = (
        None
        if isinstance(task, AdapterWorld)
        else resolve_engine_profile(task.meta.engine, registry)
    )
    digest = source_digest(task, engine)
    root = stage_root(cache_dir)
    final = root / digest[:20] / task_dir.name
    stamp = final / STAMP
    if stamp.is_file():
        data = json.loads(stamp.read_text())
        return StagedTask(task_dir, final, digest, data["engine_lock"], cached=True)
    tmp = root / f".tmp-{uuid.uuid4().hex[:12]}"
    try:
        if isinstance(task, AdapterWorld):
            _materialize(task, tmp / task_dir.name)
            (tmp / task_dir.name / STAMP).parent.mkdir(exist_ok=True)
            lock = ""
        else:
            lock = compile_task(task, tmp / task_dir.name, registry=registry).engine_lock
        (tmp / task_dir.name / STAMP).write_text(
            json.dumps(
                {"source": str(task_dir), "digest": digest, "engine_lock": lock},
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        final.parent.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(tmp, final.parent)
        except OSError:
            if not stamp.is_file():  # Not a concurrent stager's identical result.
                raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return StagedTask(task_dir, final, digest, lock)


def runnable_task_dir(task_dir: Path | str, cache_dir: Path | str | None = None) -> Path:
    """What Harbor runs: the staged bundle of a chamber/0.4 task, else the task dir itself."""
    task = resolve_task(task_dir)
    if isinstance(task, ChamberTask) and task.is_v04_source:
        return stage_task(task, cache_dir)
    return Path(task_dir)


@resolution_scope()
def export_task(task_dir: TaskInput, out_dir: Path | str) -> Path:
    """Write a standalone Harbor bundle of `task_dir` to `<out_dir>/<task dir name>`."""
    task = resolve_task(task_dir)
    task_dir = task.path
    dest = Path(out_dir) / task_dir.name
    if isinstance(task, ChamberTask) and task.is_v04_source:
        if isinstance(task, AdapterWorld):
            _materialize(task, dest)
        else:
            compile_task(task, dest)
        return dest
    if task.source.staged:
        if dest.exists() and any(dest.iterdir()):
            raise FileExistsError(f"{dest} already exists and is not empty")
        shutil.copytree(
            task_dir,
            dest,
            ignore=shutil.ignore_patterns(Path(STAMP).name, *_SKIP_NAMES, "*.pyc"),
            dirs_exist_ok=True,
        )
        return dest
    stale = build_task_dir(task_dir, check=True).stale
    if stale:
        raise StageError(f"{task_dir}: stale Harbor files {list(stale)}; run `chamber build`")
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"{dest} already exists and is not empty")
    shutil.copytree(
        task_dir, dest, ignore=shutil.ignore_patterns(*_SKIP_NAMES, "*.pyc"), dirs_exist_ok=True
    )
    return dest


__all__ = [
    "CACHE_DIR_ENV",
    "DEFAULT_STAGE_ROOT",
    "StageError",
    "StagedTask",
    "compile_task",
    "export_task",
    "generated_dirs",
    "harbor_task_toml",
    "is_staged_bundle",
    "is_v04_task",
    "runnable_task_dir",
    "source_digest",
    "stage",
    "stage_root",
    "stage_task",
    "task_format",
]
