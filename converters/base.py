"""Shared pieces of the offline benchmark converters.

A converter turns a concise per-task spec (a `TaskSpec`: name, template files and
`{{key}}` parameters) into a Chamber task dir. `Converter.render` produces the author
files (`task.toml` without `engine_lock`, `instruction.md`, `world/`, `verify/`,
`solution/`); `Converter.write` writes them, copies the hand-authored data assets from
an optional `assets_dir`, and then runs Chamber's own `build_task_dir`, which computes
`engine_lock` (inserted right after `engine = ...` in `task.toml`) and renders
`.chamber/`, `environment/` and `tests/`.

Every benchmark converter emits native `format = "chamber/0.4"` suites: task names are
`<suite>/<task>` (written to `benchmarks/<suite>/<task>/`) and each suite has a
`dataset.toml` (`SuiteSpec`). A chamber/0.4 task is written without any generated file
(`write` only computes its `engine_lock`; Chamber stages Harbor files on demand) and
without packs: world tasks are declarative `world/scene.yaml` scenes served by a built-in
engine's native world, build tasks ship their own `verify/` and `solution/`. Procedural
families and metrics live in `converters/families/` (`family_module`, `family_source`),
vendored verbatim into the tasks that need them.

Only the `dummy` converter still emits a built chamber/0.3 task (`examples/dummy-reach`,
identical to `chamber init`).
"""

import hashlib
import importlib
import json
import re
import shutil
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from types import ModuleType

TEMPLATES = Path(__file__).parent / "templates"
FAMILIES = Path(__file__).parent / "families"

# Data assets that are not generated from a spec. They are copied from the caller's
# `assets_dir` (or skipped when it is None). Keep this list minimal: since the chamber/0.4
# benchmarks are pure native scenes (their oracles are scripted `solution/solve.sh`), no
# committed task needs one.
HAND_AUTHORED: dict[str, str] = {}

DEFAULT_MODE = 0o644
MODES: dict[str, int] = {"solution/solve.sh": 0o755}

_PLACEHOLDER = re.compile(r"\{\{([A-Za-z_][A-Za-z0-9_]*)\}\}")

Param = str | int | float


class TemplateError(ValueError):
    """A template and its parameters do not match (unknown or unused keys)."""


def placeholders(text: str) -> set[str]:
    return set(_PLACEHOLDER.findall(text))


def render_template(text: str, params: Mapping[str, Param], *, strict: bool = True) -> str:
    """Substitute `{{key}}` placeholders.

    Raises `TemplateError` for a placeholder without a parameter and, when `strict`,
    for a parameter the template never uses.
    """
    keys = placeholders(text)
    missing = keys - params.keys()
    if missing:
        raise TemplateError(f"unknown template key(s): {sorted(missing)}")
    if strict and (unused := params.keys() - keys):
        raise TemplateError(f"unused template parameter(s): {sorted(unused)}")
    for key in keys:
        if isinstance(params[key], bool) or not isinstance(params[key], Param):
            raise TemplateError(f"parameter {key!r} must be str/int/float")
    return _PLACEHOLDER.sub(lambda m: str(params[m.group(1)]), text)


def plain(text: str) -> str:
    """A value that goes inside a quoted TOML/YAML string: no quotes, escapes or newlines."""
    if any(c in text for c in '"\\\n'):
        raise ValueError(f"value must not contain quotes, backslashes or newlines: {text!r}")
    return text


def str_list(items: Iterable[str]) -> str:
    """A TOML/YAML flow list of strings, e.g. `["a", "b"]`."""
    return "[" + ", ".join(json.dumps(plain(i)) for i in items) + "]"


@dataclass(frozen=True)
class TaskSpec:
    """One Chamber task: which template renders each file, and the template parameters.

    `params` is shared by all of the task's templates; every key must be used by at
    least one of them. `assets` lists the `HAND_AUTHORED` files the task needs.
    """

    name: str
    files: Mapping[str, str]  # task-relative path -> template path under templates/
    params: Mapping[str, Param] = field(default_factory=dict)
    assets: tuple[str, ...] = ()


# --------------------------------------------------------------------------- shared families
# Templates under templates/common/ are shared by several benchmark families.

RECORD_CHECKS = "common/record_checks.py.tmpl"
REPLAY_SOLVE = "common/replay_solve.sh.tmpl"

STANDARD_NOTE = (
    "    note = f\"steps={record.get('total_steps')} "
    "first_success={metrics.get('first_success_step')}\"\n"
)


def source_params(
    *, benchmark: str, upstream_ref: str, task: str, converter: str
) -> dict[str, Param]:
    """Parameters of a `[metadata.chamber.source]` table (provenance)."""
    return {
        "source_benchmark": plain(benchmark),
        "source_upstream_ref": plain(upstream_ref),
        "source_task": plain(task),
        "source_converter": plain(converter),
    }


def record_checks_params(
    *,
    benchmark: str,
    success_doc: str,
    extra_doc: str = "",
    extra_consts: str = "",
    extra_checks: str = "",
    note: str = STANDARD_NOTE,
) -> dict[str, Param]:
    """Parameters of `common/record_checks.py.tmpl`, the signed-record `success` grader.

    `success_doc` is the docstring sentence before "The record only counts ..."; the
    `extra_*` pieces are inserted verbatim (include their trailing newline).
    """
    return {
        "benchmark": benchmark,
        "success_doc": success_doc,
        "extra_doc": extra_doc,
        "extra_consts": extra_consts,
        "extra_checks": extra_checks,
        "note": note,
    }


def replay_solve_params(*, oracle_comment: str, chunk: int) -> dict[str, Param]:
    """Parameters of `common/replay_solve.sh.tmpl` (open-loop `step_chunk` demo replay)."""
    if not all(line.startswith("# ") for line in oracle_comment.splitlines()):
        raise ValueError("oracle_comment must be shell comment lines")
    return {"oracle_comment": oracle_comment, "chunk": int(chunk)}


# --------------------------------------------------------------------------- chamber/0.4 suites


def family_module(name: str) -> ModuleType:
    """`converters.families.<name>` (an offline benchmark family / metrics module)."""
    return importlib.import_module(f"converters.families.{name}")


def family_source(name: str) -> str:
    """The source text of a family module (vendored verbatim into tasks)."""
    return (FAMILIES / f"{name}.py").read_text()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class SuiteSpec:
    """One benchmark suite's `dataset.toml` (`chamber.datasets.DatasetConfig`)."""

    name: str
    description: str
    kind: str
    engines: tuple[str, ...]
    default_agent: str = "build"
    primary_metric: str = "success"
    version: str = "1.0"
    tasks: tuple[str, ...] = ("*",)

    def toml(self) -> str:
        return (
            "[dataset]\n"
            f"name = {json.dumps(plain(self.name))}\n"
            f"version = {json.dumps(plain(self.version))}\n"
            f"description = {json.dumps(plain(self.description))}\n"
            f"kind = {json.dumps(plain(self.kind))}\n"
            f"engines = {str_list(self.engines)}\n"
            f"default_agent = {json.dumps(plain(self.default_agent))}\n"
            f"primary_metric = {json.dumps(plain(self.primary_metric))}\n"
            f"tasks = {str_list(self.tasks)}\n"
        )


def task_lock(task_dir: Path) -> str:
    """Build a chamber/0.1-0.3 task in place; only lower a chamber/0.4 one (no files)."""
    from chamber.format.stage import is_v04_task

    if is_v04_task(task_dir):
        from chamber.format.runtime_spec import lower_task_dir

        return lower_task_dir(task_dir, write_lock=False).engine_lock
    from chamber.format.build import build_task_dir

    return build_task_dir(task_dir).engine_lock


@dataclass(frozen=True)
class WriteResult:
    task_dir: Path
    written: tuple[str, ...]
    skipped_assets: tuple[str, ...]
    engine_lock: str | None


class Converter:
    """Base class: subclasses set `name` and implement `tasks()` (and `suites()`)."""

    name: str = ""

    def tasks(self) -> dict[str, TaskSpec]:
        raise NotImplementedError

    def suites(self) -> dict[str, SuiteSpec]:
        """The chamber/0.4 benchmark suites whose tasks this converter writes."""
        return {}

    def write_suite(self, suite: str, out_dir: Path) -> Path:
        """Write `<out_dir>/<suite>/dataset.toml`."""
        path = Path(out_dir) / suite / "dataset.toml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.suites()[suite].toml().encode("utf-8"))
        path.chmod(DEFAULT_MODE)
        return path

    def task(self, name: str) -> TaskSpec:
        try:
            return self.tasks()[name]
        except KeyError:
            raise KeyError(f"{self.name}: no task {name!r}; have {sorted(self.tasks())}") from None

    def render(self, task: TaskSpec | str) -> dict[str, tuple[str, int]]:
        """The generated author files: `{relpath: (text, mode)}`, sorted by path."""
        spec = self.task(task) if isinstance(task, str) else task
        overlap = set(spec.files) & set(HAND_AUTHORED)
        if overlap:
            raise TemplateError(f"{spec.name}: hand-authored files cannot be templated: {overlap}")
        used: set[str] = set()
        out: dict[str, tuple[str, int]] = {}
        for rel in sorted(spec.files):
            text = (TEMPLATES / spec.files[rel]).read_bytes().decode("utf-8")
            if "\r" in text:
                raise TemplateError(f"{spec.files[rel]}: CR line endings are not allowed")
            keys = placeholders(text)
            used |= keys
            try:
                body = render_template(text, {k: v for k, v in spec.params.items() if k in keys})
            except TemplateError as exc:
                raise TemplateError(f"{spec.name}: {spec.files[rel]}: {exc}") from None
            out[rel] = (body, MODES.get(rel, DEFAULT_MODE))
        unused = spec.params.keys() - used
        if unused:
            raise TemplateError(f"{spec.name}: unused template parameter(s): {sorted(unused)}")
        return out

    def write(
        self,
        task: TaskSpec | str,
        out_dir: Path,
        *,
        assets_dir: Path | None = None,
        build: bool = True,
    ) -> WriteResult:
        """Write `out_dir/<task name>` and (by default) build it (`task_lock`).

        Hand-authored assets come from `assets_dir/<relpath>`; with `assets_dir=None`
        they are skipped. The target dir must not exist yet (or be empty).
        """
        spec = self.task(task) if isinstance(task, str) else task
        task_dir = Path(out_dir) / spec.name
        if task_dir.exists() and any(task_dir.iterdir()):
            raise FileExistsError(f"{task_dir} already exists and is not empty")
        written: list[str] = []
        for rel, (text, mode) in self.render(spec).items():
            path = task_dir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode("utf-8"))
            path.chmod(mode)
            written.append(rel)
        skipped: list[str] = []
        for rel in sorted(spec.assets):
            if rel not in HAND_AUTHORED:
                raise ValueError(f"{spec.name}: {rel} is not listed in HAND_AUTHORED")
            if assets_dir is None:
                skipped.append(rel)
                continue
            src = Path(assets_dir) / rel
            if not src.is_file():
                raise FileNotFoundError(f"{spec.name}: hand-authored asset {src} is missing")
            dst = task_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            dst.chmod(DEFAULT_MODE)
            written.append(rel)
        lock = task_lock(task_dir) if build else None
        return WriteResult(task_dir, tuple(sorted(written)), tuple(skipped), lock)


class LazyParams(Mapping[str, Param]):
    """Template parameters computed on first use (media rendering is not import-time work)."""

    def __init__(self, factory: Callable[[], dict[str, Param]]) -> None:
        self._factory = factory

    @property
    def _data(self) -> dict[str, Param]:
        return _evaluate(self._factory)

    def __getitem__(self, key: str) -> Param:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


@cache
def _evaluate(factory: Callable[[], dict[str, Param]]) -> dict[str, Param]:
    return factory()


class GeneratedConverter(Converter):
    """A converter whose tasks also ship generated text and binary files.

    `extra_files(name)` returns `{relpath: bytes}`; text files among them (`.py`, `.json`,
    `.toml`, `.md`) join `render()` like templated files, binary ones are written by
    `write()` before the task is built.
    """

    TEXT_SUFFIXES = (".py", ".json", ".toml", ".md")

    def extra_files(self, name: str) -> dict[str, bytes]:
        raise NotImplementedError

    def render(self, task: TaskSpec | str) -> dict[str, tuple[str, int]]:
        spec = self.task(task) if isinstance(task, str) else task
        out = super().render(spec)
        for rel, data in self.extra_files(spec.name).items():
            if rel.endswith(self.TEXT_SUFFIXES):
                out[rel] = (data.decode("utf-8"), DEFAULT_MODE)
        return dict(sorted(out.items()))

    def write(
        self,
        task: TaskSpec | str,
        out_dir: Path,
        *,
        assets_dir: Path | None = None,
        build: bool = True,
    ) -> WriteResult:
        spec = self.task(task) if isinstance(task, str) else task
        result = super().write(spec, out_dir, assets_dir=assets_dir, build=False)
        written = list(result.written)
        for rel, data in self.extra_files(spec.name).items():
            if rel.endswith(self.TEXT_SUFFIXES):
                continue
            path = result.task_dir / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            path.chmod(DEFAULT_MODE)
            written.append(rel)
        lock = task_lock(result.task_dir) if build else None
        return WriteResult(result.task_dir, tuple(sorted(written)), result.skipped_assets, lock)
