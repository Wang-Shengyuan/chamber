"""`world.entry`: where a world's adapter class comes from (stdlib only, world-side).

chamber/0.3 names a world's adapter with ONE `entry` string, in one of three sources:

* `pack:<pack>/<Class>`: a benchmark runtime pack (`chamber.packs`, `pack.toml [adapters]`).
* `kit:<engine>/<Class>`: a class the engine itself ships (its manifest's `[kit]` table,
  e.g. `kit:dummy/DummyWorld`). `<engine>` is the task engine's name (no version).
* `world/<relpath>.py:<Class>`: a task-local module in the task's read-only `world/` dir.

chamber/0.1 and chamber/0.2 `world.adapter = "module:Class"` strings stay valid (`module`).
A `module:Class` that a runtime pack lists in its `pack.toml [legacy_adapters]` (e.g.
`chamber.engines.mujoco.demo:DemoWorldAdapter`) resolves to that pack's adapter class
(`chamber.spec.packs.resolve_legacy_adapter`); core keeps no per-benchmark modules.

A task-local module is imported as `chamber_task_world.<relpath>` from a synthetic package
whose `__path__` is `$CHAMBER_TASK_WORLD_DIR`, so sibling modules import relatively
(`from . import helpers`) and nothing is ever added to `sys.path`. The world dir must not be
under an agent-writable root (`chamber.runtime.world_main.untrusted_roots`).

`kit:` entries read the engine manifest's `[kit]` table (`chamber.spec.engines`) lazily, so
parsing and task-local loading need no engine registry.
"""

import importlib
import importlib.machinery
import importlib.util
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Literal, TypeAlias

from chamber.spec.wire import TASK_WORLD_DIR_ENV

EntryKind: TypeAlias = Literal["pack", "kit", "task", "module"]  # noqa: UP040

_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
PACK_ENTRY = rf"pack:[a-z0-9][a-z0-9_-]*/{_IDENT}"
KIT_ENTRY = rf"kit:[a-z0-9][a-z0-9_.-]*/{_IDENT}"
TASK_ENTRY = rf"world/(?:{_IDENT}/)*{_IDENT}\.py:{_IDENT}"
# What chamber/0.3 accepts in `[metadata.chamber.world].entry`.
ENTRY_PATTERN = rf"^(?:{PACK_ENTRY}|{KIT_ENTRY}|{TASK_ENTRY})$"
_MODULE_ENTRY = re.compile(rf"^{_IDENT}(?:\.{_IDENT})*:{_IDENT}$")
_ENTRY_RE = re.compile(ENTRY_PATTERN)
TASK_PACKAGE = "chamber_task_world"


class EntryError(ValueError):
    """An entry string is malformed or does not resolve to an adapter class."""


@dataclass(frozen=True)
class WorldEntry:
    kind: EntryKind
    target: str  # pack name, engine name, `world/`-relative module path, or module.
    cls: str
    raw: str

    @property
    def task_module(self) -> str:
        """`world/sub/mod.py` -> `chamber_task_world.sub.mod` (task entries only)."""
        parts = PurePosixPath(self.target).with_suffix("").parts[1:]
        return ".".join((TASK_PACKAGE, *parts))


def parse_entry(value: str) -> WorldEntry:
    """Classify an entry string (`pack:`, `kit:`, `world/...py:`, or legacy `module:Class`)."""
    if not isinstance(value, str) or not value:
        raise EntryError(f"world entry must be a non-empty string, got {value!r}")
    if _ENTRY_RE.match(value):
        if value.startswith(("pack:", "kit:")):
            kind, _, rest = value.partition(":")
            target, _, cls = rest.partition("/")
            return WorldEntry(kind, target, cls, value)  # type: ignore[arg-type]
        target, _, cls = value.rpartition(":")
        return WorldEntry("task", target, cls, value)
    if _MODULE_ENTRY.match(value) and not value.startswith(("pack:", "kit:", "world/")):
        module, _, cls = value.partition(":")
        return WorldEntry("module", module, cls, value)
    raise EntryError(
        f"world entry {value!r} must be `pack:<pack>/<Class>`, `kit:<engine>/<Class>`, "
        "`world/<path>.py:<Class>` (or a chamber/0.2 `module:Class`)"
    )


# --------------------------------------------------------------------------- kits


def engine_kit(engine_id: str, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The `[kit]` table (`Class -> module:Class`) of engine `engine_id`'s manifest."""
    from chamber.spec.engines import UnknownEngineError, manifest_table

    try:
        return manifest_table(engine_id, "kit", environ)
    except UnknownEngineError as exc:
        raise EntryError(str(exc)) from None


def resolve_kit(entry: WorldEntry, engine_id: str, environ: Mapping[str, str] | None = None) -> str:
    """`kit:<engine>/<Class>` -> `module:Class` for the running engine `engine_id`."""
    if engine_id.partition("@")[0] != entry.target:
        raise EntryError(f"{entry.raw!r} names engine {entry.target!r}, but this is {engine_id!r}")
    kit = engine_kit(engine_id, environ)
    if entry.cls not in kit:
        known = ", ".join(sorted(kit)) or "none"
        raise EntryError(f"engine {engine_id!r} has no kit class {entry.cls!r} (has: {known})")
    return kit[entry.cls]


# --------------------------------------------------------------------------- task-local


def _is_under(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def load_task_module(
    entry: WorldEntry,
    world_dir: str,
    *,
    untrusted: tuple[str, ...] = (),
) -> object:
    """Import a `world/<relpath>.py` entry from `world_dir` without touching `sys.path`."""
    if entry.kind != "task":
        raise EntryError(f"{entry.raw!r} is not a task-local entry")
    if not world_dir or not os.path.isabs(world_dir):
        raise EntryError(f"{TASK_WORLD_DIR_ENV} must be an absolute dir, got {world_dir!r}")
    root = os.path.realpath(world_dir)
    if any(_is_under(root, os.path.realpath(r)) for r in untrusted):
        raise EntryError(f"refusing to import world code from agent-writable {root}")
    rel = PurePosixPath(entry.target).parts[1:]
    module_file = os.path.realpath(os.path.join(root, *rel))
    if not _is_under(module_file, root) or not os.path.isfile(module_file):
        raise EntryError(f"{entry.target} is not a file inside the task world dir {root}")
    package = sys.modules.get(TASK_PACKAGE)
    if package is None or list(getattr(package, "__path__", [])) != [root]:
        spec = importlib.machinery.ModuleSpec(TASK_PACKAGE, None, is_package=True)
        spec.submodule_search_locations = [root]
        package = importlib.util.module_from_spec(spec)
        sys.modules[TASK_PACKAGE] = package
        for name in [m for m in sys.modules if m.startswith(TASK_PACKAGE + ".")]:
            del sys.modules[name]
    module = importlib.import_module(entry.task_module)
    origin = os.path.realpath(getattr(module, "__file__", "") or "")
    if origin != module_file:
        raise EntryError(f"{entry.task_module} resolved to {origin}, not {module_file}")
    return module


# --------------------------------------------------------------------------- resolve


def resolve_module_path(entry: WorldEntry, engine_id: str | None = None) -> str:
    """The `module:Class` a non-task entry names (packs via `chamber.spec.packs`).

    A legacy `module:Class` a pack lists in `[legacy_adapters]` resolves to the pack's
    adapter; any other `module:Class` is returned unchanged.
    """
    if entry.kind == "module":
        from chamber.spec.packs import PackError, resolve_legacy_adapter

        try:
            return resolve_legacy_adapter(entry.raw) or entry.raw
        except PackError as exc:
            raise EntryError(str(exc)) from None
    if entry.kind == "pack":
        from chamber.spec.packs import PackError, resolve_adapter

        try:
            return resolve_adapter(entry.raw)
        except PackError as exc:
            raise EntryError(str(exc)) from None
    if entry.kind == "kit":
        if not engine_id:
            raise EntryError(f"{entry.raw!r} needs the engine id ($CHAMBER_ENGINE)")
        return resolve_kit(entry, engine_id)
    raise EntryError(f"{entry.raw!r} is a task-local entry; use load_entry_class")


def load_entry_class(
    value: str,
    *,
    world_dir: str | None = None,
    engine_id: str | None = None,
    untrusted: tuple[str, ...] = (),
) -> type:
    """Import and return the adapter class an entry (or legacy `module:Class`) names."""
    entry = parse_entry(value)
    if entry.kind == "task":
        module = load_task_module(entry, world_dir or "", untrusted=untrusted)
        attr = entry.cls
    else:
        module_name, _, attr = resolve_module_path(entry, engine_id).partition(":")
        module = importlib.import_module(module_name)
    cls = getattr(module, attr, None)
    if not isinstance(cls, type):
        raise TypeError(f"{value!r}: {attr!r} is not a class")
    return cls


__all__ = [
    "ENTRY_PATTERN",
    "TASK_PACKAGE",
    "TASK_WORLD_DIR_ENV",
    "EntryError",
    "EntryKind",
    "WorldEntry",
    "engine_kit",
    "load_entry_class",
    "load_task_module",
    "parse_entry",
    "resolve_kit",
    "resolve_module_path",
]
