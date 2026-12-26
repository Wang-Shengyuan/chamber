"""Legacy benchmark runtime packs: discovery, hashes, conventions, adapter resolution.

A pack (`packs/chamber-<bench>`) is an independently installable distribution whose
package (`chamber_<bench>`) holds a benchmark's world adapter and a declarative
`pack.toml`::

    name = "demo"
    version = "0.1.0"
    package = "chamber_demo"       # always `chamber_<name>` (`-` -> `_`)
    engine = "mujoco@3.2"
    [adapters]                       # pack:demo/DemoWorldAdapter -> module:Class
    DemoWorldAdapter = "chamber_demo.adapter:DemoWorldAdapter"
    [legacy_adapters]                # chamber/0.1-0.2 `module:Class` strings -> adapter class
    [[conventions.action_spaces]]    # the conventions the adapters implement
    id = "robosuite.osc_pose.delta/1"
    interface = "ee_delta_pose"
    tool = "step_chunk"
    description = "..."
    [[conventions.proprio_layouts]]
    id = "robosuite.eef_pose_quat_grip/1"
    description = "..."

Packs register under the `chamber.packs` entry-point group (`<name> = "<package>"`).
Where no package metadata exists (an engine Python that gets Chamber and the packs on
PYTHONPATH, e.g. `isaacsim@5.1`), `find_pack` falls back to the `chamber_<name>`
package-name convention, so `pack:<name>/<Class>` also resolves inside the world.

`[legacy_adapters]` keeps chamber/0.1-0.2 `world.adapter` strings working without any
code in Chamber core: `resolve_legacy_adapter` maps the old `module:Class` (e.g.
`chamber.engines.mujoco.demo:DemoWorldAdapter`) to the pack's adapter class, from
the installed packs or, without package metadata, from every `chamber_*` package with a
`pack.toml` on `sys.path` (`path_packs`). The old string, not the resolved module, is what
a task's `engine_lock` hashes, so those locks are unchanged.

Stdlib only (no Harbor, no pydantic): world processes import this module.
"""

import importlib.util
import pkgutil
import re
import tomllib
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

from chamber.spec.digest import content_sha256

ENTRY_POINT_GROUP = "chamber.packs"
PACK_PREFIX = "pack:"
PACK_FILE = "pack.toml"
PACK_NAME_PATTERN = r"^[a-z0-9][a-z0-9_-]*$"
CONVENTION_KINDS = ("action_spaces", "proprio_layouts")
_PACK_NAME_RE = re.compile(PACK_NAME_PATTERN)


class PackError(LookupError):
    """A pack is missing, malformed, or has no such adapter."""


@dataclass(frozen=True)
class ConventionDef:
    """One `[[conventions.<kind>]]` record of a `pack.toml` (validated by `chamber.format`)."""

    id: str
    description: str
    tool: str = ""  # Action spaces: the world tool a policy chunk lowers to.
    interface: str | None = None  # Action spaces: the control interface.


@dataclass(frozen=True)
class Pack:
    name: str
    version: str
    package: str
    engine: str
    path: Path  # The package dir.
    description: str = ""
    adapters: dict[str, str] = field(default_factory=dict)
    legacy_adapters: dict[str, str] = field(default_factory=dict)
    conventions: dict[str, tuple[ConventionDef, ...]] = field(default_factory=dict)

    def adapter(self, cls: str) -> str:
        try:
            return self.adapters[cls]
        except KeyError:
            known = ", ".join(sorted(self.adapters)) or "none"
            raise PackError(f"pack {self.name!r} has no adapter {cls!r} (has: {known})") from None

    def convention_ids(self, kind: str) -> list[str]:
        return [c.id for c in self.conventions.get(kind, ())]

    @property
    def sha256(self) -> str:
        """Content hash of the package dir (`content_sha256`)."""
        return content_sha256(self.path)


def package_for(name: str) -> str:
    """The package of pack `name` (`scene` -> `chamber_scene`)."""
    return "chamber_" + name.replace("-", "_")


def _package_dir(package: str) -> Path:
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        raise PackError(f"pack package {package!r} is not importable")
    return Path(next(iter(spec.submodule_search_locations))).resolve()


def _conventions(data: Any, where: Path) -> dict[str, tuple[ConventionDef, ...]]:
    if data is None:
        return {}
    if not isinstance(data, dict) or set(data) - set(CONVENTION_KINDS):
        raise PackError(f"{where}: [conventions] may only hold {list(CONVENTION_KINDS)}")
    out: dict[str, tuple[ConventionDef, ...]] = {}
    for kind, items in data.items():
        if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
            raise PackError(f"{where}: conventions.{kind} must be an array of tables")
        defs = []
        for item in items:
            unknown = set(item) - {"id", "description", "tool", "interface"}
            if unknown or "id" not in item or "description" not in item:
                raise PackError(
                    f"{where}: conventions.{kind} entries need id + description "
                    f"(optional tool, interface); got keys {sorted(item)}"
                )
            if kind == "action_spaces" and not item.get("tool"):
                raise PackError(f"{where}: action space {item['id']!r} needs a `tool`")
            defs.append(
                ConventionDef(
                    id=str(item["id"]),
                    description=str(item["description"]).strip(),
                    tool=str(item.get("tool", "")),
                    interface=item.get("interface"),
                )
            )
        out[kind] = tuple(defs)
    return out


def load_pack(package: str) -> Pack:
    """Read `<package>/pack.toml`."""
    path = _package_dir(package)
    where = path / PACK_FILE
    try:
        data: dict[str, Any] = tomllib.loads(where.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise PackError(f"{where}: {exc}") from None
    missing = {"name", "version", "package", "engine", "adapters"} - set(data)
    if missing:
        raise PackError(f"{where}: missing keys {sorted(missing)}")
    if data["package"] != package:
        raise PackError(f"{where}: package {data['package']!r} != {package!r}")
    name = data["name"]
    if not isinstance(name, str) or not _PACK_NAME_RE.match(name):
        raise PackError(f"{where}: name {name!r} must match {PACK_NAME_PATTERN}")
    if package != package_for(name):
        raise PackError(f"{where}: pack {name!r} must live in package {package_for(name)!r}")
    return Pack(
        name=name,
        version=data["version"],
        package=package,
        engine=data["engine"],
        path=path,
        description=data.get("description", ""),
        adapters=dict(data["adapters"]),
        legacy_adapters=dict(data.get("legacy_adapters", {})),
        conventions=_conventions(data.get("conventions"), where),
    )


def discover_packs() -> dict[str, Pack]:
    """Installed packs by name (`chamber.packs` entry points)."""
    packs: dict[str, Pack] = {}
    for ep in metadata.entry_points(group=ENTRY_POINT_GROUP):
        pack = load_pack(ep.value)
        if pack.name != ep.name:
            raise PackError(f"entry point {ep.name!r} names pack {pack.name!r}")
        packs.setdefault(pack.name, pack)
    return dict(sorted(packs.items()))


def find_pack(name: str, packs: dict[str, Pack] | None = None) -> Pack:
    """Pack `name`: from `packs` / the entry points, else the `chamber_<name>` package."""
    found = discover_packs() if packs is None else packs
    if name in found:
        return found[name]
    if packs is None and _PACK_NAME_RE.match(name):
        try:
            return load_pack(package_for(name))
        except PackError:
            pass
    known = ", ".join(sorted(found)) or "none"
    raise PackError(f"pack {name!r} is not installed (installed: {known})")


def pack_package_dirs() -> dict[str, Path]:
    """`{package: dir}` of every installed pack."""
    return {p.package: p.path for p in discover_packs().values()}


def pack_for_adapter(adapter: str | None, packs: dict[str, Pack] | None = None) -> Pack | None:
    """The installed pack implementing `adapter` (`pack:` entry, legacy path or its module)."""
    if not adapter:
        return None
    found = discover_packs() if packs is None else packs
    if adapter.startswith(PACK_PREFIX):
        name = adapter.removeprefix(PACK_PREFIX).partition("/")[0]
        return found.get(name)
    top = adapter.partition(":")[0].split(".", 1)[0]
    for pack in found.values():
        if adapter in pack.legacy_adapters or top == pack.package:
            return pack
    return None


def path_packs() -> dict[str, Pack]:
    """Packs importable from `sys.path` without package metadata, by name.

    Every top-level `chamber_*` package dir holding a `pack.toml` (nothing is imported):
    how an engine Python that only has Chamber and the packs on PYTHONPATH sees them.
    """
    found: dict[str, Pack] = {}
    for info in pkgutil.iter_modules():
        if not info.ispkg or not info.name.startswith("chamber_"):
            continue
        root = getattr(info.module_finder, "path", None)
        if not root or not (Path(root) / info.name / PACK_FILE).is_file():
            continue
        try:
            pack = load_pack(info.name)
        except PackError:
            continue
        found.setdefault(pack.name, pack)
    return dict(sorted(found.items()))


def _legacy_target(adapter: str, packs: dict[str, Pack]) -> str | None:
    for pack in packs.values():
        cls = pack.legacy_adapters.get(adapter)
        if cls is not None:
            return pack.adapter(cls)
    return None


def resolve_legacy_adapter(adapter: str, packs: dict[str, Pack] | None = None) -> str | None:
    """A chamber/0.1-0.2 `module:Class` a pack declares in `[legacy_adapters]` -> the pack's
    current `module:Class`; None when no pack declares it.

    Without `packs`: the installed packs (entry points), then `path_packs()`.
    """
    if packs is not None:
        return _legacy_target(adapter, packs)
    return _legacy_target(adapter, discover_packs()) or _legacy_target(adapter, path_packs())


def split_pack_entry(entry: str) -> tuple[str, str]:
    """`pack:<name>/<Class>` -> `(name, Class)`."""
    name, sep, cls = entry.removeprefix(PACK_PREFIX).partition("/")
    if not entry.startswith(PACK_PREFIX) or not sep or not name or not cls or "/" in cls:
        raise PackError(f"entry {entry!r} is not `pack:<name>/<Class>`")
    return name, cls


def resolve_adapter(adapter: str, packs: dict[str, Pack] | None = None) -> str:
    """`pack:<name>/<Class>` -> `module:Class`; any other string is returned unchanged."""
    if not adapter.startswith(PACK_PREFIX):
        return adapter
    name, cls = split_pack_entry(adapter)
    return find_pack(name, packs).adapter(cls)


__all__ = [
    "CONVENTION_KINDS",
    "ENTRY_POINT_GROUP",
    "PACK_FILE",
    "PACK_NAME_PATTERN",
    "PACK_PREFIX",
    "ConventionDef",
    "Pack",
    "PackError",
    "discover_packs",
    "find_pack",
    "load_pack",
    "pack_for_adapter",
    "pack_package_dirs",
    "package_for",
    "path_packs",
    "resolve_adapter",
    "resolve_legacy_adapter",
    "split_pack_entry",
]
