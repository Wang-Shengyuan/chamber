"""Convention IDs (action spaces, proprio layouts) and the control interface enum.

A convention ID names an agreement between a world and a policy, as
`<family>.<name>/<revision>`. It says what an action vector *means* (frame,
units, gripper sign); dimensions and bounds stay in the world's
`WorldSpec.action_schema`, the single source of truth.

Core defines only the schema, the closed `ControlInterface` enum, and the built-in
`dummy.*` / generic `chamber.*` conventions. Benchmark conventions live in their pack's
`pack.toml` (`[[conventions.action_spaces]]` / `[[conventions.proprio_layouts]]`) and are
loaded on first use from every installed pack (`chamber.spec.packs.discover_packs`).
`ACTION_SPACES` / `PROPRIO_LAYOUTS` are read-only mappings over core + packs.

Stdlib only (plus `chamber.spec.wire` and, lazily, `chamber.spec.packs`).
"""

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Literal, TypeAlias, get_args

from chamber.spec.wire import DEFAULT_TRACK, TRACKS

CONVENTION_PATTERN = r"^[a-z0-9_]+(\.[a-z0-9_]+)+/[0-9]+$"
_CONVENTION_RE = re.compile(CONVENTION_PATTERN)

# `X: TypeAlias` (not the 3.12 `type` statement) keeps this importable on 3.11.
ControlInterface: TypeAlias = Literal[  # noqa: UP040
    "joint_pos", "joint_delta", "ee_delta_pose", "ee_abs_pose", "primitive"
]
INTERFACES: tuple[str, ...] = get_args(ControlInterface)
# Continuous interfaces carry a vector per control step, so they need a convention.
CONTINUOUS_INTERFACES: tuple[str, ...] = tuple(i for i in INTERFACES if i != "primitive")
# The tools a continuous control exposes when it names none.
DEFAULT_CONTINUOUS_TOOLS: tuple[str, ...] = ("step", "step_chunk")
CORE_SOURCE = "core"


class ConventionError(ValueError):
    """A convention is malformed or defined twice with different meanings."""


@dataclass(frozen=True)
class Convention:
    id: str
    tool: str  # World tool a policy chunk lowers to (`step_chunk`, or `move` per step).
    description: str
    interface: str | None = None  # Action spaces: a `ControlInterface`.
    source: str = CORE_SOURCE  # `core` or `pack:<name>`.


BUILTIN_ACTION_SPACES: tuple[Convention, ...] = (
    Convention(
        "dummy.grid.delta/1",
        "move",
        "DummyWorld grid move: [dx, dy] integers in {-1, 0, 1}, one `move` per step.",
        "ee_delta_pose",
    ),
    Convention(
        "chamber.planar.delta/1",
        "step_chunk",
        "Generic planar end-effector delta: [dx, dy] in [-1, 1] per control step, world "
        "frame (+x right, +y up), scaled by the world's own max speed.",
        "ee_delta_pose",
    ),
    Convention(
        "chamber.joint_pos.abs/1",
        "step_chunk",
        "Generic absolute joint targets in the world's `action_schema.names` order "
        "(revolute rad, prismatic m).",
        "joint_pos",
    ),
    Convention(
        "chamber.joint_pos.delta/1",
        "step_chunk",
        "Generic joint-target deltas per control step in the world's `action_schema.names` "
        "order (revolute rad, prismatic m).",
        "joint_delta",
    ),
)

BUILTIN_PROPRIO_LAYOUTS: tuple[Convention, ...] = (
    Convention("dummy.grid.position/1", "", "proprio = {position[2] (x, y grid cell)}."),
    Convention(
        "chamber.planar.state/1",
        "",
        "proprio = {ee_pos[2] (x, y m, world frame)} plus named float vectors of the "
        "objects the world declares observable (e.g. box_pos[2]).",
    ),
)


def is_convention_id(value: str) -> bool:
    return bool(_CONVENTION_RE.match(value))


def _check(c: Convention, kind: str) -> Convention:
    if not is_convention_id(c.id):
        raise ConventionError(f"{c.source}: {kind} id {c.id!r} must match {CONVENTION_PATTERN}")
    if kind == "action_spaces":
        if c.interface not in INTERFACES:
            raise ConventionError(
                f"{c.source}: action space {c.id!r} interface {c.interface!r} must be one of "
                f"{list(INTERFACES)}"
            )
        if not c.tool:
            raise ConventionError(f"{c.source}: action space {c.id!r} needs a tool")
    return c


def _merge(kind: str, builtins: tuple[Convention, ...]) -> dict[str, Convention]:
    from chamber.spec.packs import discover_packs

    merged: dict[str, Convention] = {}
    candidates = list(builtins)
    for pack in discover_packs().values():
        candidates += [
            Convention(d.id, d.tool, d.description, d.interface, f"pack:{pack.name}")
            for d in pack.conventions.get(kind, ())
        ]
    for c in candidates:
        _check(c, kind)
        existing = merged.get(c.id)
        if existing is not None:
            raise ConventionError(
                f"{kind} {c.id!r} is defined by both {existing.source} and {c.source}"
            )
        merged[c.id] = c
    return dict(sorted(merged.items()))


class ConventionRegistry(Mapping[str, Convention]):
    """Core + installed-pack conventions of one kind, loaded on first access."""

    def __init__(self, kind: str, builtins: tuple[Convention, ...]) -> None:
        self.kind = kind
        self.builtins = builtins
        self._data: dict[str, Convention] | None = None

    def _load(self) -> dict[str, Convention]:
        if self._data is None:
            self._data = _merge(self.kind, self.builtins)
        return self._data

    def reload(self) -> None:
        self._data = None

    def __getitem__(self, key: str) -> Convention:
        return self._load()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._load())

    def __len__(self) -> int:
        return len(self._load())

    def __repr__(self) -> str:
        return f"ConventionRegistry({self.kind!r}, {sorted(self)})"


ACTION_SPACES: ConventionRegistry = ConventionRegistry("action_spaces", BUILTIN_ACTION_SPACES)
PROPRIO_LAYOUTS: ConventionRegistry = ConventionRegistry("proprio_layouts", BUILTIN_PROPRIO_LAYOUTS)


def reload_conventions() -> None:
    """Forget the loaded conventions (after installing or editing a pack; tests)."""
    ACTION_SPACES.reload()
    PROPRIO_LAYOUTS.reload()


__all__ = [
    "ACTION_SPACES",
    "BUILTIN_ACTION_SPACES",
    "BUILTIN_PROPRIO_LAYOUTS",
    "CONTINUOUS_INTERFACES",
    "CONVENTION_PATTERN",
    "DEFAULT_CONTINUOUS_TOOLS",
    "DEFAULT_TRACK",
    "INTERFACES",
    "PROPRIO_LAYOUTS",
    "TRACKS",
    "Convention",
    "ConventionError",
    "ConventionRegistry",
    "ControlInterface",
    "is_convention_id",
    "reload_conventions",
]
