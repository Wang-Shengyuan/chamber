"""Declarative `world/scene.yaml` mechanics of chamber/0.4 tasks: predicates, triggers, stages.

A native task's scene file describes the world (robot, objects, assets: read by the engine's
`NativeWorld`) and, optionally, its grading and state logic in three declarative keys that
this module parses, validates and evaluates (stdlib + pydantic only, so worlds and verifiers
share one implementation):

```yaml
triggers:                    # Tier 1: state rules the world applies after every step
  - name: microwave_on
    when: {all: [{joint_lt: [microwave_door, 0.05]}, {joint_gt: [start_button, 0.01]}]}
    set_flag: {microwave_on: true}
stages:                      # ordered subgoals, recorded the first step each holds
  - name: food_in_microwave
    when: {inside: [food, microwave_interior]}
success:                     # the episode's success predicate (final state)
  all: [inside(food, microwave_interior), flag_true(microwave_on)]
```

A predicate is a mapping `{op: args}` (`args` a list, or one scalar for one-argument ops), a
call string `"op(a, b, 0.05)"`, or a combinator `{all: [...]}` / `{any: [...]}` /
`{not: pred}`. YAML splits an unquoted flow list such as `[inside(food, box)]` at its commas;
`parse_predicate` re-joins such fragments, so the spec's call syntax works unquoted.

Predicates evaluate against a `WorldState`, the plain-JSON state a world records into its
signed episode record (`record["metrics"]["world_state"]`, see `WORLD_STATE_KEY`):

```json
{"bodies": {"<name>": {"pos": [x, y, z], "quat": [w, x, y, z],
                       "aabb": [[x0, y0, z0], [x1, y1, z1]], "init_pos": [x, y, z]}},
 "joints": {"<name>": {"q": 0.3, "range": [0.0, 1.6]}},   // or just a number
 "flags": {"<name>": true}, "grasped": ["<body>"]}
```

Sites / regions (e.g. `microwave_interior`) are bodies with an `aabb`. Stage history is
`record["metrics"]["stages"]` (`{stage name: first step reached}`, see `STAGES_KEY`).
"""

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

WORLD_STATE_KEY = "world_state"  # record["metrics"][WORLD_STATE_KEY]: the final WorldState.
STAGES_KEY = "stages"  # record["metrics"][STAGES_KEY]: {stage: first step reached}.
DECLARATIVE_KEYS = ("triggers", "stages", "success")
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_CALL = re.compile(r"^\s*([a-z_][a-z0-9_]*)\s*\((.*)\)\s*$", re.DOTALL)

# op -> (min args, max args, kinds): "n" an object / joint / flag name, "f" a number.
PREDICATES: dict[str, tuple[str, ...]] = {
    "on": ("n", "n"),
    "inside": ("n", "n"),
    "grasped": ("n",),
    "lifted": ("n", "f?"),
    "joint_open": ("n", "f?"),
    "joint_closed": ("n", "f?"),
    "joint_lt": ("n", "f"),
    "joint_gt": ("n", "f"),
    "distance_lt": ("n", "n", "f"),
    "upright": ("n", "f?"),
    "flag_true": ("n",),
    "flag_false": ("n",),
}
COMBINATORS = ("all", "any", "not")
# Default thresholds of the optional arguments.
ON_TOLERANCE_M = 0.02
LIFT_HEIGHT_M = 0.05
JOINT_OPEN_FRACTION = 0.9
JOINT_CLOSED_FRACTION = 0.05
UPRIGHT_TOLERANCE_DEG = 15.0


class SceneDeclError(ValueError):
    """A declarative scene key is malformed."""


# --------------------------------------------------------------------------- predicates


@dataclass(frozen=True)
class Predicate:
    """One parsed predicate: an atom (`op` + `args`) or a combinator over `children`."""

    op: str
    args: tuple[str | float, ...] = ()
    children: tuple["Predicate", ...] = ()

    def names(self, kind: str | None = None) -> set[str]:
        """Every object / joint / flag name the predicate reads (`kind`: `flag` only)."""
        if self.op in COMBINATORS:
            return set().union(*(c.names(kind) for c in self.children))
        if kind == "flag" and not self.op.startswith("flag_"):
            return set()
        return {a for a in self.args if isinstance(a, str)}

    def __str__(self) -> str:
        if self.op in COMBINATORS:
            return f"{self.op}({', '.join(map(str, self.children))})"
        return f"{self.op}({', '.join(str(a) for a in self.args)})"


def _split_args(text: str) -> list[str]:
    return [a.strip() for a in text.split(",")] if text.strip() else []


def _rejoin(items: Sequence[Any]) -> list[Any]:
    """Re-join strings YAML split at commas inside `op(...)` calls."""
    out: list[Any] = []
    buffer: str | None = None
    for item in items:
        if buffer is not None:
            buffer += ", " + str(item).strip()
            if buffer.count("(") <= buffer.count(")"):
                out.append(buffer)
                buffer = None
            continue
        if isinstance(item, str) and item.count("(") > item.count(")"):
            buffer = item.strip()
            continue
        out.append(item)
    if buffer is not None:
        out.append(buffer)
    return out


def _atom(op: str, raw_args: Sequence[Any], where: str) -> Predicate:
    if op not in PREDICATES:
        raise SceneDeclError(f"{where}: unknown predicate {op!r}; known: {sorted(PREDICATES)}")
    kinds = PREDICATES[op]
    required = sum(1 for k in kinds if not k.endswith("?"))
    if not required <= len(raw_args) <= len(kinds):
        raise SceneDeclError(
            f"{where}: {op} takes {required}"
            + (f"-{len(kinds)}" if len(kinds) != required else "")
            + f" argument(s), got {len(raw_args)}"
        )
    args: list[str | float] = []
    for kind, value in zip(kinds, raw_args, strict=False):
        if kind.startswith("f"):
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise SceneDeclError(f"{where}: {op} expects a number, got {value!r}") from None
            if isinstance(value, bool) or not math.isfinite(number):
                raise SceneDeclError(f"{where}: {op} expects a finite number, got {value!r}")
            args.append(number)
        else:
            if not isinstance(value, str) or not _NAME.match(value.strip()):
                raise SceneDeclError(f"{where}: {op} expects a name, got {value!r}")
            args.append(value.strip())
    return Predicate(op, tuple(args))


def parse_predicate(raw: Any, where: str = "predicate") -> Predicate:
    """Parse a predicate (mapping, call string or combinator); raises `SceneDeclError`."""
    if isinstance(raw, Predicate):
        return raw
    if isinstance(raw, str):
        match = _CALL.match(raw)
        if match is None:
            raise SceneDeclError(f"{where}: {raw!r} is not a predicate call `op(args)`")
        return _atom(match.group(1), _split_args(match.group(2)), where)
    if isinstance(raw, Sequence) and not isinstance(raw, str):
        # A bare list is an implicit `all`.
        return parse_predicate({"all": list(raw)}, where)
    if not isinstance(raw, Mapping) or len(raw) != 1:
        raise SceneDeclError(f"{where}: a predicate is one `op: args` mapping, got {raw!r}")
    ((op, value),) = raw.items()
    if op in ("all", "any"):
        if not isinstance(value, Sequence) or isinstance(value, str) or not value:
            raise SceneDeclError(f"{where}: {op} needs a non-empty list of predicates")
        items = _rejoin(value)
        children = tuple(parse_predicate(v, f"{where}.{op}[{i}]") for i, v in enumerate(items))
        return Predicate(op, children=children)
    if op == "not":
        return Predicate("not", children=(parse_predicate(value, f"{where}.not"),))
    args = list(value) if isinstance(value, Sequence) and not isinstance(value, str) else [value]
    return _atom(str(op), _rejoin(args), where)


# --------------------------------------------------------------------------- state


def _vec(value: Any, n: int = 3) -> tuple[float, ...] | None:
    if not isinstance(value, Sequence) or isinstance(value, str) or len(value) != n:
        return None
    try:
        return tuple(float(v) for v in value)
    except (TypeError, ValueError):
        return None


@dataclass
class WorldState:
    """Read-only view of a recorded world state with the standard spatial predicates.

    Unknown names evaluate to False (never raise), so a stale scene cannot crash a grader.
    """

    bodies: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    joints: Mapping[str, Any] = field(default_factory=dict)
    flags: Mapping[str, Any] = field(default_factory=dict)
    grasped_bodies: frozenset[str] = frozenset()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "WorldState":
        data = data if isinstance(data, Mapping) else {}
        bodies = data.get("bodies") if isinstance(data.get("bodies"), Mapping) else {}
        joints = data.get("joints") if isinstance(data.get("joints"), Mapping) else {}
        flags = data.get("flags") if isinstance(data.get("flags"), Mapping) else {}
        grasped = data.get("grasped") if isinstance(data.get("grasped"), list) else []
        return cls(bodies, joints, flags, frozenset(str(g) for g in grasped))

    # ------------------------------------------------------------------ lookups

    def pos(self, name: str) -> tuple[float, ...] | None:
        body = self.bodies.get(name)
        if not isinstance(body, Mapping):
            return None
        pos = _vec(body.get("pos"))
        if pos is None and (box := self.aabb(name)) is not None:
            pos = tuple((lo + hi) / 2 for lo, hi in zip(*box, strict=True))
        return pos

    def aabb(self, name: str) -> tuple[tuple[float, ...], tuple[float, ...]] | None:
        body = self.bodies.get(name)
        box = body.get("aabb") if isinstance(body, Mapping) else None
        if not isinstance(box, Sequence) or len(box) != 2:
            return None
        lo, hi = _vec(box[0]), _vec(box[1])
        return (lo, hi) if lo is not None and hi is not None else None

    def joint(self, name: str) -> float | None:
        value = self.joints.get(name)
        if isinstance(value, Mapping):
            value = value.get("q")
        if isinstance(value, bool) or not isinstance(value, int | float):
            return None
        return float(value)

    def joint_fraction(self, name: str) -> float | None:
        """Joint position normalised to its `range` (None without a range)."""
        value, raw = self.joint(name), self.joints.get(name)
        rng = _vec(raw.get("range"), 2) if isinstance(raw, Mapping) else None
        if value is None or rng is None or rng[1] == rng[0]:
            return None
        return (value - rng[0]) / (rng[1] - rng[0])

    def flag(self, name: str) -> bool:
        return self.flags.get(name) is True

    # ------------------------------------------------------------------ predicates

    def is_on(self, a: str, b: str, tol: float = ON_TOLERANCE_M) -> bool:
        """`a` rests on `b`: its bottom within `tol` of b's top and its centre over b."""
        box_a, box_b, pos_a = self.aabb(a), self.aabb(b), self.pos(a)
        if box_a is None or box_b is None or pos_a is None:
            return False
        over = all(box_b[0][i] <= pos_a[i] <= box_b[1][i] for i in (0, 1))
        return over and abs(box_a[0][2] - box_b[1][2]) <= tol

    def is_inside(self, a: str, b: str) -> bool:
        """`a`'s centre lies within `b`'s bounding box."""
        pos, box = self.pos(a), self.aabb(b)
        if pos is None or box is None:
            return False
        return all(box[0][i] <= pos[i] <= box[1][i] for i in range(3))

    def is_grasped(self, a: str) -> bool:
        return a in self.grasped_bodies

    def is_lifted(self, a: str, height: float = LIFT_HEIGHT_M) -> bool:
        body = self.bodies.get(a)
        pos = self.pos(a)
        init = _vec(body.get("init_pos")) if isinstance(body, Mapping) else None
        return pos is not None and init is not None and pos[2] - init[2] >= height

    def is_joint_open(self, j: str, fraction: float = JOINT_OPEN_FRACTION) -> bool:
        value = self.joint_fraction(j)
        return value is not None and value >= fraction

    def is_joint_closed(self, j: str, fraction: float = JOINT_CLOSED_FRACTION) -> bool:
        value = self.joint_fraction(j)
        return value is not None and value <= fraction

    def distance(self, a: str, b: str) -> float | None:
        pa, pb = self.pos(a), self.pos(b)
        if pa is None or pb is None:
            return None
        return math.dist(pa, pb)

    def is_upright(self, a: str, tol_deg: float = UPRIGHT_TOLERANCE_DEG) -> bool:
        """The body's z axis is within `tol_deg` of world up (`quat` = w, x, y, z)."""
        body = self.bodies.get(a)
        quat = _vec(body.get("quat"), 4) if isinstance(body, Mapping) else None
        if quat is None:
            return False
        w, x, y, _z = quat
        norm = math.sqrt(sum(q * q for q in quat)) or 1.0
        w, x, y = w / norm, x / norm, y / norm
        cos_tilt = 1.0 - 2.0 * (x * x + y * y)
        return cos_tilt >= math.cos(math.radians(tol_deg))

    def holds(self, predicate: Predicate | Any) -> bool:
        """Evaluate a predicate (parsed or raw) on this state."""
        return evaluate(parse_predicate(predicate), self)


def evaluate(pred: Predicate, state: WorldState) -> bool:
    """`pred` on `state` (unknown names are False)."""
    op, args = pred.op, pred.args
    if op == "all":
        return all(evaluate(c, state) for c in pred.children)
    if op == "any":
        return any(evaluate(c, state) for c in pred.children)
    if op == "not":
        return not evaluate(pred.children[0], state)
    if op == "on":
        return state.is_on(str(args[0]), str(args[1]))
    if op == "inside":
        return state.is_inside(str(args[0]), str(args[1]))
    if op == "grasped":
        return state.is_grasped(str(args[0]))
    if op == "lifted":
        return state.is_lifted(str(args[0]), *(float(a) for a in args[1:]))
    if op == "joint_open":
        return state.is_joint_open(str(args[0]), *(float(a) for a in args[1:]))
    if op == "joint_closed":
        return state.is_joint_closed(str(args[0]), *(float(a) for a in args[1:]))
    if op in ("joint_lt", "joint_gt"):
        value = state.joint(str(args[0]))
        if value is None:
            return False
        return value < float(args[1]) if op == "joint_lt" else value > float(args[1])
    if op == "distance_lt":
        d = state.distance(str(args[0]), str(args[1]))
        return d is not None and d < float(args[2])
    if op == "upright":
        return state.is_upright(str(args[0]), *(float(a) for a in args[1:]))
    if op == "flag_true":
        return state.flag(str(args[0]))
    if op == "flag_false":
        return not state.flag(str(args[0]))
    raise SceneDeclError(f"unknown predicate {op!r}")  # pragma: no cover - parse rejects it


# --------------------------------------------------------------------------- scene keys


class _Decl(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True, frozen=True)


def _name(value: str, where: str) -> str:
    if not isinstance(value, str) or not _NAME.match(value):
        raise ValueError(f"{where} {value!r} must be an identifier ([A-Za-z_][A-Za-z0-9_]*)")
    return value


class Trigger(_Decl):
    """Tier 1: when `when` holds after a step, the world sets each `set_flag` flag."""

    name: str
    when: Predicate
    set_flag: dict[str, bool] = Field(min_length=1)

    @field_validator("name")
    @classmethod
    def _valid_name(cls, value: str) -> str:
        return _name(value, "triggers.name")

    @field_validator("when", mode="before")
    @classmethod
    def _parse_when(cls, value: Any) -> Predicate:
        return parse_predicate(value, "triggers.when")

    @field_validator("set_flag")
    @classmethod
    def _flags(cls, value: dict[str, bool]) -> dict[str, bool]:
        for key in value:
            _name(key, "triggers.set_flag")
        return value


class Stage(_Decl):
    """An ordered subgoal: reached the first step `when` holds (a reward key of the task)."""

    name: str
    when: Predicate

    @field_validator("name")
    @classmethod
    def _valid_name(cls, value: str) -> str:
        return _name(value, "stages.name")

    @field_validator("when", mode="before")
    @classmethod
    def _parse_when(cls, value: Any) -> Predicate:
        return parse_predicate(value, "stages.when")


class SceneDecl(_Decl):
    """The declarative keys of a scene file (`triggers`, `stages`, `success`)."""

    triggers: tuple[Trigger, ...] = ()
    stages: tuple[Stage, ...] = ()
    success: Predicate | None = None

    @field_validator("success", mode="before")
    @classmethod
    def _parse_success(cls, value: Any) -> Predicate | None:
        return None if value is None else parse_predicate(value, "success")

    @model_validator(mode="after")
    def _unique(self) -> Self:
        for key, items in (("triggers", self.triggers), ("stages", self.stages)):
            names = [i.name for i in items]
            dups = sorted({n for n in names if names.count(n) > 1})
            if dups:
                raise ValueError(f"{key} names must be unique; duplicated: {dups}")
        return self

    @property
    def declarative(self) -> bool:
        return bool(self.triggers or self.stages or self.success is not None)

    def flags_set(self) -> set[str]:
        return {f for t in self.triggers for f in t.set_flag}

    def apply_triggers(self, state: WorldState, flags: dict[str, bool]) -> dict[str, bool]:
        """One world step of Tier-1 rules: the flags after every trigger that holds fired."""
        out = dict(flags)
        for trigger in self.triggers:
            view = WorldState(state.bodies, state.joints, out, state.grasped_bodies)
            if evaluate(trigger.when, view):
                out.update(trigger.set_flag)
        return out

    def stages_reached(self, state: WorldState) -> list[str]:
        return [s.name for s in self.stages if evaluate(s.when, state)]


def parse_scene_decl(scene: Mapping[str, Any] | None) -> SceneDecl:
    """The declarative keys of a parsed scene file (other keys are the engine's)."""
    if scene is None:
        return SceneDecl()
    if not isinstance(scene, Mapping):
        raise SceneDeclError("a scene file must be a mapping")
    return SceneDecl.model_validate({k: scene[k] for k in DECLARATIVE_KEYS if k in scene})


__all__ = [
    "COMBINATORS",
    "DECLARATIVE_KEYS",
    "PREDICATES",
    "STAGES_KEY",
    "WORLD_STATE_KEY",
    "Predicate",
    "SceneDecl",
    "SceneDeclError",
    "Stage",
    "Trigger",
    "WorldState",
    "evaluate",
    "parse_predicate",
    "parse_scene_decl",
]
