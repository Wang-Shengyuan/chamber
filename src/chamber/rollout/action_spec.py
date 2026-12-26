"""Optional structure for flat action vectors. Safe in stdlib-only workers."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from numbers import Real
from typing import Any

Bound = float | list[float]


def _expand(value: Bound, size: int) -> list[float]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list | tuple):
        if len(value) != size:
            raise ValueError(f"expected {size} bounds, got {len(value)}")
        return [float(x) for x in value]
    return [float(value)] * size


def _compact(values: list[float]) -> Bound:
    return values[0] if min(values) == max(values) else values


@dataclass
class ActionField:
    name: str
    size: int
    unit: str = ""
    mode: str = ""
    low: Bound | None = None
    high: Bound | None = None
    description: str = ""
    neutral: Bound | None = None


@dataclass
class ObservationSpec:
    cameras: Sequence[str] = ()
    proprio_fields: Sequence[dict[str, Any] | str] = ()
    description: str = ""
    resolution: dict[str, list[int]] | None = None  # camera -> [width, height]
    has_depth: bool = False
    control_hz: float | None = None  # None for variable-duration motion primitives

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return {k: list(v) if isinstance(v, tuple) else v for k, v in data.items()}


@dataclass
class ActionSpec:
    """Field bounds override their slice of the legacy scalar or vector defaults."""

    dim: int | None = None
    low: Bound = -1.0
    high: Bound = 1.0
    fields: Sequence[ActionField] = ()
    description: str = ""
    control_mode: str = ""
    frame: str = ""
    rotation_rep: str = ""
    scale: Bound | None = None

    def __post_init__(self) -> None:
        fields = [f if isinstance(f, ActionField) else ActionField(**f) for f in self.fields]
        if fields:
            size = sum(f.size for f in fields)
            if any(f.size < 1 for f in fields) or self.dim not in (None, size):
                raise ValueError("action field sizes must be positive and sum to dim")
            self.dim = size
        if self.dim is not None and self.dim < 1:
            raise ValueError("action dim must be positive")
        lo, hi = self.low_array(), self.high_array()
        self.fields = []
        start = 0
        for f in fields:
            end = start + f.size
            if f.low is not None:
                lo[start:end] = _expand(f.low, f.size)
            if f.high is not None:
                hi[start:end] = _expand(f.high, f.size)
            self.fields.append(
                replace(f, low=_compact(lo[start:end]), high=_compact(hi[start:end]))
            )
            start = end
        for i, (a, b) in enumerate(zip(lo, hi, strict=True)):
            if not (math.isfinite(a) and math.isfinite(b) and a <= b):
                raise ValueError(f"invalid action bounds at index {i}: [{a}, {b}]")
        self.low, self.high = _compact(lo), _compact(hi)

    @classmethod
    def from_info(cls, info: Mapping[str, Any]) -> "ActionSpec":
        """Read an adapter dict, a reset observation or worker capabilities."""
        raw = info.get("action_spec") or info
        dim = raw.get("dim", raw.get("action_dim"))
        return cls(
            dim=int(dim) if dim is not None else None,
            low=raw.get("low", raw.get("action_low", -1.0)),
            high=raw.get("high", raw.get("action_high", 1.0)),
            fields=raw.get("fields") or (),
            description=raw.get("description", ""),
            control_mode=raw.get("control_mode", ""),
            frame=raw.get("frame", ""),
            rotation_rep=raw.get("rotation_rep", ""),
            scale=raw.get("scale"),
        )

    def metadata(self) -> dict[str, Any]:
        """Keep the scalar envelope for clients predating structured actions."""
        return {
            "action_spec": asdict(self),
            "action_dim": self.dim,
            "action_low": min(self.low_array()),
            "action_high": max(self.high_array()),
        }

    def low_array(self) -> list[float]:
        return _expand(self.low, self.dim or 1)

    def high_array(self) -> list[float]:
        return _expand(self.high, self.dim or 1)

    def clip(self, row: Sequence[float]) -> list[float]:
        if len(row) == 0:
            raise ValueError("action must contain numbers")
        if self.dim is not None and len(row) != self.dim:
            raise ValueError(f"action has {len(row)} numbers, the world takes {self.dim}")
        lo, hi = _expand(self.low, len(row)), _expand(self.high, len(row))
        result = []
        for i, x in enumerate(row):
            if not isinstance(x, Real) or isinstance(x, bool) or not math.isfinite(x):
                raise ValueError(f"expected a finite number at action index {i}")
            result.append(min(hi[i], max(lo[i], float(x))))
        return result

    def validate(self, row: Sequence[float]) -> None:
        for i, x in enumerate(self.clip(row)):
            if row[i] != x:
                raise ValueError(f"action index {i} outside bounds")

    def sample(self, rng: Any, chunk: int = 1) -> Any:
        if not self.dim:
            raise ValueError("sampling requires action_dim")
        shape = (self.dim,) if chunk <= 1 else (chunk, self.dim)
        values = rng.uniform(self.low_array(), self.high_array(), size=shape)
        if not self.fields and isinstance(self.low, float) and isinstance(self.high, float):
            return values.astype("float32")
        return values

    def prompt(self) -> str:
        lines = [f"{self.dim or 'N'} numbers"]
        if not self.fields:
            lines[0] += f" in [{self.low}, {self.high}]"
        lines.extend(x for x in (self.control_mode, self.description) if x)
        start = 0
        for f in self.fields:
            end = start + f.size
            lines.append(
                f"[{start}:{end}] {f.name} {f.mode} {f.unit} "
                f"[{f.low}, {f.high}] {f.description}".rstrip()
            )
            start = end
        return "\n".join(lines)
