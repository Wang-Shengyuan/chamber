"""`chamber generate mutate`: a seeded perturbation factory over one Chamber task.

A `MutationSpec` (`chamber.mutation/0.1`, YAML or JSON) names parameter distributions over
dotted paths of the base task's `world/scene.yaml` (`goal`, `physics.friction`,
`objects.0.pose`, ...). `mutate_task` copies the base task `count` times and, per variant:

1. samples every distribution from its own RNG (`rng_seed` derived from `seed` and the
   variant index, so re-running a spec reproduces the same variants byte for byte),
2. writes the overrides into `world/scene.yaml` (other keys are kept) and the provenance
   into `world/perturbation.json`,
3. renames the task (`<org>/<name_prefix>-NNN`), records `[metadata.chamber.source]`
   (`converter = "chamber.generate.mutate/0.1"`, `upstream_ref = <base name>@<base lock>`),
   applies the optional `world.seeds` / `world.max_steps` / `capture.record_steps`
   overrides, and
4. runs `chamber build` (fresh `engine_lock`) and `chamber lint` (no finding allowed).

`<out_dir>/mutation_manifest.json` lists every variant.

Distributions (`type`):

* `uniform` `{low, high}`: scalar or per-component vector (`goal: [x, y]`).
* `normal` `{mean, std, clip_min?, clip_max?}`: scalar or vector mean.
* `choice` `{values}`, `randint` `{low, high}` (inclusive), `set` `{value}`.
* `scale` `{low, high}`: multiplies the base value (number or numeric list).
* `offset` `{low, high}`: adds a delta (scalar, or per component) to the base value.

`scale` / `offset` keep an integer base value an integer.
"""

import copy
import hashlib
import json
import math
import random
import re
import shutil
import tomllib
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import tomli_w
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MUTATION_FORMAT = "chamber.mutation/0.1"
CONVERTER = "chamber.generate.mutate/0.1"
MANIFEST_NAME = "mutation_manifest.json"
PERTURBATION_NAME = "perturbation.json"
DEFAULT_SCENE = "world/scene.yaml"
GENERATED_BENCHMARK = "chamber-generated"
_NAME_PART = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_COPY_SKIP = {".chamber", "__pycache__", ".pytest_cache", ".DS_Store"}
_ROUND = 6


class GenerateError(ValueError):
    """A generation input is invalid, or a generated task does not build / lint."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


Number = float | list[float]


def _same_shape(low: Number, high: Number, what: str) -> None:
    if isinstance(low, list) != isinstance(high, list):
        raise ValueError(f"{what}: low and high must both be scalars or both be lists")
    lows = low if isinstance(low, list) else [low]
    highs = high if isinstance(high, list) else [high]
    if len(lows) != len(highs) or not lows:
        raise ValueError(f"{what}: low and high must have the same non-zero length")
    if any(not (math.isfinite(a) and math.isfinite(b)) for a, b in zip(lows, highs, strict=True)):
        raise ValueError(f"{what}: bounds must be finite")
    if any(a > b for a, b in zip(lows, highs, strict=True)):
        raise ValueError(f"{what}: low must be <= high")


class UniformDist(_Strict):
    type: Literal["uniform"]
    low: Number
    high: Number

    @model_validator(mode="after")
    def _shape(self) -> Self:
        _same_shape(self.low, self.high, "uniform")
        return self


class NormalDist(_Strict):
    type: Literal["normal"]
    mean: Number
    std: float = Field(ge=0)
    clip_min: float | None = None
    clip_max: float | None = None

    @model_validator(mode="after")
    def _clip(self) -> Self:
        lo, hi = self.clip_min, self.clip_max
        if lo is not None and hi is not None and lo > hi:
            raise ValueError("normal: clip_min must be <= clip_max")
        return self


class ChoiceDist(_Strict):
    type: Literal["choice"]
    values: list[Any] = Field(min_length=1)


class RandIntDist(_Strict):
    type: Literal["randint"]
    low: int
    high: int

    @model_validator(mode="after")
    def _order(self) -> Self:
        if self.low > self.high:
            raise ValueError("randint: low must be <= high")
        return self


class ScaleDist(_Strict):
    type: Literal["scale"]
    low: float
    high: float

    @model_validator(mode="after")
    def _order(self) -> Self:
        _same_shape(self.low, self.high, "scale")
        return self


class OffsetDist(_Strict):
    type: Literal["offset"]
    low: Number
    high: Number

    @model_validator(mode="after")
    def _shape(self) -> Self:
        _same_shape(self.low, self.high, "offset")
        return self


class SetDist(_Strict):
    type: Literal["set"]
    value: Any


ParamDistribution = Annotated[
    UniformDist | NormalDist | ChoiceDist | RandIntDist | ScaleDist | OffsetDist | SetDist,
    Field(discriminator="type"),
]


class MutationSpec(_Strict):
    """A `chamber.mutation/0.1` perturbation spec."""

    format: Literal["chamber.mutation/0.1"] = MUTATION_FORMAT
    seed: int = 42
    count: int = Field(default=1, ge=1)
    name_prefix: str | None = None
    record_steps: bool | None = None
    world_seeds: list[int] | None = Field(default=None, min_length=1)
    scene_params: dict[str, ParamDistribution] = Field(default_factory=dict)
    max_steps: int | None = Field(default=None, ge=1)
    tags: list[str] = Field(default_factory=list)
    fault_injection: dict[str, Any] | None = None

    @field_validator("name_prefix")
    @classmethod
    def _prefix(cls, value: str | None) -> str | None:
        if value is not None and (not _NAME_PART.match(value) or ".." in value):
            raise ValueError(f"name_prefix {value!r} must match {_NAME_PART.pattern}")
        return value

    @field_validator("scene_params")
    @classmethod
    def _paths(cls, value: dict[str, Any]) -> dict[str, Any]:
        for path in value:
            parts = path.split(".")
            if not path or any(not p for p in parts):
                raise ValueError(f"scene_params path {path!r} must be dotted keys (a.b.c)")
        if "fault_injection" in value:
            raise ValueError("use the top-level `fault_injection` table, not a scene_params path")
        return value

    @field_validator("world_seeds")
    @classmethod
    def _unique(cls, value: list[int] | None) -> list[int] | None:
        if value is not None and len(set(value)) != len(value):
            raise ValueError(f"world_seeds has duplicates: {value}")
        return value

    def sha256(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()


class VariantResult(_Strict):
    index: int
    variant_id: str
    task_name: str
    path: str
    rng_seed: int
    engine_lock: str | None
    applied_overrides: dict[str, Any]
    built: bool
    linted: bool
    lint_ok: bool | None
    lint_findings: list[dict[str, Any]] = Field(default_factory=list)


class MutationBatchResult(_Strict):
    base_task: str
    base_task_name: str
    base_engine_lock: str | None
    out_dir: str
    mutation_spec_sha256: str
    seed: int
    count: int
    manifest_path: str
    variants: list[VariantResult]

    @property
    def ok(self) -> bool:
        return all(v.lint_ok is not False for v in self.variants)


# --------------------------------------------------------------------------- loading


def load_document(path: Path) -> Any:
    """A YAML (`.yaml` / `.yml`) or JSON document."""
    path = Path(path)
    if not path.is_file():
        raise GenerateError(f"{path} does not exist")
    text = path.read_text(encoding="utf-8")
    if path.suffix in {".yaml", ".yml"}:
        import yaml

        try:
            return yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise GenerateError(f"{path}: invalid YAML: {exc}") from exc
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise GenerateError(f"{path}: invalid JSON: {exc}") from exc


def load_mutation_spec(path: Path) -> MutationSpec:
    """Load and strictly validate a mutation spec (raises `pydantic.ValidationError`)."""
    data = load_document(path)
    if not isinstance(data, dict):
        raise GenerateError(f"{path} must contain a mapping")
    return MutationSpec.model_validate(data)


# --------------------------------------------------------------------------- sampling


def variant_rng_seed(seed: int, index: int) -> int:
    """The RNG seed of variant `index`: stable across Python versions and machines."""
    digest = hashlib.sha256(f"{MUTATION_FORMAT}:{seed}:{index}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _r(value: float) -> float:
    return round(float(value), _ROUND)


def _numeric_list(value: Any) -> bool:
    return isinstance(value, list) and all(
        isinstance(v, int | float) and not isinstance(v, bool) for v in value
    )


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _broadcast(value: Number, n: int, what: str) -> list[float]:
    if isinstance(value, list):
        if len(value) != n:
            raise GenerateError(f"{what}: {len(value)} bounds for a {n}-vector")
        return [float(v) for v in value]
    return [float(value)] * n


def _keep_type(base: Any, value: float) -> Any:
    return round(value) if isinstance(base, int) and not isinstance(base, bool) else _r(value)


def sample(dist: Any, base: Any, rng: random.Random, path: str) -> Any:
    """One draw of `dist` for `path` (whose current scene value is `base`)."""
    if isinstance(dist, SetDist):
        return copy.deepcopy(dist.value)
    if isinstance(dist, ChoiceDist):
        return copy.deepcopy(dist.values[rng.randrange(len(dist.values))])
    if isinstance(dist, RandIntDist):
        return rng.randint(dist.low, dist.high)
    if isinstance(dist, UniformDist):
        if isinstance(dist.low, list):
            return [_r(rng.uniform(a, b)) for a, b in zip(dist.low, dist.high, strict=True)]
        return _r(rng.uniform(dist.low, dist.high))  # type: ignore[arg-type]
    if isinstance(dist, NormalDist):
        means = dist.mean if isinstance(dist.mean, list) else [dist.mean]
        out = []
        for m in means:
            v = rng.gauss(m, dist.std)
            if dist.clip_min is not None:
                v = max(v, dist.clip_min)
            if dist.clip_max is not None:
                v = min(v, dist.clip_max)
            out.append(_r(v))
        return out if isinstance(dist.mean, list) else out[0]
    if isinstance(dist, ScaleDist):
        factor = rng.uniform(dist.low, dist.high)
        if _is_number(base):
            return _keep_type(base, base * factor)
        if _numeric_list(base) and base:
            return [_keep_type(b, b * factor) for b in base]
        raise GenerateError(f"scale {path}: base value {base!r} is not a number / numeric list")
    if isinstance(dist, OffsetDist):
        if _is_number(base):
            if isinstance(dist.low, list):
                raise GenerateError(f"offset {path}: vector bounds for a scalar base value")
            return _keep_type(base, base + rng.uniform(dist.low, dist.high))  # type: ignore[arg-type]
        if _numeric_list(base) and base:
            lows = _broadcast(dist.low, len(base), f"offset {path}")
            highs = _broadcast(dist.high, len(base), f"offset {path}")
            return [
                _keep_type(b, b + rng.uniform(lo, hi))
                for b, lo, hi in zip(base, lows, highs, strict=True)
            ]
        raise GenerateError(f"offset {path}: base value {base!r} is not a number / numeric list")
    raise GenerateError(f"unknown distribution {dist!r}")  # pragma: no cover


_MISSING = object()


def get_path(data: Any, path: str) -> Any:
    """The value at dotted `path` (`a.b.0.c`: list indices allowed), or `_MISSING`."""
    node = data
    for part in path.split("."):
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return _MISSING
    return node


def set_path(data: dict[str, Any], path: str, value: Any) -> None:
    """Set dotted `path` in `data`, creating intermediate mappings."""
    parts = path.split(".")
    node: Any = data
    for i, part in enumerate(parts[:-1]):
        if isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
            continue
        if not isinstance(node, dict):
            raise GenerateError(f"scene path {'.'.join(parts[: i + 1])!r} is not a mapping")
        child = node.get(part)
        if child is None:
            child = node[part] = {}
        node = child
    last = parts[-1]
    if isinstance(node, list) and last.isdigit() and int(last) < len(node):
        node[int(last)] = value
    elif isinstance(node, dict):
        node[last] = value
    else:
        raise GenerateError(f"scene path {path!r}: parent is not a mapping")


def sample_overrides(
    spec: MutationSpec, scene: dict[str, Any], rng: random.Random
) -> dict[str, Any]:
    """Every `scene_params` draw (sorted by path, so the RNG order is stable)."""
    out: dict[str, Any] = {}
    for path in sorted(spec.scene_params):
        dist = spec.scene_params[path]
        base = get_path(scene, path)
        if base is _MISSING and isinstance(dist, ScaleDist | OffsetDist):
            raise GenerateError(f"{dist.type} {path}: the base scene has no value to perturb")
        out[path] = sample(dist, None if base is _MISSING else base, rng, path)
    return out


# --------------------------------------------------------------------------- task files


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise GenerateError(f"{path}: invalid TOML: {exc}") from exc


def _copy_task(base: Path, dest: Path, skip: set[str]) -> None:
    """Copy `base` to `dest` without caches, `.chamber/`, and the files `build` regenerates."""

    def ignore(directory: str, names: list[str]) -> set[str]:
        rel = Path(directory).relative_to(base)
        out = {n for n in names if n in _COPY_SKIP}
        out |= {n for n in names if (rel / n).as_posix() in skip}
        return out

    shutil.copytree(base, dest, ignore=ignore, symlinks=False)


def _rendered_environment(base: Path) -> set[str]:
    """`environment/` files `chamber build` renders for the base task (regenerated)."""
    from chamber.format.build import build_task_dir

    try:
        files = build_task_dir(base, check=True).files
    except Exception:  # noqa: BLE001 - an unbuildable base is reported later
        return {"environment/Dockerfile", "environment/docker-compose.yaml"}
    return {f.path for f in files if f.path.startswith("environment/")}


def _scene_rel(chamber: dict[str, Any]) -> str:
    table = chamber.get("world") or chamber.get("build") or {}
    rel = (table.get("scene") or {}).get("config")
    if rel is None:
        return DEFAULT_SCENE
    if rel.startswith("/") or ".." in Path(rel).parts or not rel.startswith("world/"):
        raise GenerateError(f"scene.config {rel!r} must be a file under world/")
    return rel


def _load_scene(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = load_document(path)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise GenerateError(f"{path} must contain a mapping")
    return data


def _dump_scene(path: Path, scene: dict[str, Any], header: str) -> None:
    if path.suffix == ".json":
        path.write_text(json.dumps(scene, indent=2) + "\n")
        return
    import yaml

    body = yaml.safe_dump(scene, sort_keys=False, default_flow_style=None, allow_unicode=True)
    path.write_text(header + body)


def _is_generated_variant(path: Path) -> bool:
    return (path / "world" / PERTURBATION_NAME).is_file() and (path / "task.toml").is_file()


# --------------------------------------------------------------------------- build / lint


def build_and_lint(task_dir: Path, *, build: bool, lint: bool) -> dict[str, Any]:
    """`chamber build` + `chamber lint` on a generated task; a summary dict."""
    from chamber.format.build import build_task_dir
    from chamber.generate.validate import lint_task

    out: dict[str, Any] = {"built": False, "engine_lock": None, "linted": False}
    out |= {"lint_ok": None, "lint_findings": []}
    if build:
        try:
            result = build_task_dir(task_dir)
        except Exception as exc:  # noqa: BLE001
            raise GenerateError(f"{task_dir}: build failed: {type(exc).__name__}: {exc}") from exc
        out |= {"built": True, "engine_lock": result.engine_lock}
    else:
        lock = _read_toml(task_dir / "task.toml").get("metadata", {}).get("chamber", {})
        out["engine_lock"] = lock.get("engine_lock")
    if lint:
        outcome = lint_task(task_dir)
        out |= {"linted": True, "lint_ok": outcome.ok, "lint_findings": outcome.findings}
    return out


# --------------------------------------------------------------------------- mutate


def mutate_task(
    base_task: Path,
    spec: MutationSpec,
    out_dir: Path,
    *,
    count: int | None = None,
    seed: int | None = None,
    build: bool = True,
    lint: bool = True,
    force: bool = False,
) -> MutationBatchResult:
    """Generate `count` perturbed variants of `base_task` into `out_dir` (module docstring).

    Raises `GenerateError` on an invalid base / spec, and (after writing the manifest) when a
    variant does not lint clean. `force` replaces existing variant dirs this factory wrote.
    """
    base = Path(base_task).resolve()
    out = Path(out_dir).resolve()
    if not (base / "task.toml").is_file():
        raise GenerateError(f"{base} is not a Chamber task (no task.toml)")
    if out == base or out.is_relative_to(base):
        raise GenerateError(f"--out {out} must not be inside the base task {base}")
    from chamber.format.runtime_spec import load_task

    try:
        config, meta, _ = load_task(base)
    except Exception as exc:  # noqa: BLE001
        raise GenerateError(f"{base}: invalid task.toml: {type(exc).__name__}: {exc}") from exc
    if config.task is None:
        raise GenerateError(f"{base}/task.toml has no [task] name")
    base_name = config.task.name
    org, _, short = base_name.partition("/")
    effective = spec.model_copy(
        update={"count": count or spec.count, "seed": spec.seed if seed is None else seed}
    )
    if effective.count < 1:
        raise GenerateError("count must be >= 1")
    if effective.max_steps is not None and meta.world is None:
        raise GenerateError("max_steps overrides need a kind = 'world' base task")
    if effective.world_seeds is not None and meta.world is None:
        raise GenerateError("world_seeds overrides need a kind = 'world' base task")
    prefix = effective.name_prefix or f"{base.name}-var"
    spec_sha = effective.sha256()
    raw = _read_toml(base / "task.toml")
    chamber = raw["metadata"]["chamber"]
    scene_rel = _scene_rel(chamber)
    base_scene = _load_scene(base / scene_rel)
    skip = _rendered_environment(base) | {f"world/{PERTURBATION_NAME}"}
    out.mkdir(parents=True, exist_ok=True)

    variants: list[VariantResult] = []
    for index in range(effective.count):
        variant_id = f"{prefix}-{index:03d}"
        dest = out / variant_id
        if dest.exists():
            if not (force and _is_generated_variant(dest)):
                raise GenerateError(
                    f"{dest} already exists" + ("" if force else " (use --force to replace it)")
                )
            shutil.rmtree(dest)
        _copy_task(base, dest, skip)
        rng_seed = variant_rng_seed(effective.seed, index)
        rng = random.Random(rng_seed)
        scene = copy.deepcopy(base_scene)
        overrides = sample_overrides(effective, scene, rng)
        for path, value in overrides.items():
            set_path(scene, path, value)
        if effective.fault_injection is not None:
            scene["fault_injection"] = copy.deepcopy(effective.fault_injection)
        scene_path = dest / scene_rel
        scene_path.parent.mkdir(parents=True, exist_ok=True)
        header = (
            f"# Generated by `chamber generate mutate` ({CONVERTER}) from {base_name} "
            f"(variant {index}, rng_seed {rng_seed}).\n"
            f"# Provenance: world/{PERTURBATION_NAME}.\n"
        )
        _dump_scene(scene_path, scene, header)

        data = copy.deepcopy(raw)
        task_name = f"{org}/{variant_id}" if short else variant_id
        data["task"]["name"] = task_name
        description = data["task"].get("description") or ""
        data["task"]["description"] = (
            f"{description} [perturbed variant {index:03d} of {base_name}]".strip()
        )
        cm = data["metadata"]["chamber"]
        world = cm.get("world")
        if world is not None or cm.get("build") is not None:
            table = world if world is not None else cm["build"]
            table.setdefault("scene", {}).setdefault("config", scene_rel)
        if meta.is_v03:
            source = dict(cm.get("source") or {})
            cm["source"] = {
                "benchmark": source.get("benchmark") or GENERATED_BENCHMARK,
                "upstream_ref": f"{base_name}@{meta.engine_lock or 'unlocked'}",
                "task": variant_id,
                "converter": CONVERTER,
            }
        if world is not None:
            if effective.max_steps is not None:
                world["max_steps"] = effective.max_steps
            if effective.world_seeds is not None:
                world["seeds"] = {
                    "allowed": list(effective.world_seeds),
                    "default": effective.world_seeds[0],
                }
        if effective.record_steps is not None:
            cm.setdefault("capture", {})["record_steps"] = effective.record_steps
        cm.pop("engine_lock", None)
        (dest / "task.toml").write_text(tomli_w.dumps(data))

        provenance = {
            "generator": CONVERTER,
            "base_task_name": base_name,
            "base_task_dir": base.name,
            "base_engine_lock": meta.engine_lock,
            "mutation_spec_sha256": spec_sha,
            "mutation_spec": effective.model_dump(mode="json"),
            "variant_id": variant_id,
            "variant_index": index,
            "seed": effective.seed,
            "rng_seed": rng_seed,
            "applied_overrides": overrides,
            "fault_injection": effective.fault_injection,
            "task_overrides": {
                "max_steps": effective.max_steps,
                "world_seeds": effective.world_seeds,
                "record_steps": effective.record_steps,
            },
            "tags": list(effective.tags),
        }
        (dest / "world" / PERTURBATION_NAME).write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n"
        )
        status = build_and_lint(dest, build=build, lint=lint)
        variants.append(
            VariantResult(
                index=index,
                variant_id=variant_id,
                task_name=task_name,
                path=str(dest),
                rng_seed=rng_seed,
                applied_overrides=overrides,
                **status,
            )
        )

    manifest_path = out / MANIFEST_NAME
    result = MutationBatchResult(
        base_task=str(base),
        base_task_name=base_name,
        base_engine_lock=meta.engine_lock,
        out_dir=str(out),
        mutation_spec_sha256=spec_sha,
        seed=effective.seed,
        count=effective.count,
        manifest_path=str(manifest_path),
        variants=variants,
    )
    manifest = {"format": "chamber.mutation_manifest/0.1", "tags": list(effective.tags)}
    manifest |= result.model_dump(mode="json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    bad = [v for v in variants if v.lint_ok is False]
    if bad:
        lines = [
            f"{v.variant_id}: {f['rule']} {f['message']}" for v in bad for f in v.lint_findings
        ]
        raise GenerateError("generated variant(s) do not lint clean:\n  " + "\n  ".join(lines))
    return result


__all__ = [
    "CONVERTER",
    "MANIFEST_NAME",
    "MUTATION_FORMAT",
    "PERTURBATION_NAME",
    "ChoiceDist",
    "GenerateError",
    "MutationBatchResult",
    "MutationSpec",
    "NormalDist",
    "OffsetDist",
    "ParamDistribution",
    "RandIntDist",
    "ScaleDist",
    "SetDist",
    "UniformDist",
    "VariantResult",
    "build_and_lint",
    "get_path",
    "load_document",
    "load_mutation_spec",
    "mutate_task",
    "sample",
    "sample_overrides",
    "set_path",
    "variant_rng_seed",
]
