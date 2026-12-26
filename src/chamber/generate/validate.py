"""`chamber validate-scene`: an automatic physical / visual sanity gate for a Chamber task.

Generated tasks (`chamber generate mutate`, `chamber generate from-assets`) can be broken in
ways `chamber lint` cannot see: objects that start inside each other, physics that blows up
or turns NaN, cameras that render a black frame, a verifier that crashes or hands out reward
for nothing. `validate_scene` runs these checks and returns a `SceneValidationReport`:

1. `format_and_lint`: `task.toml` parses (`chamber.format.schema`) and `chamber lint` (Harbor's
   default rules + Chamber's + `chamber/build-fresh`) has no finding.
2. `verify_module`: `verify.entry` parses; a Python verifier defines a callable `grade` (or
   `evaluate`). It is imported and called on an empty artifacts dir in a separate Python
   process: it must not raise, and must not award any reward without an episode record.
3. `scene_geometry_sanity`: every number in `world.scene.config` is finite; `objects` with a
   `pose` and `bounds_xyz` (full box extents, m) have positive masses, non-negative
   frictions, and no initial AABB interpenetration deeper than `penetration_tol`.
4. `world_physics_probe` (`kind = "world"`): the world entry is instantiated locally
   (`chamber.spec.entry.load_entry_class` + `from_config`), reset, stepped `steps` times
   with a neutral action (zero `step` vector, else `hold`), finished and closed. Proprio,
   state, rewards and metrics must stay finite and bounded (`max_state_delta`), and the task
   must not be solved (or done) at reset. Engines / packs that are not installed locally make
   this a `warn` ("engine/pack unavailable locally"), never a crash.
5. `camera_render_sanity`: every declared camera renders a non-empty `H x W x C` PNG of the
   declared size that is not a single constant colour (black screen, broken frustum, lens
   occlusion), at reset and after the last probe step.

`passed` is true when no check failed (`warn` passes).
"""

import ast
import base64
import json
import math
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

CheckStatus = Literal["pass", "warn", "fail"]
CHECK_NAMES = (
    "format_and_lint",
    "verify_module",
    "scene_geometry_sanity",
    "world_physics_probe",
    "camera_render_sanity",
)
UNAVAILABLE = "engine/pack unavailable locally"
VERIFY_FUNCTIONS = ("grade", "evaluate")
VERIFY_TIMEOUT_S = 60.0


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CheckResult(_Strict):
    name: str
    status: CheckStatus
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class SceneValidationReport(_Strict):
    task_dir: str
    task_name: str | None
    passed: bool
    summary: dict[str, int]
    checks: list[CheckResult]

    def check(self, name: str) -> CheckResult:
        return next(c for c in self.checks if c.name == name)


class WorldUnavailableError(RuntimeError):
    """The task's world needs an engine, pack or dependency that is not installed here."""


# --------------------------------------------------------------------------- lint / build


@dataclass(frozen=True)
class LintOutcome:
    findings: list[dict[str, Any]]
    compose_checked: bool

    @property
    def ok(self) -> bool:
        return not self.findings


def lint_task(task_dir: Path) -> LintOutcome:
    """`chamber lint` on one task (Harbor defaults + Chamber rules + `chamber/build-fresh`).

    Harbor lints `docker-compose.yaml` through the Docker CLI. Without it the Compose-backed
    Harbor rules are skipped (`compose_checked = False`) instead of aborting the lint.
    """
    from harbor.lint.compose import ComposeLoadError
    from harbor.lint.models import COMPOSE_RULES

    from chamber.format.build import BUILD_RULES
    from chamber.format.lint import DEFAULT_RULES, lint_chamber_task

    def run(selected: set[str] | None) -> list[dict[str, Any]]:
        found = lint_chamber_task(Path(task_dir), selected_rules=selected, extra_rules=BUILD_RULES)
        return [
            {"rule": str(f.rule), "path": f.path, "line": f.line, "message": f.message}
            for f in found
        ]

    try:
        return LintOutcome(run(None), compose_checked=True)
    except ComposeLoadError:
        compose = {str(r) for r in COMPOSE_RULES}
        selected = (set(DEFAULT_RULES) | {r.name for r in BUILD_RULES}) - compose
        return LintOutcome(run(selected), compose_checked=False)


# --------------------------------------------------------------------------- numbers


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def iter_numbers(value: Any, path: str = "") -> Iterator[tuple[str, float]]:
    """Every number in a nested mapping / list, with its dotted path."""
    if _is_number(value):
        yield path, float(value)
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from iter_numbers(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list | tuple):
        for i, item in enumerate(value):
            yield from iter_numbers(item, f"{path}[{i}]")


def _non_finite(value: Any, path: str = "") -> list[str]:
    return [p or "<value>" for p, v in iter_numbers(value, path) if not math.isfinite(v)]


# --------------------------------------------------------------------------- local world


def _scene_file(task_dir: Path, meta: Any) -> Path | None:
    scene = meta.scene
    if scene is None or scene.config is None or scene.config.startswith("/"):
        return None
    path = task_dir / scene.config
    return path if path.is_file() else None


def load_scene_config(task_dir: Path, meta: Any) -> dict[str, Any] | None:
    """The parsed `scene.config` (YAML / JSON) of a task, or None when it has none."""
    path = _scene_file(task_dir, meta)
    if path is None:
        return None
    from chamber.sdk.config import load_scene_file

    return load_scene_file(path)


def world_config(task_dir: Path, meta: Any) -> Any:
    """The `WorldConfig` the world process would see, with paths mapped to `task_dir`.

    A chamber/0.4 task gets what staging adds: its engine's `default_adapter` when it names
    no `entry`, plus its task name and instruction."""
    from chamber.format.runtime_spec import TASK_WORLD_DIR, load_task, task_settings, task_world_env
    from chamber.sdk.config import WorldConfig
    from chamber.spec.engines import resolve_engine_profile

    task_dir = Path(task_dir).resolve()
    engine = settings = None
    if meta.is_v04:
        engine = resolve_engine_profile(meta.engine)
        settings = task_settings(load_task(task_dir)[0], meta)
    data = json.loads(task_world_env(meta, engine, settings)["CHAMBER_WORLD_CONFIG"])
    for key in ("scene_entry", "scene_config"):
        if data.get(key):
            data[key] = data[key].replace(TASK_WORLD_DIR, str(task_dir / "world"), 1)
    data["assets"] = {name: path for name, (path, _) in local_assets(task_dir, meta).items()}
    return WorldConfig.from_mapping(data)


def local_assets(task_dir: Path, meta: Any) -> dict[str, tuple[str, bool]]:
    """Each scene asset's local path and whether it exists on this machine.

    Task assets live in the task dir; store assets resolve like every host backend does
    (`chamber.assets.store_path`: `$CHAMBER_ASSET_<NAME>`, else the asset store incl. the
    `chamber assets pull` cache), falling back to their in-sandbox mount path.
    """
    from chamber.assets import local_path
    from chamber.format.runtime_spec import asset_mount_path

    out: dict[str, tuple[str, bool]] = {}
    scene = meta.scene
    for asset in scene.assets if scene is not None else []:
        if asset.path is not None and not asset.path.startswith("/"):
            path = str(Path(task_dir) / asset.path)
        else:
            host = local_path(asset.name, asset.version)
            path = str(host) if host is not None else asset_mount_path(asset.name, asset.version)
        out[asset.name] = (path, Path(path).exists())
    return out


def load_task_world(
    task_dir: Path,
    *,
    seed: int | None = None,
    artifacts_dir: Path | None = None,
    max_steps: int | None = None,
) -> tuple[Any, Any]:
    """Instantiate a world task's adapter in this process: `(adapter, ChamberMeta)`.

    Raises `WorldUnavailableError` when the engine kit, pack or a third-party module the world
    imports is not installed locally; any other error is the task's own fault.
    """
    from chamber.format.runtime_spec import load_task
    from chamber.spec.entry import EntryError, load_entry_class, parse_entry
    from chamber.spec.packs import PackError

    task_dir = Path(task_dir).resolve()
    _, meta, _ = load_task(task_dir)
    if meta.world is None:
        raise ValueError(f"{task_dir} is not a kind = 'world' task")
    raw = meta.world.entry or meta.world.adapter
    if not raw and meta.is_v04:  # A native chamber/0.4 world: the engine's default adapter.
        from chamber.spec.engines import resolve_engine_profile

        raw = resolve_engine_profile(meta.engine).default_adapter
    if not raw:
        raise ValueError("the task names no world.entry / world.adapter")
    entry = parse_entry(raw)
    dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # Never write __pycache__ into the task's world/ dir.
    try:
        cls = load_entry_class(raw, world_dir=str(task_dir / "world"), engine_id=meta.engine)
    except ModuleNotFoundError as exc:
        raise WorldUnavailableError(f"{UNAVAILABLE}: {exc}") from exc
    except (EntryError, PackError) as exc:
        if entry.kind in ("pack", "kit", "module"):
            raise WorldUnavailableError(f"{UNAVAILABLE}: {exc}") from exc
        raise
    finally:
        sys.dont_write_bytecode = dont_write
    if not hasattr(cls, "from_config"):
        raise TypeError(f"{raw}: {cls.__name__} has no `from_config` classmethod")
    config = world_config(task_dir, meta)
    artifacts = artifacts_dir or Path(tempfile.mkdtemp(prefix="chamber-world-"))
    try:
        adapter = cls.from_config(
            config,
            seed=meta.world.seeds.default if seed is None else seed,
            max_steps=max_steps or meta.world.max_steps,
            blind=meta.world.blind,
            artifacts_dir=str(artifacts),
        )
    except ModuleNotFoundError as exc:
        raise WorldUnavailableError(f"{UNAVAILABLE}: {exc}") from exc
    except OSError as exc:
        missing = sorted(n for n, (_, ok) in local_assets(task_dir, meta).items() if not ok)
        if missing:
            raise WorldUnavailableError(
                f"{UNAVAILABLE}: store asset(s) {missing} not on this host ({exc})"
            ) from exc
        raise
    return adapter, meta


# --------------------------------------------------------------------------- check 1


def _check_format_and_lint(task_dir: Path) -> tuple[CheckResult, Any]:
    from chamber.format.runtime_spec import load_task

    name = "format_and_lint"
    if not (task_dir / "task.toml").is_file():
        return CheckResult(name=name, status="fail", message="no task.toml"), None
    try:
        config, meta, _ = load_task(task_dir)
    except Exception as exc:  # noqa: BLE001 - any parse / validation error fails the check
        msg = f"task.toml is invalid: {type(exc).__name__}: {exc}"
        return CheckResult(name=name, status="fail", message=msg), None
    task_name = config.task.name if config.task else None
    try:
        outcome = lint_task(task_dir)
    except Exception as exc:  # noqa: BLE001
        msg = f"lint crashed: {type(exc).__name__}: {exc}"
        return CheckResult(name=name, status="fail", message=msg), (meta, task_name)
    details: dict[str, Any] = {
        "findings": outcome.findings,
        "compose_checked": outcome.compose_checked,
        "format": meta.format,
        "kind": meta.kind,
        "engine": meta.engine,
    }
    if outcome.findings:
        rules = sorted({f["rule"] for f in outcome.findings})
        message = f"{len(outcome.findings)} lint finding(s): {', '.join(rules)}"
        return CheckResult(name=name, status="fail", message=message, details=details), (
            meta,
            task_name,
        )
    message = f"{meta.format} {meta.kind} task, lint clean"
    if not outcome.compose_checked:
        message += " (Compose rules skipped: no Docker CLI)"
    return CheckResult(name=name, status="pass", message=message, details=details), (
        meta,
        task_name,
    )


# --------------------------------------------------------------------------- check 2

_VERIFY_PROBE = """
import importlib.util, inspect, json, sys
from pathlib import Path
path, artifacts, names = sys.argv[1], Path(sys.argv[2]), sys.argv[3].split(",")
spec = importlib.util.spec_from_file_location("chamber_verify_probe", path)
module = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(module)
except ModuleNotFoundError as exc:
    print(json.dumps({"ok": True, "missing": str(exc)}))
    raise SystemExit(0)
fn = next((getattr(module, n) for n in names if callable(getattr(module, n, None))), None)
if fn is None:
    print(json.dumps({"ok": False, "error": "no callable " + " / ".join(names)}))
    raise SystemExit(0)
params = [
    p for p in inspect.signature(fn).parameters.values()
    if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty
]
if len(params) != 1:
    print(json.dumps({"ok": True, "function": fn.__name__, "called": False}))
    raise SystemExit(0)
result = fn(artifacts)
value = result[0] if isinstance(result, tuple) and result else result
nums = []
if isinstance(value, dict):
    nums = [v for v in value.values() if isinstance(v, (int, float)) and not isinstance(v, bool)]
elif isinstance(value, (int, float)) and not isinstance(value, bool):
    nums = [value]
print(json.dumps({"ok": True, "function": fn.__name__, "called": True,
                  "rewards": [float(v) for v in nums], "repr": repr(result)[:300]}))
"""


def _check_verify_module(task_dir: Path, meta: Any) -> CheckResult:
    name = "verify_module"
    from chamber.spec.schema import V04_VERIFY_ENTRY

    entry = meta.verify.entry
    path = task_dir / entry
    if meta.is_v04 and entry == V04_VERIFY_ENTRY and not path.exists():
        return CheckResult(
            name=name,
            status="pass",
            message="no verify/checks.py: graded declaratively by chamber.runtime.verify_runner",
        )
    if entry.startswith("/") or not path.resolve().is_relative_to(task_dir.resolve()):
        return CheckResult(name=name, status="fail", message=f"verify.entry {entry!r} escapes")
    if not path.is_file():
        return CheckResult(name=name, status="fail", message=f"{entry} does not exist")
    if path.suffix != ".py":
        if not path.read_text(errors="replace").strip():
            return CheckResult(name=name, status="fail", message=f"{entry} is empty")
        return CheckResult(name=name, status="pass", message=f"{entry} (non-Python verifier)")
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (SyntaxError, UnicodeDecodeError) as exc:
        return CheckResult(name=name, status="fail", message=f"{entry} does not parse: {exc}")
    defined = [
        n.name
        for n in tree.body
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and n.name in VERIFY_FUNCTIONS
    ]
    if not defined:
        return CheckResult(
            name=name,
            status="fail",
            message=f"{entry} defines no top-level {' / '.join(VERIFY_FUNCTIONS)} function",
        )
    with tempfile.TemporaryDirectory(prefix="chamber-verify-") as tmp:
        artifacts = Path(tmp) / "artifacts"
        artifacts.mkdir()
        env = {
            **os.environ,
            "CHAMBER_ARTIFACTS_DIR": str(artifacts),
            "CHAMBER_REWARD_PATH": str(Path(tmp) / "reward.json"),
            "CHAMBER_REWARD_KEYS": ",".join(meta.verify.reward_keys),
            "PYTHONSAFEPATH": "1",
            "PYTHONDONTWRITEBYTECODE": "1",  # Never write __pycache__ into the task dir.
        }
        env.pop("CHAMBER_RECORD_SECRET", None)
        cmd = [sys.executable, "-c", _VERIFY_PROBE, str(path), str(artifacts)]
        cmd.append(",".join(VERIFY_FUNCTIONS))
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, env=env, cwd=tmp, timeout=VERIFY_TIMEOUT_S
            )
        except subprocess.TimeoutExpired:
            return CheckResult(
                name=name, status="fail", message=f"{entry} timed out on an empty artifacts dir"
            )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    if proc.returncode != 0 or not lines:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        return CheckResult(
            name=name,
            status="fail",
            message=f"{entry} raised on import or on an empty artifacts dir",
            details={"stderr": tail, "returncode": proc.returncode},
        )
    result = json.loads(lines[-1])
    if not result.get("ok"):
        return CheckResult(name=name, status="fail", message=f"{entry}: {result.get('error')}")
    if "missing" in result:
        return CheckResult(
            name=name,
            status="warn",
            message=f"{entry} defines {defined[0]!r}; not imported: {UNAVAILABLE} "
            f"({result['missing']})",
        )
    if not result.get("called"):
        return CheckResult(
            name=name,
            status="pass",
            message=f"{entry}: `{result['function']}` imports (engine verifier signature, "
            "not called on an empty episode)",
            details={"function": result["function"]},
        )
    details = {"function": result["function"], "empty_artifacts_result": result["repr"]}
    if any(not math.isfinite(v) or v > 0 for v in result["rewards"]):
        return CheckResult(
            name=name,
            status="fail",
            message=f"{entry} awards reward {result['rewards']} without any episode record",
            details=details,
        )
    return CheckResult(
        name=name,
        status="pass",
        message=f"{entry}: `{result['function']}` imports and grades an empty episode as 0",
        details=details,
    )


# --------------------------------------------------------------------------- check 3


def _quat_rotate(q: list[float], v: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    vx, vy, vz = v
    # v' = v + 2w (q x v) + 2 q x (q x v)
    cx, cy, cz = y * vz - z * vy, z * vx - x * vz, x * vy - y * vx
    ccx, ccy, ccz = y * cz - z * cy, z * cx - x * cz, x * cy - y * cx
    return (vx + 2 * (w * cx + ccx), vy + 2 * (w * cy + ccy), vz + 2 * (w * cz + ccz))


def _yawed(pose: list[float], yaw_deg: float) -> list[float]:
    """A 7-number pose rotated by `yaw_deg` about world z (q_yaw * q)."""
    x, y, z, w = pose[3:7] if len(pose) == 7 else (0.0, 0.0, 0.0, 1.0)
    h = math.radians(yaw_deg) / 2
    c, s_ = math.cos(h), math.sin(h)
    return list(pose[:3]) + [c * x - s_ * y, c * y + s_ * x, c * z + s_ * w, c * w - s_ * z]


def object_aabb(
    pose: list[float], bounds_xyz: list[float], yaw_deg: float = 0.0
) -> tuple[list[float], list[float]]:
    """World AABB `(lo, hi)` of a box with full extents `bounds_xyz` at `pose` (3 or 7),
    rotated by `yaw_deg` about world z (real 3D scenes)."""
    if yaw_deg:
        pose = _yawed(list(pose), yaw_deg)
    center = pose[:3]
    half = [b / 2 for b in bounds_xyz]
    if len(pose) == 7:
        corners = [
            _quat_rotate(list(pose[3:7]), (sx * half[0], sy * half[1], sz * half[2]))
            for sx in (-1, 1)
            for sy in (-1, 1)
            for sz in (-1, 1)
        ]
        extent = [max(abs(c[i]) for c in corners) for i in range(3)]
    else:
        extent = half
    return [center[i] - extent[i] for i in range(3)], [center[i] + extent[i] for i in range(3)]


def aabb_penetration(a: tuple[list[float], list[float]], b: tuple[list[float], list[float]]):
    """Penetration depth (m) of two AABBs: the smallest per-axis overlap, 0 when apart."""
    overlaps = [min(a[1][i], b[1][i]) - max(a[0][i], b[0][i]) for i in range(3)]
    return max(0.0, min(overlaps))


def _check_scene_geometry(task_dir: Path, meta: Any, penetration_tol: float) -> CheckResult:
    name = "scene_geometry_sanity"
    try:
        scene = load_scene_config(task_dir, meta)
    except Exception as exc:  # noqa: BLE001
        return CheckResult(name=name, status="fail", message=f"scene config unreadable: {exc}")
    if scene is None:
        return CheckResult(name=name, status="pass", message="no scene config to check")
    problems: list[str] = []
    bad = _non_finite(scene)
    if bad:
        problems.append(f"non-finite numbers at {bad}")
    physics = scene.get("physics")
    if isinstance(physics, Mapping):
        for key in ("friction", "mass", "mass_kg"):
            value = physics.get(key)
            if _is_number(value) and value < 0:
                problems.append(f"physics.{key} = {value} is negative")
    objects = scene.get("objects")
    boxes: list[tuple[str, bool, tuple[list[float], list[float]]]] = []
    if isinstance(objects, list):
        for i, obj in enumerate(objects):
            if not isinstance(obj, Mapping):
                continue
            label = str(obj.get("name", f"objects[{i}]"))
            pose, bounds = obj.get("pose"), obj.get("bounds_xyz")
            mass, friction = obj.get("mass_kg", obj.get("mass")), obj.get("friction")
            if _is_number(mass) and not mass > 0:
                problems.append(f"{label}: mass {mass} must be > 0")
            if _is_number(friction) and friction < 0:
                problems.append(f"{label}: friction {friction} must be >= 0")
            if pose is None:
                continue
            if not isinstance(pose, list) or len(pose) not in (3, 7):
                problems.append(f"{label}: pose must be [x,y,z] or [x,y,z,qx,qy,qz,qw]")
                continue
            if not all(_is_number(v) and math.isfinite(v) for v in pose):
                problems.append(f"{label}: pose {pose} is not finite")
                continue
            if len(pose) == 7 and abs(math.sqrt(sum(v * v for v in pose[3:])) - 1.0) > 1e-3:
                problems.append(f"{label}: quaternion {pose[3:]} is not unit length")
            if bounds is None:
                continue
            ok_bounds = isinstance(bounds, list) and len(bounds) == 3
            if not ok_bounds or not all(_is_number(v) and math.isfinite(v) for v in bounds):
                problems.append(f"{label}: bounds_xyz must be 3 finite numbers")
                continue
            if any(v <= 0 for v in bounds):
                problems.append(f"{label}: bounds_xyz {bounds} must be positive")
                continue
            yaw = obj.get("yaw_deg", 0.0)
            yaw = float(yaw) if _is_number(yaw) and math.isfinite(yaw) else 0.0
            boxes.append((label, bool(obj.get("static", False)), object_aabb(pose, bounds, yaw)))
    overlaps = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (na, sa, ba), (nb, sb, bb) = boxes[i], boxes[j]
            if sa and sb:
                continue  # Static scenery may intersect (walls, table legs, ...).
            depth = aabb_penetration(ba, bb)
            if depth > penetration_tol:
                overlaps.append({"a": na, "b": nb, "depth_m": round(depth, 6)})
    if overlaps:
        pairs = ", ".join(f"{o['a']}<->{o['b']} ({o['depth_m']} m)" for o in overlaps)
        problems.append(f"initial interpenetration > {penetration_tol} m: {pairs}")
    details = {"objects_checked": len(boxes), "interpenetrations": overlaps}
    if problems:
        return CheckResult(name=name, status="fail", message="; ".join(problems), details=details)
    return CheckResult(
        name=name,
        status="pass",
        message=f"scene numbers finite; {len(boxes)} object box(es), no interpenetration",
        details=details,
    )


# --------------------------------------------------------------------------- checks 4 + 5


def _state_vector(adapter: Any, obs: Any) -> tuple[list[float], list[str]]:
    """Proprio + the adapter's `state()` (or its numeric public attributes) as one vector."""
    from chamber.runtime.recording import flatten_proprio

    values, names = flatten_proprio(obs.proprio or {})
    names = [f"proprio.{n}" for n in names]
    state_fn = getattr(adapter, "state", None)
    source: Any
    if callable(state_fn):
        try:
            source = state_fn()
        except TypeError:
            source = None
    else:
        source = None
    if source is None:
        source = {
            k: v
            for k, v in vars(adapter).items()
            if not k.startswith("_")
            and (
                (_is_number(v) and k not in ("step", "seed", "max_steps", "keyframes"))
                or (isinstance(v, tuple | list) and 0 < len(v) <= 16 and all(map(_is_number, v)))
            )
        }
    for path, value in iter_numbers(source, "state"):
        values.append(value)
        names.append(path)
    reward = (obs.info or {}).get("reward")
    if _is_number(reward):
        values.append(float(reward))
        names.append("info.reward")
    return values, names


def _neutral_action(spec: Any) -> Any:
    from chamber.sdk.world import HOLD_TOOL, Action

    tools = {t.name for t in spec.tools}
    dim = spec.action_schema.get("dim") if isinstance(spec.action_schema, dict) else None
    if "step" in tools and isinstance(dim, int) and dim > 0:
        return Action(tool="step", args={"action": [0.0] * dim})
    dt = spec.action_schema.get("control_dt_s") if isinstance(spec.action_schema, dict) else None
    return Action(tool=HOLD_TOOL, hold_seconds=float(dt) if _is_number(dt) else 0.0)


def image_stats(png_b64: str) -> dict[str, Any]:
    """Width, height, channels, distinct-colour count and pixel std of a base64 PNG."""
    from chamber.sdk.png import decode_png

    width, height, channels, pixels = decode_png(base64.b64decode(png_b64))
    n = len(pixels)
    mean = sum(pixels) / n if n else 0.0
    std = math.sqrt(sum((p - mean) ** 2 for p in pixels) / n) if n else 0.0
    colors = {pixels[i : i + channels] for i in range(0, n, channels)} if n else set()
    return {
        "width": width,
        "height": height,
        "channels": channels,
        "unique_colors": len(colors),
        "std": round(std, 4),
        "mean": round(mean, 4),
    }


def _camera_problems(obs: Any, cameras: list[Any], when: str) -> tuple[list[str], dict]:
    problems: list[str] = []
    stats: dict[str, Any] = {}
    for cam in cameras:
        b64 = obs.images_png_b64.get(cam.name)
        if not b64:
            problems.append(f"{when}: camera {cam.name!r} returned no image")
            continue
        try:
            s = image_stats(b64)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{when}: camera {cam.name!r} image does not decode ({exc})")
            continue
        stats[cam.name] = s
        if s["width"] * s["height"] == 0:
            problems.append(f"{when}: camera {cam.name!r} image is empty")
        elif (s["width"], s["height"]) != (cam.width, cam.height):
            problems.append(
                f"{when}: camera {cam.name!r} is {s['width']}x{s['height']}, "
                f"declared {cam.width}x{cam.height}"
            )
        if s["unique_colors"] <= 1 or s["std"] == 0:
            problems.append(
                f"{when}: camera {cam.name!r} renders a constant image (blank / black screen, "
                "broken frustum or occluded lens)"
            )
    return problems, stats


def _trivially_solved(adapter: Any, obs: Any) -> str | None:
    info = obs.info or {}
    if info.get("success") in (True, 1, 1.0):
        return "observation info reports success at reset"
    for attr in ("is_success", "success_now"):
        fn = getattr(adapter, attr, None)
        if callable(fn):
            try:
                if fn():
                    return f"{attr}() is true at reset"
            except Exception:  # noqa: BLE001, S110 - optional probe
                pass
    distance, tol = getattr(adapter, "distance", None), getattr(adapter, "goal_tol", None)
    if _is_number(distance) and _is_number(tol) and distance <= tol:
        return f"distance {distance:.4f} <= goal_tol {tol} at reset"
    return None


def _probe_world(
    task_dir: Path,
    meta: Any,
    *,
    steps: int,
    seed: int | None,
    max_state_delta: float,
) -> tuple[CheckResult, CheckResult]:
    probe, cams = "world_physics_probe", "camera_render_sanity"

    def both(status: CheckStatus, message: str) -> tuple[CheckResult, CheckResult]:
        return (
            CheckResult(name=probe, status=status, message=message),
            CheckResult(name=cams, status=status, message=f"not rendered: {message}"),
        )

    from chamber.sdk.record import reset_process_secret
    from chamber.sdk.track import reset_session
    from chamber.sdk.world import WorldError

    reset_session()
    reset_process_secret()
    problems: list[str] = []
    warnings: list[str] = []
    cam_problems: list[str] = []
    cam_stats: dict[str, Any] = {}
    details: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="chamber-probe-") as tmp:
        try:
            adapter, _ = load_task_world(task_dir, seed=seed, artifacts_dir=Path(tmp))
        except WorldUnavailableError as exc:
            return both("warn", str(exc))
        except Exception as exc:  # noqa: BLE001
            return both("fail", f"world failed to load: {type(exc).__name__}: {exc}")
        try:
            spec = adapter.spec()
            cameras = list(spec.cameras)
            use_seed = meta.world.seeds.default if seed is None else seed
            obs = adapter.reset(use_seed)
            details |= {"world_id": spec.world_id, "seed": use_seed, "cameras": len(cameras)}
            if obs.done:
                problems.append("the episode is already done at reset")
            solved = _trivially_solved(adapter, obs)
            if solved:
                warnings.append(f"task looks solved at reset ({solved})")
            report_fn = getattr(adapter, "physics_report", None)
            if callable(report_fn):
                # Real 3D worlds: contact penetration at spawn + settle drift at rest.
                report = report_fn()
                details["physics_report"] = report
                problems += [f"physics: {p}" for p in report.get("problems", [])]
                obs = adapter.observe(None)
            prev, names = _state_vector(adapter, obs)
            details["state_dim"] = len(prev)
            if not math.isfinite(sum(prev)):
                bad = [n for n, v in zip(names, prev, strict=True) if not math.isfinite(v)]
                problems.append(f"non-finite state at reset: {bad}")
            full = adapter.observe(None)
            p, s = _camera_problems(full, cameras, "reset")
            cam_problems += p
            cam_stats["reset"] = s
            action = _neutral_action(spec)
            details["neutral_action"] = action.model_dump(mode="json", exclude_none=True)
            max_delta, max_abs, taken = 0.0, max((abs(v) for v in prev), default=0.0), 0
            for i in range(steps):
                if obs.done:
                    break
                try:
                    obs = adapter.act(action)
                except WorldError as exc:
                    problems.append(f"step {i + 1}: neutral action rejected: {exc}")
                    break
                taken += 1
                cur, names = _state_vector(adapter, obs)
                bad = [n for n, v in zip(names, cur, strict=True) if not math.isfinite(v)]
                if bad:
                    problems.append(f"step {taken}: NaN / Inf in {bad[:6]}")
                    break
                if len(cur) == len(prev):
                    delta = max((abs(a - b) for a, b in zip(cur, prev, strict=True)), default=0.0)
                    max_delta = max(max_delta, delta)
                max_abs = max(max_abs, max((abs(v) for v in cur), default=0.0))
                if max_delta > max_state_delta or max_abs > max_state_delta:
                    problems.append(
                        f"step {taken}: physics explosion (max |state| {max_abs:.3g}, max "
                        f"|delta| {max_delta:.3g} > {max_state_delta:g}) under a neutral action"
                    )
                    break
                prev = cur
            details |= {
                "steps_taken": taken,
                "max_abs_state": round(max_abs, 6) if math.isfinite(max_abs) else str(max_abs),
                "max_step_delta": round(max_delta, 6),
            }
            full = adapter.observe(None)
            p, s = _camera_problems(full, cameras, f"step {taken}")
            cam_problems += p
            cam_stats["final"] = s
            record = adapter.finish()
            bad = _non_finite(record.metrics, "metrics")
            if bad:
                problems.append(f"finish() metrics are not finite: {bad}")
            details["metrics_keys"] = sorted(record.metrics)
        except Exception as exc:  # noqa: BLE001 - any unhandled world error fails the probe
            problems.append(f"unhandled {type(exc).__name__}: {exc}")
        finally:
            close = getattr(adapter, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as exc:  # noqa: BLE001
                    problems.append(f"close() raised {type(exc).__name__}: {exc}")
            reset_session()
            reset_process_secret()
    if problems:
        status: CheckStatus = "fail"
        message = "; ".join(problems + warnings)
    elif warnings:
        status, message = "warn", "; ".join(warnings)
    else:
        status = "pass"
        message = (
            f"reset + {details.get('steps_taken', 0)} neutral step(s) + finish: finite, "
            f"bounded (max |delta| {details.get('max_step_delta', 0)})"
        )
    probe_result = CheckResult(name=probe, status=status, message=message, details=details)
    if not cam_stats and not cam_problems:
        cam_result = CheckResult(name=cams, status="fail", message="world never rendered")
    elif not any(cam_stats.values()) and not cam_problems:
        cam_result = CheckResult(name=cams, status="pass", message="the world declares no camera")
    elif cam_problems:
        cam_result = CheckResult(
            name=cams, status="fail", message="; ".join(cam_problems), details=cam_stats
        )
    else:
        names = sorted(cam_stats.get("reset", {}))
        cam_result = CheckResult(
            name=cams,
            status="pass",
            message=f"camera(s) {names} render non-constant images of the declared size",
            details=cam_stats,
        )
    return probe_result, cam_result


# --------------------------------------------------------------------------- repair


class SceneRepair(_Strict):
    task_dir: str
    changed: bool
    fixes: list[dict[str, Any]]
    built: bool = False
    lint_ok: bool | None = None


def repair_scene(
    task_dir: Path,
    *,
    clearance_m: float = 0.0005,
    build: bool = True,
    lint: bool = True,
) -> SceneRepair:
    """Auto-fix spawn poses in `world/scene.yaml`: re-ground sunk / floating objects.

    Every non-static object with `pose` + `bounds_xyz` is put back on the highest static
    object below it (its `rest_on`, else the static box whose xy footprint contains it):
    its box bottom is set `clearance_m` above that support's top face. Objects still
    overlapping a dynamic neighbour afterwards are lifted onto it. The fixes are written to
    the scene, recorded in `world/repair.json`, and the task is rebuilt and linted.
    """
    from chamber.format.runtime_spec import load_task
    from chamber.generate.mutate import _dump_scene, build_and_lint

    task_dir = Path(task_dir).resolve()
    _, meta, _ = load_task(task_dir)
    path = _scene_file(task_dir, meta)
    if path is None:
        return SceneRepair(task_dir=str(task_dir), changed=False, fixes=[])
    scene = load_scene_config(task_dir, meta) or {}
    objects = [o for o in scene.get("objects") or [] if isinstance(o, dict)]

    def box(o: dict[str, Any]) -> tuple[list[float], list[float]] | None:
        pose, bounds = o.get("pose"), o.get("bounds_xyz")
        if not (isinstance(pose, list) and len(pose) in (3, 7) and isinstance(bounds, list)):
            return None
        return object_aabb(pose, bounds, float(o.get("yaw_deg", 0.0) or 0.0))

    by_name = {str(o.get("name")): o for o in objects}
    fixes: list[dict[str, Any]] = []
    for obj in objects:
        if obj.get("static") or box(obj) is None:
            continue
        lo, hi = box(obj)
        cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
        support = by_name.get(str(obj.get("rest_on")))
        if support is None or box(support) is None:
            tops = []
            for other in objects:
                ob = box(other)
                if other is obj or not other.get("static") or ob is None:
                    continue
                inside = ob[0][0] <= cx <= ob[1][0] and ob[0][1] <= cy <= ob[1][1]
                if inside and ob[1][2] <= hi[2]:
                    tops.append((ob[1][2], other))
            support = max(tops, key=lambda t: t[0])[1] if tops else None
        if support is None:
            continue
        top = box(support)[1][2]
        dz = top + clearance_m - lo[2]
        if abs(dz) <= 1e-3:
            continue
        old = float(obj["pose"][2])
        obj["pose"][2] = round(old + dz, 6)
        fixes.append(
            {
                "object": obj.get("name"),
                "support": support.get("name"),
                "issue": "sunk into support" if dz > 0 else "floating above support",
                "old_z": old,
                "new_z": obj["pose"][2],
                "delta_m": round(dz, 6),
            }
        )
    if not fixes:
        return SceneRepair(task_dir=str(task_dir), changed=False, fixes=[])
    header = "# Repaired by `chamber validate-scene --repair` (see world/repair.json).\n"
    _dump_scene(path, scene, header)
    (task_dir / "world" / "repair.json").write_text(json.dumps({"fixes": fixes}, indent=2) + "\n")
    status = build_and_lint(task_dir, build=build, lint=lint)
    return SceneRepair(
        task_dir=str(task_dir),
        changed=True,
        fixes=fixes,
        built=bool(status.get("built")),
        lint_ok=status.get("lint_ok"),
    )


# --------------------------------------------------------------------------- entry point


def validate_scene(
    task_dir: Path,
    *,
    steps: int = 10,
    seed: int | None = None,
    run_world_probe: bool = True,
    max_state_delta: float = 1e4,
    penetration_tol: float = 1e-3,
) -> SceneValidationReport:
    """Run the sanity checks on `task_dir` (see the module docstring)."""
    task_dir = Path(task_dir).resolve()
    checks: list[CheckResult] = []
    first, loaded = _check_format_and_lint(task_dir)
    checks.append(first)
    task_name = loaded[1] if loaded else None
    meta = loaded[0] if loaded else None
    if meta is None:
        for name in CHECK_NAMES[1:]:
            checks.append(CheckResult(name=name, status="fail", message="task.toml is invalid"))
    else:
        checks.append(_check_verify_module(task_dir, meta))
        checks.append(_check_scene_geometry(task_dir, meta, penetration_tol))
        if meta.world is None:
            for name in CHECK_NAMES[3:]:
                checks.append(
                    CheckResult(name=name, status="pass", message="kind = 'build': no world")
                )
        elif not run_world_probe:
            for name in CHECK_NAMES[3:]:
                checks.append(CheckResult(name=name, status="warn", message="probe skipped"))
        else:
            checks.extend(
                _probe_world(
                    task_dir, meta, steps=steps, seed=seed, max_state_delta=max_state_delta
                )
            )
    summary = {s: sum(c.status == s for c in checks) for s in ("pass", "warn", "fail")}
    return SceneValidationReport(
        task_dir=str(task_dir),
        task_name=task_name,
        passed=all(c.status != "fail" for c in checks),
        summary=summary,
        checks=checks,
    )


__all__ = [
    "CHECK_NAMES",
    "UNAVAILABLE",
    "CheckResult",
    "LintOutcome",
    "SceneRepair",
    "SceneValidationReport",
    "WorldUnavailableError",
    "aabb_penetration",
    "image_stats",
    "iter_numbers",
    "lint_task",
    "load_scene_config",
    "load_task_world",
    "local_assets",
    "object_aabb",
    "repair_scene",
    "validate_scene",
    "world_config",
]
