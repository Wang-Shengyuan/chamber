"""The chamber/0.4 verifier runner: every task-independent step of grading, in one place.

A chamber/0.4 task's generated `tests/test.sh` runs `python -m chamber.runtime.verify_runner`
in the separate verifier. The runner:

1. authenticates `episode_record.json` against `episode_record.sig` under
   `$CHAMBER_RECORD_SECRET` and enforces the task's track / tool limits (`$CHAMBER_TRACKS`)
   for `kind = "world"` tasks (`chamber.sdk.record.load_verified_record`); an unsigned,
   tampered, unfinished or off-track record scores 0.0 on every reward key,
2. builds a `VerifyContext` over the verified record, the build deliverables, the read-only
   inputs and the scene file,
3. grades: the task's `verify/checks.py` `verify(ctx) -> dict[str, float]` when it exists,
   else the scene's declarative `success:` / `stages:` (`chamber.spec.scene`), else (world
   tasks) the world's own `metrics["success"]`,
4. validates the result (numbers clamped to [0, 1], unknown keys dropped, missing keys 0.0;
   `success`, when not returned, is 1.0 iff every other reward key is 1.0; a
   declared stage key not returned comes from the record's stage history), and
5. writes `reward.json` (exactly the task's reward keys) and `details.json` (notes).

So a task's `verify/checks.py` holds only its grading logic::

    def verify(ctx):
        mesh = ctx.mesh("gear.stl")
        return {"watertight": float(mesh.watertight)}

Exceptions still score zero for evaluation. `details.json` distinguishes verifier
failures and missing or malformed rewards from valid zero scores for training.

Environment (set by `test.sh`): `CHAMBER_KIND`, `CHAMBER_REWARD_KEYS`, `CHAMBER_REWARD_PATH`,
`CHAMBER_ARTIFACTS_DIR`, `CHAMBER_VERIFY_ENTRY` (the checks file), `CHAMBER_SCENE_CONFIG`
(the scene file), `CHAMBER_VERIFY_STAGES`, and for build tasks `CHAMBER_BUILD_OUTPUT_DIR`,
`CHAMBER_INPUT_DIR`, `CHAMBER_TASK_WORLD_DIR`.
"""

import importlib.util
import json
import math
import os
import sys
import traceback
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from chamber.sdk.record import load_verified_record
from chamber.spec.scene import (
    STAGES_KEY,
    WORLD_STATE_KEY,
    SceneDecl,
    WorldState,
    evaluate,
    parse_scene_decl,
)
from chamber.spec.wire import STAGES_ENV

VERIFY_ENTRY_ENV = "CHAMBER_VERIFY_ENTRY"
SCENE_CONFIG_ENV = "CHAMBER_SCENE_CONFIG"
DEFAULT_REWARD_PATH = "/logs/verifier/reward.json"
DEFAULT_ARTIFACTS_DIR = "/logs/artifacts"
DEFAULT_VERIFY_ENTRY = "/tests/verify/checks.py"
VERIFY_FUNCTION = "verify"
SUCCESS = "success"
FULL = 0.9999  # A sub-score at or above this counts as full credit for `success`.


class DeliverableError(FileNotFoundError):
    """A deliverable or input the grader asked for is missing, empty or outside its dir."""


# --------------------------------------------------------------------------- meshes


@dataclass(frozen=True)
class Mesh:
    """A loaded triangle mesh plus its `chamber.sdk.mesh.MeshReport` (attribute access).

    `mesh.watertight`, `mesh.genus`, `mesh.components`, `mesh.volume`, `mesh.bbox_min`, ...
    read the report; `vertices` / `faces` are the welded geometry.
    """

    vertices: list[tuple[float, float, float]]
    faces: list[tuple[int, int, int]]
    report: Any

    def __getattr__(self, name: str) -> Any:
        if name in {"vertices", "faces", "report"}:
            raise AttributeError(name)
        return getattr(self.report, name)


def _read_obj(text: str) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v" and len(parts) >= 4:
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif parts[0] == "f" and len(parts) >= 4:
            idx = []
            for token in parts[1:]:
                i = int(token.split("/")[0])
                idx.append(i - 1 if i > 0 else len(verts) + i)
            faces += [(idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1)]
    if any(i < 0 or i >= len(verts) for f in faces for i in f):
        raise ValueError("OBJ face index out of range")
    return verts, faces


def load_mesh(path: Path) -> Mesh:
    """Load an `.stl` or `.obj` file and check it with `chamber.sdk.mesh`."""
    from chamber.sdk.mesh import check_mesh, read_stl

    suffix = path.suffix.lower()
    if suffix == ".stl":
        vertices, faces = read_stl(path.read_bytes())
    elif suffix == ".obj":
        vertices, faces = _read_obj(path.read_text(encoding="utf-8", errors="replace"))
    else:
        raise ValueError(f"{path.name}: unsupported mesh format (use .stl or .obj)")
    return Mesh(list(vertices), list(faces), check_mesh(vertices, faces))


# --------------------------------------------------------------------------- context


def _inside(root: Path | None, rel: str, what: str) -> Path:
    if root is None:
        raise DeliverableError(f"this task has no {what} dir")
    parts = PurePosixPath(rel).parts
    if not rel or rel.startswith("/") or ".." in parts:
        raise DeliverableError(f"{rel!r} must be a relative path inside the {what} dir")
    return root.joinpath(*parts)


@dataclass
class VerifyContext:
    """What a task's `verify(ctx)` grades: verified inputs only (never agent claims)."""

    kind: str
    reward_keys: list[str]
    reward_path: Path
    artifacts_dir: Path
    deliverables_dir: Path | None = None
    input_dir: Path | None = None
    world_dir: Path | None = None
    verify_dir: Path | None = None
    verify_assets_dir: Path | None = None
    media: dict[str, Any] = field(default_factory=dict)
    record: dict[str, Any] | None = None
    scene: dict[str, Any] | None = None
    scene_decl: SceneDecl = field(default_factory=SceneDecl)
    stages: list[str] = field(default_factory=list)
    notes: dict[str, Any] = field(default_factory=dict)
    _evidence: list[dict[str, Any]] = field(default_factory=list)
    reward_valid: bool = True

    # ------------------------------------------------------------------ record

    @property
    def metrics(self) -> dict[str, Any]:
        """The verified record's `metrics` (empty for build tasks)."""
        metrics = (self.record or {}).get("metrics")
        return metrics if isinstance(metrics, dict) else {}

    @property
    def world(self) -> WorldState:
        """The recorded final world state with the standard spatial predicates."""
        return WorldState.from_dict(self.metrics.get(WORLD_STATE_KEY))

    @property
    def stage_history(self) -> dict[str, Any]:
        """`{stage: first step reached}` as the world recorded it."""
        history = self.metrics.get(STAGES_KEY)
        return history if isinstance(history, dict) else {}

    def stage_reached(self, name: str) -> bool:
        if name in self.stage_history:
            return True
        stage = next((s for s in self.scene_decl.stages if s.name == name), None)
        return stage is not None and evaluate(stage.when, self.world)

    # ------------------------------------------------------------------ files

    @property
    def verifier_dir(self) -> Path:
        return self.reward_path.parent

    def file(self, rel: str) -> Path:
        """A deliverable (relative to the build output dir); raises `DeliverableError`."""
        path = _inside(self.deliverables_dir, rel, "deliverables")
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise DeliverableError(f"deliverable {rel} is missing or empty")
        return path

    def input(self, rel: str) -> Path:
        """A read-only task input (`/app/input/<rel>`, the verifier's own mount)."""
        path = _inside(self.input_dir, rel, "input")
        if not path.exists():
            raise DeliverableError(f"input {rel} is missing")
        return path

    def task_file(self, rel: str) -> Path:
        """A file next to `verify/checks.py` (e.g. hidden ground truth)."""
        return _inside(self.verify_dir, rel, "verify")

    def verify_asset(self, name: str, version: str) -> Path:
        """An offline verifier asset (`verify.assets`), e.g. frozen metric weights."""
        return _inside(self.verify_assets_dir, f"{name}/{version}", "verify-assets")

    def text(self, rel: str) -> str:
        return self.file(rel).read_text(encoding="utf-8")

    def json(self, rel: str) -> Any:
        return json.loads(self.text(rel))

    def mesh(self, rel: str) -> Mesh:
        """A deliverable mesh (`.stl` / `.obj`), re-checked with `chamber.sdk.mesh`."""
        try:
            return load_mesh(self.file(rel))
        except (ValueError, OSError, UnicodeDecodeError) as exc:
            if isinstance(exc, DeliverableError):
                raise
            raise DeliverableError(f"{rel} is not a readable mesh: {exc}") from None

    def image(self, rel: str) -> tuple[int, int, int, bytes]:
        """A PNG deliverable as `(width, height, channels, pixels)`."""
        from chamber.sdk.png import decode_png

        return decode_png(self.file(rel).read_bytes())

    # ------------------------------------------------------------------ outputs

    def note(self, key: str, value: Any) -> None:
        """Record a detail in `details.json` (never in the reward)."""
        self.notes[key] = value

    def evidence(
        self, item_id: str, name: str, data: bytes, *, kind: str = "image", description: str = ""
    ) -> Path:
        """Write an evidence file for review / the host-side judge and list it in the manifest
        (`$CHAMBER_EVIDENCE_MANIFEST`, default `<verifier dir>/evidence.json`)."""
        rel = PurePosixPath("evidence", name)
        if ".." in rel.parts or len(rel.parts) != 2:
            raise ValueError(f"evidence name {name!r} must be a plain file name")
        path = self.verifier_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        self._evidence.append(
            {"id": item_id, "path": rel.as_posix(), "kind": kind, "description": description}
        )
        manifest = Path(
            os.environ.get("CHAMBER_EVIDENCE_MANIFEST") or self.verifier_dir / "evidence.json"
        )
        manifest.write_text(json.dumps({"version": 1, "items": self._evidence}, indent=2) + "\n")
        return path


# --------------------------------------------------------------------------- grading


def _env_path(env: Mapping[str, str], *names: str) -> Path | None:
    for name in names:
        if env.get(name):
            return Path(env[name])
    return None


def _load_scene(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        data = json.loads(text)
    else:
        import yaml

        data = yaml.safe_load(text)
    return data if isinstance(data, dict) else None


def load_checks(entry: Path) -> Any:
    """Import `verify/checks.py` (its dir first on sys.path, no byte-code written)."""
    sys.path.insert(0, str(entry.parent))
    spec = importlib.util.spec_from_file_location("chamber_task_checks", entry)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {entry}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    fn = getattr(module, VERIFY_FUNCTION, None)
    if not callable(fn):
        raise TypeError(f"{entry.name} defines no `{VERIFY_FUNCTION}(ctx)` function")
    return fn


def declarative_rewards(ctx: VerifyContext) -> dict[str, float]:
    """The scene's `success:` on the final state and each declared stage's history."""
    decl = ctx.scene_decl
    out: dict[str, float] = {}
    if decl.success is not None:
        out[SUCCESS] = float(evaluate(decl.success, ctx.world))
    for stage in decl.stages:
        out[stage.name] = float(ctx.stage_reached(stage.name))
    ctx.note("graded_by", "scene")
    return out


def _clamp(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return max(0.0, min(1.0, number)) if math.isfinite(number) else None


def finalize(ctx: VerifyContext, result: Any) -> dict[str, float]:
    """Validated rewards for exactly `ctx.reward_keys` (see the module docstring)."""
    if not isinstance(result, Mapping):
        raise TypeError(f"verify(ctx) must return a dict of reward keys, got {type(result)}")
    keys = ctx.reward_keys
    values = {str(k): _clamp(v) for k, v in result.items()}
    ignored = sorted(k for k in values if k not in keys)
    if ignored:
        ctx.note("ignored_reward_keys", ignored)
    for stage in ctx.stages:
        if stage in keys and stage not in values:
            values[stage] = float(ctx.stage_reached(stage))
    rewards = {k: values.get(k) or 0.0 for k in keys}
    if SUCCESS in keys and SUCCESS not in values:
        parts = [rewards[k] for k in keys if k != SUCCESS]
        if parts:
            values[SUCCESS] = rewards[SUCCESS] = float(all(v >= FULL for v in parts))
    invalid = [k for k in keys if values.get(k) is None]
    if invalid or not keys:
        ctx.reward_valid = False
        ctx.note("invalid_reward_keys", invalid)
    return {k: round(v, 6) for k, v in rewards.items()}


def context_from_env(env: Mapping[str, str] | None = None) -> VerifyContext:
    env = os.environ if env is None else env
    keys = [k for k in (env.get("CHAMBER_REWARD_KEYS") or SUCCESS).split(",") if k]
    entry = Path(env.get(VERIFY_ENTRY_ENV) or DEFAULT_VERIFY_ENTRY)
    scene = _load_scene(_env_path(env, SCENE_CONFIG_ENV))
    return VerifyContext(
        kind=env.get("CHAMBER_KIND") or "world",
        reward_keys=keys,
        reward_path=Path(env.get("CHAMBER_REWARD_PATH") or DEFAULT_REWARD_PATH),
        artifacts_dir=Path(env.get("CHAMBER_ARTIFACTS_DIR") or DEFAULT_ARTIFACTS_DIR),
        deliverables_dir=_env_path(env, "CHAMBER_BUILD_OUTPUT_DIR", "CHAMBER_OUTPUT_DIR"),
        input_dir=_env_path(env, "CHAMBER_INPUT_DIR"),
        world_dir=_env_path(env, "CHAMBER_TASK_WORLD_DIR"),
        verify_dir=entry.parent,
        verify_assets_dir=_env_path(env, "CHAMBER_VERIFY_ASSETS_DIR"),
        media=json.loads(env.get("CHAMBER_BUILD_MEDIA") or "{}"),
        scene=scene,
        scene_decl=parse_scene_decl(scene),
        stages=[s for s in (env.get(STAGES_ENV) or "").split(",") if s],
    )


def grade(ctx: VerifyContext, entry: Path | None) -> dict[str, float]:
    """Authenticate (world tasks), call the task's grader, validate. Raises on failure."""
    if ctx.kind == "world":
        record, reason = load_verified_record(ctx.artifacts_dir)
        if record is None:
            raise PermissionError(reason)
        if not record.get("finished"):
            raise PermissionError("episode not finished")
        ctx.record = record
    if entry is not None and entry.is_file():
        result = load_checks(entry)(ctx)
        ctx.notes.setdefault("graded_by", entry.name)
    elif ctx.scene_decl.success is not None or ctx.scene_decl.stages:
        result = declarative_rewards(ctx)
    elif ctx.kind == "world":
        success = ctx.metrics.get(SUCCESS)
        result = {SUCCESS: float(success == 1.0) if _clamp(success) is not None else None}
        ctx.note("graded_by", "world metrics")
    else:
        raise FileNotFoundError("nothing to grade: no verify/checks.py and no scene success:")
    return finalize(ctx, result)


def write_reward(
    ctx: VerifyContext, rewards: dict[str, float], status: str, error_type: str | None = None
) -> None:
    ctx.reward_path.parent.mkdir(parents=True, exist_ok=True)
    ctx.reward_path.write_text(json.dumps(rewards) + "\n")
    valid = ctx.reward_valid and status == "ok"
    details = {
        **ctx.notes,
        "status": status,
        "rewards": rewards,
        "reward_valid": valid,
        "trainable": valid,
        "error_kind": None if valid else "infra_error",
        "error_type": None if valid else error_type or "InvalidRewardError",
    }
    (ctx.verifier_dir / "details.json").write_text(
        json.dumps(details, indent=2, sort_keys=True, default=str) + "\n"
    )


def run(env: Mapping[str, str] | None = None) -> dict[str, float]:
    """Grade the trial described by `env` and write `reward.json`; never raises."""
    env = os.environ if env is None else env
    try:
        ctx = context_from_env(env)
    except Exception as exc:  # noqa: BLE001 - a broken scene still writes a zero reward
        keys = [k for k in (env.get("CHAMBER_REWARD_KEYS") or SUCCESS).split(",") if k]
        ctx = VerifyContext(
            kind=env.get("CHAMBER_KIND") or "world",
            reward_keys=keys,
            reward_path=Path(env.get("CHAMBER_REWARD_PATH") or DEFAULT_REWARD_PATH),
            artifacts_dir=Path(env.get("CHAMBER_ARTIFACTS_DIR") or DEFAULT_ARTIFACTS_DIR),
        )
        rewards = dict.fromkeys(keys, 0.0)
        error_type = type(exc).__name__
        write_reward(ctx, rewards, f"scene config unusable: {error_type}: {exc}", error_type)
        return rewards
    entry = Path(env.get(VERIFY_ENTRY_ENV) or DEFAULT_VERIFY_ENTRY)
    error_type = None
    try:
        rewards = grade(ctx, entry)
        status = "ok"
    except Exception as exc:  # noqa: BLE001 - every failure grades 0 with its reason
        error_type = type(exc).__name__
        rewards = dict.fromkeys(ctx.reward_keys, 0.0)
        status = f"{error_type}: {exc}"
        ctx.note("traceback", traceback.format_exc(limit=5)[-3000:])
    write_reward(ctx, rewards, status, error_type)
    return rewards


def main() -> int:
    rewards = run()
    print(f"chamber-verify: {json.dumps(rewards)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "DeliverableError",
    "Mesh",
    "VerifyContext",
    "context_from_env",
    "declarative_rewards",
    "finalize",
    "grade",
    "load_checks",
    "load_mesh",
    "run",
]
