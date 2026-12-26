"""`chamber generate from-assets`: compile a Real2Sim / Blender / USD scene bundle into a task.

Whatever produced the scene (video or image capture + 3DGS, a scan, CAD, a Blender
session, a procedural generator), it hands Chamber one `SceneBundleManifest`
(`chamber.scene_bundle/0.1`, YAML or JSON) next to its asset files. `compile_scene_bundle`
turns it into a standard Chamber Format v0.3 task:

* every asset is checked (exists; a relative `source_path` stays inside the bundle dir),
  copied to `world/assets/<name>/<version>/` (`copy_into_task`, default) and pinned in
  `[[metadata.chamber.world.scene.assets]]` with its `format` and content `sha256`
  (`chamber.spec.digest.content_sha256` of that dir; store assets are pinned the same way);
* `world/scene.yaml` holds the normalized scene (objects with poses, extents and physics
  properties, cameras, goal, workspace); `world/scene_bundle.json` the provenance and
  resolved hashes;
* `task.toml` (`[metadata.chamber.source].converter = "chamber.generate.real2sim/0.1"`),
  `instruction.md`, `verify/checks.py` (copied, or a signed-record goal-distance verifier)
  and `solution/solve.sh` (copied, or a minimal client stub) are written;
* for `engine = "dummy@0.1"` without a `world_code_path`, a runnable task-local
  `world/world.py:SceneWorld` is scaffolded: a quasi-static planar pusher over the bundle's
  objects with a synthetic orthographic render per declared camera, so the task runs,
  builds, lints and passes `chamber validate-scene` as compiled;
* for `engine = "mujoco@3.2"` / `"isaacsim@5.1"` without a `world_code_path`, a real 3D
  world is scaffolded from the bundle's mesh assets (`chamber.generate.scene3d`): convex-hull
  collision meshes (`mesh_collision`), `world/scene.xml` + `MuJoCoSceneWorld`
  (`mujoco_scaffold`) or `world/scene.usda` + `IsaacSceneWorld` (`isaac_scaffold`), a
  Cartesian gantry gripper, the bundle's cameras and a scripted pick-and-place oracle.
  `compile_scene_bundle(..., engine=...)` compiles one bundle for either engine;
* `chamber build` + `chamber lint` run on the result (no finding allowed).
"""

import json
import math
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any, Literal, Self

import tomli_w
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from chamber.generate.mutate import GenerateError, build_and_lint, load_document
from chamber.spec.conventions import CONVENTION_PATTERN, ControlInterface
from chamber.spec.digest import content_sha256, file_sha256
from chamber.spec.engines import ENGINE_PATTERN
from chamber.spec.entry import ENTRY_PATTERN
from chamber.spec.schema import PackRef

BUNDLE_FORMAT = "chamber.scene_bundle/0.1"
CONVERTER = "chamber.generate.real2sim/0.1"
BENCHMARK = "chamber-real2sim"
BUNDLE_RECORD = "scene_bundle.json"
SCENE_PATH = "world/scene.yaml"
DEFAULT_ENTRY = "world/world.py:SceneWorld"
MUJOCO_ENGINE = "mujoco@3.2"
ISAAC_ENGINE = "isaacsim@5.1"
# The world class scaffolded per engine when the bundle brings no world code.
SCAFFOLD_ENTRIES = {
    "dummy@0.1": DEFAULT_ENTRY,
    MUJOCO_ENGINE: "world/world.py:MuJoCoSceneWorld",
    ISAAC_ENGINE: "world/world.py:IsaacSceneWorld",
}
SCAFFOLD_ENGINES = tuple(SCAFFOLD_ENTRIES)
REAL3D_ENGINES = (MUJOCO_ENGINE, ISAAC_ENGINE)
JOINT_DELTA_CONVENTION = "chamber.joint_pos.delta/1"
PLANAR_CONVENTION = "chamber.planar.delta/1"
PLANAR_STATE = "chamber.planar.state/1"
_TASK_NAME = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*/[a-zA-Z0-9][a-zA-Z0-9._-]*$")
_ASSET_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.+-]*$")
_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _finite(values: list[float], what: str) -> list[float]:
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"{what} must be finite numbers, got {values}")
    return values


class SceneProvenance(_Strict):
    input_type: Literal["video", "images", "scan", "cad", "blender", "procedural", "real2sim"]
    pipeline: str = Field(min_length=1)
    source_uri: str | None = None
    notes: str | None = None


class BundleEmbodiment(_Strict):
    robot: str = Field(min_length=1)
    gripper: str | None = None
    arms: int | None = Field(default=None, ge=1)


class BundleResources(_Strict):
    gpus: int = Field(default=0, ge=0)
    vram_gb: float = Field(default=0.0, ge=0)
    cpus: int = Field(default=2, ge=1)
    memory_mb: int = Field(default=4096, ge=1)


class BundleAsset(_Strict):
    name: str
    version: str
    source_path: str = Field(min_length=1)
    format: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    copy_into_task: bool = True

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        if not _ASSET_NAME.match(value):
            raise ValueError(f"asset name {value!r} must match {_ASSET_NAME.pattern}")
        return value

    @field_validator("version")
    @classmethod
    def _version(cls, value: str) -> str:
        if not _VERSION.match(value) or ".." in value:
            raise ValueError(f"asset version {value!r} must match {_VERSION.pattern}")
        return value


class BundleCamera(_Strict):
    name: str
    width: int = Field(ge=1, le=4096)
    height: int = Field(ge=1, le=4096)
    position: list[float] = Field(min_length=3, max_length=3)
    look_at: list[float] = Field(min_length=3, max_length=3)
    fov_deg: float = Field(default=60.0, gt=0, lt=180)
    # `ee`: mounted on the end effector; position / look_at are in its frame (real 3D engines).
    mount: Literal["world", "ee"] = "world"

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        if not _LABEL.match(value):
            raise ValueError(f"camera name {value!r} must match {_LABEL.pattern}")
        return value

    @model_validator(mode="after")
    def _geometry(self) -> Self:
        _finite(self.position + self.look_at, "camera position / look_at")
        if self.position == self.look_at:
            raise ValueError(f"camera {self.name!r}: position and look_at coincide")
        return self


class BundleObject(_Strict):
    name: str
    asset: str | None = None
    pose: list[float]
    mass_kg: float | None = Field(default=None, gt=0)
    friction: float | None = Field(default=None, ge=0)
    static: bool = False
    bounds_xyz: list[float] | None = Field(default=None, min_length=3, max_length=3)
    # Real 3D engines (mujoco@3.2 / isaacsim@5.1):
    yaw_deg: float = 0.0  # extra rotation about world z, applied after the pose quaternion
    rest_on: str | None = None  # ground the object on this static object's top face
    collision: Literal["convex_hull", "decompose"] | None = None  # mesh collision geometry
    max_hulls: int = Field(default=16, ge=1, le=64)  # `decompose` part budget
    scale: float = Field(default=1.0, gt=0)  # mesh units -> m
    grasp_point: list[float] | None = Field(default=None, min_length=3, max_length=3)
    rgba: list[float] | None = Field(default=None, min_length=4, max_length=4)

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        if not _LABEL.match(value):
            raise ValueError(f"object name {value!r} must match {_LABEL.pattern}")
        return value

    @model_validator(mode="after")
    def _pose(self) -> Self:
        if len(self.pose) not in (3, 7):
            raise ValueError(f"object {self.name!r}: pose must be [x,y,z] or [x,y,z,qx,qy,qz,qw]")
        _finite(self.pose, f"object {self.name!r} pose")
        if len(self.pose) == 7:
            norm = math.sqrt(sum(v * v for v in self.pose[3:]))
            if abs(norm - 1.0) > 1e-3:
                raise ValueError(f"object {self.name!r}: quaternion must be unit length")
        if self.bounds_xyz is not None:
            _finite(self.bounds_xyz, f"object {self.name!r} bounds_xyz")
            if any(v <= 0 for v in self.bounds_xyz):
                raise ValueError(f"object {self.name!r}: bounds_xyz must be positive")
        if self.mass_kg is not None and not math.isfinite(self.mass_kg):
            raise ValueError(f"object {self.name!r}: mass_kg must be finite")
        if self.friction is not None and not math.isfinite(self.friction):
            raise ValueError(f"object {self.name!r}: friction must be finite")
        _finite([self.yaw_deg, self.scale], f"object {self.name!r} yaw_deg / scale")
        if self.grasp_point is not None:
            _finite(self.grasp_point, f"object {self.name!r} grasp_point")
        if self.rgba is not None and not all(0 <= v <= 1 for v in _finite(self.rgba, "rgba")):
            raise ValueError(f"object {self.name!r}: rgba components must be in [0, 1]")
        if self.rest_on == self.name:
            raise ValueError(f"object {self.name!r} cannot rest on itself")
        return self


class BundleControl(_Strict):
    interface: ControlInterface
    convention: str | None = Field(default=None, pattern=CONVENTION_PATTERN)
    tools: list[str] | None = None


class BundleVerify(_Strict):
    script_path: str | None = None
    goal_object: str | None = None
    target_pos: list[float] | None = Field(default=None, min_length=2, max_length=3)
    tolerance_m: float = Field(default=0.05, gt=0)
    reward_keys: list[str] = Field(default_factory=lambda: ["success"], min_length=1)


class BundleCapture(_Strict):
    record_steps: bool = True
    rollout_mp4: bool = False
    keyframes: int = Field(default=4, ge=0)


class SceneBundleManifest(_Strict):
    """A `chamber.scene_bundle/0.1` scene bundle manifest."""

    format: Literal["chamber.scene_bundle/0.1"] = BUNDLE_FORMAT
    task_name: str
    description: str = Field(min_length=1)
    instruction: str = Field(min_length=1)
    kind: Literal["world", "build"] = "world"
    engine: str = Field(pattern=ENGINE_PATTERN)
    world_entry: str | None = Field(default=None, pattern=ENTRY_PATTERN)
    packs: list[PackRef] = Field(default_factory=list)
    provenance: SceneProvenance
    embodiment: BundleEmbodiment | None = None
    resources: BundleResources | None = None
    assets: list[BundleAsset] = Field(default_factory=list)
    cameras: list[BundleCamera] = Field(default_factory=list)
    objects: list[BundleObject] = Field(default_factory=list)
    controls: dict[str, BundleControl] | None = None
    verify: BundleVerify = Field(default_factory=BundleVerify)
    capture: BundleCapture = Field(default_factory=BundleCapture)
    max_steps: int = Field(default=200, ge=1)
    seeds: list[int] = Field(default_factory=lambda: [0, 1, 2], min_length=1)
    deliverables: list[str] = Field(default_factory=list)  # kind = "build" only.
    world_code_path: str | None = None
    solution_path: str | None = None

    @field_validator("task_name")
    @classmethod
    def _task_name(cls, value: str) -> str:
        if not _TASK_NAME.match(value) or ".." in value:
            raise ValueError(f"task_name {value!r} must be `<org>/<name>` ({_TASK_NAME.pattern})")
        return value

    @model_validator(mode="after")
    def _coherent(self) -> Self:
        for label, names in (
            ("assets", [a.name for a in self.assets]),
            ("cameras", [c.name for c in self.cameras]),
            ("objects", [o.name for o in self.objects]),
        ):
            dup = sorted({n for n in names if names.count(n) > 1})
            if dup:
                raise ValueError(f"{label} names must be unique; duplicated: {dup}")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"seeds has duplicates: {self.seeds}")
        assets = {a.name for a in self.assets}
        missing = sorted({o.asset for o in self.objects if o.asset and o.asset not in assets})
        if missing:
            raise ValueError(f"objects reference undeclared asset(s) {missing}")
        statics = {o.name for o in self.objects if o.static}
        order = [o.name for o in self.objects]
        for obj in self.objects:
            if obj.rest_on is None:
                continue
            if obj.rest_on not in statics:
                raise ValueError(
                    f"object {obj.name!r}: rest_on {obj.rest_on!r} is not a static object"
                )
            if order.index(obj.rest_on) > order.index(obj.name):
                raise ValueError(
                    f"object {obj.name!r}: rest_on {obj.rest_on!r} must be declared first"
                )
        goal = self.verify.goal_object
        if goal is not None and goal not in {o.name for o in self.objects}:
            raise ValueError(f"verify.goal_object {goal!r} is not a declared object")
        if (goal is None) != (self.verify.target_pos is None):
            raise ValueError("verify.goal_object and verify.target_pos go together")
        if self.verify.target_pos is not None:
            _finite(self.verify.target_pos, "verify.target_pos")
        if self.kind == "build":
            if not self.deliverables:
                raise ValueError('kind = "build" needs `deliverables`')
            if self.verify.script_path is None:
                raise ValueError('kind = "build" needs verify.script_path (the grader)')
            if self.world_entry or self.world_code_path or self.controls:
                raise ValueError('kind = "build" takes no world_entry / world_code_path / controls')
        elif self.deliverables:
            raise ValueError('`deliverables` is only for kind = "build"')
        return self

    @property
    def scaffold_world(self) -> bool:
        """A world is generated (a scaffold engine, no custom world code)."""
        return (
            self.kind == "world"
            and self.world_code_path is None
            and self.engine in SCAFFOLD_ENGINES
            and self.world_entry in (None, SCAFFOLD_ENTRIES[self.engine])
        )

    @property
    def real3d(self) -> bool:
        """The scaffolded world is a real 3D physics world (MuJoCo / Isaac Sim)."""
        return self.scaffold_world and self.engine in REAL3D_ENGINES


class ResolvedBundleAsset(_Strict):
    name: str
    version: str
    format: str
    source_path: str
    sha256: str
    copy_into_task: bool
    task_path: str | None
    mount_path: str
    files: list[str]


class CompiledSceneResult(_Strict):
    task_dir: str
    task_name: str
    engine: str
    world_entry: str | None
    engine_lock: str | None
    scaffolded_world: bool
    real3d: bool = False
    manifest_sha256: str
    assets: list[ResolvedBundleAsset]
    built: bool
    linted: bool
    lint_ok: bool | None
    lint_findings: list[dict[str, Any]] = Field(default_factory=list)


# --------------------------------------------------------------------------- loading


def load_scene_bundle(path: Path) -> SceneBundleManifest:
    """Load and strictly validate a bundle manifest (raises `pydantic.ValidationError`)."""
    data = load_document(path)
    if not isinstance(data, dict):
        raise GenerateError(f"{path} must contain a mapping")
    return SceneBundleManifest.model_validate(data)


def _bundle_path(bundle_dir: Path, value: str, what: str) -> Path:
    """`value` resolved against the bundle dir; relative paths must stay inside it."""
    raw = Path(value)
    if raw.is_absolute():
        path = raw.resolve()
    else:
        if ".." in raw.parts:
            raise GenerateError(f"{what} {value!r} must not contain '..' (path traversal)")
        path = (bundle_dir / raw).resolve()
        if not path.is_relative_to(bundle_dir):
            raise GenerateError(f"{what} {value!r} resolves outside the bundle dir {bundle_dir}")
    if not path.exists():
        raise GenerateError(f"{what} {value!r} does not exist ({path})")
    return path


def _hash_as_dir(src: Path) -> tuple[str, list[str]]:
    """`content_sha256` of the asset dir `src` would be mounted as, and its files."""
    if src.is_dir():
        files = sorted(p.relative_to(src).as_posix() for p in src.rglob("*") if p.is_file())
        return content_sha256(src), files
    with tempfile.TemporaryDirectory(prefix="chamber-asset-") as tmp:
        shutil.copy2(src, Path(tmp) / src.name)
        return content_sha256(Path(tmp)), [src.name]


# --------------------------------------------------------------------------- scene


def _support(manifest: SceneBundleManifest) -> BundleObject | None:
    """The static object the goal object rests on (its top within 1 cm of the goal's bottom)."""
    goal = next((o for o in manifest.objects if o.name == manifest.verify.goal_object), None)
    if goal is None or goal.bounds_xyz is None:
        return None
    bottom = goal.pose[2] - goal.bounds_xyz[2] / 2
    for obj in manifest.objects:
        if not obj.static or obj.bounds_xyz is None or obj is goal:
            continue
        hx, hy, hz = (b / 2 for b in obj.bounds_xyz)
        on_top = abs(obj.pose[2] + hz - bottom) <= 0.01
        inside = abs(goal.pose[0] - obj.pose[0]) <= hx and abs(goal.pose[1] - obj.pose[1]) <= hy
        if on_top and inside:
            return obj
    return None


def _workspace(manifest: SceneBundleManifest) -> dict[str, list[float]]:
    """The effector's xy workspace: the goal object's support surface, else the scene + 10 cm."""
    support = _support(manifest)
    if support is not None and support.bounds_xyz is not None:
        hx, hy = support.bounds_xyz[0] / 2, support.bounds_xyz[1] / 2
        x, y = support.pose[0], support.pose[1]
        return {
            "x": [round(x - hx, 6), round(x + hx, 6)],
            "y": [round(y - hy, 6), round(y + hy, 6)],
        }
    xs: list[float] = []
    ys: list[float] = []
    for obj in manifest.objects:
        hx, hy = (obj.bounds_xyz[0] / 2, obj.bounds_xyz[1] / 2) if obj.bounds_xyz else (0, 0)
        xs += [obj.pose[0] - hx, obj.pose[0] + hx]
        ys += [obj.pose[1] - hy, obj.pose[1] + hy]
    if manifest.verify.target_pos is not None:
        xs.append(manifest.verify.target_pos[0])
        ys.append(manifest.verify.target_pos[1])
    if not xs:
        return {"x": [0.0, 1.0], "y": [0.0, 1.0]}
    pad = 0.1
    lo_x, hi_x, lo_y, hi_y = min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad
    return {"x": [round(lo_x, 6), round(hi_x, 6)], "y": [round(lo_y, 6), round(hi_y, 6)]}


def _effector(manifest: SceneBundleManifest, workspace: dict[str, list[float]]) -> dict[str, Any]:
    half = 0.02
    goal = next((o for o in manifest.objects if o.name == manifest.verify.goal_object), None)
    z = goal.pose[2] if goal is not None else 0.0
    (x0, x1), (y0, y1) = workspace["x"], workspace["y"]
    m = 2 * half
    candidates = [
        (x0 + m, (y0 + y1) / 2),
        (x0 + m, y0 + m),
        (x0 + m, y1 - m),
        (x1 - m, (y0 + y1) / 2),
        ((x0 + x1) / 2, y0 + m),
        ((x0 + x1) / 2, y1 - m),
    ]

    def free(x: float, y: float) -> bool:
        for obj in manifest.objects:
            if obj.bounds_xyz is None:
                continue
            hx, hy, hz = (b / 2 for b in obj.bounds_xyz)
            if not obj.pose[2] - hz <= z <= obj.pose[2] + hz:
                continue
            if abs(x - obj.pose[0]) < hx + half and abs(y - obj.pose[1]) < hy + half:
                return False
        return True

    x, y = next((c for c in candidates if free(*c)), candidates[0])
    return {"start": [round(x, 6), round(y, 6)], "z": round(z, 6), "half": half, "max_step": 0.03}


def build_scene(
    manifest: SceneBundleManifest, assets: dict[str, ResolvedBundleAsset]
) -> dict[str, Any]:
    """The normalized `world/scene.yaml` mapping."""
    objects = []
    for obj in manifest.objects:
        item: dict[str, Any] = {"name": obj.name, "pose": list(obj.pose)}
        if obj.asset is not None:
            asset = assets[obj.asset]
            item["asset"] = obj.asset
            main = asset.files[0] if len(asset.files) == 1 else None
            item["asset_path"] = f"{asset.mount_path}/{main}" if main else asset.mount_path
        if obj.bounds_xyz is not None:
            item["bounds_xyz"] = list(obj.bounds_xyz)
        if obj.mass_kg is not None:
            item["mass_kg"] = obj.mass_kg
        if obj.friction is not None:
            item["friction"] = obj.friction
        item["static"] = obj.static
        objects.append(item)
    workspace = _workspace(manifest)
    scene: dict[str, Any] = {
        "generator": CONVERTER,
        "world_id": manifest.task_name,
        "task_text": manifest.instruction.strip().splitlines()[0][:200],
        "workspace": workspace,
        "physics": {"gravity": [0.0, 0.0, -9.81]},
        "objects": objects,
        "cameras": [c.model_dump(mode="json") for c in manifest.cameras],
    }
    if manifest.verify.goal_object is not None:
        scene["goal"] = {
            "object": manifest.verify.goal_object,
            "target_pos": list(manifest.verify.target_pos or []),
            "tolerance_m": manifest.verify.tolerance_m,
        }
    if manifest.scaffold_world:
        scene["effector"] = _effector(manifest, workspace)
    return scene


# --------------------------------------------------------------------------- templates

SCENE_WORLD_PY = '''"""`SceneWorld`: a task-local planar world compiled from a Chamber scene bundle.

Generated by `chamber generate from-assets` (chamber.generate.real2sim/0.1). Everything it
simulates comes from `world/scene.yaml`:

* `objects`: boxes (`pose` [x,y,z(,qx,qy,qz,qw)], `bounds_xyz` full extents in m). A
  non-static object is pushed quasi-statically (axis of least penetration, no rotation) by
  the red planar effector when the effector height `effector.z` is inside the object's
  z-range; static objects block both. Masses and frictions are carried for real engines.
* `cameras`: each renders a synthetic orthographic view along `look_at - position`
  (workspace, goal marker, object boxes far-to-near, the effector).
* `goal`: `object` must end within `tolerance_m` of `target_pos` (xy, or xyz) at finish.
* `fault_injection` (optional): `actuator_noise_std` (m-scaled Gaussian noise on actions),
  `camera_blackout` (camera names that render black).

Tools: `step` ([dx, dy] in [-1, 1] times `effector.max_step` m, `repeat` times),
`step_chunk` and `hold`. Proprio: `ee_pos` (chamber.planar.state/1). Stdlib + Chamber only.
"""

import base64
import math
import os
import random
from pathlib import Path
from typing import Any

from chamber.runtime.png import encode_png
from chamber.runtime.world import (
    HOLD_TOOL,
    Action,
    CameraSpec,
    EpisodeRecord,
    EpisodeStepRecord,
    InvalidActionError,
    Observation,
    ObserveRequest,
    StepBudgetExceededError,
    ToolSpec,
    WorldFinishedError,
    WorldSpec,
    resolve_artifacts_dir,
    write_episode_record,
)

STEP, CHUNK = "step", "step_chunk"
MAX_REPEAT, MAX_CHUNK = 50, 500
BACKGROUND, TABLE, GOAL, EFFECTOR = (30, 34, 40), (210, 205, 195), (40, 170, 70), (220, 40, 40)
PALETTE = [(40, 90, 220), (230, 160, 30), (150, 70, 190), (30, 170, 190), (200, 90, 60)]
STATIC = (120, 120, 120)


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise InvalidActionError(f"action values must be finite numbers, got {value!r}")
    return float(value)


def _sub(a, b):
    return [a[i] - b[i] for i in range(3)]


def _dot(a, b):
    return sum(a[i] * b[i] for i in range(3))


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _unit(a):
    n = math.sqrt(_dot(a, a)) or 1.0
    return [v / n for v in a]


def _rotate(q, v):
    x, y, z, w = q
    cx, cy, cz = _cross([x, y, z], v)
    ccx, ccy, ccz = _cross([x, y, z], [cx, cy, cz])
    return [v[0] + 2 * (w * cx + ccx), v[1] + 2 * (w * cy + ccy), v[2] + 2 * (w * cz + ccz)]


class SceneWorld:
    """A bundle-compiled planar pushing world (`WorldAdapter`)."""

    control_dt = 0.1

    def __init__(
        self,
        *,
        scene: dict[str, Any],
        seed: int = 0,
        max_steps: int = 200,
        blind: bool = True,
        artifacts_dir: str | os.PathLike[str] | None = None,
        keyframes: int = 4,
    ) -> None:
        self.scene = scene
        self.world_id = str(scene.get("world_id", "real2sim/scene"))
        self.task_text = str(scene.get("task_text", "Complete the scene task, then finish."))
        self.max_steps = max_steps
        self.blind = blind
        self.artifacts_dir = resolve_artifacts_dir(artifacts_dir)
        self.keyframes = keyframes
        ws = scene.get("workspace") or {"x": [0.0, 1.0], "y": [0.0, 1.0]}
        self.workspace = ([float(v) for v in ws["x"]], [float(v) for v in ws["y"]])
        eff = scene.get("effector") or {}
        self.ee_start = [float(v) for v in eff.get("start", [self.workspace[0][0] + 0.05, 0.0])]
        self.ee_z = float(eff.get("z", 0.0))
        self.ee_half = float(eff.get("half", 0.02))
        self.max_step = float(eff.get("max_step", 0.03))
        self.objects = [dict(o) for o in scene.get("objects") or []]
        for obj in self.objects:
            pose = [float(v) for v in obj["pose"]]
            obj["start"] = pose[:3]
            obj["quat"] = pose[3:7] if len(pose) == 7 else None
            obj["extent"] = self._extent(obj)
        self.cameras = list(scene.get("cameras") or [])
        goal = scene.get("goal") or {}
        self.goal_object = goal.get("object")
        self.target = [float(v) for v in goal.get("target_pos") or []] or None
        self.goal_tol = float(goal.get("tolerance_m", 0.05))
        faults = scene.get("fault_injection") or {}
        self.noise_std = float(faults.get("actuator_noise_std", 0.0))
        self.blackout = set(faults.get("camera_blackout") or [])
        self.reset(seed)

    @classmethod
    def from_config(cls, config: Any, **kwargs: Any) -> "SceneWorld":
        """Build from Chamber's world config (`world/scene.yaml` holds the scene)."""
        return cls(scene=config.scene(), keyframes=int(config.keyframes), **kwargs)

    # ------------------------------------------------------------------ geometry

    @staticmethod
    def _extent(obj: dict[str, Any]) -> list[float]:
        bounds = obj.get("bounds_xyz")
        if not bounds:
            return [0.0, 0.0, 0.0]
        half = [float(b) / 2 for b in bounds]
        if obj.get("quat") is None:
            return half
        corners = [
            _rotate(obj["quat"], [sx * half[0], sy * half[1], sz * half[2]])
            for sx in (-1, 1)
            for sy in (-1, 1)
            for sz in (-1, 1)
        ]
        return [max(abs(c[i]) for c in corners) for i in range(3)]

    def _at_height(self, obj: dict[str, Any]) -> bool:
        ext = obj["extent"]
        return ext[0] > 0 and obj["pos"][2] - ext[2] <= self.ee_z <= obj["pos"][2] + ext[2]

    def _overlap(self, x: float, y: float, half: float, obj: dict[str, Any]) -> tuple[float, float]:
        ext = obj["extent"]
        return (half + ext[0] - abs(x - obj["pos"][0]), half + ext[1] - abs(y - obj["pos"][1]))

    def _blocked(self, obj: dict[str, Any]) -> bool:
        for other in self.objects:
            if other is obj or not other.get("static") or not self._at_height(other):
                continue
            ox = obj["extent"][0] + other["extent"][0] - abs(obj["pos"][0] - other["pos"][0])
            oy = obj["extent"][1] + other["extent"][1] - abs(obj["pos"][1] - other["pos"][1])
            if ox > 1e-9 and oy > 1e-9:
                return True
        (x0, x1), (y0, y1) = self.workspace
        ex, ey = obj["extent"][0], obj["extent"][1]
        px, py = obj["pos"][0], obj["pos"][1]
        return px - ex < x0 or px + ex > x1 or py - ey < y0 or py + ey > y1

    def _move(self, dx: float, dy: float) -> None:
        substeps = 6
        (x0, x1), (y0, y1) = self.workspace
        for _ in range(substeps):
            px = min(max(self.ee[0] + dx * self.max_step / substeps, x0), x1)
            py = min(max(self.ee[1] + dy * self.max_step / substeps, y0), y1)
            saved = [list(o["pos"]) for o in self.objects]
            ok = True
            for obj in self.objects:
                if not self._at_height(obj):
                    continue
                ox, oy = self._overlap(px, py, self.ee_half, obj)
                if ox <= 0 or oy <= 0:
                    continue
                if obj.get("static"):
                    ok = False
                    break
                if ox < oy:
                    obj["pos"][0] += math.copysign(ox, obj["pos"][0] - px)
                else:
                    obj["pos"][1] += math.copysign(oy, obj["pos"][1] - py)
                if self._blocked(obj):
                    ok = False
                    break
            if not ok:
                for obj, pos in zip(self.objects, saved, strict=True):
                    obj["pos"] = pos
                return
            self.ee = [px, py]

    def _goal(self) -> dict[str, Any] | None:
        return next((o for o in self.objects if o["name"] == self.goal_object), None)

    @property
    def distance(self) -> float | None:
        obj = self._goal()
        if obj is None or self.target is None:
            return None
        return math.dist(obj["pos"][: len(self.target)], self.target)

    def is_success(self) -> bool:
        d = self.distance
        return d is not None and d <= self.goal_tol

    def state(self) -> dict[str, Any]:
        objects = {o["name"]: list(o["pos"]) for o in self.objects}
        return {"ee_pos": list(self.ee), "objects": objects}

    # ------------------------------------------------------------------ rendering

    def render_png(self, camera: dict[str, Any]) -> bytes:
        w, h = int(camera["width"]), int(camera["height"])
        if camera["name"] in self.blackout:
            return encode_png(w, h, bytes(w * h * 3), channels=3)
        eye = [float(v) for v in camera["position"]]
        d = _unit(_sub([float(v) for v in camera["look_at"]], eye))
        up_hint = [0.0, 1.0, 0.0] if abs(d[2]) > 0.9 else [0.0, 0.0, 1.0]
        r = _unit(_cross(d, up_hint))
        u = _cross(r, d)
        (x0, x1), (y0, y1) = self.workspace
        ground = min((o["pos"][2] - o["extent"][2] for o in self.objects), default=0.0)
        boxes = []  # (depth, color, corners)
        table = [[x, y, ground] for x in (x0, x1) for y in (y0, y1)]
        boxes.append((float("inf"), TABLE, table))
        if self.target is not None:
            t = self.target + [self.ee_z] * (3 - len(self.target))
            s = self.goal_tol
            marker = [[t[0] + a * s, t[1] + b * s, t[2]] for a in (-1, 1) for b in (-1, 1)]
            boxes.append((1e30, GOAL, marker))
        for i, obj in enumerate(self.objects):
            ext = obj["extent"]
            if ext[0] <= 0:
                continue
            c = obj["pos"]
            corners = [
                [c[0] + a * ext[0], c[1] + b * ext[1], c[2] + e * ext[2]]
                for a in (-1, 1)
                for b in (-1, 1)
                for e in (-1, 1)
            ]
            color = STATIC if obj.get("static") else PALETTE[i % len(PALETTE)]
            boxes.append((_dot(_sub(c, eye), d), color, corners))
        e = self.ee_half
        ee = [[self.ee[0] + a * e, self.ee[1] + b * e, self.ee_z] for a in (-1, 1) for b in (-1, 1)]
        boxes.append((-float("inf"), EFFECTOR, ee))
        pts = [(_dot(p, r), _dot(p, u)) for _, _, cs in boxes for p in cs]
        lo_u, hi_u = min(p[0] for p in pts), max(p[0] for p in pts)
        lo_v, hi_v = min(p[1] for p in pts), max(p[1] for p in pts)
        span = max(hi_u - lo_u, (hi_v - lo_v) * w / h, 1e-6) * 1.1
        scale = w / span
        cu, cv = (lo_u + hi_u) / 2, (lo_v + hi_v) / 2
        rows = [bytearray(bytes(BACKGROUND) * w) for _ in range(h)]
        for _, color, corners in sorted(boxes, key=lambda b: -b[0]):
            us = [(_dot(p, r) - cu) * scale + w / 2 for p in corners]
            vs = [h / 2 - (_dot(p, u) - cv) * scale for p in corners]
            c0, c1 = max(0, int(min(us))), min(w, int(math.ceil(max(us))))
            r0, r1 = max(0, int(min(vs))), min(h, int(math.ceil(max(vs))))
            if c1 <= c0:
                c1 = min(w, c0 + 1)
            if r1 <= r0:
                r1 = min(h, r0 + 1)
            fill = bytes(color) * (c1 - c0)
            for row in range(r0, r1):
                rows[row][c0 * 3 : c1 * 3] = fill
        return encode_png(w, h, b"".join(bytes(row) for row in rows), channels=3)

    # ------------------------------------------------------------------ protocol

    def spec(self) -> WorldSpec:
        vector = {
            "type": "array",
            "items": {"type": "number", "minimum": -1.0, "maximum": 1.0},
            "minItems": 2,
            "maxItems": 2,
        }
        return WorldSpec(
            world_id=self.world_id,
            task_text=self.task_text,
            clock="step",
            max_steps=self.max_steps,
            cameras=[
                CameraSpec(name=c["name"], width=int(c["width"]), height=int(c["height"]))
                for c in self.cameras
            ],
            action_schema={
                "type": "control_vector",
                "dim": 2,
                "names": ["dx", "dy"],
                "low": -1.0,
                "high": 1.0,
                "control_dt_s": self.control_dt,
                "max_step_m": self.max_step,
            },
            tools=[
                ToolSpec(
                    name=STEP,
                    description=f"Move the effector by [dx, dy] * {self.max_step} m for "
                    "`repeat` control steps.",
                    parameters_schema={
                        "type": "object",
                        "properties": {
                            "action": vector,
                            "repeat": {"type": "integer", "minimum": 1, "maximum": MAX_REPEAT},
                        },
                        "required": ["action"],
                        "additionalProperties": False,
                    },
                ),
                ToolSpec(
                    name=CHUNK,
                    description="Apply a list of [dx, dy] actions, one per control step.",
                    parameters_schema={
                        "type": "object",
                        "properties": {
                            "actions": {
                                "type": "array",
                                "items": vector,
                                "minItems": 1,
                                "maxItems": MAX_CHUNK,
                            }
                        },
                        "required": ["actions"],
                        "additionalProperties": False,
                    },
                ),
                ToolSpec(
                    name=HOLD_TOOL,
                    description="Keep the effector still and let simulated time pass.",
                    parameters_schema={
                        "type": "object",
                        "properties": {"seconds": {"type": "number", "minimum": 0}},
                        "additionalProperties": False,
                    },
                ),
            ],
            blind=self.blind,
        )

    def reset(self, seed: int) -> Observation:
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        for obj in self.objects:
            obj["pos"] = list(obj["start"])
        self.ee = list(self.ee_start)
        self.start_distance = self.distance
        self.step = 0
        self.sim_time_s = 0.0
        self.finished = False
        self.record: EpisodeRecord | None = None
        self.steps: list[EpisodeStepRecord] = []
        self.frames: list[tuple[int, bytes]] = []
        if self.cameras:
            self.frames.append((0, self.render_png(self.cameras[0])))
        return self.observe()

    def observe(self, req: ObserveRequest | None = None) -> Observation:
        known = {c["name"]: c for c in self.cameras}
        names = list(known) if req is None or req.cameras is None else list(req.cameras)
        unknown = sorted(set(names) - set(known))
        if unknown:
            raise InvalidActionError(f"unknown camera(s) {unknown}; available: {sorted(known)}")
        images = {n: base64.b64encode(self.render_png(known[n])).decode() for n in names}
        return Observation(
            step=self.step,
            sim_time_s=round(self.sim_time_s, 9),
            images_png_b64=images,
            proprio={"ee_pos": [round(v, 6) for v in self.ee]},
            done=self.step >= self.max_steps,
        )

    def _vector(self, value: Any) -> tuple[float, float]:
        if not isinstance(value, list | tuple) or len(value) != 2:
            raise InvalidActionError(f"action must be [dx, dy], got {value!r}")
        dx, dy = (_number(v) for v in value)
        if abs(dx) > 1.0 + 1e-6 or abs(dy) > 1.0 + 1e-6:
            raise InvalidActionError(f"action values must be in [-1, 1], got {[dx, dy]}")
        return dx, dy

    def _controls(self, action: Action) -> list[tuple[float, float]]:
        args = action.args
        if action.is_hold:
            seconds = action.hold_seconds
            seconds = _number(args.get("seconds", 0.0)) if seconds is None else seconds
            return [(0.0, 0.0)] * max(1, round(seconds / self.control_dt))
        if action.tool == STEP:
            repeat = args.get("repeat", 1)
            if isinstance(repeat, bool) or not isinstance(repeat, int):
                raise InvalidActionError(f"repeat must be an integer, got {repeat!r}")
            if not 1 <= repeat <= MAX_REPEAT or set(args) - {"action", "repeat"}:
                raise InvalidActionError(f"step takes `action` and `repeat` in 1..{MAX_REPEAT}")
            return [self._vector(args.get("action"))] * repeat
        if action.tool == CHUNK:
            actions = args.get("actions")
            if not isinstance(actions, list) or not 1 <= len(actions) <= MAX_CHUNK:
                raise InvalidActionError(f"actions must be a list of 1..{MAX_CHUNK} [dx, dy]")
            return [self._vector(a) for a in actions]
        raise InvalidActionError(f"unknown tool {action.tool!r}; available: step, step_chunk, hold")

    def act(self, action: Action) -> Observation:
        if self.finished:
            raise WorldFinishedError("episode already finished")
        if self.step >= self.max_steps:
            raise StepBudgetExceededError(f"step budget of {self.max_steps} exhausted")
        controls = self._controls(action)
        applied = controls[: self.max_steps - self.step]
        for dx, dy in applied:
            if self.noise_std > 0 and (dx or dy):
                dx += self.rng.gauss(0.0, self.noise_std)
                dy += self.rng.gauss(0.0, self.noise_std)
            self._move(dx, dy)
            self.step += 1
            self.sim_time_s = self.step * self.control_dt
        if self.cameras:
            self.frames.append((self.step, self.render_png(self.cameras[0])))
        self.steps.append(
            EpisodeStepRecord(
                step=self.step,
                sim_time_s=round(self.sim_time_s, 9),
                action=action,
                info={"control_steps": len(applied)},
            )
        )
        return self.observe(
            None if action.cameras is None else ObserveRequest(cameras=action.cameras)
        )

    def finish(self) -> EpisodeRecord:
        if self.record is not None:
            return self.record
        self.finished = True
        out = Path(self.artifacts_dir)
        saved = []
        if self.keyframes > 0 and self.frames:
            (out / "keyframes").mkdir(parents=True, exist_ok=True)
            last = len(self.frames) - 1
            count = min(self.keyframes, len(self.frames))
            idx = sorted({round(i * last / max(1, count - 1)) for i in range(count)})
            for i in idx:
                step, png = self.frames[i]
                rel = f"keyframes/{self.cameras[0]['name']}_step_{step:04d}.png"
                (out / rel).write_bytes(png)
                saved.append(rel)
        distance = self.distance
        record = EpisodeRecord(
            world_id=self.world_id,
            seed=self.seed,
            total_steps=self.step,
            sim_time_s=round(self.sim_time_s, 9),
            finished=True,
            metrics={
                "success": 1.0 if self.is_success() else 0.0,
                "final_distance": None if distance is None else round(distance, 6),
                "start_distance": None
                if self.start_distance is None
                else round(self.start_distance, 6),
                "goal_object": self.goal_object,
                "target_pos": self.target,
                "tolerance_m": self.goal_tol,
                "objects": {o["name"]: [round(v, 6) for v in o["pos"]] for o in self.objects},
                "steps": self.step,
            },
            frames_saved=saved,
            steps=self.steps,
        )
        write_episode_record(out, record)
        self.record = record
        return record
'''


def _checks_py(reward_keys: list[str]) -> str:
    from chamber.authoring.templates import VERIFIED_RECORD_LOADER

    keys = json.dumps(reward_keys)
    return (
        '''"""Grade a compiled scene-bundle episode from the signed record written at `finish`.

Generated by `chamber generate from-assets` (chamber.generate.real2sim/0.1). Each reward key
is read from the record's `metrics` (`success` = the goal object ended within tolerance of
its target). The record only counts when `episode_record.sig` is a valid HMAC-SHA256 under
the trial's `$CHAMBER_RECORD_SECRET`. Writes `$CHAMBER_REWARD_PATH`. Stdlib only.
"""

import json
import math
import os
import sys
from pathlib import Path

'''
        + VERIFIED_RECORD_LOADER
        + f"""
ARTIFACTS = Path(os.environ.get("CHAMBER_ARTIFACTS_DIR", "/logs/artifacts"))
REWARD_PATH = Path(os.environ.get("CHAMBER_REWARD_PATH", "/logs/verifier/reward.json"))
REWARD_KEYS = {keys}


def _score(value):
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, int | float) and math.isfinite(value):
        return max(0.0, min(1.0, float(value)))
    return 0.0


def grade(artifacts: Path) -> tuple[dict[str, float], str]:
    zero = dict.fromkeys(REWARD_KEYS, 0.0)
    record, reason = load_verified_record(artifacts)
    if record is None:
        return zero, reason
    if not record.get("finished"):
        return zero, "episode not finished"
    metrics = record.get("metrics", {{}})
    rewards = {{key: _score(metrics.get(key)) for key in REWARD_KEYS}}
    note = (
        f"steps={{record.get('total_steps')}} distance={{metrics.get('final_distance')}} "
        f"objects={{metrics.get('objects')}}"
    )
    return rewards, note


def main() -> int:
    reward, note = grade(ARTIFACTS)
    REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    REWARD_PATH.write_text(json.dumps(reward) + "\\n")
    print(f"reward={{reward}} ({{note}})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
"""
    )


SOLVE_SH = """\
#!/usr/bin/env bash
# Minimal stub generated by `chamber generate from-assets`: connects to the world, reports
# its spec and finishes. Replace it with a real oracle for this scene.
set -euo pipefail
exec python3 - <<'PY'
from chamber.runtime.client import WorldClient

client = WorldClient()
client.wait_ready(timeout_s=60)
spec = client.spec()
print(f"world={spec.world_id} cameras={[c.name for c in spec.cameras]}")
print("finish:", client.finish().model_dump())
PY
"""


def _instruction(manifest: SceneBundleManifest) -> str:
    text = manifest.instruction.strip() + "\n"
    if manifest.kind != "world":
        return text
    return (
        text
        + """
A simulated world is running next to you at `http://127.0.0.1:$CHAMBER_WORLD_PORT`.
Drive it with the MCP server `chamber-mcp-stdio` (`world_spec`, `world_observe`,
`world_act`, `world_hold`, `world_finish`) or `from chamber.runtime.client import
WorldClient`. `world_spec` lists the action tools and cameras. Observing never advances
time; every action does. The episode is graded only after `finish`.
"""
    )


# --------------------------------------------------------------------------- task.toml


def _drop_none(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _drop_none(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_drop_none(v) for v in value]
    return value


def task_toml(
    manifest: SceneBundleManifest,
    assets: list[ResolvedBundleAsset],
    world_entry: str | None,
) -> dict[str, Any]:
    """The compiled task's `task.toml` mapping (without `engine_lock`; `build` adds it)."""
    res = engine_resources(manifest)
    short = manifest.task_name.split("/", 1)[1]
    scene: dict[str, Any] = {
        "config": SCENE_PATH,
        "assets": [
            {
                "name": a.name,
                "version": a.version,
                "path": a.task_path,
                "sha256": a.sha256,
                "format": a.format,
            }
            for a in assets
        ],
    }
    chamber: dict[str, Any] = {
        "format": "chamber/0.3",
        "kind": manifest.kind,
        "engine": manifest.engine,
        "source": {
            "benchmark": BENCHMARK,
            "upstream_ref": manifest.provenance.source_uri,
            "task": short,
            "converter": CONVERTER,
        },
        "embodiment": manifest.embodiment.model_dump(mode="json") if manifest.embodiment else None,
        "resources": res.model_dump(mode="json"),
        "capture": manifest.capture.model_dump(mode="json"),
        "verify": {"entry": "verify/checks.py", "reward_keys": list(manifest.verify.reward_keys)},
    }
    if manifest.kind == "build":
        chamber["build"] = {"deliverables": list(manifest.deliverables), "scene": scene}
    else:
        if manifest.controls is not None:
            controls = {
                n: c.model_dump(mode="json", exclude_none=True)
                for n, c in sorted(manifest.controls.items())
            }
        elif manifest.real3d:
            # Gantry joint-target deltas (x, y, z, finger opening) in m per control step.
            controls = {
                "gantry": {"interface": "joint_delta", "convention": JOINT_DELTA_CONVENTION}
            }
        else:
            controls = {"push": {"interface": "ee_delta_pose", "convention": PLANAR_CONVENTION}}
        continuous = [n for n, c in controls.items() if c.get("convention")]
        cameras = manifest.cameras
        world: dict[str, Any] = {
            "entry": world_entry,
            "packs": [p.model_dump(mode="json", exclude_none=True) for p in manifest.packs] or None,
            "clock": "step",
            "max_steps": manifest.max_steps,
            "blind": True,
            "proprio_layout": PLANAR_STATE
            if manifest.scaffold_world and not manifest.real3d
            else None,
            "seeds": {"allowed": list(manifest.seeds), "default": manifest.seeds[0]},
            "scene": scene,
            "observe": {
                "cameras": [c.name for c in cameras] if cameras else None,
                "image_hw": [cameras[0].height, cameras[0].width] if cameras else None,
            },
            "controls": controls,
            "tracks": {"policy": {"controls": continuous}} if continuous else None,
        }
        chamber["world"] = world
    data = {
        "schema_version": "1.4",
        "task": {"name": manifest.task_name, "description": manifest.description},
        "environment": {
            "network_mode": "no-network",
            "cpus": res.cpus,
            "memory_mb": res.memory_mb,
        },
        "agent": {"network_mode": "no-network", "timeout_sec": 600.0},
        "verifier": {
            "environment_mode": "separate",
            "network_mode": "no-network",
            "timeout_sec": 120.0,
        },
        "metadata": {"chamber": chamber},
    }
    cleaned = _drop_none(data)
    observe = cleaned["metadata"]["chamber"].get("world", {}).get("observe")
    if observe == {}:
        cleaned["metadata"]["chamber"]["world"].pop("observe")
    return cleaned


def engine_resources(manifest: SceneBundleManifest) -> BundleResources:
    """The bundle's resources, raised to what the engine needs (Isaac Sim: 1 GPU, RTX)."""
    res = manifest.resources or BundleResources()
    if manifest.engine == ISAAC_ENGINE and manifest.real3d:
        res = res.model_copy(
            update={
                "gpus": max(res.gpus, 1),
                "vram_gb": max(res.vram_gb, 8.0),
                "cpus": max(res.cpus, 4),
                "memory_mb": max(res.memory_mb, 16384),
            }
        )
    return res


def _real3d_files(
    manifest: SceneBundleManifest,
    out: Path,
    sources: dict[str, Path],
) -> dict[str, Any]:
    """Build the 3D scene, write meshes + the engine's world files; return the scene."""
    from chamber.generate import isaac_scaffold, mujoco_scaffold, scene3d
    from chamber.generate.mesh_collision import MeshError

    sizes = {(c.width, c.height) for c in manifest.cameras}
    if not manifest.cameras or len(sizes) > 1:
        raise GenerateError(
            f"engine {manifest.engine!r} needs >= 1 camera, all the same size (got {sorted(sizes)})"
        )
    files: dict[str, Path] = {}
    formats = {a.name: a.format for a in manifest.assets}
    for obj in manifest.objects:
        if obj.asset is None:
            continue
        if not scene3d.is_mesh_asset(formats[obj.asset]):
            raise GenerateError(
                f"object {obj.name!r}: asset {obj.asset!r} format {formats[obj.asset]!r} is not "
                f"a mesh ({list(scene3d.MESH_ASSET_FORMATS)})"
            )
        src = sources[obj.asset]
        if src.is_dir():
            meshes = sorted(p for p in src.iterdir() if p.suffix.lstrip(".") == formats[obj.asset])
            if len(meshes) != 1:
                raise GenerateError(f"asset {obj.asset!r} dir must hold exactly one mesh file")
            src = meshes[0]
        files[obj.asset] = src
    try:
        scene = scene3d.build_scene3d(manifest, files, out / "world", generator=CONVERTER)
    except (MeshError, ValueError) as exc:
        raise GenerateError(f"3D scene compile failed: {exc}") from exc
    if manifest.engine == MUJOCO_ENGINE:
        (out / mujoco_scaffold.SCENE_XML).write_text(mujoco_scaffold.build_mjcf(scene))
        (out / "world" / "world.py").write_text(mujoco_scaffold.MUJOCO_WORLD_PY)
    else:
        (out / isaac_scaffold.SCENE_USDA).write_text(
            isaac_scaffold.build_usda(scene, out / "world")
        )
        (out / "world" / "world.py").write_text(isaac_scaffold.isaac_world_py(scene))
    return scene


# --------------------------------------------------------------------------- compile


def _prepare_out(out: Path, force: bool) -> None:
    if out.exists() and any(out.iterdir()):
        if not (force and (out / "world" / BUNDLE_RECORD).is_file()):
            raise GenerateError(
                f"{out} exists and is not empty" + ("" if force else " (use --force)")
            )
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)


def compile_scene_bundle(
    manifest_path: Path,
    out_dir: Path,
    *,
    build: bool = True,
    lint: bool = True,
    force: bool = False,
    engine: str | None = None,
) -> CompiledSceneResult:
    """Compile the bundle at `manifest_path` into a Chamber v0.3 task at `out_dir`.

    `engine` overrides the manifest's engine, so one bundle compiles for several engines
    (e.g. `mujoco@3.2` and `isaacsim@5.1`). Raises `GenerateError` (bad paths, unknown
    engine, missing world code, bad meshes, lint findings) or `pydantic.ValidationError`
    (invalid manifest). `force` replaces a task this compiler wrote.
    """
    from chamber.spec.engines import UnknownEngineError, resolve_engine_profile

    manifest_path = Path(manifest_path).resolve()
    manifest = load_scene_bundle(manifest_path)
    if engine is not None and engine != manifest.engine:
        manifest = SceneBundleManifest.model_validate(
            manifest.model_dump(mode="json") | {"engine": engine}
        )
    bundle_dir = manifest_path.parent
    out = Path(out_dir).resolve()
    if out == bundle_dir or bundle_dir.is_relative_to(out):
        raise GenerateError(f"--out {out} must not contain the bundle dir {bundle_dir}")
    try:
        resolve_engine_profile(manifest.engine)
    except UnknownEngineError as exc:
        raise GenerateError(str(exc)) from exc

    world_entry: str | None = None
    world_code: Path | None = None
    if manifest.kind == "world":
        if manifest.world_code_path is not None:
            world_code = _bundle_path(bundle_dir, manifest.world_code_path, "world_code_path")
            if not world_code.is_file():
                raise GenerateError(f"world_code_path {manifest.world_code_path!r} is not a file")
            world_entry = manifest.world_entry
            if world_entry is None or not world_entry.startswith("world/"):
                raise GenerateError(
                    "world_code_path needs a task-local world_entry `world/<path>.py:<Class>`"
                )
        elif manifest.scaffold_world:
            world_entry = SCAFFOLD_ENTRIES[manifest.engine]
        elif manifest.world_entry is None or manifest.world_entry.startswith("world/"):
            raise GenerateError(
                f"engine {manifest.engine!r} needs a `world_entry` (`kit:` / `pack:`) or a "
                f"`world_code_path`; a SceneWorld is only scaffolded for {list(SCAFFOLD_ENGINES)}"
            )
        else:
            world_entry = manifest.world_entry
    verify_src = (
        _bundle_path(bundle_dir, manifest.verify.script_path, "verify.script_path")
        if manifest.verify.script_path
        else None
    )
    solution_src = (
        _bundle_path(bundle_dir, manifest.solution_path, "solution_path")
        if manifest.solution_path
        else None
    )
    sources = {
        a.name: _bundle_path(bundle_dir, a.source_path, f"asset {a.name!r}")
        for a in manifest.assets
    }

    from chamber.format.runtime_spec import asset_mount_path

    _prepare_out(out, force)
    resolved: list[ResolvedBundleAsset] = []
    for asset in manifest.assets:
        src = sources[asset.name]
        task_path = None
        if asset.copy_into_task:
            rel = f"world/assets/{asset.name}/{asset.version}"
            dest = out / rel
            if src.is_dir():
                shutil.copytree(src, dest, symlinks=False)
            else:
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest / src.name)
            digest = content_sha256(dest)
            files = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
            task_path = rel
        else:
            digest, files = _hash_as_dir(src)
        resolved.append(
            ResolvedBundleAsset(
                name=asset.name,
                version=asset.version,
                format=asset.format,
                source_path=asset.source_path,
                sha256=digest,
                copy_into_task=asset.copy_into_task,
                task_path=task_path,
                mount_path=asset_mount_path(asset.name, asset.version),
                files=files,
            )
        )
    by_name = {a.name: a for a in resolved}

    import yaml

    (out / "world").mkdir(parents=True, exist_ok=True)
    if manifest.real3d:
        scene = _real3d_files(manifest, out, sources)
    else:
        scene = build_scene(manifest, by_name)
    header = f"# Generated by `chamber generate from-assets` ({CONVERTER}); see {BUNDLE_RECORD}.\n"
    (out / SCENE_PATH).write_text(
        header + yaml.safe_dump(scene, sort_keys=False, default_flow_style=None)
    )
    manifest_sha = file_sha256(manifest_path)
    record = {
        "generator": CONVERTER,
        "format": BUNDLE_FORMAT,
        "manifest_file": manifest_path.name,
        "manifest_sha256": manifest_sha,
        "task_name": manifest.task_name,
        "engine": manifest.engine,
        "world_entry": world_entry,
        "scaffolded_world": manifest.scaffold_world,
        "real3d": manifest.real3d,
        "collision": {
            o["name"]: o["mesh"] | {"bounds_xyz": o["bounds_xyz"], "pose": o["pose"]}
            for o in scene["objects"]
            if o.get("mesh")
        },
        "provenance": manifest.provenance.model_dump(mode="json"),
        "assets": [a.model_dump(mode="json") for a in resolved],
        "manifest": manifest.model_dump(mode="json"),
    }
    (out / "world" / BUNDLE_RECORD).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    if world_code is not None and world_entry is not None:
        target = out / world_entry.rpartition(":")[0]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(world_code, target)
    elif manifest.scaffold_world and not manifest.real3d:
        (out / "world" / "world.py").write_text(SCENE_WORLD_PY)

    (out / "verify").mkdir(exist_ok=True)
    if verify_src is not None:
        if not verify_src.is_file():
            raise GenerateError(f"verify.script_path {manifest.verify.script_path!r} is not a file")
        shutil.copy2(verify_src, out / "verify" / "checks.py")
    else:
        (out / "verify" / "checks.py").write_text(_checks_py(list(manifest.verify.reward_keys)))
    (out / "solution").mkdir(exist_ok=True)
    solve = out / "solution" / "solve.sh"
    if solution_src is not None:
        shutil.copy2(solution_src, solve)
    elif manifest.real3d and scene.get("goal", {}).get("rest_center_z") is not None:
        from chamber.generate.scene3d import solve_sh

        timeout = 300.0 if manifest.engine == ISAAC_ENGINE else 60.0
        solve.write_text(solve_sh(scene, ready_timeout_s=timeout))
    else:
        solve.write_text(SOLVE_SH)
    solve.chmod(0o755)
    (out / "instruction.md").write_text(_instruction(manifest))
    (out / "task.toml").write_text(tomli_w.dumps(task_toml(manifest, resolved, world_entry)))

    status = build_and_lint(out, build=build, lint=lint)
    result = CompiledSceneResult(
        task_dir=str(out),
        task_name=manifest.task_name,
        engine=manifest.engine,
        world_entry=world_entry,
        scaffolded_world=manifest.scaffold_world,
        real3d=manifest.real3d,
        manifest_sha256=manifest_sha,
        assets=resolved,
        **status,
    )
    if result.lint_ok is False:
        lines = [f"{f['rule']}: {f['message']}" for f in result.lint_findings]
        raise GenerateError(f"compiled task {out} does not lint clean:\n  " + "\n  ".join(lines))
    return result


__all__ = [
    "BUNDLE_FORMAT",
    "BUNDLE_RECORD",
    "CONVERTER",
    "DEFAULT_ENTRY",
    "BundleAsset",
    "BundleCamera",
    "BundleCapture",
    "BundleControl",
    "BundleEmbodiment",
    "BundleObject",
    "BundleResources",
    "BundleVerify",
    "CompiledSceneResult",
    "ISAAC_ENGINE",
    "MUJOCO_ENGINE",
    "REAL3D_ENGINES",
    "SCAFFOLD_ENTRIES",
    "ResolvedBundleAsset",
    "SceneBundleManifest",
    "SceneProvenance",
    "build_scene",
    "compile_scene_bundle",
    "engine_resources",
    "load_scene_bundle",
    "task_toml",
]
