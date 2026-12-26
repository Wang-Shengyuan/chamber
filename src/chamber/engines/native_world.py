"""`NativeWorld`: the shared runtime every chamber/0.4 world task runs on, with no pack.

A chamber/0.4 world task that omits `entry` runs on its engine manifest's `default_adapter`
(`chamber.engines.<engine>.native`), which is a thin subclass of one of:

* `NativeWorld` (a `VectorControlWorld`): one env, one `NativeBackend`.
* `NativeBatchedWorld` (a `BatchedWorldAdapter`): `num_envs` envs on one `BatchedBackend`
  (GPU-vectorized engines), with `NativeBatchedView` as its single-env world entry.

Both read `world/scene.yaml` (`NativeScene`):

```yaml
scene_file: scene.xml          # optional engine scene (MJCF / URDF / USD) next to scene.yaml
robot: franka_panda            # default: task.toml `robot`, else franka_panda
controller: osc_pose           # default: task.toml `controller`, else the robot's
control_freq: 20               # Hz (control_dt = 1 / control_freq); n_substeps: 10
physics: auto                  # auto | native (the real engine, required) | reference (NumPy)
instruction: Put the cube on the plate.
objects:                       # bodies: box half-extents, cylinder [radius, half height]
  cube: {shape: box, size: [0.02, 0.02, 0.02], pos: [0.0, 0.0, 0.42], rgba: [0.8, 0.2, 0.2, 1]}
  mug: {mesh: meshes/mug.obj, size: [0.04, 0.04, 0.05], quat: [1, 0, 0, 0]}  # textured mesh
  table: {aabb: [[-0.4, -0.4, 0.0], [0.4, 0.4, 0.4]], fixed: true}
regions:                       # AABB sites (or {site: <model site>} in scene_file)
  goal: {aabb: [[0.1, -0.05, 0.4], [0.2, 0.05, 0.5]]}
joints:                        # articulated scene joints (doors, knobs, buttons)
  door: {range: [0, 1.6], handle: [0.3, 0.0, 0.5], drive: [0, 1, 0]}
init_state: {ee: [0, 0, 0.6], gripper: 0.0, objects: {cube: {pos: [0, 0, 0.42]}}}
init_states: [...]             # seed-indexed (`init_states[seed % n]`), over init_state
randomization: {cube: {xy: 0.03}, door: {q: [0.0, 0.2]}}
cameras: {agentview: {pos: [1.0, 0.0, 1.2], lookat: [0, 0, 0.4], fovy: 45}}
lighting:                      # optional, engine-neutral (each engine maps what it supports)
  dome: {hdr: assets/studio.hdr, intensity: 1000.0}   # HDR dome / environment light
  lights: [{type: distant, intensity: 3000.0, direction: [0, 0, -1]}]
rendering: {exposure: 0.0, tone_mapping: aces, samples: 64, resolution: [640, 480]}
settle_steps: 50               # physics steps to settle the scene before the episode starts
triggers: [...]                # Tier 1 (chamber.spec.scene)
stages: [...]
success: on(cube, goal)
```

Every control step the world (1) applies the controller (`chamber.engines.controllers`)
through the backend, (2) applies the Tier-1 `triggers` (`SceneDecl.apply_triggers`),
(3) calls the optional Tier-2 `world/hooks.py` `on_step(sim)` (`load_hooks`,
`HookWorldView`), then (4) records each stage the first step it holds and tracks
`success`. The signed episode record carries `world_state` (`WORLD_STATE_KEY`),
`stages` (`STAGES_KEY`), `progress`, `success`, `physics_backend` and
`first_success_step`, so `chamber.runtime.verify_runner` grades a declarative task with no
`verify/checks.py`.

A backend is either the engine's real simulator (when it is installed and `physics` is not
`reference`) or `chamber.engines.reference.ReferenceBackend`, a deterministic NumPy
simulation of the same declarative scene with the same `WorldState` schema.
"""

import importlib.util
import math
import os
import random
import re
import sys
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Protocol, runtime_checkable

import numpy as np

from chamber.engines.controllers import ControlCommand, Controller, JointPos, make_controller
from chamber.engines.robots import RobotPreset, get_robot
from chamber.sdk.batched_world import BatchedToSingleView, EnvState, check_batch
from chamber.sdk.config import WorldConfig
from chamber.sdk.vector_world import VectorControlWorld
from chamber.sdk.world import InvalidActionError
from chamber.spec.scene import (
    STAGES_KEY,
    WORLD_STATE_KEY,
    SceneDecl,
    WorldState,
    evaluate,
    parse_scene_decl,
)
from chamber.spec.wire import TASK_WORLD_DIR_ENV

PHYSICS_MODES = ("auto", "native", "reference")
SHAPES = ("box", "cylinder", "sphere")
HOOKS_FILE = "hooks.py"
DEFAULT_ROBOT = "franka_panda"
DEFAULT_CONTROL_FREQ = 20.0
DEFAULT_SUBSTEPS = 10
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# Metric keys the world owns (a Tier-2 hook may not overwrite them).
RESERVED_METRICS = frozenset(
    {
        "success",
        "progress",
        WORLD_STATE_KEY,
        STAGES_KEY,
        "stage_names",
        "physics_backend",
        "first_success_step",
        "success_ever",
        "flags",
        "engine",
        "robot",
        "controller",
        "steps",
        "max_steps",
        "sim_time_s",
    }
)


class NativeSceneError(ValueError):
    """`world/scene.yaml` is malformed for a native world."""


# --------------------------------------------------------------------------- scene


def _floats(value: Any, n: int, where: str) -> tuple[float, ...]:
    if not isinstance(value, Sequence) or isinstance(value, str) or len(value) != n:
        raise NativeSceneError(f"{where} must be a list of {n} numbers, got {value!r}")
    try:
        out = tuple(float(v) for v in value)
    except (TypeError, ValueError):
        raise NativeSceneError(f"{where} must be numbers, got {value!r}") from None
    if not all(math.isfinite(v) for v in out):
        raise NativeSceneError(f"{where} must be finite, got {value!r}")
    return out


def _box(value: Any, where: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if not isinstance(value, Sequence) or len(value) != 2:
        raise NativeSceneError(f"{where} must be [[x0, y0, z0], [x1, y1, z1]], got {value!r}")
    lo, hi = _floats(value[0], 3, where), _floats(value[1], 3, where)
    if any(a > b for a, b in zip(lo, hi, strict=True)):
        raise NativeSceneError(f"{where}: lower corner {lo} is above the upper corner {hi}")
    return lo, hi


def _name(name: Any, where: str) -> str:
    if not isinstance(name, str) or not _IDENT.match(name):
        raise NativeSceneError(f"{where} name {name!r} must be an identifier")
    return name


def default_rgba(name: str) -> tuple[float, float, float, float]:
    """A stable colour per body name."""
    h = zlib.crc32(name.encode())
    return (
        0.25 + (h & 0xFF) / 400,
        0.25 + ((h >> 8) & 0xFF) / 400,
        0.25 + ((h >> 16) & 0xFF) / 400,
        1.0,
    )


@dataclass(frozen=True)
class ObjectDecl:
    """A body: box (`size` = half extents), cylinder (`[radius, half height]`) or sphere."""

    name: str
    shape: str = "box"
    size: tuple[float, ...] = (0.02, 0.02, 0.02)
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    fixed: bool = False
    rgba: tuple[float, float, float, float] = (0.6, 0.6, 0.6, 1.0)
    mass: float = 0.1
    visible: bool = True
    # A visual / collision mesh (relative to world/, or `asset:<name>/<path>`); `shape` +
    # `size` stay its bounding proxy for engines and the reference backend.
    mesh: str | None = None

    @property
    def half(self) -> tuple[float, float, float]:
        """Half extents of the body's axis-aligned box."""
        if self.shape == "box":
            return (self.size[0], self.size[1], self.size[2])
        if self.shape == "cylinder":
            return (self.size[0], self.size[0], self.size[1])
        return (self.size[0],) * 3

    @classmethod
    def parse(cls, name: str, data: Any) -> "ObjectDecl":
        where = f"objects.{name}"
        if not isinstance(data, Mapping):
            raise NativeSceneError(f"{where} must be a mapping")
        known = {"shape", "size", "pos", "quat", "fixed", "rgba", "mass", "visible", "aabb", "mesh"}
        unknown = sorted(set(data) - known)
        if unknown:
            raise NativeSceneError(f"{where}: unknown key(s) {unknown}")
        if "aabb" in data:
            lo, hi = _box(data["aabb"], f"{where}.aabb")
            shape = "box"
            size = tuple((b - a) / 2 for a, b in zip(lo, hi, strict=True))
            pos = tuple((a + b) / 2 for a, b in zip(lo, hi, strict=True))
        else:
            shape = str(data.get("shape", "box"))
            if shape not in SHAPES:
                raise NativeSceneError(f"{where}.shape must be one of {SHAPES}, got {shape!r}")
            n = {"box": 3, "cylinder": 2, "sphere": 1}[shape]
            size = _floats(data.get("size", [0.02] * n), n, f"{where}.size")
            half_z = size[2] if shape == "box" else size[1] if shape == "cylinder" else size[0]
            pos = _floats(data.get("pos", [0.0, 0.0, half_z]), 3, f"{where}.pos")
        if any(s <= 0 for s in size):
            raise NativeSceneError(f"{where}.size must be positive, got {size}")
        rgba = data.get("rgba")
        mesh = data.get("mesh")
        if mesh is not None:
            mesh = _mesh_path(mesh, f"{where}.mesh")
        quat = data.get("quat")
        quat = _floats(quat if quat is not None else [1, 0, 0, 0], 4, f"{where}.quat")
        if not any(quat):
            raise NativeSceneError(f"{where}.quat must be a non-zero quaternion (w, x, y, z)")
        return cls(
            name=name,
            shape=shape,
            size=tuple(size),
            pos=pos,  # type: ignore[arg-type]
            quat=quat,  # type: ignore[arg-type]
            fixed=bool(data.get("fixed", False)),
            rgba=_floats(rgba, 4, f"{where}.rgba") if rgba is not None else default_rgba(name),  # type: ignore[arg-type]
            mass=float(data.get("mass", 0.1)),
            visible=bool(data.get("visible", True)),
            mesh=mesh,
        )


def _mesh_path(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise NativeSceneError(f"{where} must be a path string, got {value!r}")
    rel = value[len("asset:") :] if value.startswith("asset:") else value
    if rel.startswith("/") or ".." in Path(rel).parts or "\\" in rel:
        raise NativeSceneError(f"{where} {value!r} must be relative (to world/ or an asset)")
    return value


def _options(value: Any, where: str) -> dict[str, Any]:
    """An optional engine-neutral options table (`lighting`, `rendering`)."""
    if value is None:
        return {}
    if not isinstance(value, Mapping) or not all(isinstance(k, str) for k in value):
        raise NativeSceneError(f"{where} must be a mapping with string keys")
    out = dict(value)
    for key in ("exposure", "intensity"):
        if key in out and not isinstance(out[key], int | float):
            raise NativeSceneError(f"{where}.{key} must be a number, got {out[key]!r}")
    if "tone_mapping" in out and not isinstance(out["tone_mapping"], str):
        raise NativeSceneError(f"{where}.tone_mapping must be a string")
    if "dome" in out:
        dome = out["dome"]
        if not isinstance(dome, Mapping):
            raise NativeSceneError(f"{where}.dome must be a mapping")
        if "hdr" in dome:
            _mesh_path(dome["hdr"], f"{where}.dome.hdr")
    if "lights" in out and (
        not isinstance(out["lights"], Sequence)
        or isinstance(out["lights"], str)
        or not all(isinstance(light, Mapping) for light in out["lights"])
    ):
        raise NativeSceneError(f"{where}.lights must be a list of mappings")
    return out


@dataclass(frozen=True)
class RegionDecl:
    """An AABB site (`aabb`, or `pos` + half `size`), or a named site of the scene file."""

    name: str
    lo: tuple[float, ...] | None = None
    hi: tuple[float, ...] | None = None
    site: str | None = None
    visible: bool = False
    rgba: tuple[float, float, float, float] = (0.3, 0.8, 0.3, 0.35)

    @classmethod
    def parse(cls, name: str, data: Any) -> "RegionDecl":
        where = f"regions.{name}"
        if not isinstance(data, Mapping):
            raise NativeSceneError(f"{where} must be a mapping")
        visible = bool(data.get("visible", False))
        rgba = data.get("rgba")
        extra = {"visible": visible}
        if rgba is not None:
            extra["rgba"] = _floats(rgba, 4, f"{where}.rgba")
        if "aabb" in data:
            lo, hi = _box(data["aabb"], f"{where}.aabb")
            return cls(name, lo, hi, **extra)
        if "pos" in data:
            pos = _floats(data["pos"], 3, f"{where}.pos")
            half = _floats(data.get("size", [0.05, 0.05, 0.05]), 3, f"{where}.size")
            lo = tuple(p - h for p, h in zip(pos, half, strict=True))
            hi = tuple(p + h for p, h in zip(pos, half, strict=True))
            return cls(name, lo, hi, **extra)
        if "site" in data:
            return cls(name, site=str(data["site"]), **extra)
        raise NativeSceneError(f"{where} needs `aabb`, `pos` + `size` or `site`")

    @property
    def center(self) -> tuple[float, ...] | None:
        if self.lo is None or self.hi is None:
            return None
        return tuple((a + b) / 2 for a, b in zip(self.lo, self.hi, strict=True))


@dataclass(frozen=True)
class JointDecl:
    """An articulated scene joint (door, drawer, knob, button).

    The reference backend actuates it when the end effector is within `reach` of `handle`:
    `q += gain * (EE motion . drive)`, clipped to `range`; `spring` joints relax to the
    lower end when released (buttons). `joint` names the joint in the scene file.
    """

    name: str
    range: tuple[float, float] = (0.0, 1.0)
    q: float = 0.0
    handle: tuple[float, float, float] | None = None
    drive: tuple[float, float, float] = (1.0, 0.0, 0.0)
    gain: float | None = None
    reach: float = 0.06
    spring: bool = False
    joint: str | None = None

    @classmethod
    def parse(cls, name: str, data: Any) -> "JointDecl":
        where = f"joints.{name}"
        if not isinstance(data, Mapping):
            raise NativeSceneError(f"{where} must be a mapping")
        rng = _floats(data.get("range", [0.0, 1.0]), 2, f"{where}.range")
        if rng[0] >= rng[1]:
            raise NativeSceneError(f"{where}.range must be increasing, got {rng}")
        drive = np.asarray(_floats(data.get("drive", [1, 0, 0]), 3, f"{where}.drive"))
        norm = float(np.linalg.norm(drive))
        if norm == 0:
            raise NativeSceneError(f"{where}.drive must be non-zero")
        handle = data.get("handle")
        return cls(
            name=name,
            range=(rng[0], rng[1]),
            q=float(data.get("q", rng[0])),
            handle=_floats(handle, 3, f"{where}.handle") if handle is not None else None,  # type: ignore[arg-type]
            drive=tuple(float(d) for d in drive / norm),  # type: ignore[arg-type]
            gain=float(data["gain"]) if "gain" in data else None,
            reach=float(data.get("reach", 0.06)),
            spring=bool(data.get("spring", False)),
            joint=str(data["joint"]) if "joint" in data else None,
        )

    @property
    def effective_gain(self) -> float:
        """Joint units per metre of EE motion along `drive` (default: a 10 cm full stroke)."""
        return self.gain if self.gain is not None else (self.range[1] - self.range[0]) / 0.1


@dataclass(frozen=True)
class CameraDecl:
    name: str
    pos: tuple[float, float, float] | None = None
    lookat: tuple[float, float, float] | None = None
    fovy: float = 45.0
    follow: str | None = None  # e.g. `robot0_eef`: an eye-in-hand camera.


@dataclass(frozen=True)
class EpisodeInit:
    """One episode's initial state (seeded), shared by every backend."""

    seed: int
    objects: Mapping[str, tuple[tuple[float, ...], tuple[float, ...]]]
    joints: Mapping[str, float]
    ee: tuple[tuple[tuple[float, ...], tuple[float, ...], float], ...]
    base: tuple[float, float, float] = (0.0, 0.0, 0.0)
    torso: float = 0.0
    robot_joints: tuple[float, ...] | None = None
    qpos: tuple[float, ...] | None = None
    qvel: tuple[float, ...] | None = None


_SCENE_KEYS = {
    "scene_file",
    "robot",
    "controller",
    "controller_params",
    "control_freq",
    "n_substeps",
    "physics",
    "instruction",
    "world_id",
    "objects",
    "bodies",
    "regions",
    "joints",
    "init_state",
    "init_states",
    "randomization",
    "cameras",
    "workspace",
    "triggers",
    "stages",
    "success",
    "lighting",
    "rendering",
    "settle_steps",
}


@dataclass(frozen=True)
class NativeScene:
    """The parsed `world/scene.yaml` of a native world (see the module docstring).

    Keys outside the native schema are kept in `raw` for engine-specific backends.
    """

    raw: Mapping[str, Any]
    decl: SceneDecl
    robot: RobotPreset
    controller: str
    controller_params: Mapping[str, Any]
    control_freq: float
    n_substeps: int
    physics: str
    objects: tuple[ObjectDecl, ...]
    regions: tuple[RegionDecl, ...]
    joints: tuple[JointDecl, ...]
    cameras: Mapping[str, CameraDecl]
    scene_file: Path | None
    world_dir: Path | None
    instruction: str | None
    world_id: str | None
    workspace: tuple[np.ndarray, np.ndarray]
    tracked_bodies: tuple[str, ...] = ()
    init_state: Mapping[str, Any] = field(default_factory=dict)
    init_states: tuple[Mapping[str, Any], ...] = ()
    randomization: Mapping[str, Any] = field(default_factory=dict)
    # Optional render fidelity, engine-neutral: HDR dome / lights, exposure, tone mapping.
    lighting: Mapping[str, Any] = field(default_factory=dict)
    rendering: Mapping[str, Any] = field(default_factory=dict)
    settle_steps: int = 0

    @property
    def control_dt(self) -> float:
        return 1.0 / self.control_freq

    def object(self, name: str) -> ObjectDecl | None:
        return next((o for o in self.objects if o.name == name), None)

    @classmethod
    def from_config(cls, config: WorldConfig) -> "NativeScene":
        data = config.scene()
        return cls.parse(
            data,
            world_dir=config.scene_dir,
            robot=getattr(config, "robot", None),
            controller=getattr(config, "controller", None),
        )

    @classmethod
    def parse(
        cls,
        data: Mapping[str, Any],
        *,
        world_dir: Path | None = None,
        robot: str | None = None,
        controller: str | None = None,
    ) -> "NativeScene":
        if not isinstance(data, Mapping):
            raise NativeSceneError("world/scene.yaml must be a mapping")
        unknown = sorted(set(data) - _SCENE_KEYS)
        if unknown:
            raise NativeSceneError(
                f"world/scene.yaml: unknown key(s) {unknown}; native keys: {sorted(_SCENE_KEYS)}"
            )
        decl = parse_scene_decl(data)
        try:
            preset = get_robot(data.get("robot") or robot, DEFAULT_ROBOT)
        except (KeyError, ValueError) as exc:
            raise NativeSceneError(str(exc)) from None
        ctrl = data.get("controller") or controller or preset.default_controller
        physics = str(data.get("physics", "auto"))
        if physics not in PHYSICS_MODES:
            raise NativeSceneError(f"physics must be one of {PHYSICS_MODES}, got {physics!r}")
        freq = float(data.get("control_freq", DEFAULT_CONTROL_FREQ))
        if not freq > 0:
            raise NativeSceneError(f"control_freq must be positive, got {freq}")
        objects = tuple(
            ObjectDecl.parse(_name(n, "objects"), v) for n, v in (data.get("objects") or {}).items()
        )
        regions = tuple(
            RegionDecl.parse(_name(n, "regions"), v) for n, v in (data.get("regions") or {}).items()
        )
        joints = tuple(
            JointDecl.parse(_name(n, "joints"), v) for n, v in (data.get("joints") or {}).items()
        )
        names = [o.name for o in objects] + [r.name for r in regions]
        dups = sorted({n for n in names if names.count(n) > 1})
        if dups:
            raise NativeSceneError(f"objects and regions share name(s) {dups}")
        cameras = {}
        for name, cam in (data.get("cameras") or {}).items():
            cam = cam or {}
            cameras[str(name)] = CameraDecl(
                name=str(name),
                pos=_floats(cam["pos"], 3, f"cameras.{name}.pos") if "pos" in cam else None,  # type: ignore[arg-type]
                lookat=_floats(cam["lookat"], 3, f"cameras.{name}.lookat")
                if "lookat" in cam
                else None,  # type: ignore[arg-type]
                fovy=float(cam.get("fovy", 45.0)),
                follow=cam.get("follow"),
            )
        scene_file = None
        if data.get("scene_file"):
            rel = str(data["scene_file"])
            if rel.startswith("/") or ".." in Path(rel).parts:
                raise NativeSceneError(f"scene_file {rel!r} must be relative to world/")
            scene_file = (world_dir / rel) if world_dir is not None else Path(rel)
        init_states = data.get("init_states") or ()
        if not isinstance(init_states, Sequence) or isinstance(init_states, str):
            raise NativeSceneError("init_states must be a list of init states")
        bodies = data.get("bodies") or ()
        settle = data.get("settle_steps", 0)
        if isinstance(settle, bool) or not isinstance(settle, int) or settle < 0:
            raise NativeSceneError(f"settle_steps must be a non-negative integer, got {settle!r}")
        workspace = (
            _box(data["workspace"], "workspace")
            if "workspace" in data
            else _default_workspace(objects, regions)
        )
        return cls(
            raw=dict(data),
            decl=decl,
            robot=preset,
            controller=str(ctrl),
            controller_params=dict(data.get("controller_params") or {}),
            control_freq=freq,
            n_substeps=int(data.get("n_substeps", DEFAULT_SUBSTEPS)),
            physics=physics,
            objects=objects,
            regions=regions,
            joints=joints,
            cameras=cameras,
            scene_file=scene_file,
            world_dir=world_dir,
            instruction=data.get("instruction"),
            world_id=data.get("world_id"),
            workspace=(np.asarray(workspace[0], float), np.asarray(workspace[1], float)),
            tracked_bodies=tuple(str(b) for b in bodies),
            init_state=dict(data.get("init_state") or {}),
            init_states=tuple(dict(s) for s in init_states),
            randomization=dict(data.get("randomization") or {}),
            lighting=_options(data.get("lighting"), "lighting"),
            rendering=_options(data.get("rendering"), "rendering"),
            settle_steps=settle,
        )

    # ------------------------------------------------------------------ episodes

    def support_top(self, xy: Sequence[float], below: float = math.inf) -> float:
        """The highest fixed-object top under `xy` (at or below `below`), else 0."""
        top = 0.0
        for obj in self.objects:
            if not obj.fixed:
                continue
            h = obj.half
            if abs(xy[0] - obj.pos[0]) <= h[0] and abs(xy[1] - obj.pos[1]) <= h[1]:
                t = obj.pos[2] + h[2]
                if t <= below + 1e-9:
                    top = max(top, t)
        return top

    def _default_ee(self) -> list[tuple[float, ...]]:
        movable = [o for o in self.objects if not o.fixed] or list(self.objects)
        if movable:
            cx = float(np.mean([o.pos[0] for o in movable]))
            cy = float(np.mean([o.pos[1] for o in movable]))
            top = max(o.pos[2] + o.half[2] for o in movable)
        else:
            cx, cy, top = 0.0, 0.0, 0.0
        if self.robot.pusher:
            r = self.robot.ee_radius
            x0 = min((o.pos[0] - o.half[0] for o in movable), default=0.0) - 3 * r
            return [(x0, cy, self.support_top((x0, cy)) + r)]
        if self.robot.num_arms == 2:
            return [(cx, cy + 0.25, top + 0.15), (cx, cy - 0.25, top + 0.15)]
        return [(cx, cy, top + 0.15)] * max(1, self.robot.num_arms)

    def episode_init(self, seed: int) -> EpisodeInit:
        """The seeded initial state: `init_state`, `init_states[seed % n]`, `randomization`."""
        state: dict[str, Any] = dict(self.init_state)
        if self.init_states:
            chosen = self.init_states[int(seed) % len(self.init_states)]
            for key, value in chosen.items():
                if isinstance(value, Mapping) and isinstance(state.get(key), Mapping):
                    state[key] = {**state[key], **value}
                else:
                    state[key] = value
        rng = random.Random(int(seed))
        objects: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {}
        init_objs = state.get("objects") or {}
        for obj in self.objects:
            spec = init_objs.get(obj.name) or {}
            pos = (
                list(_floats(spec["pos"], 3, f"init_state.objects.{obj.name}.pos"))
                if "pos" in spec
                else list(obj.pos)
            )
            quat = (
                _floats(spec["quat"], 4, f"init_state.objects.{obj.name}.quat")
                if "quat" in spec
                else obj.quat
            )
            rand = self.randomization.get(obj.name) or {}
            if rand:
                xy = float(rand.get("xy", 0.0))
                pos[0] += rng.uniform(-xy, xy)
                pos[1] += rng.uniform(-xy, xy)
                if "pos" in rand:
                    lo, hi = _box(rand["pos"], f"randomization.{obj.name}.pos")
                    for i in range(3):
                        pos[i] += rng.uniform(lo[i], hi[i])
            objects[obj.name] = (tuple(pos), tuple(quat))
        joints: dict[str, float] = {}
        init_joints = state.get("joints") or {}
        for joint in self.joints:
            q = float(init_joints.get(joint.name, joint.q))
            rand = self.randomization.get(joint.name) or {}
            if "q" in rand:
                lo, hi = _floats(rand["q"], 2, f"randomization.{joint.name}.q")
                q = rng.uniform(lo, hi)
            joints[joint.name] = float(np.clip(q, *joint.range))
        ee_raw = state.get("ee")
        if ee_raw is None:
            ee_pos = self._default_ee()
        elif isinstance(ee_raw[0], Sequence):
            ee_pos = [_floats(p, 3, "init_state.ee") for p in ee_raw]
        else:
            ee_pos = [_floats(ee_raw, 3, "init_state.ee")]
        n_arms = max(1, self.robot.num_arms)
        if len(ee_pos) != n_arms:
            raise NativeSceneError(
                f"init_state.ee needs {n_arms} position(s) for {self.robot.name}"
            )
        quat = _floats(state.get("ee_quat", [0.0, 1.0, 0.0, 0.0]), 4, "init_state.ee_quat")
        if self.robot.pusher:
            quat = (1.0, 0.0, 0.0, 0.0)
        gripper = float(state.get("gripper", 0.0))
        robot_joints = (
            state.get("robot_joints")
            or self.robot.joint_home
            or tuple(q for arm in self.robot.arms for q in arm.home_qpos)
            or None
        )
        return EpisodeInit(
            seed=int(seed),
            objects=objects,
            joints=joints,
            ee=tuple((tuple(p), quat, gripper) for p in ee_pos),
            base=_floats(state.get("base", [0.0, 0.0, 0.0]), 3, "init_state.base"),  # type: ignore[arg-type]
            torso=float(state.get("torso", 0.0)),
            robot_joints=tuple(float(v) for v in robot_joints) if robot_joints else None,
            qpos=tuple(float(v) for v in state["qpos"]) if "qpos" in state else None,
            qvel=tuple(float(v) for v in state["qvel"]) if "qvel" in state else None,
        )


def _default_workspace(
    objects: Sequence[ObjectDecl], regions: Sequence[RegionDecl]
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    lows, highs = [], []
    for obj in objects:
        lows.append([p - h for p, h in zip(obj.pos, obj.half, strict=True)])
        highs.append([p + h for p, h in zip(obj.pos, obj.half, strict=True)])
    for region in regions:
        if region.lo is not None and region.hi is not None:
            lows.append(list(region.lo))
            highs.append(list(region.hi))
    if not lows:
        return (-1.0, -1.0, 0.0), (1.0, 1.0, 1.5)
    lo, hi = np.min(lows, axis=0), np.max(highs, axis=0)
    return (lo[0] - 0.4, lo[1] - 0.4, 0.0), (hi[0] + 0.4, hi[1] + 0.4, hi[2] + 0.6)


# --------------------------------------------------------------------------- backends


@runtime_checkable
class NativeBackend(Protocol):
    """One env of a native world on one simulator.

    `state()` is a `WorldState` dict (`bodies` with `pos` / `quat` / `aabb`, `joints` with
    `q` / `range`, `grasped`); the world adds `flags` and `init_pos`.
    """

    name: str

    def prewarm(self) -> None: ...

    def reset(self, init: EpisodeInit) -> None: ...

    def apply(self, command: ControlCommand) -> None:
        """Advance one control step (`n_substeps` physics steps)."""
        ...

    def state(self) -> dict[str, Any]: ...

    def proprio(self) -> dict[str, Any]: ...

    def render(self, camera: str, hw: tuple[int, int]) -> np.ndarray: ...

    def close(self) -> None: ...


@runtime_checkable
class BatchedBackend(Protocol):
    """`num_envs` envs of a native world on one (vectorized) simulator."""

    name: str
    num_envs: int

    def prewarm(self) -> None: ...

    def reset(self, env_ids: Sequence[int], inits: Sequence[EpisodeInit]) -> None: ...

    def apply(self, commands: Sequence[ControlCommand | None]) -> None:
        """One control step; `None` envs hold (a lockstep engine still advances them)."""
        ...

    def state(self, env: int) -> dict[str, Any]: ...

    def proprio(self, env: int) -> dict[str, Any]: ...

    def render(self, env: int, camera: str, hw: tuple[int, int]) -> np.ndarray: ...

    def close(self) -> None: ...


class BackendBatch:
    """N single-env `NativeBackend`s as one `BatchedBackend` (the reference vectorization)."""

    def __init__(self, backends: Sequence[NativeBackend]) -> None:
        if not backends:
            raise ValueError("BackendBatch needs at least one backend")
        self.backends = list(backends)
        self.name = self.backends[0].name
        self.num_envs = len(self.backends)

    def prewarm(self) -> None:
        for backend in self.backends:
            backend.prewarm()

    def reset(self, env_ids: Sequence[int], inits: Sequence[EpisodeInit]) -> None:
        for env, init in zip(env_ids, inits, strict=True):
            self.backends[env].reset(init)

    def apply(self, commands: Sequence[ControlCommand | None]) -> None:
        for backend, command in zip(self.backends, commands, strict=True):
            if command is not None:
                backend.apply(command)

    def state(self, env: int) -> dict[str, Any]:
        return self.backends[env].state()

    def proprio(self, env: int) -> dict[str, Any]:
        return self.backends[env].proprio()

    def render(self, env: int, camera: str, hw: tuple[int, int]) -> np.ndarray:
        return self.backends[env].render(camera, hw)

    def close(self) -> None:
        for backend in self.backends:
            backend.close()


class BatchEnvBackend:
    """Env `env` of a `BatchedBackend` as a single-env `NativeBackend` (engines whose real
    driver is batched, e.g. `RigidBatchBackend`, behind a single-env `NativeWorld`)."""

    def __init__(self, batch: BatchedBackend, env: int = 0) -> None:
        self.batch = batch
        self.env = int(env)
        self.name = batch.name

    def prewarm(self) -> None:
        self.batch.prewarm()

    def reset(self, init: EpisodeInit) -> None:
        self.batch.reset([self.env], [init])

    def apply(self, command: ControlCommand) -> None:
        commands: list[ControlCommand | None] = [None] * self.batch.num_envs
        commands[self.env] = command
        self.batch.apply(commands)

    def state(self) -> dict[str, Any]:
        return self.batch.state(self.env)

    def proprio(self) -> dict[str, Any]:
        return self.batch.proprio(self.env)

    def render(self, camera: str, hw: tuple[int, int]) -> np.ndarray:
        return self.batch.render(self.env, camera, hw)

    def close(self) -> None:
        self.batch.close()


def choose_physics(physics: str, module: str | None) -> str:
    """`native` or `reference` for a scene's `physics` and the engine's Python module."""
    if physics == "reference" or module is None:
        return "reference"
    available = importlib.util.find_spec(module) is not None
    if physics == "native" and not available:
        raise RuntimeError(f"scene physics = 'native' needs the {module!r} module installed")
    return "native" if available else "reference"


# --------------------------------------------------------------------------- Tier-2 hooks


class HookError(PermissionError):
    """A task-local `world/hooks.py` is refused (agent-writable or outside world/)."""


@dataclass
class Hooks:
    """The optional `on_reset(sim)` / `on_step(sim)` of a task's `world/hooks.py`."""

    path: Path
    on_reset: Callable[[Any], Any] | None = None
    on_step: Callable[[Any], Any] | None = None


def _under(path: Path, roots: Sequence[str]) -> bool:
    text = os.path.normpath(str(path))
    return any(text == r or text.startswith(r.rstrip("/") + "/") for r in roots)


def load_hooks(world_dir: Path | None, environ: Mapping[str, str] | None = None) -> Hooks | None:
    """Import `<world_dir>/hooks.py` (None when there is none).

    Only the task's read-only world dir qualifies: it must be `$CHAMBER_TASK_WORLD_DIR`
    when that is set, neither it nor the resolved file may be under an agent-writable root
    (`chamber.runtime.world_main.untrusted_roots`), and the file must not be a symlink. The
    module is imported from its path (no `sys.path` change, no byte-code written).
    """
    from chamber.runtime.world_main import untrusted_roots

    if world_dir is None:
        return None
    env = os.environ if environ is None else environ
    path = Path(world_dir) / HOOKS_FILE
    if not path.exists() and not path.is_symlink():
        return None
    task_dir = env.get(TASK_WORLD_DIR_ENV)
    if task_dir and Path(task_dir).resolve() != Path(world_dir).resolve():
        raise HookError(f"{path}: hooks load only from ${TASK_WORLD_DIR_ENV} ({task_dir})")
    roots = untrusted_roots(dict(env))
    resolved = path.resolve()
    for candidate in (Path(world_dir), Path(world_dir).resolve(), path, resolved):
        if _under(candidate, roots):
            raise HookError(f"{path}: refusing hooks from an agent-writable dir ({candidate})")
    if path.is_symlink() or resolved.parent != Path(world_dir).resolve():
        raise HookError(f"{path}: hooks must be a regular file inside world/")
    module_name = f"chamber_task_hooks_{zlib.crc32(str(resolved).encode()):08x}"
    spec = importlib.util.spec_from_file_location(module_name, resolved)
    if spec is None or spec.loader is None:
        raise HookError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    hooks = Hooks(
        path=resolved,
        on_reset=getattr(module, "on_reset", None),
        on_step=getattr(module, "on_step", None),
    )
    for name in ("on_reset", "on_step"):
        fn = getattr(hooks, name)
        if fn is not None and not callable(fn):
            raise HookError(f"{path}: {name} must be a function")
    return hooks


class HookWorldView:
    """What a Tier-2 hook sees (`sim`): the world state and a few writes, nothing else."""

    def __init__(self, episode: "EpisodeTracker") -> None:
        self._episode = episode

    @property
    def state(self) -> WorldState:
        """The current world state (flags included) with the standard predicates."""
        return WorldState.from_dict(self._episode.state_dict())

    @property
    def flags(self) -> dict[str, bool]:
        return dict(self._episode.flags)

    @property
    def step(self) -> int:
        return self._episode.step

    @property
    def seed(self) -> int:
        return self._episode.seed

    def holds(self, predicate: Any) -> bool:
        return self.state.holds(predicate)

    def set_flag(self, name: str, value: bool = True) -> None:
        if not isinstance(name, str) or not _IDENT.match(name):
            raise ValueError(f"flag name {name!r} must be an identifier")
        self._episode.flags[name] = bool(value)

    def set_metric(self, name: str, value: float | int | bool | str) -> None:
        """A trusted metric of the episode record (the world's own keys are reserved)."""
        if not isinstance(name, str) or not _IDENT.match(name) or name in RESERVED_METRICS:
            raise ValueError(f"metric name {name!r} is not an identifier or is reserved")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"metric {name} must be finite")
        if not isinstance(value, bool | int | float | str):
            raise ValueError(f"metric {name} must be a number, bool or string")
        self._episode.hook_metrics[name] = value


# --------------------------------------------------------------------------- episodes


def _round(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, list | tuple):
        return [_round(v) for v in value]
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    if isinstance(value, np.floating):
        return round(float(value), 6)
    if isinstance(value, np.ndarray):
        return _round(value.tolist())
    return value


class EpisodeTracker:
    """One env's declarative mechanics: flags (triggers + hooks), stage history, success."""

    def __init__(self, decl: SceneDecl, hooks: Hooks | None = None) -> None:
        self.decl = decl
        self.hooks = hooks
        self.view = HookWorldView(self)
        self.seed = 0
        self.step = 0
        self.flags: dict[str, bool] = {}
        self.history: dict[str, int] = {}
        self.hook_metrics: dict[str, Any] = {}
        self.success = False
        self.success_ever = False
        self.first_success_step: int | None = None
        self._raw: dict[str, Any] = {}
        self._init_pos: dict[str, Any] = {}

    def start(self, seed: int, raw: dict[str, Any]) -> None:
        self.seed, self.step = int(seed), 0
        self.flags = dict.fromkeys(sorted(self.decl.flags_set()), False)
        self.history, self.hook_metrics = {}, {}
        self.success, self.success_ever, self.first_success_step = False, False, None
        self._raw = raw
        self._init_pos = {
            name: body.get("pos")
            for name, body in (raw.get("bodies") or {}).items()
            if isinstance(body, Mapping) and body.get("pos") is not None
        }
        if self.hooks is not None and self.hooks.on_reset is not None:
            self.hooks.on_reset(self.view)
        self._evaluate()

    def advance(self, step: int, raw: dict[str, Any]) -> None:
        self.step, self._raw = int(step), raw
        if self.decl.triggers:
            self.flags = self.decl.apply_triggers(self.world_state(), self.flags)
        if self.hooks is not None and self.hooks.on_step is not None:
            self.hooks.on_step(self.view)
        self._evaluate()

    def state_dict(self) -> dict[str, Any]:
        bodies = {}
        for name, body in (self._raw.get("bodies") or {}).items():
            body = dict(body)
            if "init_pos" not in body and name in self._init_pos:
                body["init_pos"] = self._init_pos[name]
            bodies[name] = body
        return {
            "bodies": bodies,
            "joints": dict(self._raw.get("joints") or {}),
            "flags": dict(self.flags),
            "grasped": sorted(self._raw.get("grasped") or []),
        }

    def world_state(self) -> WorldState:
        return WorldState.from_dict(self.state_dict())

    def _evaluate(self) -> None:
        state = self.world_state()
        for stage in self.decl.stages:
            if stage.name not in self.history and evaluate(stage.when, state):
                self.history[stage.name] = self.step
        if self.decl.success is not None:
            self.success = evaluate(self.decl.success, state)
        elif "success" in self.hook_metrics:
            self.success = bool(float(self.hook_metrics["success"]) >= 1.0)
        elif self.decl.stages:
            self.success = len(self.history) == len(self.decl.stages)
        else:
            self.success = False
        if self.success and not self.success_ever:
            self.success_ever, self.first_success_step = True, self.step

    @property
    def progress(self) -> float:
        if self.success:
            return 1.0
        if not self.decl.stages:
            return 0.0
        return len(self.history) / len(self.decl.stages)

    def metrics(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            **{k: v for k, v in self.hook_metrics.items() if k != "success"},
            "success": 1.0 if self.success else 0.0,
            "progress": round(self.progress, 6),
            WORLD_STATE_KEY: _round(self.state_dict()),
            STAGES_KEY: dict(self.history),
            "stage_names": [s.name for s in self.decl.stages],
            "flags": dict(self.flags),
            "success_ever": self.success_ever,
            "first_success_step": self.first_success_step,
        }
        return out


class LazyFrames(Mapping[str, Any]):
    """Camera frames rendered on first access (observing renders only what is asked)."""

    def __init__(self, cameras: Sequence[str], render: Callable[[str], Any]) -> None:
        self._cameras = tuple(cameras)
        self._render = render
        self._cache: dict[str, Any] = {}

    def __getitem__(self, camera: str) -> Any:
        if camera not in self._cameras:
            raise KeyError(camera)
        if camera not in self._cache:
            self._cache[camera] = self._render(camera)
        return self._cache[camera]

    def __iter__(self) -> Iterator[str]:
        return iter(self._cameras)

    def __len__(self) -> int:
        return len(self._cameras)


# --------------------------------------------------------------------------- task


@dataclass
class NativeTask:
    """Everything a native world derives from its config: scene, robot, controller, hooks."""

    config: WorldConfig
    scene: NativeScene
    controller: Controller
    engine: str
    hooks: Hooks | None = None

    @classmethod
    def from_config(cls, config: WorldConfig, engine: str) -> "NativeTask":
        scene = NativeScene.from_config(config)
        try:
            controller = make_controller(scene.controller, scene.robot, scene.controller_params)
        except ValueError as exc:
            raise NativeSceneError(str(exc)) from None
        return cls(config, scene, controller, engine, load_hooks(scene.world_dir))

    @property
    def robot(self) -> RobotPreset:
        return self.scene.robot

    @property
    def control_dt(self) -> float:
        return self.scene.control_dt

    @property
    def joint_names(self) -> tuple[str, ...]:
        """Joints driven in joint space: the `joint_pos` action order, else the robot's."""
        if isinstance(self.controller, JointPos):
            return self.controller.action_names
        return self.robot.joints

    @property
    def world_id(self) -> str:
        name = self.scene.world_id or getattr(self.config, "task_name", None)
        if name:
            return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(name)).strip("-") or f"{self.engine}-native"
        return f"{self.engine}-native"

    @property
    def task_text(self) -> str:
        text = self.scene.instruction or getattr(self.config, "instruction", None)
        if text:
            return str(text)
        if self.scene.decl.success is not None:
            return f"Make this hold: {self.scene.decl.success}."
        return "Complete the task shown in the cameras."

    def base_metrics(self, backend_name: str) -> dict[str, Any]:
        return {
            "physics_backend": backend_name,
            "engine": self.engine,
            "robot": self.robot.name,
            "controller": self.controller.name,
        }

    def parse(self, action: Sequence[float]) -> ControlCommand:
        try:
            return self.controller.parse(action)
        except ValueError as exc:
            raise InvalidActionError(str(exc)) from None


def reference_backend(task: NativeTask) -> NativeBackend:
    from chamber.engines.reference import ReferenceBackend

    return ReferenceBackend(task)


class NativeWorld(VectorControlWorld):
    """A chamber/0.4 world on one engine, configured by `world/scene.yaml` (single env).

    An engine subclass sets `engine`, `native_module` (the simulator's Python module) and
    implements `native_backend()`; without the module (or with `physics: reference`) the
    world runs on the deterministic reference backend.
    """

    engine: ClassVar[str] = "native"
    native_module: ClassVar[str | None] = None

    def __init__(self, config: WorldConfig, **kwargs: Any) -> None:
        self.task = NativeTask.from_config(config, self.engine)
        self.action_dim = self.task.controller.action_dim
        self.action_names = self.task.controller.action_names
        super().__init__(config, **kwargs)

    @property
    def world_id(self) -> str:
        return self.task.world_id

    @property
    def task_text(self) -> str:
        return self.task.task_text

    @property
    def control_dt(self) -> float:
        return self.task.control_dt

    def native_backend(self) -> NativeBackend:
        raise NotImplementedError(f"{type(self).__name__} has no native {self.engine} backend")

    def make_backend(self) -> NativeBackend:
        if choose_physics(self.task.scene.physics, self.native_module) == "native":
            return self.native_backend()
        return reference_backend(self.task)

    @property
    def diagnostics(self) -> dict[str, Any]:
        return {"physics_backend": self.backend.name, "robot": self.task.robot.name}

    def _setup(self) -> None:
        self.backend = self.make_backend()
        self.backend.prewarm()
        self.episode = EpisodeTracker(self.task.scene.decl, self.task.hooks)
        self._frame_cache: LazyFrames | None = None

    def _load(self, seed: int) -> None:
        self.backend.reset(self.task.scene.episode_init(seed))
        self._frame_cache = None
        self.episode.start(seed, self.backend.state())

    def _control(self, action: list[float]) -> None:
        self.backend.apply(self.task.parse(action))
        self._frame_cache = None

    def _after_control(self) -> None:
        self.episode.advance(self.step, self.backend.state())

    def _frames(self) -> dict[str, Any]:
        if self._frame_cache is None:
            self._frame_cache = LazyFrames(
                self.config.cameras, lambda cam: self.backend.render(cam, self.config.hw(cam))
            )
        return self._frame_cache  # type: ignore[return-value]

    def _proprio(self) -> dict[str, Any]:
        return _round(self.backend.proprio())

    def _metrics(self) -> dict[str, Any]:
        return {**self.task.base_metrics(self.backend.name), **self.episode.metrics()}

    def close(self) -> None:
        self.backend.close()


class NativeBatchedWorld:
    """`num_envs` envs of a native world in lockstep (`chamber.sdk.BatchedWorldAdapter`).

    A vectorized engine subclass implements `native_backend(num_envs)`; the reference
    vectorization is `BackendBatch` of reference backends.
    """

    engine: ClassVar[str] = "native"
    native_module: ClassVar[str | None] = None
    action_low = -1.0
    action_high = 1.0

    def __init__(
        self, config: WorldConfig, *, num_envs: int = 1, backend: BatchedBackend | None = None
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be >= 1")
        self.config = config
        self.task = NativeTask.from_config(config, self.engine)
        self.action_dim = self.task.controller.action_dim
        self.action_names = self.task.controller.action_names
        self.world_id = self.task.world_id
        self.task_text = self.task.task_text
        self.control_dt = self.task.control_dt
        self._n = int(num_envs)
        self.backend = backend or self.make_backend(self._n)
        if self.backend.num_envs != self._n:
            raise ValueError(f"backend has {self.backend.num_envs} envs, not {self._n}")
        self.episodes = [
            EpisodeTracker(self.task.scene.decl, self.task.hooks) for _ in range(self._n)
        ]
        self._steps = [0] * self._n
        self._prewarmed = False

    @property
    def num_envs(self) -> int:
        return self._n

    def native_backend(self, num_envs: int) -> BatchedBackend:
        raise NotImplementedError(f"{type(self).__name__} has no native {self.engine} backend")

    def make_backend(self, num_envs: int) -> BatchedBackend:
        if choose_physics(self.task.scene.physics, self.native_module) == "native":
            return self.native_backend(num_envs)
        return BackendBatch([reference_backend(self.task) for _ in range(num_envs)])

    def prewarm(self) -> None:
        if not self._prewarmed:
            self.backend.prewarm()
            self._prewarmed = True

    def reset_batch(self, seeds: Sequence[int | None]) -> list[EnvState]:
        check_batch(seeds, self._n, "reset_batch")
        self.prewarm()
        ids = [i for i, s in enumerate(seeds) if s is not None]
        if ids:
            inits = [self.task.scene.episode_init(int(seeds[i])) for i in ids]  # type: ignore[arg-type]
            self.backend.reset(ids, inits)
            for i in ids:
                self._steps[i] = 0
                self.episodes[i].start(int(seeds[i]), self.backend.state(i))  # type: ignore[arg-type]
        return self.observe_batch()

    def step_batch(self, actions: Sequence[Sequence[float] | None]) -> list[EnvState]:
        check_batch(actions, self._n, "step_batch")
        commands = [None if a is None else self.task.parse(list(a)) for a in actions]
        self.backend.apply(commands)
        for i, command in enumerate(commands):
            if command is not None:
                self._steps[i] += 1
                self.episodes[i].advance(self._steps[i], self.backend.state(i))
        return self.observe_batch()

    def _env_state(self, env: int) -> EnvState:
        frames = LazyFrames(
            self.config.cameras,
            lambda cam: self.backend.render(env, cam, self.config.hw(cam)),
        )
        return EnvState(frames=frames, proprio=_round(self.backend.proprio(env)))

    def observe_batch(self) -> list[EnvState]:
        return [self._env_state(i) for i in range(self._n)]

    def is_success_batch(self) -> list[bool]:
        return [e.success for e in self.episodes]

    def metrics_batch(self) -> list[dict[str, Any]]:
        base = self.task.base_metrics(self.backend.name)
        return [{**base, **e.metrics()} for e in self.episodes]

    def close(self) -> None:
        self.backend.close()


class NativeBatchedView(BatchedToSingleView):
    """Env 0 of a one-env `NativeBatchedWorld`: the single-env world entry of a vectorized
    engine (its `batched_world` names the engine's batched class)."""

    batched_world: ClassVar[Callable[..., Any] | None] = NativeBatchedWorld

    @property
    def diagnostics(self) -> dict[str, Any]:
        return {"physics_backend": self.world.backend.name, "num_envs": self.world.num_envs}

    def _frames(self) -> dict[str, Any]:
        return self._state.frames  # type: ignore[return-value]


__all__ = [
    "PHYSICS_MODES",
    "BackendBatch",
    "BatchEnvBackend",
    "BatchedBackend",
    "CameraDecl",
    "EpisodeInit",
    "EpisodeTracker",
    "HookError",
    "HookWorldView",
    "Hooks",
    "JointDecl",
    "LazyFrames",
    "NativeBackend",
    "NativeBatchedView",
    "NativeBatchedWorld",
    "NativeScene",
    "NativeSceneError",
    "NativeTask",
    "NativeWorld",
    "ObjectDecl",
    "RegionDecl",
    "choose_physics",
    "default_rgba",
    "load_hooks",
]
