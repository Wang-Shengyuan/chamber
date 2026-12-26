"""Backend-neutral `RuntimeSpec` IR, `engine_lock` hashing, and task lowering.

`RuntimeSpec` is what Chamber's sandbox backends (Docker Compose, bwrap; M3)
render from. It is lowered from three inputs:

* `TaskSettings`: the few Harbor-owned task settings that enter the IR (network policy,
  verifier mode, verifier resources). `chamber.format.runtime_spec.task_settings` reads
  them from Harbor's `TaskConfig`; this module never imports Harbor, so engine venvs and
  OCI rootfs images can lower, hash and validate tasks.
* the task's `[metadata.chamber]` (`ChamberMeta`),
* the `EngineProfile` for `ChamberMeta.engine` (engine image + world command).

`compute_engine_lock` hashes the canonical JSON of a `RuntimeSpec`, so any
change to the lowered runtime (engine version or digest included) changes the
lock that `chamber lint` checks.

chamber/0.3 tasks lower to `chamber.runtime/0.3`: the world `entry`, the pinned `packs`
(with their content hashes), the named `controls` (each track's allowlist expanded from
its controls), asset `format`s, `embodiment` and `source` all enter the lock. chamber/0.1
and chamber/0.2 tasks still lower to `chamber.runtime/0.2` with byte-identical canonical
JSON, so their existing `engine_lock`s stay valid.

Optional additions of any format enter the lock only when used, so tasks without them
keep byte-identical canonical JSON: per-role build `deps` (`RuntimeSpec.deps`, from
`[metadata.chamber.{agent,world,verify}.deps]`) and `capture.record_steps = true`.

The chamber/0.3 multimodal primitives follow the same rule: `readonly_inputs` (from
`build.inputs`, mounted read-only at `/app/input/<name>` for agent and verifier),
`verifier_assets` (from `verify.assets`, verifier-only at
`/opt/chamber/verify-assets/<name>/<version>`), `build.media` and `verify.judge` appear in
the payload only when declared.

chamber/0.4 tasks lower to `chamber.runtime/0.4` (the 0.3 payload under a new version tag):
resources default to the engine manifest's `[resources]` (`effective_resources`), the world
config also carries the standard `controller` and `robot`, and task-local `build.inputs`
/ `verify.assets` without a `sha256` get it from their files (`fill_task_digests`).
"""

import hashlib
import json
import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field

from chamber.spec.compat.legacy import v02_payload
from chamber.spec.digest import path_digest
from chamber.spec.engines import (
    ENGINES,
    EngineProfile,
    UnknownEngineError,
    resolve_engine_profile,
)
from chamber.spec.schema import (
    INPUT_DIR,
    METADATA_KEY,
    VERIFY_ASSET_MOUNT_ROOT,
    AgentTracksSpec,
    AssetRef,
    CaptureSpec,
    ChamberMeta,
    ControlSpec,
    DepsSpec,
    EmbodimentSpec,
    InputRef,
    MediaSpec,
    ObserveSpec,
    PackRef,
    ResourcesSpec,
    SourceSpec,
    TrackSpec,
    VerifySpec,
    WorldSpec,
)
from chamber.spec.wire import (
    MCP_PROXY_CMD,
    RECORD_STEPS_ENV,
    TASK_WORLD_DIR,
    TRACKS_ENV,
    WORLD_HOST,
)

# 0.2: WorldRuntime carries the v0.2 convention IDs and per-track limits (chamber/0.1-0.2).
RUNTIME_SPEC_V02 = "chamber.runtime/0.2"
# 0.3: + world entry, packs, controls, asset formats, embodiment, source (chamber/0.3).
RUNTIME_SPEC_V03 = "chamber.runtime/0.3"
# 0.4: the 0.3 payload of a chamber/0.4 task (+ world controller / robot in its config).
RUNTIME_SPEC_V04 = "chamber.runtime/0.4"
RUNTIME_SPEC_VERSION = RUNTIME_SPEC_V04  # The newest IR this release lowers to.
ASSET_MOUNT_ROOT = "/opt/chamber/assets"
# Host-side asset store (never in task configs): one asset, else a `<name>/<version>/` tree.
ASSET_ENV_PREFIX = "CHAMBER_ASSET_"
ASSETS_DIR_ENV = "CHAMBER_ASSETS_DIR"
DEFAULT_ASSETS_DIR = Path("~/.cache/chamber/assets")
WRITABLE_PATHS: tuple[str, ...] = ("/app", "/app/output", "/tmp", "/logs", "/logs/artifacts")
# Env of the chamber/0.3 multimodal primitives (set only when the task declares them).
INPUT_DIR_ENV = "CHAMBER_INPUT_DIR"  # main + verifier: the read-only `/app/input`.
MEDIA_ENV = "CHAMBER_BUILD_MEDIA"  # main + verifier: `build.media` as JSON.
VERIFY_ASSETS_ENV = "CHAMBER_VERIFY_ASSETS_DIR"  # verifier: the verify-assets root.
EVIDENCE_ENV = "CHAMBER_EVIDENCE_MANIFEST"  # verifier: where the judge's evidence is listed.
VERIFIER_LOGS_DIR = "/logs/verifier"

# `X: TypeAlias` (not the 3.12 `type` statement) keeps this module importable on 3.11.
NetworkModeName: TypeAlias = Literal["no-network", "public", "allowlist"]  # noqa: UP040
VerifierModeName: TypeAlias = Literal["separate", "shared"]  # noqa: UP040


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------- engines

# The registry lives in `chamber.spec.engines`; this is the same dict.
BUILTIN_ENGINES: dict[str, EngineProfile] = ENGINES


# --------------------------------------------------------------------------- IR


class ProcessSpec(_Frozen):
    """A long-lived process in the trial sandbox."""

    name: Literal["main", "world"]
    command: tuple[str, ...] | None = None  # None: the backend's default (idle) command.
    address: str | None = None  # host:port the process listens on, if any.
    network_namespace: Literal["main"] = "main"  # world always shares main's loopback.
    env: dict[str, str] = Field(default_factory=dict)


class RoleResources(_Frozen):
    gpus: int = 0
    vram_gb: float = 0.0
    cpus: int | float | None = None
    memory_mb: int | None = None


class RuntimeResources(_Frozen):
    agent: RoleResources
    verifier: RoleResources


class ResolvedAsset(_Frozen):
    """An `AssetRef` with its source and fixed read-only mount point.

    `source`: `task` (shipped in the task dir at `host_path`), `store` (chamber/0.3: the
    host's asset store, `$CHAMBER_ASSET_<NAME>` / `$CHAMBER_ASSETS_DIR`), or `pack`
    (chamber/0.1-0.2 spelling of a non-task asset).
    """

    name: str
    version: str
    sha256: str | None = None
    source: Literal["task", "pack", "store"]
    host_path: str | None = None  # Relative to the task dir when source == "task".
    mount_path: str
    format: str | None = None  # chamber/0.3.
    optional: bool = False  # Skipped (not mounted) when the host lacks it.


class ResolvedInput(_Frozen):
    """A `build.inputs` entry with its source and fixed read-only mount (`/app/input/<name>`).

    `source`: `task` (`host_path` under the task's `input/` dir) or `store` (the host's
    asset store, keyed by `name` + `version`, exactly like a store asset).
    """

    name: str
    version: str | None = None
    sha256: str
    source: Literal["task", "store"]
    host_path: str | None = None
    mount_path: str
    media_type: str | None = None
    format: str | None = None


class WorldRuntime(_Frozen):
    adapter: str | None
    scene_entry: str | None
    scene_config: str | None
    clock: Literal["step", "realtime"]
    max_steps: int
    seeds_allowed: tuple[int, ...]
    seed_default: int
    blind: bool
    observe: ObserveSpec
    world_port: int
    agent_tracks: AgentTracksSpec
    action_space: str | None = None
    proprio_layout: str | None = None
    tracks: dict[str, TrackSpec] = Field(default_factory=dict)
    # chamber/0.3 (stripped from chamber.runtime/0.2 canonical JSON):
    entry: str | None = None
    packs: tuple[PackRef, ...] = ()
    controls: dict[str, ControlSpec] = Field(default_factory=dict)


class BuildRuntime(_Frozen):
    output_dir: str
    deliverables: tuple[str, ...]
    scene_entry: str | None
    scene_config: str | None
    media: dict[str, MediaSpec] = Field(default_factory=dict)  # chamber/0.3, when declared.


class RuntimeDeps(_Frozen):
    """Build-time dependencies per role image (only non-empty roles are set)."""

    agent: DepsSpec | None = None
    world: DepsSpec | None = None
    verify: DepsSpec | None = None


class RuntimeSpec(_Frozen):
    spec_version: Literal["chamber.runtime/0.2", "chamber.runtime/0.3", "chamber.runtime/0.4"] = (
        RUNTIME_SPEC_VERSION
    )
    format: str
    kind: Literal["world", "build"]
    engine_id: str
    engine_image: str | None
    engine_image_digest: str | None
    processes: tuple[ProcessSpec, ...]
    resources: RuntimeResources
    writable_paths: tuple[str, ...] = WRITABLE_PATHS
    readonly_assets: tuple[ResolvedAsset, ...] = ()
    # chamber/0.3 build inputs (agent + verifier) and verifier-only offline weights.
    readonly_inputs: tuple[ResolvedInput, ...] = ()
    verifier_assets: tuple[ResolvedAsset, ...] = ()
    agent_network_mode: NetworkModeName = "no-network"
    verifier_network_mode: NetworkModeName = "no-network"
    verifier_environment_mode: Literal["separate", "shared"] = "separate"
    mcp_proxy_cmd: str = MCP_PROXY_CMD
    world: WorldRuntime | None = None
    build: BuildRuntime | None = None
    capture: CaptureSpec
    verify: VerifySpec
    embodiment: EmbodimentSpec | None = None  # chamber/0.3.
    source: SourceSpec | None = None  # chamber/0.3.
    deps: RuntimeDeps | None = None  # Any format; absent from the payload when None.

    def process(self, name: str) -> ProcessSpec | None:
        return next((p for p in self.processes if p.name == name), None)

    @property
    def world_address(self) -> str | None:
        world = self.process("world")
        return world.address if world else None


# --------------------------------------------------------------------------- lowering


class LoweringError(ValueError):
    """The task cannot be lowered to a `RuntimeSpec`."""


@dataclass(frozen=True)
class TaskSettings:
    """The Harbor-owned task settings that enter a `RuntimeSpec` (backend-neutral).

    Network modes are the effective ones: Chamber sandboxes are `no-network` unless the
    task explicitly opts in. `verifier_cpus` / `verifier_memory_mb` are the separate
    verifier environment's own values (None: inherit `[metadata.chamber].resources`).
    """

    agent_network_mode: NetworkModeName = "no-network"
    verifier_network_mode: NetworkModeName = "no-network"
    verifier_environment_mode: VerifierModeName = "shared"
    verifier_cpus: int | float | None = None
    verifier_memory_mb: int | None = None
    # chamber/0.4 world tasks: `[task].name` / `[task].description`, passed to the world.
    task_name: str | None = None
    instruction: str | None = None


def asset_env_var(name: str) -> str:
    """`CHAMBER_ASSET_<NAME>` for an asset name (`scene-repo` -> `..._SCENE_REPO`)."""
    return ASSET_ENV_PREFIX + "".join(c if c.isalnum() else "_" for c in name).upper()


def assets_dir(environ: Mapping[str, str] | None = None) -> Path:
    """The host's asset store: `$CHAMBER_ASSETS_DIR`, else `~/.cache/chamber/assets`."""
    env = os.environ if environ is None else environ
    return Path(env.get(ASSETS_DIR_ENV) or DEFAULT_ASSETS_DIR).expanduser()


def cache_path(name: str, version: str, environ: Mapping[str, str] | None = None) -> Path:
    """`<asset store>/<name>/<version>`: where `chamber assets pull` puts `name@version`."""
    return assets_dir(environ) / name / version


def store_path(name: str, version: str, environ: Mapping[str, str] | None = None) -> Path:
    """THE host path of store asset `name@version` (it may not exist yet).

    Every host-side consumer (bwrap binds, Docker input checks, input staging,
    `chamber generate validate`, `chamber assets list|pull`, rollout workers) resolves
    through here:

    1. `$CHAMBER_ASSET_<NAME>` (one asset, e.g. a local checkout), else
    2. `$CHAMBER_ASSETS_DIR/<name>/<version>`, else
    3. `~/.cache/chamber/assets/<name>/<version>` (the default `chamber assets pull` cache).
    """
    env = os.environ if environ is None else environ
    explicit = env.get(asset_env_var(name))
    if explicit:
        return Path(explicit).expanduser()
    return cache_path(name, version, env)


def local_path(name: str, version: str, environ: Mapping[str, str] | None = None) -> Path | None:
    """`store_path(name, version)` when it exists on this host, else None."""
    path = store_path(name, version, environ)
    return path if path.exists() else None


def asset_mount_path(name: str, version: str, root: str = ASSET_MOUNT_ROOT) -> str:
    """The standard in-sandbox mount point of an asset (`root` = scene or verify assets)."""
    return f"{root}/{name}/{version}"


def verify_asset_mount_path(name: str, version: str) -> str:
    """Where a `verify.assets` entry mounts in the separate verifier."""
    return asset_mount_path(name, version, VERIFY_ASSET_MOUNT_ROOT)


def _resolve_asset(
    asset: AssetRef, *, v03: bool = False, root: str = ASSET_MOUNT_ROOT
) -> ResolvedAsset:
    mount = asset_mount_path(asset.name, asset.version, root)
    common = {"name": asset.name, "version": asset.version, "sha256": asset.sha256}
    if asset.optional:
        common["optional"] = True
    if v03:
        common["format"] = asset.format
    if asset.path is not None and not asset.path.startswith("/"):
        return ResolvedAsset(**common, source="task", host_path=asset.path, mount_path=mount)
    if v03 and asset.path is not None:
        raise LoweringError(
            f"asset {asset.name!r}: chamber/0.3 assets mount at {mount}; drop the absolute "
            f"path {asset.path!r} (the host resolves it via $CHAMBER_ASSET_<NAME>)"
        )
    return ResolvedAsset(
        **common, source="store" if v03 else "pack", host_path=None, mount_path=asset.path or mount
    )


def resolve_input(ref: InputRef) -> ResolvedInput:
    """`build.inputs` entry -> its read-only mount at `/app/input/<name>`."""
    if ref.sha256 is None:
        raise LoweringError(
            f"build.inputs {ref.name!r} has no sha256; lower the task from its directory "
            "(chamber/0.4 computes it from the file)"
        )
    return ResolvedInput(
        name=ref.name,
        version=ref.version,
        sha256=ref.sha256,
        source="task" if ref.path is not None else "store",
        host_path=ref.path,
        mount_path=ref.mount_path,
        media_type=ref.media_type,
        format=ref.format,
    )


def media_json(media: dict[str, MediaSpec]) -> str:
    """Canonical `$CHAMBER_BUILD_MEDIA` JSON (unset bounds omitted)."""
    data = {k: v.model_dump(mode="json", exclude_none=True) for k, v in sorted(media.items())}
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def _task_world_path(rel: str | None, field: str) -> str | None:
    if rel is None:
        return None
    parts = PurePosixPath(rel).parts
    if rel.startswith("/") or len(parts) < 2 or parts[0] != "world" or ".." in parts:
        raise LoweringError(f"{field} = {rel!r} must be a file under the task's world/ dir")
    return str(PurePosixPath(TASK_WORLD_DIR, *parts[1:]))


def task_world_env(
    meta: ChamberMeta,
    engine: EngineProfile | None = None,
    settings: TaskSettings | None = None,
) -> dict[str, str]:
    """World env for `task_world` engines (and every chamber/0.3 world): the world/ mount
    and the world config JSON.

    The config tells a generic engine entrypoint which adapter to load and how to
    observe and capture; scene paths are rewritten to their in-sandbox location.
    chamber/0.3 names the adapter as `entry` and maps each asset to its mount path.
    A chamber/0.4 task that omits `entry` gets the engine manifest's `default_adapter`
    (its native world, `chamber.engines.<engine>.native`), plus its `robot`, `controller`,
    `task_name` and `instruction`.
    """
    assert meta.world is not None
    w = meta.world
    config: dict[str, object] = {"entry": w.entry} if meta.is_v03 else {"adapter": w.adapter}
    config |= {
        "scene_entry": _task_world_path(w.scene.entry, "world.scene.entry"),
        "scene_config": _task_world_path(w.scene.config, "world.scene.config"),
        "clock": w.clock,
        "observe": w.observe.model_dump(mode="json"),
        "capture": capture_payload(meta.capture),
    }
    if meta.is_v03:
        config["assets"] = {a.name: asset_mount_path(a.name, a.version) for a in w.scene.assets}
    if meta.is_v04:
        if w.entry is None and w.adapter is None and engine and engine.default_adapter:
            config["entry"] = engine.default_adapter
        if settings is not None and settings.task_name:
            config["task_name"] = settings.task_name
        if settings is not None and settings.instruction:
            config["instruction"] = settings.instruction
        if w.controller is not None:
            config["controller"] = w.controller
        if meta.embodiment is not None:
            config["robot"] = meta.embodiment.robot
    return {
        "CHAMBER_TASK_WORLD_DIR": TASK_WORLD_DIR,
        "CHAMBER_WORLD_CONFIG": json.dumps(config, sort_keys=True, separators=(",", ":")),
    }


def capture_payload(capture: CaptureSpec) -> dict:
    """`capture` as JSON, without `record_steps` while it is off (keeps old locks)."""
    data = capture.model_dump(mode="json")
    if not capture.record_steps:
        data.pop("record_steps", None)
    return data


def _nonempty(deps: DepsSpec | None) -> DepsSpec | None:
    return None if deps is None or deps.is_empty else deps


def runtime_deps(meta: ChamberMeta) -> RuntimeDeps | None:
    """The task's per-role build deps, or None when no role declares any."""
    deps = RuntimeDeps(
        agent=_nonempty(meta.agent.deps if meta.agent else None),
        world=_nonempty(meta.world.deps if meta.world else None),
        verify=_nonempty(meta.verify.deps),
    )
    return None if deps == RuntimeDeps() else deps


def tracks_json(tracks: dict[str, TrackSpec]) -> str:
    """Canonical `$CHAMBER_TRACKS` JSON (world and verifier) for declared track limits.

    chamber/0.2 tracks dump exactly `{tools, max_steps}` (their locks are unchanged);
    expanded chamber/0.3 tracks also carry the `controls` they were expanded from.
    """
    data = {
        name: spec.model_dump(mode="json", exclude={"controls"} if spec.controls is None else None)
        for name, spec in sorted(tracks.items())
    }
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def expand_tracks(world: WorldSpec) -> dict[str, TrackSpec]:
    """Per-track limits with each track's `controls` expanded into its tool allowlist.

    The world (`WorldServer`, HTTP 403) and the verifier only read `tools`, so a v0.3
    track is enforced exactly like a v0.2 one with the same tools.
    """
    return {
        name: TrackSpec(
            tools=world.control_tools(name), max_steps=spec.max_steps, controls=spec.controls
        )
        for name, spec in world.tracks.items()
    }


def build_world_env(meta: ChamberMeta) -> dict[str, str]:
    """Agent + verifier env for a `kind = "build"` task: outputs and the read-only world/ dir.

    `CHAMBER_TASK_WORLD_DIR` (and the scene paths inside it) appear only when the task
    declares `build.scene` inputs under `world/` (e.g. `world/spec.yaml`); backends mount
    the task's `world/` there read-only for both the agent and the separate verifier.
    """
    assert meta.build is not None
    b = meta.build
    env = {
        "CHAMBER_OUTPUT_DIR": b.output_dir,
        "CHAMBER_BUILD_OUTPUT_DIR": b.output_dir,
        "CHAMBER_BUILD_DELIVERABLES": ",".join(b.deliverables),
    }
    if b.inputs:
        env[INPUT_DIR_ENV] = INPUT_DIR
    if b.media:
        env[MEDIA_ENV] = media_json(b.media)
    scene = b.scene
    if scene is None or (scene.entry is None and scene.config is None):
        return env
    entry = _task_world_path(scene.entry, "build.scene.entry")
    config = _task_world_path(scene.config, "build.scene.config")
    env["CHAMBER_TASK_WORLD_DIR"] = TASK_WORLD_DIR
    if entry is not None:
        env["CHAMBER_BUILD_SCENE_ENTRY"] = entry
    if config is not None:
        env["CHAMBER_BUILD_SCENE_CONFIG"] = config
    return env


def effective_resources(meta: ChamberMeta, engine: EngineProfile) -> ResourcesSpec:
    """The task's resources: chamber/0.4 fills every key it omits from the engine manifest
    (`EngineProfile.default_resources`); earlier formats use their table as written."""
    if not meta.is_v04:
        return meta.resources
    explicit = meta.resources.model_dump(include=meta.resources.model_fields_set)
    return ResourcesSpec.model_validate({**engine.default_resources(), **explicit})


def fill_task_digests(meta: ChamberMeta, task_dir: Path, *, strict: bool = True) -> ChamberMeta:
    """chamber/0.4: `meta` with each task-local `build.inputs` / `verify.assets` `sha256`
    computed from its file or dir (declared digests are kept: lint compares them).

    `strict=False` (lint) leaves a missing file's digest unset for its own rule to report.
    """
    root = Path(task_dir)

    def digest(name: str, rel: str | None, where: str) -> str | None:
        if rel is None or rel.startswith("/"):
            if strict:
                raise LoweringError(f"{where} {name!r}: a store-backed entry needs a sha256")
            return None
        path = root / rel
        if not path.exists():
            if strict:
                raise LoweringError(f"{where} {name!r}: {rel} does not exist")
            return None
        return path_digest(path)

    update: dict[str, object] = {}
    if meta.build is not None and any(i.sha256 is None for i in meta.build.inputs):
        inputs = [
            i
            if i.sha256 is not None
            else i.model_copy(update={"sha256": digest(i.name, i.path, "build.inputs")})
            for i in meta.build.inputs
        ]
        update["build"] = meta.build.model_copy(update={"inputs": inputs})
    if any(a.sha256 is None and a.path is not None for a in meta.verify.assets):
        assets = [
            a
            if a.sha256 is not None or a.path is None
            else a.model_copy(update={"sha256": digest(a.name, a.path, "verify.assets")})
            for a in meta.verify.assets
        ]
        update["verify"] = meta.verify.model_copy(update={"assets": assets})
    return meta.model_copy(update=update) if update else meta


def lower(settings: TaskSettings, meta: ChamberMeta, engine: EngineProfile) -> RuntimeSpec:
    """Lower `(TaskSettings, ChamberMeta, EngineProfile)` into a `RuntimeSpec`."""
    if engine.engine_id != meta.engine:
        raise LoweringError(
            f"Engine profile {engine.engine_id!r} does not match "
            f"[metadata.chamber].engine {meta.engine!r}"
        )
    if meta.kind not in engine.kinds:
        raise LoweringError(f"Engine {engine.engine_id!r} does not support kind {meta.kind!r}")

    res = effective_resources(meta, engine)
    resources = RuntimeResources(
        agent=RoleResources(
            gpus=res.gpus, vram_gb=res.vram_gb, cpus=res.cpus, memory_mb=res.memory_mb
        ),
        verifier=RoleResources(
            gpus=res.verifier_gpus,
            vram_gb=res.verifier_vram_gb,
            cpus=settings.verifier_cpus or res.cpus,
            memory_mb=settings.verifier_memory_mb or res.memory_mb,
        ),
    )

    main_env: dict[str, str] = {"CHAMBER_ENGINE": meta.engine, "CHAMBER_KIND": meta.kind}
    processes: list[ProcessSpec] = []
    world_rt: WorldRuntime | None = None
    build_rt: BuildRuntime | None = None

    v03 = meta.is_v03
    if meta.world is not None:
        w = meta.world
        address = f"{WORLD_HOST}:{w.world_port}"
        world_env = {
            "CHAMBER_ENGINE": meta.engine,
            "CHAMBER_WORLD_HOST": WORLD_HOST,
            "CHAMBER_WORLD_PORT": str(w.world_port),
        }
        if engine.task_world or v03:
            # Every chamber/0.3 world reads its entry (and scene) from the world config.
            world_env |= task_world_env(meta, engine, settings)
        tracks = expand_tracks(w) if v03 else dict(w.tracks)
        if tracks:
            # Locked with the rest of the RuntimeSpec; `$CHAMBER_TRACK` (which track is
            # active) is injected by the host backend at world launch.
            world_env[TRACKS_ENV] = tracks_json(tracks)
        if meta.capture.record_steps:
            world_env[RECORD_STEPS_ENV] = "1"
        main_env |= {
            "CHAMBER_WORLD_PORT": str(w.world_port),
            "CHAMBER_WORLD_URL": f"http://{address}",
        }
        processes.append(ProcessSpec(name="main", env=main_env))
        processes.append(
            ProcessSpec(
                name="world",
                command=engine.world_command or None,
                address=address,
                env=world_env,
            )
        )
        world_rt = WorldRuntime(
            adapter=w.adapter,
            scene_entry=w.scene.entry,
            scene_config=w.scene.config,
            clock=w.clock,
            max_steps=w.max_steps,
            seeds_allowed=tuple(w.seeds.allowed),
            seed_default=w.seeds.default,
            blind=w.blind,
            observe=w.observe,
            world_port=w.world_port,
            agent_tracks=w.agent_tracks,
            action_space=w.effective_action_space() if v03 else w.action_space,
            proprio_layout=w.proprio_layout,
            tracks=tracks,
            entry=w.entry,
            packs=tuple(w.packs),
            controls=dict(w.controls),
        )
    else:
        assert meta.build is not None  # Guaranteed by ChamberMeta's validator.
        b = meta.build
        main_env |= build_world_env(meta)
        processes.append(ProcessSpec(name="main", env=main_env))
        build_rt = BuildRuntime(
            output_dir=b.output_dir,
            deliverables=tuple(b.deliverables),
            scene_entry=b.scene.entry if b.scene else None,
            scene_config=b.scene.config if b.scene else None,
            media=dict(b.media),
        )

    scene = meta.scene
    assets = tuple(_resolve_asset(a, v03=v03) for a in (scene.assets if scene else []))
    inputs = tuple(resolve_input(i) for i in (meta.build.inputs if meta.build else []))
    verifier_assets = tuple(
        _resolve_asset(a, v03=True, root=VERIFY_ASSET_MOUNT_ROOT) for a in meta.verify.assets
    )
    writable = WRITABLE_PATHS
    if meta.build is not None and meta.build.output_dir not in writable:
        writable = (*writable, meta.build.output_dir)

    return RuntimeSpec(
        spec_version=(
            RUNTIME_SPEC_V04 if meta.is_v04 else RUNTIME_SPEC_V03 if v03 else RUNTIME_SPEC_V02
        ),
        format=meta.format,
        kind=meta.kind,
        engine_id=engine.engine_id,
        engine_image=engine.image,
        engine_image_digest=engine.image_digest,
        processes=tuple(processes),
        resources=resources,
        writable_paths=writable,
        readonly_assets=assets,
        readonly_inputs=inputs,
        verifier_assets=verifier_assets,
        agent_network_mode=settings.agent_network_mode,
        verifier_network_mode=settings.verifier_network_mode,
        verifier_environment_mode=settings.verifier_environment_mode,
        world=world_rt,
        build=build_rt,
        capture=meta.capture,
        # Deps live in `RuntimeSpec.deps` (one place for every role), resolved verify
        # assets in `verifier_assets`.
        verify=meta.verify.model_copy(update={"deps": None, "assets": []}),
        embodiment=meta.embodiment,
        source=meta.source,
        deps=runtime_deps(meta),
    )


def runtime_payload(runtime_spec: RuntimeSpec) -> dict:
    """The JSON payload of a `RuntimeSpec` (v0.3-only keys dropped for `chamber.runtime/0.2`)."""
    data = runtime_spec.model_dump(mode="json")
    # Optional additions of every format: present only when used.
    data["verify"].pop("deps", None)
    data["verify"].pop("assets", None)
    if data["verify"].get("judge") is None:
        data["verify"].pop("judge", None)
    for key in ("readonly_inputs", "verifier_assets"):
        if not data.get(key):
            data.pop(key, None)
    for asset in (data.get("readonly_assets") or []) + (data.get("verifier_assets") or []):
        if not asset.get("optional"):
            asset.pop("optional", None)  # Present only when used (keeps existing locks).
    if data.get("build") is not None and not data["build"].get("media"):
        data["build"].pop("media", None)
    if not runtime_spec.capture.record_steps:
        data["capture"].pop("record_steps", None)
    if data.get("deps") is None:
        data.pop("deps", None)
    else:
        data["deps"] = {
            role: {k: v for k, v in deps.items() if v not in (None, [])}
            for role, deps in data["deps"].items()
            if deps is not None
        }
    return v02_payload(data) if runtime_spec.spec_version == RUNTIME_SPEC_V02 else data


def canonical_json(runtime_spec: RuntimeSpec) -> str:
    """Stable JSON: sorted keys, no whitespace, UTF-8 preserved."""
    return json.dumps(
        runtime_payload(runtime_spec),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def compute_engine_lock(runtime_spec: RuntimeSpec) -> str:
    digest = hashlib.sha256(canonical_json(runtime_spec).encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


# --------------------------------------------------------------------------- task.toml lock


_HEADER = re.compile(r"^\s*\[\s*metadata\s*\.\s*chamber\s*\]\s*(#.*)?$")
_ANY_HEADER = re.compile(r"^\s*\[")
_LOCK_LINE = re.compile(r"^(\s*)engine_lock\s*=.*$")
_ENGINE_LINE = re.compile(r"^(\s*)engine\s*=")


def set_engine_lock(toml_text: str, lock: str) -> str:
    """Return `toml_text` with `[metadata.chamber].engine_lock = lock`.

    Edits only the one line when the table is a standard `[metadata.chamber]`
    header; otherwise falls back to a full `tomli_w` rewrite. The result is
    re-parsed to confirm the lock round-trips.
    """
    lines = toml_text.splitlines(keepends=True)
    start = next((i for i, line in enumerate(lines) if _HEADER.match(line)), None)
    new_text: str | None = None
    if start is not None:
        end = next(
            (j for j in range(start + 1, len(lines)) if _ANY_HEADER.match(lines[j])),
            len(lines),
        )
        assignment = f"engine_lock = {json.dumps(lock)}\n"
        lock_idx = next((j for j in range(start + 1, end) if _LOCK_LINE.match(lines[j])), None)
        if lock_idx is not None:
            indent = _LOCK_LINE.match(lines[lock_idx]).group(1)  # type: ignore[union-attr]
            lines[lock_idx] = indent + assignment
        else:
            engine_idx = next(
                (j for j in range(start + 1, end) if _ENGINE_LINE.match(lines[j])), None
            )
            at = (engine_idx if engine_idx is not None else start) + 1
            if at > 0 and not lines[at - 1].endswith("\n"):
                lines[at - 1] += "\n"
            lines.insert(at, assignment)
        new_text = "".join(lines)
        if _read_lock(new_text) != lock:
            new_text = None
    if new_text is None:
        import tomli_w

        data = tomllib.loads(toml_text)
        data.setdefault("metadata", {}).setdefault(METADATA_KEY, {})["engine_lock"] = lock
        new_text = tomli_w.dumps(data)
        if _read_lock(new_text) != lock:  # pragma: no cover - defensive
            raise LoweringError("Failed to write engine_lock into task.toml")
    return new_text


def _read_lock(toml_text: str) -> str | None:
    try:
        return tomllib.loads(toml_text).get("metadata", {}).get(METADATA_KEY, {}).get("engine_lock")
    except (tomllib.TOMLDecodeError, AttributeError):
        return None


__all__ = [
    "assets_dir",
    "cache_path",
    "local_path",
    "store_path",
    "BUILTIN_ENGINES",
    "ASSETS_DIR_ENV",
    "ASSET_ENV_PREFIX",
    "ASSET_MOUNT_ROOT",
    "DEFAULT_ASSETS_DIR",
    "EVIDENCE_ENV",
    "INPUT_DIR",
    "INPUT_DIR_ENV",
    "MCP_PROXY_CMD",
    "MEDIA_ENV",
    "RECORD_STEPS_ENV",
    "RUNTIME_SPEC_V02",
    "RUNTIME_SPEC_V03",
    "RUNTIME_SPEC_V04",
    "RUNTIME_SPEC_VERSION",
    "TASK_WORLD_DIR",
    "VERIFIER_LOGS_DIR",
    "VERIFY_ASSETS_ENV",
    "VERIFY_ASSET_MOUNT_ROOT",
    "VerifierModeName",
    "NetworkModeName",
    "WORLD_HOST",
    "WRITABLE_PATHS",
    "BuildRuntime",
    "EngineProfile",
    "LoweringError",
    "ProcessSpec",
    "ResolvedAsset",
    "ResolvedInput",
    "RoleResources",
    "RuntimeDeps",
    "RuntimeResources",
    "RuntimeSpec",
    "TaskSettings",
    "UnknownEngineError",
    "WorldRuntime",
    "asset_env_var",
    "asset_mount_path",
    "build_world_env",
    "capture_payload",
    "canonical_json",
    "compute_engine_lock",
    "effective_resources",
    "expand_tracks",
    "fill_task_digests",
    "lower",
    "media_json",
    "resolve_engine_profile",
    "resolve_input",
    "runtime_deps",
    "runtime_payload",
    "set_engine_lock",
    "task_world_env",
    "tracks_json",
    "verify_asset_mount_path",
]
