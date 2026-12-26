"""Engine registry: what Chamber knows about each engine release (`name@version[+flavor]`).

Engines are open, declarative TOML manifests, loaded in priority order:

1. the built-in `chamber/engines/manifests/*.toml` (every engine Chamber ships: `dummy`,
   `mujoco`, `mjwarp`, `maniskill3`, `isaacsim`, `genesis`, `newton`, `motrixsim`,
   `blender`, `bob`, `cadquery`, `sculta`),
2. the manifest dirs installed packages register under the `chamber.engines` entry-point
   group (`<name> = "<package>"`: the package dir holds `<id>.toml` files; it is located,
   not imported, unless it is a subpackage), by entry-point name,
3. every dir in `$CHAMBER_ENGINE_PATH` (`:`-separated), in order.

So a new simulator or release (`newsim@0.2`, `mujoco@3.3`, `isaacsim@4.5+isaaclab2.1`)
is one `<id>.toml` file with no change to Chamber: shipped by a package
(`[project.entry-points."chamber.engines"] newsim = "chamber_newsim.engine"`) or put
on `$CHAMBER_ENGINE_PATH`. A manifest may add a new engine id but never redefine one
already loaded (that would silently change existing tasks' locks).

Manifest layout::

    id = "newsim@0.2+cuda12"         # name@version, optional +flavor (or `flavor = "..."`)
    kinds = ["world"]                # world and/or build
    description = "..."

    [locked]                         # enters the RuntimeSpec, hence every `engine_lock`
    image = "ghcr.io/org/engine-newsim:0.2"
    image_digest = "sha256:..."      # optional
    task_world = true                # mount world/ read-only, pass CHAMBER_WORLD_CONFIG
    world_command = [...]            # optional for `world` engines, see below
    gl_backends = ["vulkan"]         # world_main knobs (chamber.runtime.world_main)
    main_thread = false
    exit_hard = false
    egl_fallback = false
    default_adapter = "pkg.mod:Class"
    python = "3.12"                  # the engine Python (informational in chamber/0.2)

    [kit]                            # classes the engine ships: `kit:newsim/<Class>` entries
    RigidWorld = "chamber_newsim_kit.worlds:RigidWorld"

    [graphics]                       # named GL backends the engine ships (`gl_backends`)
    newsim = "chamber_newsim_kit.gl:configure"     # zero-arg callable, returns a note

    [capabilities]                   # what the engine can do (EngineCapabilities), never locked
    paradigm = "interactive_world"   # interactive_world | artifact_build | hybrid (from kinds)
    parallelism = "vectorized"       # single_env | vectorized
    max_envs = 64
    warm_reset = true                # in-process reset across episodes (no cold reboot)
    prewarm_jit = true               # one-time JIT / Kit prewarm before the first step
    headless_gl = "vulkan"           # none | egl | vulkan | rtx | osmesa
    transport = "http"               # http | unix_socket | cli | mcp_native
    typical_vram_gb = 6.0            # VRAM-aware packing hint
    deterministic_seed = true

    [resources]                      # chamber/0.4 task defaults (a task overrides any key)
    cpus = 4                         # gpus / vram_gb default from capabilities.typical_vram_gb
    memory_mb = 8192

    [host]                           # host-backend launch knobs, never in the lock
    venv = "newsim"
    ready_timeout_sec = 60.0
    extra_ro_paths = [], writable_overlays = [], prewarm_cache = "/tmp/x"
    extra_ro_paths_env / writable_overlays_env / prewarm_cache_env = "CHAMBER_ENGINE_..."
    chamber_pythonpath = false
    [host.world_env]

The world knobs reach the world process through `world_command`: when a `world` engine's
manifest has no `world_command`, it is `python -m chamber.runtime.world_main` plus the
knobs as flags (so they are locked). The built-in engines keep their chamber/0.2
`world_command` (`python -m chamber.engines.<name>.entrypoint`, thin wrappers over
`world_main` with the same knobs), so every existing `engine_lock` is unchanged.

`[kit]` and `[graphics]` map names to `module:attr` strings. Only the names enter the lock
(through the task's `world.entry` and the locked `world_command` / `gl_backends`), so an
engine can move its implementation without changing any task's `engine_lock`.
`[capabilities]` (`EngineCapabilities`, modelled on Harbor's `EnvironmentCapabilities`)
declares what the engine can do. Schedulers, pools, preflight and lint read these typed
fields and never branch on an engine name. The table is optional (a missing table means
the defaults, with `paradigm` derived from `kinds`) and never enters the lock, so adding
or changing it changes no task's `engine_lock`.

`find_manifest` / `manifest_table` read one engine's raw manifest with the stdlib only (the
world process uses them for `kit:` entries and named GL backends).

This module depends on pydantic and the stdlib only: engine venvs install Chamber with
`--no-deps` and never import Harbor.
"""

import importlib.util
import os
import tomllib
import warnings
from collections.abc import Iterable, Mapping
from importlib import metadata
from pathlib import Path
from typing import Any, Literal, Self, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from chamber.spec.wire import ENGINE_PATH_ENV, WORLD_MAIN_COMMAND, WorldPreset

ENGINE_PATTERN = r"^[a-z0-9][a-z0-9_.-]*@[A-Za-z0-9][A-Za-z0-9_.+-]*$"
ENTRY_POINT_GROUP = "chamber.engines"
# The built-in manifests (package data of `chamber.engines`; located, never imported).
MANIFEST_DIR = Path(__file__).resolve().parent.parent / "engines" / "manifests"


EngineKind: TypeAlias = Literal["world", "build"]  # noqa: UP040
Paradigm: TypeAlias = Literal["interactive_world", "artifact_build", "hybrid"]  # noqa: UP040
Parallelism: TypeAlias = Literal["single_env", "vectorized"]  # noqa: UP040
HeadlessGL: TypeAlias = Literal["none", "egl", "vulkan", "rtx", "osmesa"]  # noqa: UP040
Transport: TypeAlias = Literal["http", "unix_socket", "cli", "mcp_native"]  # noqa: UP040

# The task kinds each paradigm serves (and the paradigm a set of kinds implies).
PARADIGM_KINDS: dict[str, frozenset[str]] = {
    "interactive_world": frozenset({"world"}),
    "artifact_build": frozenset({"build"}),
    "hybrid": frozenset({"world", "build"}),
}


def paradigm_for(kinds: Iterable[str]) -> Paradigm:
    """The paradigm implied by an engine's `kinds` (`world` + `build` -> `hybrid`)."""
    wanted = frozenset(kinds)
    for paradigm, served in PARADIGM_KINDS.items():
        if served == wanted:
            return paradigm  # type: ignore[return-value]
    raise ValueError(f"no paradigm serves kinds {sorted(wanted)}")


class EngineCapabilities(BaseModel):
    """`[capabilities]`: what one engine release can do (never locked).

    Harbor's `EnvironmentCapabilities` describes sandbox providers (ssh, gpus, network
    allowlists); this is the same idea for simulators and build engines. Every consumer
    (the RL rollout pool, the GPU packer, preflight, lint) reads these fields instead of
    the engine id, so a new engine is one manifest and no Chamber edit.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    paradigm: Paradigm = "interactive_world"
    """`interactive_world` (a world process the agent acts in), `artifact_build` (the agent
    writes files a separate verifier grades) or `hybrid` (both). Defaults to the paradigm
    the manifest's `kinds` imply."""

    parallelism: Parallelism = "single_env"
    """`vectorized`: one process steps `max_envs` environments in lockstep (GPU batch)."""

    max_envs: int = Field(default=1, ge=1)
    """Environments one engine process can step together (1 unless `vectorized`)."""

    warm_reset: bool = False
    """The engine resets in-process across episodes, so a rollout pool can reuse a warm
    process instead of cold-booting a sandbox per episode."""

    prewarm_jit: bool = False
    """The engine exposes a one-time `prewarm()` (JIT compile, Kit / shader warm-up) that
    should run before the first timed step (`chamber.sdk.lifecycle.EngineLifecycle`)."""

    headless_gl: HeadlessGL = "none"
    """The headless graphics stack the engine needs on the host (`none`: CPU only)."""

    transport: Transport = "http"
    """How Chamber talks to the engine: the world server over `http` / a `unix_socket`, a
    `cli` the agent and verifier invoke, or an engine that is itself an MCP server
    (`mcp_native`)."""

    typical_vram_gb: float = Field(default=0.0, ge=0.0)
    """Typical VRAM of one engine process (a scheduling hint for VRAM-aware packing)."""

    deterministic_seed: bool = True
    """The same seed reproduces the same episode / artifact."""

    scaffold: str | None = None
    """Optional `chamber tasks init` template key declared by the manifest (`dummy_world`,
    `blender_build`, etc.); world engines with a built-in `default_adapter` fall back to the
    generic declarative `native_world` scaffold without needing this field."""

    @model_validator(mode="after")
    def _coherent(self) -> Self:
        if self.parallelism == "single_env" and self.max_envs != 1:
            raise ValueError(f"max_envs = {self.max_envs} needs parallelism = 'vectorized'")
        return self

    @property
    def vectorized(self) -> bool:
        return self.parallelism == "vectorized"

    @property
    def kinds(self) -> frozenset[str]:
        """The task kinds this paradigm serves."""
        return PARADIGM_KINDS[self.paradigm]

    def envs_per_process(self, wanted: int) -> int:
        """How many of `wanted` environments one engine process should host."""
        return max(1, min(int(wanted), self.max_envs))


class EngineResources(BaseModel):
    """`[resources]`: the default compute of a chamber/0.4 task on this engine (never locked).

    A task's `[metadata.chamber.resources]` overrides any key; omitted keys fall back to
    these, then to `ResourcesSpec`'s defaults. Without `gpus` / `vram_gb`, an engine whose
    `capabilities.typical_vram_gb` is positive defaults to one GPU with that much VRAM.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    gpus: int | None = Field(default=None, ge=0)
    vram_gb: float | None = Field(default=None, ge=0)
    cpus: int | None = Field(default=None, ge=1)
    memory_mb: int | None = Field(default=None, ge=1)
    verifier_gpus: int | None = Field(default=None, ge=0)
    verifier_vram_gb: float | None = Field(default=None, ge=0)


class EngineProfile(BaseModel):
    """One engine release."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    engine_id: str = Field(pattern=ENGINE_PATTERN)
    description: str = ""
    # ---- locked: lowered into the RuntimeSpec (`image`, `image_digest`, `world_command`,
    # `kinds`, `task_world`) or into `world_command` (the world knobs).
    image: str | None = None
    image_digest: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")
    world_command: tuple[str, ...] = ()
    kinds: tuple[EngineKind, ...] = ("world",)
    task_world: bool = Field(
        default=False,
        description="Mount the task's world/ dir read-only at TASK_WORLD_DIR in the world "
        "and pass the world config (adapter, scene, observe, capture) as CHAMBER_WORLD_CONFIG.",
    )
    gl_backends: tuple[str, ...] = Field(
        default=(),
        description="chamber.runtime.gl backends the world configures before the simulator "
        "is imported (`mujoco`, `vulkan`, `kit`, `none`, or `module:function`).",
    )
    main_thread: bool = Field(
        default=False, description="Keep the adapter on the world's main thread (Kit)."
    )
    exit_hard: bool = Field(
        default=False, description="End the world with os._exit after adapter.close()."
    )
    egl_fallback: bool = Field(
        default=False, description="Re-execute once with OSMesa when auto-EGL start fails."
    )
    default_adapter: str | None = Field(
        default=None, description="Adapter `module:Class` when the task names none."
    )
    python: str | None = Field(default=None, description="The engine's Python version.")
    kit: dict[str, str] = Field(
        default_factory=dict,
        description="`[kit]`: adapter classes the engine ships, `Class -> module:Class`; a "
        'chamber/0.3 task names one as `world.entry = "kit:<engine name>/<Class>"` (the '
        "entry string, not this mapping, enters the lock).",
    )
    graphics: dict[str, str] = Field(
        default_factory=dict,
        description="`[graphics]`: named GL backends the engine ships, `name -> "
        "module:function` (zero-arg, returns a note); `gl_backends` may then name them. "
        "Only the name enters the lock.",
    )
    # ---- host: host-backend (bwrap) launch knobs. None of these are part of the lowered
    # RuntimeSpec, so they never change a task's `engine_lock`.
    venv: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$",
        description="Per-engine venv name for host-OS backends (bwrap): the world runs "
        "with $CHAMBER_ENGINE_VENV_<NAME>, else <engine venv root>/<venv>, on PATH. For "
        "`build` tasks the agent and the separate verifier both get it (read-only) on PATH.",
    )
    ready_timeout_sec: float = Field(
        default=60.0,
        gt=0,
        description="How long the host waits for the world's /health after launch (bwrap). "
        "`--ek world_ready_timeout_sec` overrides it.",
    )
    extra_ro_paths: tuple[str, ...] = Field(
        default=(),
        description="More host paths the world needs read-only (e.g. a benchmark checkout), "
        "each `/src` or `/src=/target`. `$CHAMBER_ENGINE_EXTRA_RO_<NAME>` (`:`-separated) adds "
        "to it. Paths under untraversable host dirs are staged by root (bwrap `staging.py`).",
    )
    extra_ro_paths_env: str | None = Field(
        default=None, description="Env var adding extra_ro_paths (default from `venv`)."
    )
    writable_overlays: tuple[str, ...] = Field(
        default=(),
        description="Sandbox paths inside a read-only engine dir that get a fresh per-trial "
        "writable dir (e.g. `<repo>/eval_result`); `$CHAMBER_ENGINE_OVERLAYS_<NAME>` adds to it.",
    )
    writable_overlays_env: str | None = Field(
        default=None, description="Env var adding writable_overlays (default from `venv`)."
    )
    prewarm_cache: str | None = Field(
        default=None,
        description="Sandbox path (under /tmp or /root) seeded per trial with `cp -a` from a "
        "read-only host cache (`$CHAMBER_ENGINE_CACHE_<NAME>`), e.g. Kit's shader cache.",
    )
    prewarm_cache_env: str | None = Field(
        default=None, description="Env var naming the prewarm cache source (default from `venv`)."
    )
    chamber_pythonpath: bool = Field(
        default=False,
        description="The engine's Python does not have Chamber installed (e.g. a 3.11 conda "
        "env): bind Chamber's pure-Python package (and every installed pack's) read-only and "
        "put them on the world's PYTHONPATH.",
    )
    world_env: dict[str, str] = Field(
        default_factory=dict,
        description="Extra world-process env set by the host backend (not locked).",
    )
    # ---- resources: chamber/0.4 task defaults (the lowered values enter the lock, these
    # defaults themselves do not).
    resources: EngineResources = Field(
        default_factory=EngineResources,
        description="`[resources]`: default compute of chamber/0.4 tasks on this engine.",
    )
    # ---- capabilities: what the engine can do (never part of the lowered RuntimeSpec).
    capabilities: EngineCapabilities = Field(
        default_factory=EngineCapabilities,
        description="`[capabilities]`: declarative engine capabilities (`EngineCapabilities`); "
        "`paradigm` defaults to the one `kinds` implies.",
    )

    @model_validator(mode="before")
    @classmethod
    def _derive_paradigm(cls, data: Any) -> Any:
        """An omitted `capabilities.paradigm` is the one `kinds` implies."""
        if not isinstance(data, dict):
            return data
        caps = data.get("capabilities")
        if isinstance(caps, EngineCapabilities):
            return data
        caps = dict(caps or {})
        if "paradigm" not in caps:
            try:
                caps["paradigm"] = paradigm_for(data.get("kinds") or ("world",))
            except ValueError:
                return data  # `kinds` itself is invalid; reported by field validation.
        return {**data, "capabilities": caps}

    @model_validator(mode="after")
    def _paradigm_serves_kinds(self) -> Self:
        served = self.capabilities.kinds
        if set(self.kinds) != served:
            raise ValueError(
                f"capabilities.paradigm = {self.capabilities.paradigm!r} serves kinds "
                f"{sorted(served)}, but the engine declares kinds {sorted(self.kinds)}"
            )
        return self

    @property
    def name(self) -> str:
        return self.engine_id.split("@", 1)[0]

    @property
    def version(self) -> str:
        """The release without its flavor (`isaacsim@5.1+isaaclab2.3.2` -> `5.1`)."""
        return self.engine_id.split("@", 1)[1].split("+", 1)[0]

    @property
    def flavor(self) -> str | None:
        """The build flavor after `+` (`isaacsim@5.1+isaaclab2.3.2` -> `isaaclab2.3.2`)."""
        _, _, flavor = self.engine_id.split("@", 1)[1].partition("+")
        return flavor or None

    def env_var(self, kind: Literal["EXTRA_RO", "OVERLAYS", "CACHE"]) -> str | None:
        """The host env var adding to a launch knob: explicit, else derived from `venv`."""
        explicit = {
            "EXTRA_RO": self.extra_ro_paths_env,
            "OVERLAYS": self.writable_overlays_env,
            "CACHE": self.prewarm_cache_env,
        }[kind]
        if explicit:
            return explicit
        if not self.venv:
            return None
        return (
            f"CHAMBER_ENGINE_{kind}_"
            + "".join(c if c.isalnum() else "_" for c in self.venv).upper()
        )

    def default_resources(self) -> dict[str, int | float]:
        """The chamber/0.4 resource defaults (`[resources]`, GPU from `typical_vram_gb`)."""
        data = self.resources.model_dump(exclude_none=True)
        vram = self.capabilities.typical_vram_gb
        if "gpus" not in data and "vram_gb" not in data and vram > 0:
            data |= {"gpus": 1, "vram_gb": vram}
        return data

    def world_knobs(self) -> list[str]:
        """The world knobs as `chamber.runtime.world_main` flags."""
        return WorldPreset(
            gl_backends=self.gl_backends,
            main_thread=self.main_thread,
            exit_hard=self.exit_hard,
            default_adapter=self.default_adapter,
            egl_fallback=self.egl_fallback,
        ).argv()


class UnknownEngineError(LookupError):
    """No `EngineProfile` is registered for the requested engine id."""


class EngineManifestError(ValueError):
    """An engine manifest (TOML) is malformed or conflicts with a loaded engine."""


TOP_KEYS = frozenset(
    {
        "id",
        "kinds",
        "description",
        "flavor",
        "locked",
        "host",
        "kit",
        "graphics",
        "capabilities",
        "resources",
    }
)
LOCKED_KEYS = frozenset(
    {
        "image",
        "image_digest",
        "world_command",
        "task_world",
        "gl_backends",
        "main_thread",
        "exit_hard",
        "egl_fallback",
        "default_adapter",
        "python",
    }
)
HOST_KEYS = frozenset(
    {
        "venv",
        "ready_timeout_sec",
        "extra_ro_paths",
        "extra_ro_paths_env",
        "writable_overlays",
        "writable_overlays_env",
        "prewarm_cache",
        "prewarm_cache_env",
        "chamber_pythonpath",
        "world_env",
    }
)


def _engine_id(data: Mapping[str, Any], where: str) -> str:
    engine_id = data.get("id")
    if not isinstance(engine_id, str):
        raise EngineManifestError(f'{where}: `id = "name@version"` is required')
    flavor = data.get("flavor")
    if flavor is not None:
        if not isinstance(flavor, str) or not flavor:
            raise EngineManifestError(f"{where}: `flavor` must be a non-empty string")
        if "+" not in engine_id.partition("@")[2]:
            engine_id = f"{engine_id}+{flavor}"
        elif not engine_id.endswith(f"+{flavor}"):
            raise EngineManifestError(f"{where}: id {engine_id!r} disagrees with flavor {flavor!r}")
    return engine_id


def profile_from_manifest(data: Mapping[str, Any], *, source: str = "<manifest>") -> EngineProfile:
    """Validate one parsed manifest into an `EngineProfile`."""
    unknown = set(data) - TOP_KEYS
    locked = data.get("locked") or {}
    host = data.get("host") or {}
    tables = (
        locked,
        host,
        data.get("kit") or {},
        data.get("graphics") or {},
        data.get("capabilities") or {},
        data.get("resources") or {},
    )
    if not all(isinstance(table, dict) for table in tables):
        raise EngineManifestError(
            f"{source}: [locked], [host], [kit], [graphics], [capabilities] and [resources] "
            "must be tables"
        )
    unknown |= {f"locked.{k}" for k in set(locked) - LOCKED_KEYS}
    unknown |= {f"host.{k}" for k in set(host) - HOST_KEYS}
    if unknown:
        raise EngineManifestError(f"{source}: unknown manifest keys {sorted(unknown)}")
    fields: dict[str, Any] = {
        "engine_id": _engine_id(data, source),
        **{
            k: v
            for k, v in data.items()
            if k in {"kinds", "description", "kit", "graphics", "capabilities", "resources"}
        },
        **locked,
        **host,
    }
    try:
        profile = EngineProfile(**fields)
    except ValidationError as exc:
        raise EngineManifestError(f"{source}: {exc}") from None
    if "world_command" not in locked and "world" in profile.kinds:
        # The world knobs enter the lock through the derived command.
        command = (*WORLD_MAIN_COMMAND, *profile.world_knobs())
        profile = profile.model_copy(update={"world_command": command})
    return profile


def load_manifest(path: Path) -> EngineProfile:
    """Parse `<id>.toml`; the file name must be the engine id."""
    path = Path(path)
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise EngineManifestError(f"{path}: {exc}") from None
    profile = profile_from_manifest(data, source=str(path))
    if path.stem != profile.engine_id:
        raise EngineManifestError(
            f"{path}: file name must be the engine id ({profile.engine_id}.toml)"
        )
    return profile


def engine_path_dirs(environ: Mapping[str, str] | None = None) -> list[Path]:
    """Extra manifest dirs from `$CHAMBER_ENGINE_PATH`, in order."""
    env = os.environ if environ is None else environ
    return [Path(p).expanduser() for p in env.get(ENGINE_PATH_ENV, "").split(":") if p.strip()]


def entry_point_dirs() -> list[Path]:
    """Manifest dirs registered under the `chamber.engines` entry-point group, by name.

    Each value names a package whose dir holds `<engine id>.toml` manifests. A
    top-level package is located without being imported.
    """
    dirs: list[Path] = []
    for ep in sorted(metadata.entry_points(group=ENTRY_POINT_GROUP), key=lambda e: e.name):
        try:
            spec = importlib.util.find_spec(ep.value)
        except (ImportError, ValueError):
            spec = None
        if spec is None or not spec.submodule_search_locations:
            warnings.warn(
                f"{ENTRY_POINT_GROUP} entry point {ep.name!r} names {ep.value!r}, which is "
                "not an importable package; skipped",
                stacklevel=2,
            )
            continue
        dirs.append(Path(next(iter(spec.submodule_search_locations))).resolve())
    return dirs


def manifest_dirs(environ: Mapping[str, str] | None = None) -> list[Path]:
    """Every manifest dir in priority order: built-in, entry points, `$CHAMBER_ENGINE_PATH`."""
    return [MANIFEST_DIR, *entry_point_dirs(), *engine_path_dirs(environ)]


def find_manifest(engine_id: str, environ: Mapping[str, str] | None = None) -> Path | None:
    """The `<engine_id>.toml` that defines `engine_id` (first in priority order), if any."""
    for directory in manifest_dirs(environ):
        path = directory / f"{engine_id}.toml"
        if path.is_file():
            return path
    return None


def manifest_table(
    engine_id: str, table: Literal["kit", "graphics"], environ: Mapping[str, str] | None = None
) -> dict[str, str]:
    """One `name -> module:attr` table (`[kit]` / `[graphics]`) of `engine_id`'s raw manifest.

    Stdlib only (no validation into an `EngineProfile`): what the world process reads.
    """
    path = find_manifest(engine_id, environ)
    if path is None:
        raise UnknownEngineError(f"no manifest for engine {engine_id!r}")
    data = tomllib.loads(path.read_text(encoding="utf-8")).get(table) or {}
    return {str(k): str(v) for k, v in data.items()}


def load_engines(
    dirs: Iterable[Path] | None = None, *, environ: Mapping[str, str] | None = None
) -> tuple[dict[str, EngineProfile], dict[str, str]]:
    """`(profiles by id, manifest path by id)` from `dirs` (default: `manifest_dirs()`)."""
    profiles: dict[str, EngineProfile] = {}
    sources: dict[str, str] = {}
    for directory in manifest_dirs(environ) if dirs is None else dirs:
        directory = Path(directory)
        if not directory.is_dir():
            warnings.warn(
                f"engine manifest dir {directory} is not a directory; skipped", stacklevel=2
            )
            continue
        for path in sorted(directory.glob("*.toml")):
            profile = load_manifest(path)
            existing = profiles.get(profile.engine_id)
            if existing is not None and existing != profile:
                raise EngineManifestError(
                    f"{path}: engine {profile.engine_id!r} is already defined by "
                    f"{sources[profile.engine_id]}"
                )
            profiles.setdefault(profile.engine_id, profile)
            sources.setdefault(profile.engine_id, str(path))
    return profiles, sources


# Registered engines by id. `register_engine` adds to it; `BUILTIN_ENGINES` in
# `chamber.spec.runtime_spec` is this same dict.
ENGINES: dict[str, EngineProfile] = {}
# Manifest file of each loaded engine (absent for engines registered in code).
ENGINE_SOURCES: dict[str, str] = {}


def register_engine(profile: EngineProfile, *, replace: bool = False) -> EngineProfile:
    """Add `profile` to the registry. Re-registering an equal profile is a no-op."""
    existing = ENGINES.get(profile.engine_id)
    if existing is not None and existing != profile and not replace:
        raise ValueError(f"Engine {profile.engine_id!r} is already registered differently")
    ENGINES[profile.engine_id] = profile
    return profile


def reload_engines(environ: Mapping[str, str] | None = None) -> dict[str, EngineProfile]:
    """Re-read the built-in manifests and `$CHAMBER_ENGINE_PATH` into `ENGINES` in place."""
    profiles, sources = load_engines(environ=environ)
    # Unchanged engines keep their profile object (module constants stay `is`-identical).
    profiles = {k: ENGINES[k] if ENGINES.get(k) == v else v for k, v in profiles.items()}
    ENGINES.clear()
    ENGINES.update(profiles)
    ENGINE_SOURCES.clear()
    ENGINE_SOURCES.update(sources)
    return ENGINES


def resolve_engine_profile(
    engine: str, registry: dict[str, EngineProfile] | None = None
) -> EngineProfile:
    profiles = ENGINES if registry is None else registry
    try:
        return profiles[engine]
    except KeyError:
        known = ", ".join(sorted(profiles)) or "none"
        raise UnknownEngineError(
            f"Unknown engine {engine!r}; registered engines: {known}"
        ) from None


reload_engines()

DUMMY_ENGINE = ENGINES["dummy@0.1"]
MUJOCO_ENGINE = ENGINES["mujoco@3.2"]
MANISKILL3_ENGINE = ENGINES["maniskill3@3.0"]
BLENDER_ENGINE = ENGINES["blender@4.2"]
ISAACSIM_ENGINE = ENGINES["isaacsim@5.1"]


__all__ = [
    "PARADIGM_KINDS",
    "BLENDER_ENGINE",
    "DUMMY_ENGINE",
    "ENGINES",
    "ENGINE_PATH_ENV",
    "ENGINE_PATTERN",
    "ENGINE_SOURCES",
    "ENTRY_POINT_GROUP",
    "ISAACSIM_ENGINE",
    "MANIFEST_DIR",
    "MANISKILL3_ENGINE",
    "MUJOCO_ENGINE",
    "WORLD_MAIN_COMMAND",
    "EngineCapabilities",
    "EngineKind",
    "EngineResources",
    "EngineManifestError",
    "EngineProfile",
    "HeadlessGL",
    "Paradigm",
    "Parallelism",
    "Transport",
    "UnknownEngineError",
    "engine_path_dirs",
    "entry_point_dirs",
    "find_manifest",
    "load_engines",
    "load_manifest",
    "manifest_dirs",
    "manifest_table",
    "paradigm_for",
    "profile_from_manifest",
    "register_engine",
    "reload_engines",
    "resolve_engine_profile",
]
