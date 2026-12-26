"""`BwrapEnvironment`: a persistent bubblewrap sandbox per Harbor environment.

Dev / Dockerless-cluster track (`chamber run --env bwrap`), built on the M0
spike's Approach A (m0_bwrap_spike_report.md):

* One long-lived `bwrap` process per environment whose init is a stdlib exec
  server (`server.py`) listening on `<sandbox>/ctl/exec.sock`. Every
  `exec()` is a request on that socket, so state, background processes and
  the loopback world server persist across calls.
* The sandbox runs under a dedicated, unprivileged host uid per trial
  (`setpriv --reuid=U --regid=U --clear-groups`) when Harbor runs as root, so
  sandbox code cannot signal host processes and teardown is "kill every
  process with uid U". Without root it falls back to the caller's uid and
  identifies the sandbox by its user-namespace inode.
* Rootfs: `--tmpfs /`, host `/usr` `/etc` `/opt` `/sys` read-only, private
  writable `/app` `/tests` `/logs` `/tmp` `/installed-agent`
  `/root` `/ctl` (no `/solution` until Harbor's OracleAgent uploads one),
  Harbor's trial dirs bound at `/logs/{agent,verifier,artifacts}`
  (so `mounted=True`), optional read-only Chamber venv, `--unshare-net`.
* GPUs are hard-pinned: only the selected `/dev/nvidiaN` nodes are bound and
  `CUDA_VISIBLE_DEVICES=0..n-1`. Without explicit `pinned_gpu_ids`, `start()`
  takes the trial's lease from `chamber.gpu`'s broker (published by
  `GpuSlotPlugin`) or acquires one from the active pool (released in `stop()`);
  `CHAMBER_HOST_GPU` and the trial stamp record the host index(es).
* For a Chamber `kind = "world"` task, `start()` of the agent environment
  launches the `RuntimeSpec`'s world process inside the sandbox and returns
  only after `127.0.0.1:$CHAMBER_WORLD_PORT/health` answers 200.

* Engine images: when the engine env is needed (the world of a `kind = "world"` agent env,
  both sandboxes of a `kind = "build"` task), the engine declares a standard OCI `image`
  and no engine venv is configured or found, `start()` pulls that image once into a
  shared cache with `chamber.environments.oci_rootfs` (daemonless, digest-checked) and the
  sandbox runs on its rootfs (`/usr`, `/etc`, `/opt`) instead of the host OS
  (`--ek engine_image=never` keeps the host OS).

Honest capabilities: `gpus`, `disable_internet`, `mounted`. There is no egress
allowlist, no Compose, and no PID namespace (the host kernel forbids nested
`/proc`), so this backend is stamped `dev_only: true`; release runs use Docker.
"""

import asyncio
import contextlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import (
    EnvironmentCapabilities,
    EnvironmentResourceCapabilities,
)
from harbor.environments.options import EnvironmentOptions
from pydantic import Field

from chamber.environments import oci_rootfs
from chamber.environments.assets import AssetResolutionError, asset_host_path, stage_inputs
from chamber.environments.bwrap import procs
from chamber.environments.bwrap.layout import (
    MAX_SOCKET_PATH,
    OUTBOX_DIR,
    SANDBOX_DIRS,
    SERVER_NAME,
    XFER_DIR,
    Bind,
    SandboxLayout,
    parse_dockerfile,
    resolve_copy,
)
from chamber.environments.roles import Role, resolve_role
from chamber.format.build import (
    build_task_world,
    load_runtime_spec,
    main_env,
    world_env,
    world_python_env,
)
from chamber.format.runtime_spec import INPUT_DIR, RuntimeSpec
from chamber.gpu.broker import EnvironmentGpuSlot, acquire_environment_slot
from chamber.gpu.pool import GpuRequest
from chamber.sdk.record import SECRET_ENV, ensure_trial_secret, read_trial_secret
from chamber.sdk.track import DEFAULT_TRACK, TRACK_ENV
from chamber.spec.engines import EngineProfile, UnknownEngineError, resolve_engine_profile
from chamber.spec.schema import ChamberMetaMissingError

ENV_TYPE = "bwrap"
SERVER_SOURCE = Path(__file__).with_name("server.py")
WORLD_LOG = "/logs/agent/chamber-world.log"
WORLD_PID = "/ctl/world.pid"
ROOT_USERS = {None, "root", 0, "0"}
TASK_WORLD_STAGE = "task-world"  # Host-owned copy of the task's world/ dir, bound read-only.
# Host-owned, sha256-checked copy of the task's `build.inputs`, bound read-only at /app/input.
TASK_INPUT_STAGE = "task-input"
STAGE_DIR = "stage"  # Mount points for root-staged engine paths (`staging.py`).
OVERLAY_DIR = "overlays"  # Per-trial writable dirs bound inside read-only engine dirs.
CHAMBER_PY_DIR = "/chamber/py"  # PYTHONPATH entry holding Chamber's package (read-only).
OCI_CACHE_ENV = "CHAMBER_OCI_CACHE"  # Root of the pulled engine images (`<root>/oci/...`).
# Interpreters the exec server may run as inside an image rootfs, in order.
ROOTFS_PYTHONS = ("/usr/bin/python3", "/usr/local/bin/python3")


class BwrapOptions(EnvironmentOptions):
    """`--ek` kwargs for `BwrapEnvironment`."""

    auto_mounting: bool = Field(default=True, description="Bind Harbor's trial dirs (default on).")
    sandbox_root: str | None = Field(
        default=None,
        description="Parent dir for per-sandbox dirs; default $CHAMBER_BWRAP_ROOT or "
        "<tmp>/chamber-bwrap. Keep it short: it holds the exec socket path.",
    )
    venv_path: str | None = Field(
        default=None,
        description="Read-only venv bound into the sandbox (put first on PATH); default "
        "$CHAMBER_VENV, else the venv running Chamber.",
    )
    engine_venv_path: str | None = Field(
        default=None,
        description="Read-only venv the world process runs in, for engines that declare one "
        "(e.g. mujoco@3.2); default $CHAMBER_ENGINE_VENV_<NAME>, else "
        "<$CHAMBER_ENGINE_VENV_ROOT or the Chamber venv's parent dir>/<name> if it exists.",
    )
    isolate_uid: bool | None = Field(
        default=None, description="Run under a per-trial host uid; default: when root."
    )
    uid_base: int = Field(default=61000, ge=1000)
    uid_slots: int = Field(default=512, ge=1)
    uid_lock_dir: str | None = Field(
        default=None, description="flock dir for uid leases; default <sandbox_root>/.uid-locks."
    )
    pinned_gpu_ids: list[int] | None = None
    gpu_admission_timeout_sec: float | None = Field(
        default=None, description="Max wait for a GPU lease from the active pool (None: forever)."
    )
    seed: int | None = Field(default=None, description="Override the world seed.")
    track: Literal["coding", "vlm", "policy", "oracle"] = Field(
        default=DEFAULT_TRACK,
        description="Agent track the world enforces (tool allowlist, step budget) and signs "
        "into the episode record; `chamber run` sets it from --agent.",
    )
    server_python: str = "/usr/bin/python3"
    bwrap_path: str = "bwrap"
    setpriv_path: str = "setpriv"
    start_timeout_sec: float = Field(default=30.0, gt=0)
    world_ready_timeout_sec: float | None = Field(
        default=None,
        gt=0,
        description="Max wait for the world's /health; default the engine profile's "
        "`ready_timeout_sec` (60 s; isaacsim@5.1: 300 s).",
    )
    engine_cache_path: str | None = Field(
        default=None,
        description="Read-only host dir copied (`cp -a`) into the engine's `prewarm_cache` "
        "sandbox path per trial; default $CHAMBER_ENGINE_CACHE_<NAME>.",
    )
    engine_extra_ro_paths: list[str] | None = Field(
        default=None,
        description="More read-only host paths for the engine (`/src` or `/src=/target`); "
        "default $CHAMBER_ENGINE_EXTRA_RO_<NAME> (`:`-separated) plus the profile's.",
    )
    keep_sandbox: bool = Field(default=False, description="Keep the sandbox dir after stop.")
    engine_image: Literal["auto", "never"] = Field(
        default="auto",
        description="auto: run the engine env on the engine's OCI image rootfs (pulled with "
        "chamber.environments.oci_rootfs) when no engine venv is configured or found; never: the "
        "host OS.",
    )
    oci_cache_dir: str | None = Field(
        default=None,
        description="Cache root of pulled engine images; default $CHAMBER_OCI_CACHE, else "
        "$CHAMBER_CACHE_DIR, else ~/.cache/chamber.",
    )
    oci_platform: str = Field(default="linux/amd64", description="Image platform to pull.")


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _default_venv() -> str | None:
    if sys.prefix != sys.base_prefix:
        return sys.prefix
    return None


def engine_env_var(prefix: str, name: str) -> str:
    """`CHAMBER_ENGINE_<PREFIX>_<NAME>` for an engine venv name (non-alphanumerics -> `_`)."""
    return f"CHAMBER_ENGINE_{prefix}_" + "".join(c if c.isalnum() else "_" for c in name).upper()


def engine_venv_env_var(name: str) -> str:
    """`CHAMBER_ENGINE_VENV_<NAME>` for an engine venv name (non-alphanumerics -> `_`)."""
    return engine_env_var("VENV", name)


def parse_path_spec(spec: str) -> tuple[str, str]:
    """`/src` or `/src=/target` -> (source, target); both must be absolute."""
    src, eq, target = spec.strip().partition("=")
    target = target if eq else src
    if not src.startswith("/") or not target.startswith("/"):
        raise ValueError(f"engine path {spec!r} must be /src or /src=/target (absolute)")
    return str(PurePosixPath(src)), str(PurePosixPath(target))


def split_env_paths(raw: str | None) -> list[str]:
    return [p for p in (raw or "").split(":") if p.strip()]


def world_launch_script(command: Sequence[str]) -> str:
    """Start the world in `/` in the background (its pid in WORLD_PID).

    An empty PYTHONPATH is unset, so no relative entry can resolve against a cwd.
    """
    return (
        '[ -n "${PYTHONPATH:-}" ] || unset PYTHONPATH\n'
        "cd / || exit 1\n"
        f"nohup {shlex.join(command)} > {WORLD_LOG} 2>&1 < /dev/null &\n"
        f"echo $! > {WORLD_PID}\n"
    )


def chamber_package_dir() -> Path:
    """Host dir of Chamber's pure-Python package (bound for engines without Chamber)."""
    import chamber

    return Path(chamber.__file__).resolve().parent


def pack_package_dirs(adapter: str | None, packs: Sequence[str] = ()) -> dict[str, Path]:
    """`{package: host dir}` of the runtime packs a world needs.

    chamber/0.3: the declared `world.packs` (by name). chamber/0.2: the installed pack
    implementing `adapter` (`pack:` entry, legacy `module:Class` or its module), if any.
    """
    from chamber.spec.packs import find_pack, pack_for_adapter

    if packs:
        found = [find_pack(name) for name in packs]
        return {p.package: p.path for p in found}
    pack = pack_for_adapter(adapter)
    return {} if pack is None else {pack.package: pack.path}


def find_engine_venv(
    name: str,
    *,
    explicit: str | None = None,
    chamber_venv: Path | None = None,
    environ: dict[str, str] | None = None,
) -> Path | None:
    """Resolve an engine's venv: explicit > `$CHAMBER_ENGINE_VENV_<NAME>` > `<root>/<name>`.

    `<root>` is `$CHAMBER_ENGINE_VENV_ROOT`, else the dir holding the Chamber venv
    (on 5090b `/mnt/workspace/chamber/envs`). Auto-discovery only accepts a dir
    with `bin/python`; explicit settings are returned as given.
    """
    env = os.environ if environ is None else environ
    raw = explicit or env.get(engine_venv_env_var(name))
    if raw:
        return Path(raw).resolve()
    root = env.get("CHAMBER_ENGINE_VENV_ROOT")
    if not root and chamber_venv is not None:
        root = str(chamber_venv.parent)
    if root:
        candidate = Path(root) / name
        if (candidate / "bin" / "python").exists():
            return candidate.resolve()
    return None


def _venv_base_prefix(venv: Path) -> Path | None:
    """The interpreter prefix a venv links to (`home = .../bin` in pyvenv.cfg)."""
    cfg = venv / "pyvenv.cfg"
    if not cfg.is_file():
        return None
    for line in cfg.read_text().splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "home" and value.strip():
            return Path(value.strip()).parent
    return None


def _untraversable(path: Path) -> Path | None:
    """First directory on `path` that "other" users cannot search, if any."""
    current = Path(path).resolve()
    for parent in [current, *current.parents]:
        try:
            mode = parent.stat().st_mode
        except OSError:
            continue
        if parent.is_dir() and not mode & 0o001:
            return parent
    return None


def _copy_into(source: Path, dest: Path) -> None:
    if source.is_dir():
        shutil.copytree(source, dest, symlinks=True, dirs_exist_ok=True)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest, follow_symlinks=False)


def _make_readable(root: Path) -> None:
    """chmod a+rX so the unprivileged sandbox uid can read staged uploads."""
    paths = [root] if not root.is_dir() else [root, *root.rglob("*")]
    for path in paths:
        if path.is_symlink():
            continue
        mode = path.stat().st_mode
        extra = 0o555 if path.is_dir() or mode & 0o111 else 0o444
        path.chmod((mode | extra) & 0o7777)


def _store_binds(refs: Sequence[Any], task_dir: Path) -> list[Bind]:
    """Read-only binds of declared assets at their standard mounts.

    Host sources resolve through `chamber.environments.assets.asset_host_path` (store
    assets: `chamber.assets.store_path`, which includes the `chamber assets pull` cache);
    an `optional` asset that the host lacks is skipped (e.g. on CI or a laptop) instead of
    failing the trial.
    """
    binds = []
    for ref in refs:
        target = str(PurePosixPath(ref.mount_path))
        if not target.startswith("/"):
            raise AssetResolutionError(f"asset {ref.name!r} mount {target!r} is not absolute")
        try:
            source = asset_host_path(ref, task_dir)
        except AssetResolutionError:
            if getattr(ref, "optional", False):
                continue
            raise
        binds.append(Bind(str(source), target, read_only=True))
    return binds


class BwrapEnvironment(BaseEnvironment):
    options_model = BwrapOptions
    options: BwrapOptions

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("auto_mounting", True)
        super().__init__(*args, **kwargs)
        resolved = resolve_role(self.environment_dir)
        task_dir, paths = resolved.task_dir, resolved.paths
        # Harbor builds every non-agent environment of a task for its separate verifier.
        self.role: Role = resolved.role or "verifier"
        self.runtime_spec: RuntimeSpec | None = None
        self.engine_lock: str | None = None
        if paths.config_path.is_file():
            # A plain Harbor task (no [metadata.chamber]) gets no world and no Chamber env.
            with contextlib.suppress(ChamberMetaMissingError):
                self.runtime_spec, self.engine_lock = load_runtime_spec(task_dir)
        self.pinned_gpu_ids: list[int] | None = self.options.pinned_gpu_ids
        self.layout: SandboxLayout | None = None
        self._process: asyncio.subprocess.Process | None = None
        self._lease: procs.UidLease | None = None
        self._userns: str | None = None
        self._server_pid: int | None = None
        self._stamp: dict[str, Any] = {}
        self.gpu_slot: EnvironmentGpuSlot | None = None
        self._warned_users: set[str] = set()
        self._stopped = False
        self._verifier_secret: str | None = None
        self._prewarm: dict[str, Any] | None = None
        self.engine_rootfs: oci_rootfs.OciImage | None = None

    # ------------------------------------------------------------------ Harbor API

    @staticmethod
    def type() -> str:
        return ENV_TYPE

    @property
    def capabilities(self) -> EnvironmentCapabilities:
        return EnvironmentCapabilities(gpus=True, disable_internet=True, mounted=True)

    @classmethod
    def resource_capabilities(cls) -> EnvironmentResourceCapabilities:
        # bwrap enforces no CPU/memory limits; Harbor treats requests as advisory.
        return EnvironmentResourceCapabilities()

    def _validate_definition(self) -> None:
        if not self.environment_dir.is_dir():
            raise FileNotFoundError(f"Environment directory not found: {self.environment_dir}")

    @property
    def dev_only(self) -> bool:
        return True

    @property
    def sandbox_uid(self) -> int | None:
        return self._lease.uid if self._lease else None

    # ------------------------------------------------------------------ planning

    def _gpu_count(self) -> int:
        return self.gpu_request().gpus

    def gpu_request(self) -> GpuRequest:
        """This environment's GPU demand (task `[environment].gpus` + Chamber resources)."""
        count, vram = self._effective_gpus, 0.0
        if self.runtime_spec is not None:
            role = self.runtime_spec.resources.agent
            if self.role == "verifier":
                role = self.runtime_spec.resources.verifier
            count = max(count, role.gpus)
            vram = role.vram_gb
        return GpuRequest(self.role, count, vram if count else 0.0)

    @property
    def trial_name(self) -> str:
        return self.trial_paths.trial_dir.name

    async def _acquire_gpus(self) -> None:
        """Pin the trial's leased GPUs unless `pinned_gpu_ids` was given explicitly."""
        if self.pinned_gpu_ids is not None or self.gpu_slot is not None:
            return
        request = self.gpu_request()
        if request.empty:
            return
        self.gpu_slot = await acquire_environment_slot(
            self.trial_name, request, timeout_s=self.options.gpu_admission_timeout_sec
        )
        if self.gpu_slot is not None:
            self.pinned_gpu_ids = self.gpu_slot.gpu_ids

    def _release_gpus(self) -> None:
        if self.gpu_slot is not None:
            self.gpu_slot.release()

    def _gpu_ids(self) -> list[int]:
        count = self._gpu_count()
        if count == 0:
            return []
        ids = list(self.pinned_gpu_ids or [])
        if len(ids) < count:
            raise RuntimeError(
                f"{self.session_id} needs {count} GPU(s) but pinned_gpu_ids={ids}; pass "
                "--ek pinned_gpu_ids=[...] or run with the GPU scheduler (`chamber run --gpu-ids`)."
            )
        return ids[:count]

    def _isolate(self) -> bool:
        if self.options.isolate_uid is not None:
            return self.options.isolate_uid
        return os.geteuid() == 0 and shutil.which(self.options.setpriv_path) is not None

    def _sandbox_root(self) -> Path:
        root = self.options.sandbox_root or os.environ.get("CHAMBER_BWRAP_ROOT")
        if root:
            return Path(root)
        return Path("/tmp") / "chamber-bwrap"

    def _venv(self) -> Path | None:
        raw = self.options.venv_path or os.environ.get("CHAMBER_VENV") or _default_venv()
        return Path(raw).resolve() if raw else None

    def engine_profile(self) -> EngineProfile | None:
        if self.runtime_spec is None:
            return None
        try:
            return resolve_engine_profile(self.runtime_spec.engine_id)
        except UnknownEngineError:
            return None

    def _runs_world(self) -> bool:
        spec = self.runtime_spec
        return self.role == "agent" and spec is not None and spec.world is not None

    def _is_build(self) -> bool:
        return self.runtime_spec is not None and self.runtime_spec.build is not None

    def _uses_engine_env(self) -> bool:
        """World tasks: the agent env's world process. Build tasks: agent AND verifier."""
        return self._runs_world() or self._is_build()

    def _engine_venv(self, chamber_venv: Path | None) -> Path | None:
        """The engine's own venv (None: run from the Chamber venv).

        `kind = "world"`: only the world process of the agent env runs in it.
        `kind = "build"`: it is the toolchain (e.g. `blender`) of both the agent sandbox
        and the separate verifier, bound read-only and first on PATH.
        """
        profile = self.engine_profile()
        if not self._uses_engine_env() or profile is None or profile.venv is None:
            return None
        return find_engine_venv(
            profile.venv, explicit=self.options.engine_venv_path, chamber_venv=chamber_venv
        )

    # ------------------------------------------------------------------ engine images

    def _oci_cache_root(self) -> Path:
        raw = self.options.oci_cache_dir or os.environ.get(OCI_CACHE_ENV)
        if raw:
            return Path(raw)
        cache = os.environ.get("CHAMBER_CACHE_DIR")
        return Path(cache) if cache else Path.home() / ".cache" / "chamber"

    def engine_image_ref(self) -> str | None:
        """The OCI image to run the engine env on, or None (host OS + venvs).

        Only when this sandbox needs the engine env, the engine declares an image, and no
        engine venv is configured (`--ek engine_venv_path`, `$CHAMBER_ENGINE_VENV_<NAME>`)
        or discovered next to the Chamber venv.
        """
        spec, profile = self.runtime_spec, self.engine_profile()
        if self.options.engine_image == "never" or spec is None or profile is None:
            return None
        if not self._uses_engine_env() or not spec.engine_image:
            return None
        if profile.venv is not None and self._engine_venv(self._venv()) is not None:
            return None
        digest = spec.engine_image_digest
        return spec.engine_image + (f"@{digest}" if digest else "")

    def resolve_engine_rootfs(self) -> oci_rootfs.OciImage | None:
        """Pull (or reuse from the cache) the engine image this sandbox runs on."""
        ref = self.engine_image_ref()
        if ref is None:
            return None
        self.engine_rootfs = oci_rootfs.pull_image(
            ref,
            self._oci_cache_root(),
            platform=self.options.oci_platform,
            log=self.logger.debug,
        )
        return self.engine_rootfs

    def _rootfs_python(self, rootfs: Path) -> str:
        for candidate in ROOTFS_PYTHONS:
            if (rootfs / candidate.lstrip("/")).exists():
                return candidate
        raise RuntimeError(
            f"engine image {self.engine_rootfs.reference if self.engine_rootfs else ''} has no "
            f"python3 ({' or '.join(ROOTFS_PYTHONS)}) for the bwrap exec server"
        )

    def _task_world_mounts(self, sandbox_dir: Path) -> list[Bind]:
        if self._is_build():
            # Build inputs (e.g. world/spec.yaml): read-only for the agent and the verifier.
            target = build_task_world(self.runtime_spec) if self.runtime_spec else None
            binds = (
                [Bind(str(sandbox_dir / TASK_WORLD_STAGE), target, read_only=True)]
                if target
                else []
            )
            return binds + self._task_input_mounts(sandbox_dir)
        if not self._runs_world():
            return []
        world = self.runtime_spec.process("world") if self.runtime_spec else None
        target = (world.env if world else {}).get("CHAMBER_TASK_WORLD_DIR")
        if not target:
            return []
        return [Bind(str(sandbox_dir / TASK_WORLD_STAGE), target, read_only=True)]

    def _task_input_mounts(self, sandbox_dir: Path) -> list[Bind]:
        """`build.inputs`: one staged dir, read-only at /app/input, for agent AND verifier.

        Bound after the writable `/app`, so the agent can neither modify nor replace the
        reference media; the verifier stages its own copy from the task dir / store.
        """
        if self.runtime_spec is None or not self.runtime_spec.readonly_inputs:
            return []
        return [Bind(str(sandbox_dir / TASK_INPUT_STAGE), INPUT_DIR, read_only=True)]

    def _ro_binds(self, venv: Path | None, engine_venv: Path | None = None) -> list[str]:
        binds: list[str] = []
        covered = [PurePosixPath(p) for p in ("/usr", "/etc", "/opt")]

        def add(path: Path) -> None:
            pp = PurePosixPath(path)
            if any(pp == c or pp.is_relative_to(c) for c in covered):
                return
            binds.append(str(path))
            covered.append(pp)

        for path in (venv, engine_venv):
            if path is None:
                continue
            add(path)
            base = _venv_base_prefix(path)
            if base is not None:
                add(base.resolve())
        return binds

    def _base_env(
        self,
        dockerfile_env: dict[str, str],
        venv: Path | None,
        engine_venv: Path | None = None,
    ) -> dict[str, str]:
        env: dict[str, str] = {}
        if self.runtime_spec is not None and self.role == "agent":
            env |= main_env(self.runtime_spec)
        env |= dockerfile_env
        if self.engine_lock:
            env["CHAMBER_ENGINE_LOCK"] = self.engine_lock
        env["CHAMBER_ROLE"] = self.role
        if venv is not None:
            env["VIRTUAL_ENV"] = str(venv)
            env["PATH"] = f"{venv}/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
        if engine_venv is not None and self._is_build():
            # Build toolchain first (bin/blender, bin/python with the engine's packages),
            # then the Chamber venv.
            env["VIRTUAL_ENV"] = str(engine_venv)
            env["CHAMBER_ENGINE_VENV"] = str(engine_venv)
            rest = env.get("PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
            env["PATH"] = f"{engine_venv}/bin:{rest}"
        if self._build_uses_host_chamber():
            # The host's Chamber package (bound read-only) shadows any stale copy in the
            # toolchain venv and stands in for an editable install whose source is not
            # bound, so `python3 -m chamber.runtime.verify_runner` grades with the same
            # Chamber that staged the task.
            env["PYTHONPATH"] = CHAMBER_PY_DIR
        return env

    def _build_uses_host_chamber(self) -> bool:
        """Build task on the host OS (no engine image): bind the host's Chamber package."""
        return self._is_build() and self.engine_rootfs is None

    def _world_profile(self) -> EngineProfile | None:
        """The engine profile when this sandbox runs the engine's world process."""
        return self.engine_profile() if self._runs_world() else None

    def _engine_extra_ro(self) -> list[tuple[str, str]]:
        profile = self._world_profile()
        if profile is None:
            return []
        specs = list(profile.extra_ro_paths)
        if self.options.engine_extra_ro_paths is not None:
            specs += self.options.engine_extra_ro_paths
        elif (var := profile.env_var("EXTRA_RO")) is not None:
            specs += split_env_paths(os.environ.get(var))
        return [parse_path_spec(spec) for spec in specs]

    def _engine_overlays(self) -> list[str]:
        profile = self._world_profile()
        if profile is None:
            return []
        targets = list(profile.writable_overlays)
        if (var := profile.env_var("OVERLAYS")) is not None:
            targets += split_env_paths(os.environ.get(var))
        return [parse_path_spec(t)[1] for t in targets]

    def _engine_cache_source(self) -> Path | None:
        profile = self._world_profile()
        if profile is None or profile.prewarm_cache is None:
            return None
        raw = self.options.engine_cache_path
        if raw is None and (var := profile.env_var("CACHE")) is not None:
            raw = os.environ.get(var)
        return Path(raw) if raw else None

    def _engine_binds(self, sandbox_dir: Path) -> list[Bind]:
        """Read-only extra engine paths, writable overlays and Chamber's package."""
        binds = [Bind(src, target, read_only=True) for src, target in self._engine_extra_ro()]
        for i, target in enumerate(self._engine_overlays()):
            binds.append(Bind(str(sandbox_dir / OVERLAY_DIR / str(i)), target))
        profile = self._world_profile()
        if self._build_uses_host_chamber():
            binds.append(
                Bind(str(chamber_package_dir()), f"{CHAMBER_PY_DIR}/chamber", read_only=True)
            )
        if profile is not None and profile.chamber_pythonpath:
            binds.append(
                Bind(str(chamber_package_dir()), f"{CHAMBER_PY_DIR}/chamber", read_only=True)
            )
            # The task's benchmark runtime pack(s) (packs/*), next to Chamber on PYTHONPATH.
            world = self.runtime_spec.world if self.runtime_spec is not None else None
            adapter = (world.entry or world.adapter) if world is not None else None
            names = [p.name for p in world.packs] if world is not None else []
            for package, path in sorted(pack_package_dirs(adapter, names).items()):
                binds.append(Bind(str(path), f"{CHAMBER_PY_DIR}/{package}", read_only=True))
        return binds + self._asset_binds() + self._verify_asset_binds()

    def _asset_binds(self) -> list[Bind]:
        """Read-only scene assets at their standard mounts (`/opt/chamber/assets/...`).

        World tasks: in the agent env, which runs the world. Build tasks: in both the agent
        and the separate verifier (they are the build inputs). Host sources come from
        `chamber.environments.assets` (`chamber.assets.store_path` for store assets).
        """
        spec = self.runtime_spec
        if spec is None or not spec.readonly_assets or not self._uses_engine_env():
            return []
        task_dir = self.environment_dir.resolve().parent
        return _store_binds(spec.readonly_assets, task_dir)

    def _verify_asset_binds(self) -> list[Bind]:
        """`verify.assets` (offline metric weights): read-only in the separate verifier only,
        at `/opt/chamber/verify-assets/<name>/<version>`. The agent never sees them."""
        spec = self.runtime_spec
        if spec is None or not spec.verifier_assets or self.role != "verifier":
            return []
        task_dir = self.environment_dir.resolve().parent
        return _store_binds(spec.verifier_assets, task_dir)

    def _stage_untraversable(self, layout: SandboxLayout) -> list[tuple[str, str]]:
        """Root only: route read-only engine paths the sandbox uid cannot reach via staging.

        Each such path is bind-mounted read-only (in a private mount namespace, by
        `staging.py`) onto `<sandbox>/stage/<i>`, which bwrap then binds back onto the
        original path. Those sources are exempt from `_check_traversable`; every other
        bind keeps the strict check.
        """
        stage_root = layout.sandbox_dir / STAGE_DIR
        pairs: list[tuple[str, str]] = []
        staged: dict[str, str] = {}

        def stage(source: str) -> str:
            # One stage dir per source, however many sandbox paths bind it (e.g. a repo that
            # is both an engine path and a task asset).
            if source in staged:
                return staged[source]
            stage_dir = stage_root / str(len(pairs))
            stage_dir.mkdir(parents=True, mode=0o755)
            stage_root.chmod(0o755)
            stage_dir.chmod(0o755)
            pairs.append((source, str(stage_dir)))
            staged[source] = str(stage_dir)
            return str(stage_dir)

        kept: list[str] = []
        staged_ro: list[Bind] = []
        for path in layout.ro_binds:
            if _untraversable(Path(path)) is None:
                kept.append(path)
            else:
                staged_ro.append(Bind(stage(path), path, read_only=True))
        binds: list[Bind] = []
        for bind in layout.engine_binds:
            if bind.read_only and _untraversable(Path(bind.source)) is not None:
                if not Path(bind.source).exists():
                    raise FileNotFoundError(f"engine path {bind.source} does not exist")
                bind = Bind(stage(bind.source), bind.target, read_only=True)
            binds.append(bind)
        layout.ro_binds = kept
        layout.engine_binds = staged_ro + binds
        if layout.system_root is not None and _untraversable(Path(layout.system_root)):
            # An engine image rootfs in an untraversable cache (e.g. under /root).
            layout.system_bind_root = stage(layout.system_root)
        layout.staged = pairs
        return pairs

    def _extra_binds(self) -> list[Bind]:
        binds = []
        for mount in self._mounts:
            if mount.get("type") != "bind":
                raise ValueError(f"bwrap supports only bind mounts, got {mount}")
            binds.append(
                Bind(mount["source"], mount["target"], read_only=bool(mount.get("read_only")))
            )
        return binds

    def plan(self, sandbox_dir: Path) -> SandboxLayout:
        """The sandbox layout for this environment (pure apart from reading files)."""
        dockerfile = self.environment_dir / "Dockerfile"
        lite = parse_dockerfile(dockerfile.read_text()) if dockerfile.is_file() else None
        workdir = self.task_env_config.workdir or (lite.workdir if lite else None) or "/app"
        image = self.engine_rootfs
        # On an engine image the image's own Python (with Chamber) replaces the host venvs.
        venv = None if image is not None else self._venv()
        engine_venv = None if image is not None else self._engine_venv(venv)
        env = image.env() if image is not None else {}
        env |= self._base_env(lite.env if lite else {}, venv, engine_venv)
        return SandboxLayout(
            sandbox_dir=sandbox_dir,
            server_python=(
                self._rootfs_python(image.rootfs)
                if image is not None
                else self.options.server_python
            ),
            system_root=str(image.rootfs) if image is not None else None,
            unshare_net=not self._network_is_public,
            workdir=workdir,
            env=env | (self.gpu_slot.env() if self.gpu_slot else {}),
            extra_binds=self._extra_binds(),
            ro_binds=self._ro_binds(venv, engine_venv),
            ro_mounts=self._task_world_mounts(sandbox_dir),
            engine_binds=self._engine_binds(sandbox_dir),
            gpu_ids=self._gpu_ids(),
            setpriv_uid=None,
            bwrap_path=self.options.bwrap_path,
            setpriv_path=self.options.setpriv_path,
        )

    # ------------------------------------------------------------------ start

    def _prepare_dirs(self, layout: SandboxLayout) -> None:
        layout.sandbox_dir.mkdir(parents=True, exist_ok=False)
        layout.sandbox_dir.chmod(0o755)
        for name in SANDBOX_DIRS:
            layout.host_dir(name).mkdir(mode=0o755)
        layout.xfer_host_dir.mkdir(mode=0o755)
        # Mount points nested in another bind must exist before bwrap runs.
        all_binds = layout.all_binds()
        for bind in layout.extra_binds:
            source = Path(bind.source)
            if not source.exists():
                source.mkdir(parents=True)
                if not bind.read_only:
                    source.chmod(0o777)  # Like Harbor's own mount dirs: writable by the sandbox.
            target = PurePosixPath(bind.target)
            parents = [
                b
                for b in all_binds
                if b is not bind
                and not b.read_only
                and target != PurePosixPath(b.target)
                and target.is_relative_to(b.target)
            ]
            if parents:
                parent = max(parents, key=lambda b: len(PurePosixPath(b.target).parts))
                rel = target.relative_to(parent.target)
                Path(parent.source, *rel.parts).mkdir(parents=True, exist_ok=True)
        workdir_host = layout.host_path(layout.workdir)
        if workdir_host is not None:
            workdir_host.mkdir(parents=True, exist_ok=True)
        for mount in layout.ro_mounts:
            if Path(mount.source).name == TASK_WORLD_STAGE:
                self._stage_task_world(Path(mount.source))
            elif Path(mount.source).name == TASK_INPUT_STAGE:
                self._stage_task_inputs(Path(mount.source))
        for bind in layout.engine_binds:
            if not bind.read_only and Path(bind.source).parent.name == OVERLAY_DIR:
                Path(bind.source).mkdir(parents=True, exist_ok=True)
                Path(bind.source).parent.chmod(0o755)
        self._prewarm_engine_cache(layout)
        shutil.copy2(SERVER_SOURCE, layout.ctl_host_dir / SERVER_NAME)
        (layout.ctl_host_dir / SERVER_NAME).chmod(0o644)

    def _prewarm_engine_cache(self, layout: SandboxLayout) -> None:
        """Seed the engine's writable cache dir (e.g. Kit's /tmp/kit) from a host cache.

        A read-only mount of a warm shader cache is as slow as a cold one (Kit must write
        next to it), so each trial gets its own `cp -a` copy (~0.12 s for 313 MB).
        """
        profile = self._world_profile()
        if profile is None or profile.prewarm_cache is None:
            return
        dest = layout.host_path(profile.prewarm_cache)
        if dest is None:
            raise ValueError(
                f"{profile.engine_id} prewarm_cache {profile.prewarm_cache} is not under a "
                "writable sandbox dir"
            )
        dest.mkdir(parents=True, exist_ok=True)
        source = self._engine_cache_source()
        started = time.monotonic()
        copied = False
        if source is not None and source.is_dir():
            subprocess.run(["cp", "-a", f"{source}/.", f"{dest}/"], check=True)
            copied = True
        self._prewarm = {
            "target": profile.prewarm_cache,
            "source": str(source) if source else None,
            "copied": copied,
            "seconds": round(time.monotonic() - started, 3),
        }

    def _stage_task_world(self, dest: Path) -> None:
        """Copy the task's world/ dir to a host-owned, world-readable dir (bound read-only)."""
        source = self.environment_dir.resolve().parent / "world"
        if source.is_dir():
            shutil.copytree(source, dest, symlinks=False)
        else:
            dest.mkdir()
        _make_readable(dest)

    def _stage_task_inputs(self, dest: Path) -> None:
        """Copy `build.inputs` to a host-owned, world-readable dir, checking each sha256."""
        assert self.runtime_spec is not None
        stage_inputs(self.runtime_spec, self.environment_dir.resolve().parent, dest)
        _make_readable(dest)

    def _apply_copies(self, layout: SandboxLayout) -> list[str]:
        dockerfile = self.environment_dir / "Dockerfile"
        if not dockerfile.is_file():
            return []
        lite = parse_dockerfile(dockerfile.read_text())
        copied = []
        for sources, dest in lite.copies:
            for src, target in resolve_copy(self.environment_dir, sources, dest, lite.workdir):
                host = layout.host_path(target)
                if host is None:
                    raise ValueError(
                        f"Dockerfile COPY to {target} is outside the sandbox's writable dirs"
                    )
                _copy_into(src, host)
                copied.append(target)
        for line in lite.ignored:
            self.logger.debug(f"bwrap: ignoring Dockerfile instruction: {line}")
        return copied

    def _check_traversable(self, layout: SandboxLayout) -> None:
        paths = [layout.sandbox_dir, *(Path(b.source) for b in layout.extra_binds)]
        paths += [Path(p) for p in layout.ro_binds]
        paths += [Path(b.source) for b in layout.ro_mounts]
        root = layout.system_bind_root or layout.system_root
        paths += [Path(root)] if root is not None else []
        # Staged engine paths are already routed via their 0755 stage dirs here.
        paths += [Path(b.source) for b in layout.engine_binds]
        for path in paths:
            blocked = _untraversable(path)
            if blocked is not None:
                raise PermissionError(
                    f"{path} is not reachable by the unprivileged sandbox uid: {blocked} "
                    "lacks o+x. Use world-traversable dirs (e.g. under /mnt/workspace)."
                )

    async def start(self, force_build: bool) -> None:
        await self._acquire_gpus()
        try:
            await self._start(force_build)
        except BaseException:
            self._release_gpus()
            raise

    def _signs_records(self) -> bool:
        """A Chamber world task: its world signs the record and its verifier checks it."""
        spec = self.runtime_spec
        return spec is not None and spec.world is not None

    def _load_verifier_secret(self) -> None:
        """Separate verifier: read the secret the agent env created in the host trial dir."""
        if self.role != "verifier" or not self._signs_records():
            return
        self._verifier_secret = read_trial_secret(self.trial_paths.trial_dir)
        if self._verifier_secret is None:
            self.logger.warning("bwrap verifier: no trial record secret; every record grades 0")

    def _reset_verifier_dir(self) -> list[str]:
        """Separate verifier: empty the host trial's verifier dir before the sandbox starts.

        The agent sandbox has the same host dir bound at /logs/verifier. Harbor's own
        `empty_dirs` runs inside the verifier sandbox under its unprivileged uid, which
        cannot delete subdirectories the agent planted there (e.g. forged renders/); the
        host can, so nothing the agent wrote under /logs/verifier reaches the verifier.
        """
        if self.role != "verifier":
            return []
        sources = [m["source"] for m in self._mounts if m.get("target") == "/logs/verifier"]
        root = Path(sources[-1]) if sources else self.trial_paths.verifier_dir
        removed = []
        if root.is_dir() and not root.is_symlink():
            for child in sorted(root.iterdir()):
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
                removed.append(child.name)
        return removed

    async def _start(self, force_build: bool) -> None:
        self._load_verifier_secret()
        reset = self._reset_verifier_dir()
        if self.engine_rootfs is None:
            await asyncio.to_thread(self.resolve_engine_rootfs)
        sandbox_dir = self._sandbox_root() / uuid.uuid4().hex[:12]
        layout = self.plan(sandbox_dir)
        if len(str(layout.socket_path)) > MAX_SOCKET_PATH:
            raise ValueError(
                f"Socket path {layout.socket_path} is too long for AF_UNIX; set "
                "--ek sandbox_root=<short dir> or $CHAMBER_BWRAP_ROOT."
            )
        self.layout = layout
        layout.sandbox_dir.parent.mkdir(parents=True, exist_ok=True)
        self._prepare_dirs(layout)
        copied = self._apply_copies(layout)
        if self._isolate():
            lock_dir = self.options.uid_lock_dir or self._sandbox_root() / ".uid-locks"
            self._lease = procs.UidAllocator(
                Path(lock_dir),
                base=self.options.uid_base,
                slots=self.options.uid_slots,
            ).acquire()
            layout.setpriv_uid = self._lease.uid
            self._stage_untraversable(layout)
            self._check_traversable(layout)
            for name in SANDBOX_DIRS:
                procs.chown_tree(layout.host_dir(name), self._lease.uid, self._lease.uid)
            procs.chown_tree(layout.sandbox_dir / OVERLAY_DIR, self._lease.uid, self._lease.uid)
        argv = layout.argv()
        log = open(layout.sandbox_dir / "holder.log", "wb")  # noqa: SIM115 - owned by the process
        try:
            self._process = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=log,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log.close()
        self._stamp = {
            "environment": ENV_TYPE,
            "dev_only": True,
            "role": self.role,
            "session_id": self.session_id,
            "sandbox_dir": str(layout.sandbox_dir),
            "isolated_uid": self.sandbox_uid,
            "holder_pid": self._process.pid,
            "gpu_ids": layout.gpu_ids,
            "host_gpu": ",".join(str(i) for i in layout.gpu_ids) or None,
            "gpu_lease": self.gpu_slot.stamp() if self.gpu_slot else None,
            "network": "loopback-only" if layout.unshare_net else "host",
            "engine_lock": self.engine_lock,
            "toolchain_venv": (
                str(self._engine_venv(self._venv()) or "") or None if self._is_build() else None
            ),
            "dockerfile_copies": copied,
            "verifier_dir_reset": reset,
            "staged": [{"source": src, "stage": stage} for src, stage in layout.staged],
            "engine_binds": [
                {"source": b.source, "target": b.target, "read_only": b.read_only}
                for b in layout.engine_binds
            ],
            "prewarm_cache": self._prewarm,
            "engine_image": (
                {
                    "reference": self.engine_rootfs.reference,
                    "digest": self.engine_rootfs.digest,
                    "rootfs": str(self.engine_rootfs.rootfs),
                    "cached": self.engine_rootfs.cached,
                }
                if self.engine_rootfs is not None
                else None
            ),
            "argv": argv,
            "started_at": _now(),
        }
        try:
            ping = await self._wait_ready()
            self._userns = ping.get("userns")
            self._server_pid = ping.get("pid")
            self._stamp |= {"server_pid": self._server_pid, "userns": self._userns}
            await self.ensure_dirs(self._mount_targets(writable_only=True))
            await self.exec(f"mkdir -p {shlex.quote(layout.workdir)}", cwd="/")
            if self.role == "agent" and self.runtime_spec is not None and self.runtime_spec.build:
                output_dir = self.runtime_spec.build.output_dir
                await self.exec(f"mkdir -p {shlex.quote(output_dir)}", cwd="/")
                self._stamp |= {"build": {"output_dir": output_dir}}
            if self.role == "agent" and self.runtime_spec is not None and self.runtime_spec.world:
                await self._start_world()
        except BaseException:
            self._write_stamp()
            await self.stop(delete=not self.options.keep_sandbox)
            raise
        self._write_stamp()
        self.logger.debug(f"bwrap sandbox ready (dev_only): {self._stamp}")

    async def _wait_ready(self) -> dict[str, Any]:
        assert self.layout is not None and self._process is not None
        deadline = time.monotonic() + self.options.start_timeout_sec
        last: Exception | None = None
        while time.monotonic() < deadline:
            if self._process.returncode is not None:
                break
            if self.layout.socket_path.exists():
                try:
                    reply = await self._request({"op": "ping"}, timeout=5)
                    if reply.get("ok"):
                        return reply
                except (TimeoutError, OSError, ValueError) as exc:
                    last = exc
            await asyncio.sleep(0.05)
        log = (self.layout.sandbox_dir / "holder.log").read_text(errors="replace")[-4000:]
        raise RuntimeError(
            f"bwrap sandbox failed to start (rc={self._process.returncode}, last={last!r}):\n{log}"
        )

    async def _start_world(self) -> None:
        spec = self.runtime_spec
        assert spec is not None and spec.world is not None
        world = spec.process("world")
        if world is None or not world.command:
            raise RuntimeError(f"Engine {spec.engine_id!r} defines no world command")
        # Host-decided track: only in the world's launch env, never in main's exec env.
        profile = self.engine_profile()
        env = dict(profile.world_env) if profile is not None else {}
        env |= world_env(spec, self.options.seed) | {TRACK_ENV: self.options.track}
        engine_venv = self._engine_venv(self._venv())
        if engine_venv is not None:
            env |= {
                "VIRTUAL_ENV": str(engine_venv),
                "PATH": f"{engine_venv}/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin"
                ":/sbin:/bin",
            }
        # Chamber's pure-Python source only (never the Chamber venv's site-packages, whose
        # compiled deps are built for another Python), else nothing: no agent-writable dir
        # is ever on the world's import path.
        pythonpath = CHAMBER_PY_DIR if profile is not None and profile.chamber_pythonpath else ""
        env |= world_python_env(pythonpath)
        timeout = self._world_ready_timeout()
        port = spec.world.world_port
        launched = time.monotonic()
        launch = world_launch_script(world.command)
        # The record secret goes only into this launch's env (over the exec socket, never
        # argv); the world pops it and goes non-dumpable before the agent runs. The world
        # starts in `/`, never in the agent-writable workdir.
        result = await self._exec(
            launch,
            cwd="/",
            env=env,
            timeout_sec=30,
            world_secret=ensure_trial_secret(self.trial_paths.trial_dir),
        )
        if result.return_code != 0:
            raise RuntimeError(f"Failed to launch world: {result.stderr or result.stdout}")
        probe = (
            "import os, sys, time, urllib.request\n"
            f"pid = int(open({WORLD_PID!r}).read())\n"
            f"url = 'http://127.0.0.1:{port}/health'\n"
            "opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))\n"
            f"deadline = time.monotonic() + {timeout}\n"
            "while time.monotonic() < deadline:\n"
            "    try:\n"
            "        os.kill(pid, 0)\n"
            "    except ProcessLookupError:\n"
            "        sys.exit('world process exited before becoming healthy')\n"
            "    try:\n"
            "        with opener.open(url, timeout=2) as r:\n"
            "            if r.status == 200:\n"
            "                print(r.read().decode())\n"
            "                sys.exit(0)\n"
            "    except OSError:\n"
            "        pass\n"
            "    time.sleep(0.05)\n"
            "sys.exit('world not healthy before timeout')\n"
        )
        ready = await self.exec(
            f"python3 -c {shlex.quote(probe)}",
            timeout_sec=int(timeout) + 10,
        )
        if ready.return_code != 0:
            log = await self.exec(f"tail -n 50 {WORLD_LOG}")
            raise RuntimeError(
                f"World {spec.engine_id} did not become healthy on 127.0.0.1:{port}: "
                f"{ready.stderr.strip() if ready.stderr else ''}\n{log.stdout}"
            )
        self._stamp |= {
            "world": {
                "address": f"127.0.0.1:{port}",
                "command": list(world.command),
                "seed": int(env["CHAMBER_SEED"]),
                "track": self.options.track,
                "engine_venv": str(engine_venv) if engine_venv else None,
                "ready_timeout_sec": timeout,
                "ready_seconds": round(time.monotonic() - launched, 3),
                "health": (ready.stdout or "").strip(),
                "log": WORLD_LOG,
            }
        }

    def _world_ready_timeout(self) -> float:
        if self.options.world_ready_timeout_sec is not None:
            return self.options.world_ready_timeout_sec
        profile = self.engine_profile()
        return profile.ready_timeout_sec if profile is not None else 60.0

    # ------------------------------------------------------------------ stop

    def _members(self) -> list[int]:
        if self._lease is not None:
            return procs.pids_with_uid(self._lease.uid)
        if self._userns:
            return procs.pids_in_userns(self._userns)
        return []

    async def stop(self, delete: bool) -> None:
        if self._stopped or self.layout is None:
            self._release()
            return
        self._stopped = True
        layout = self.layout
        if self._process is not None and self._process.returncode is None:
            with contextlib.suppress(Exception):
                await self._request({"op": "shutdown"}, timeout=10)
            try:
                await asyncio.wait_for(self._process.wait(), timeout=5)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    self._process.kill()
                await self._process.wait()
        survivors = await asyncio.to_thread(procs.sweep, self._members)
        self._stamp |= {"stopped_at": _now(), "survivors": survivors}
        if survivors:
            self.logger.warning(f"bwrap teardown left processes behind: {survivors}")
        if self._lease is not None:
            uid, gid = os.getuid(), os.getgid()
            for bind in layout.extra_binds:
                await asyncio.to_thread(procs.chown_tree, Path(bind.source), uid, gid)
            if not delete or self.options.keep_sandbox:
                await asyncio.to_thread(procs.chown_tree, layout.sandbox_dir, uid, gid)
        self._write_stamp()
        self._release()
        if delete and not self.options.keep_sandbox:
            await asyncio.to_thread(shutil.rmtree, layout.sandbox_dir, True)
        if survivors:
            raise RuntimeError(f"bwrap teardown left {len(survivors)} process(es): {survivors}")

    def _release(self) -> None:
        if self._lease is not None:
            self._lease.release()
            self._lease = None
        self._release_gpus()

    def _write_stamp(self) -> None:
        if not self._stamp:
            return
        path = self.trial_paths.trial_dir / f"chamber-bwrap-{self.role}.json"
        with contextlib.suppress(OSError):
            path.write_text(json.dumps(self._stamp, indent=2, default=str) + "\n")

    # ------------------------------------------------------------------ exec

    async def _request(self, payload: dict[str, Any], timeout: float | None) -> dict[str, Any]:
        assert self.layout is not None

        async def roundtrip() -> dict[str, Any]:
            reader, writer = await asyncio.open_unix_connection(str(self.layout.socket_path))
            try:
                writer.write(json.dumps(payload).encode() + b"\n")
                await writer.drain()
                data = await reader.read()
            finally:
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()
            if not data:
                raise ConnectionError("bwrap exec server closed the connection")
            reply = json.loads(data)
            if "error" in reply:
                raise RuntimeError(f"bwrap exec server: {reply['error']}")
            return reply

        return await asyncio.wait_for(roundtrip(), timeout=timeout)

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        return await self._exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec, user=user)

    async def _exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
        world_secret: str | None = None,
    ) -> ExecResult:
        if self.layout is None or self._stopped:
            raise RuntimeError("bwrap environment is not running")
        resolved = self._resolve_user(user)
        if resolved not in ROOT_USERS and str(resolved) not in self._warned_users:
            self._warned_users.add(str(resolved))
            self.logger.debug(
                f"bwrap has a single sandbox user; running as root instead of {resolved!r}"
            )
        payload = {
            "op": "exec",
            "cmd": command,
            "cwd": cwd,
            "env": self._exec_env(env, world_secret=world_secret),
            "timeout": timeout_sec,
        }
        host_timeout = None if timeout_sec is None else timeout_sec + 30
        reply = await self._request(payload, timeout=host_timeout)
        result = ExecResult(
            stdout=reply.get("stdout"),
            stderr=reply.get("stderr"),
            return_code=int(reply.get("rc", 1)),
        )
        callback = self._output_callback()
        if callback is not None:
            if result.stdout:
                await callback(result.stdout, "stdout")
            if result.stderr:
                await callback(result.stderr, "stderr")
        return result

    def _exec_env(
        self, env: dict[str, str] | None, *, world_secret: str | None = None
    ) -> dict[str, str] | None:
        """Harbor's merged exec env, with the record secret only where it belongs.

        Agent sandbox: never, except the one world launch (`world_secret`).
        Separate verifier: always, so `verify/checks.py` can authenticate the record.
        """
        merged = dict(self._merge_env(env) or {})
        merged.pop(SECRET_ENV, None)
        if world_secret is None:
            merged.pop(TRACK_ENV, None)  # Agent code never sees (or sets) the world's track.
        if world_secret is not None:
            merged[SECRET_ENV] = world_secret
        elif self.role == "verifier" and self._verifier_secret:
            merged[SECRET_ENV] = self._verifier_secret
        return merged or None

    async def _checked(self, command: str, what: str) -> None:
        result = await self.exec(command, cwd="/", timeout_sec=600)
        if result.return_code != 0:
            raise RuntimeError(f"{what} failed: {result.stderr or result.stdout}")

    # ------------------------------------------------------------------ transfers

    def _stage(self, source: Path) -> tuple[str, Path]:
        """Copy `source` into the host-owned /xfer dir; return (sandbox path, host dir)."""
        assert self.layout is not None
        token = uuid.uuid4().hex
        host_dir = self.layout.xfer_host_dir / token
        host_dir.mkdir(mode=0o755)
        dest = host_dir / source.name
        _copy_into(source, dest)
        _make_readable(host_dir)
        return f"{XFER_DIR}/{token}/{source.name}", host_dir

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        source = Path(source_path)
        if not source.is_file():
            raise FileNotFoundError(f"Source file not found: {source}")
        staged, host_dir = self._stage(source)
        try:
            parent = str(PurePosixPath(target_path).parent)
            await self._checked(
                f"mkdir -p {shlex.quote(parent)} && "
                f"cp --preserve=mode,timestamps {shlex.quote(staged)} {shlex.quote(target_path)}",
                f"upload {source} -> {target_path}",
            )
        finally:
            shutil.rmtree(host_dir, ignore_errors=True)

    async def upload_dir(self, source_dir: Path | str, target_dir: str) -> None:
        source = Path(source_dir)
        if not source.is_dir():
            raise FileNotFoundError(f"Source directory not found: {source}")
        staged, host_dir = self._stage(source)
        try:
            await self._checked(
                f"mkdir -p {shlex.quote(target_dir)} && cp -R --preserve=mode,timestamps "
                f"{shlex.quote(staged)}/. {shlex.quote(target_dir)}/",
                f"upload {source} -> {target_dir}",
            )
        finally:
            shutil.rmtree(host_dir, ignore_errors=True)

    async def _download(self, source: str, target: Path, *, is_dir: bool) -> None:
        assert self.layout is not None
        token = uuid.uuid4().hex
        box = f"{OUTBOX_DIR}/{token}"
        name = "dir" if is_dir else "file"
        copy = (
            f"cp -R {shlex.quote(source)}/. {box}/{name}/"
            if is_dir
            else f"cp -L {shlex.quote(source)} {box}/{name}"
        )
        mkdir = f"mkdir -p {box}/{name}" if is_dir else f"mkdir -p {box}"
        host_box = self.layout.ctl_host_dir / "outbox" / token
        try:
            await self._checked(f"{mkdir} && {copy}", f"download {source}")
            staged = host_box / name
            if staged.is_symlink() or host_box.is_symlink():
                raise RuntimeError(f"Refusing to follow a symlink while downloading {source}")
            if is_dir:
                target.mkdir(parents=True, exist_ok=True)
                shutil.copytree(staged, target, symlinks=True, dirs_exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(staged, target, follow_symlinks=False)
        finally:
            with contextlib.suppress(Exception):
                await self.exec(f"rm -rf {box}", cwd="/", timeout_sec=60)

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        await self._download(source_path, Path(target_path), is_dir=False)

    async def download_dir(self, source_dir: str, target_dir: Path | str) -> None:
        await self._download(source_dir, Path(target_dir), is_dir=True)


__all__ = ["ENV_TYPE", "BwrapEnvironment", "BwrapOptions"]
