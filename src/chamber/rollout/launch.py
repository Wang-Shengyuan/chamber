"""How a host launches `chamber.rollout.task_worker` for a task: engine Python and sandbox.

* `engine_python(venv)`: the engine's interpreter. `$CHAMBER_ENGINE_VENV_<SLUG>` (a venv
  dir or a `python` executable; `<SLUG>` is the manifest's `[host] venv`, else the engine
  name, upper-cased), else
  `$CHAMBER_ENGINE_VENV_ROOT/<venv>/bin/python`, else the host's `sys.executable`.
* `worker_launch(...)`: the worker command and env. `sandbox="local"` runs it directly
  (cwd `/`, `PYTHONSAFEPATH=1`, Chamber's package first on `PYTHONPATH`);
  `sandbox="bwrap"` wraps it in a minimal bubblewrap sandbox (`bwrap_argv`): the host
  root read-only except `/home` and `/root` (credentials; only the engine interpreter's
  prefix under them is bound), a fresh `/proc` (`mount` mode) or—for trusted RL workers on
  K8s pods that refuse procfs mounts—the host's `/proc` read-only (`bind` mode; note that
  same-UID `bind` mode exposes `/proc/<pid>/root` and `/proc/<pid>/environ`, so `eval`
  workers refuse `bind` mode unless `allow_shared_proc=True`), a fresh `/dev` holding only
  the leased `/dev/nvidia{gpu}` (plus the control nodes), a private `/tmp` and PID
  namespace (plus `--unshare-net` in `eval`), `--die-with-parent`, Chamber at
  `/chamber/py` and the task at `/chamber/task`, both read-only. `{gpu}` / `{worker_id}`
  are expanded per worker by `subprocess_worker_factory`. `sandbox="auto"` requires `bwrap`
  in eval, and can fall back to `local` in trusted RL. In `local` mode
  every run gets its own scratch root (`$TMPDIR/chamber-rollout/<run id>`), so concurrent
  runs never collide.
"""

import functools
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from chamber.rollout.protocol import RolloutError
from chamber.rollout.task_env import ENGINE_VENV_PREFIX, ENGINE_VENV_ROOT_ENV, venv_slug
from chamber.sdk.subprocess_env import subprocess_env, validate_env_keys

Sandbox = Literal["auto", "bwrap", "local"]
SANDBOXES: tuple[str, ...] = ("auto", "bwrap", "local")
ProcMode = Literal["mount", "bind"]
# Host root entries never shown to a sandboxed worker (user credentials: ~/.ssh, ~/.aws, ...).
HIDDEN_ROOTS = frozenset({"home", "root"})
WORKER_MODULE = "chamber.rollout.task_worker"
SANDBOX_PY = "/chamber/py"
SANDBOX_TASK = "/chamber/task"
SANDBOX_SCRATCH = "/tmp/chamber-rollout/{worker_id}"
# Device nodes every CUDA / Vulkan client needs besides its own `/dev/nvidia<N>`.
NVIDIA_CONTROL_NODES = (
    "/dev/nvidiactl",
    "/dev/nvidia-uvm",
    "/dev/nvidia-uvm-tools",
    "/dev/nvidia-modeset",
)


def chamber_package_dir() -> Path:
    import chamber

    return Path(chamber.__file__).resolve().parent


def chamber_pythonpath(environ: Mapping[str, str] | None = None, *, overlay: str = "") -> str:
    """`PYTHONPATH` of a host-side Chamber subprocess in an engine interpreter.

    A source checkout (`src/`) goes first on the path; an installed Chamber's
    site-packages never does (it would shadow the engine venv's own packages)."""
    env = os.environ if environ is None else environ
    package = chamber_package_dir()
    own = "" if package.parent.name in {"site-packages", "dist-packages"} else str(package.parent)
    paths = [own, *overlay.split(os.pathsep), *env.get("PYTHONPATH", "").split(os.pathsep)]
    return os.pathsep.join(dict.fromkeys(filter(None, paths)))


def engine_python(
    venv: str,
    *,
    explicit: str | os.PathLike[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    """The engine's Python executable (see the module docstring)."""
    env = subprocess_env(environ)
    raw = str(explicit) if explicit else env.get(ENGINE_VENV_PREFIX + venv_slug(venv))
    if not raw and env.get(ENGINE_VENV_ROOT_ENV):
        candidate = Path(env[ENGINE_VENV_ROOT_ENV]) / venv / "bin" / "python"
        raw = str(candidate) if candidate.exists() else None
    if not raw:
        return sys.executable
    path = Path(raw)
    return str(path / "bin" / "python") if path.is_dir() else str(path)


def engine_bin_dir(venv: str, *, environ: Mapping[str, str] | None = None) -> Path | None:
    """The configured engine venv's `bin/` (same resolution as `engine_python`), else None.

    None when neither `$CHAMBER_ENGINE_VENV_<SLUG>` nor `$CHAMBER_ENGINE_VENV_ROOT/<venv>`
    is configured: the host's own interpreter is never treated as an engine venv."""
    env = os.environ if environ is None else environ
    python = engine_python(venv, environ=env)
    if python == sys.executable and not env.get(ENGINE_VENV_PREFIX + venv_slug(venv)):
        return None
    folder = Path(python).parent
    return folder if folder.is_dir() else None


def _proc_args(proc_mode: ProcMode) -> list[str]:
    """A fresh `/proc` (`mount`), or the host's read-only (`bind`: where mounting is EPERM)."""
    return ["--proc", "/proc"] if proc_mode == "mount" else ["--ro-bind", "/proc", "/proc"]


def bwrap_env_args(env: Mapping[str, str]) -> list[str]:
    """Reset the inner environment even when an outer launcher adds variables."""
    args = ["--clearenv"]
    for key, value in sorted(subprocess_env(env).items()):
        args.extend(("--setenv", key, value))
    return args


@functools.cache
def bwrap_proc_mode(bwrap: str | None = None, *, unshare_net: bool = False) -> ProcMode | None:
    """The `/proc` strategy under which the real worker layout starts here, else None.

    Probes the exact `bwrap_argv` layout (`--tmpfs /`, the root entries, `--dev /dev`, and
    `--unshare-net` when requested) with a fresh `/proc` first, then with the host's bound
    read-only (K8s pods refuse a new procfs mount; note `bind` mode is dev/RL-only because
    same-UID `/proc/<pid>/root` and `/proc/<pid>/environ` remain readable). None off Linux,
    without `bwrap`, or without user namespaces."""
    exe = bwrap or shutil.which("bwrap")
    if exe is None or not sys.platform.startswith("linux"):
        return None
    env = subprocess_env()
    base = [exe, *bwrap_env_args({"PATH": os.defpath}), "--die-with-parent", "--new-session"]
    base += ["--unshare-user", "--unshare-pid"]
    base += ["--unshare-ipc", *(["--unshare-net"] if unshare_net else [])]
    base += ["--tmpfs", "/", *_root_entries(), "--dev", "/dev"]
    for mode in ("mount", "bind"):
        try:
            probe = [*base, *_proc_args(mode), "--chdir", "/", "true"]
            if subprocess.run(probe, env=env, capture_output=True, timeout=10).returncode == 0:
                return mode
        except subprocess.TimeoutExpired:
            continue
        except OSError:
            return None
    return None


def bwrap_usable(bwrap: str | None = None, *, unshare_net: bool = False) -> bool:
    """Whether the worker `bwrap` sandbox starts on this host (Linux, user namespaces)."""
    mode = bwrap_proc_mode(bwrap, unshare_net=unshare_net)
    return mode == "mount" if unshare_net else mode is not None


def resolve_sandbox(sandbox: str) -> Literal["bwrap", "local"]:
    if sandbox not in SANDBOXES:
        raise ValueError(f"sandbox must be one of {SANDBOXES}, got {sandbox!r}")
    if sandbox == "auto":
        return "bwrap" if bwrap_usable() else "local"
    return sandbox  # type: ignore[return-value]


def _root_entries() -> list[str]:
    """Read-only host root binds/symlinks on top of `--tmpfs /` (so `/chamber` can be created).

    `/home` and `/root` (`HIDDEN_ROOTS`) are left out: `bwrap_argv` binds only what a
    worker needs from them (the engine interpreter's prefix, `ro_paths`)."""
    skip = {"dev", "tmp", "proc", "chamber", *HIDDEN_ROOTS}
    args: list[str] = []
    try:
        entries = sorted(os.scandir("/"), key=lambda e: e.name)
    except OSError:
        return [
            item
            for name in (
                "bin",
                "etc",
                "lib",
                "lib64",
                "mnt",
                "opt",
                "sbin",
                "sys",
                "usr",
                "var",
            )
            for item in ("--ro-bind-try", f"/{name}", f"/{name}")
        ]
    for entry in entries:
        if entry.name in skip:
            continue
        if entry.is_symlink():
            args += ["--symlink", os.readlink(entry.path), f"/{entry.name}"]
        else:
            args += ["--ro-bind-try", f"/{entry.name}", f"/{entry.name}"]
    return args


def python_prefixes(python: str | os.PathLike[str]) -> list[str]:
    """Prefixes of `python` (as given, and resolved) under a hidden root (`/home`, `/root`).

    `<prefix>/bin/python` -> `<prefix>` (a venv / conda env); a venv's symlinked base
    interpreter (e.g. a uv-managed CPython under `~/.local`) adds its own prefix."""
    out: list[str] = []
    for path in (Path(os.path.abspath(python)), Path(python).resolve()):
        prefix = path.parent.parent if path.parent.name == "bin" else path.parent
        parts = prefix.parts
        if len(parts) > 2 and parts[1] in HIDDEN_ROOTS and str(prefix) not in out:
            out.append(str(prefix))
    return out


def bwrap_argv(
    *,
    package_dir: Path,
    task_dir: Path,
    bwrap: str = "bwrap",
    ro_paths: Sequence[str] = (),
    gpu: str = "{gpu}",
    proc_mode: ProcMode | None = "mount",
    python: str | os.PathLike[str] | None = None,
    unshare_net: bool = False,
    allow_shared_proc: bool = False,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """The `bwrap` prefix of a sandboxed worker (the worker argv follows it).

    `proc_mode` is `bwrap_proc_mode()`'s probe result; `python` (the engine interpreter)
    gets its prefix bound read-only when it lives under `/home` or `/root`."""
    if proc_mode not in ("mount", "bind"):
        raise RolloutError(
            "bwrap requires working user namespaces and /proc. "
            "Use an explicit local sandbox only for trusted tasks."
        )
    if unshare_net and proc_mode != "mount" and not allow_shared_proc:
        raise RolloutError(
            "eval bwrap sandbox refused host-shared /proc (bind mode): same-UID "
            "/proc/<pid>/root and /proc/<pid>/environ expose hidden host paths and tokens. "
            "Run on a host that allows a private /proc or use --env docker."
        )
    args = [
        bwrap,
        *bwrap_env_args({"PATH": os.defpath, **(env or {})}),
        "--die-with-parent",
        "--new-session",
        "--unshare-user",
        "--unshare-pid",
        "--unshare-ipc",
        *(["--unshare-net"] if unshare_net else []),
        "--tmpfs",
        "/",
        *_root_entries(),
        "--dev",
        "/dev",
        *_proc_args(proc_mode),
        "--tmpfs",
        "/tmp",
        "--tmpfs",
        "/dev/shm",
    ]
    args += ["--dev-bind-try", f"/dev/nvidia{gpu}", f"/dev/nvidia{gpu}"]
    for node in NVIDIA_CONTROL_NODES:
        args += ["--dev-bind-try", node, node]
    for prefix in python_prefixes(python) if python is not None else ():
        args += ["--ro-bind-try", prefix, prefix]
    args += ["--ro-bind", str(package_dir), f"{SANDBOX_PY}/chamber"]
    args += ["--ro-bind", str(task_dir), SANDBOX_TASK]
    for path in ro_paths:
        args += ["--ro-bind", path, path]
    return [*args, "--chdir", "/", "--"]


def bind_bwrap_env(command: list[str], env: Mapping[str, str]) -> list[str]:
    """Replace just the recipe's leading environment options after lease binding."""
    if command[1:2] != ["--clearenv"]:
        raise RolloutError("bwrap worker recipe is missing --clearenv")
    end = 2
    while command[end : end + 1] == ["--setenv"]:
        end += 3
    return [command[0], *bwrap_env_args({"PATH": os.defpath, **env}), *command[end:]]


@dataclass(frozen=True)
class WorkerLaunch:
    command: tuple[str, ...]
    env: Mapping[str, str] = field(default_factory=dict)
    sandbox: str = "local"


def worker_launch(
    task_dir: Path,
    *,
    venv: str,
    engine_id: str,
    sandbox: str = "auto",
    num_envs: int = 1,
    physics: str = "auto",
    engine_python_path: str | os.PathLike[str] | None = None,
    bridge: bool = False,
    max_steps: int | None = None,
    gl: Sequence[str] = (),
    assets: Mapping[str, str] | None = None,
    world_env: Mapping[str, str] | None = None,
    scratch_root: str | os.PathLike[str] | None = None,
    unshare_net: bool = False,
    stop_on_success: bool = False,
    allow_shared_proc: bool = False,
) -> WorkerLaunch:
    """The `task_worker` command and env for `task_dir` (see the module docstring).

    `unshare_net=True` cuts the sandboxed worker off the network (eval: the policy runs
    on the host); `stop_on_success=True` ends an env's episode once it succeeds. In `bwrap`
    with `unshare_net=True` (eval), host-shared `/proc` (`bind` mode) is refused unless
    `allow_shared_proc=True` because same-UID `/proc/<pid>/root` and `/proc/<pid>/environ`
    can reach hidden host paths and tokens."""
    mode = resolve_sandbox("bwrap" if sandbox == "auto" and unshare_net else sandbox)
    python = engine_python(venv, explicit=engine_python_path)
    package = chamber_package_dir()
    task_arg = SANDBOX_TASK if mode == "bwrap" else str(task_dir)
    worker = [python, "-m", WORKER_MODULE, "--task-dir", task_arg]
    worker += ["--num-envs", str(num_envs), "--physics", physics]
    if bridge:
        worker.append("--bridge")
    if max_steps:
        worker += ["--max-steps", str(max_steps)]
    if stop_on_success:
        worker.append("--stop-on-success")
    for backend in gl:
        worker += ["--gl", backend]
    env = {
        **dict(world_env or {}),
        "CHAMBER_ENGINE": engine_id,
        "PYTHONSAFEPATH": "1",
        "PYTHONUNBUFFERED": "1",
    }
    from chamber.spec.runtime_spec import asset_env_var

    env |= {asset_env_var(name): path for name, path in (assets or {}).items()}
    validate_env_keys(env, "world env")
    if mode == "bwrap":
        exe = shutil.which("bwrap") or "bwrap"
        detected = bwrap_proc_mode(exe, unshare_net=True) if unshare_net else bwrap_proc_mode(exe)
        env |= {
            "PYTHONPATH": SANDBOX_PY,
            "CHAMBER_TASK_WORLD_DIR": f"{SANDBOX_TASK}/world",
            "CHAMBER_ARTIFACTS_DIR": SANDBOX_SCRATCH,
            # The sandbox shows one GPU node, which CUDA enumerates as device 0.
            "CUDA_VISIBLE_DEVICES": "0",
        }
        prefix = bwrap_argv(
            package_dir=package,
            task_dir=task_dir,
            bwrap=exe,
            ro_paths=sorted(set((assets or {}).values())),
            proc_mode=detected,
            python=python,
            unshare_net=unshare_net,
            allow_shared_proc=allow_shared_proc,
            env=env,
        )
        return WorkerLaunch((*prefix, *worker), env, mode)
    # One scratch root per run: concurrent runs on a host never share `env0/artifacts`.
    run_id = uuid.uuid4().hex[:12]
    root = Path(scratch_root or Path(tempfile.gettempdir()) / "chamber-rollout" / run_id)
    env |= {
        "PYTHONPATH": chamber_pythonpath(),
        "CHAMBER_TASK_WORLD_DIR": str(task_dir / "world"),
        "CHAMBER_ARTIFACTS_DIR": str(root / "{worker_id}"),
    }
    return WorkerLaunch(tuple(worker), env, mode)


__all__ = [
    "HIDDEN_ROOTS",
    "NVIDIA_CONTROL_NODES",
    "SANDBOXES",
    "SANDBOX_PY",
    "SANDBOX_TASK",
    "ProcMode",
    "Sandbox",
    "WorkerLaunch",
    "bwrap_argv",
    "bwrap_proc_mode",
    "bwrap_usable",
    "chamber_package_dir",
    "chamber_pythonpath",
    "engine_bin_dir",
    "engine_python",
    "python_prefixes",
    "resolve_sandbox",
    "worker_launch",
]
