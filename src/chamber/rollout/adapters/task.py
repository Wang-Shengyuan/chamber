"""Host side of native adapter tasks: detection, lowering and the worker command.

A native adapter task (`ChamberMeta.is_native`: `world.adapter` without `world.scene`)
lowers here instead of through an engine manifest, the same way for every benchmark:

* `is_native_adapter_task(task_dir)`.
* `native_world_config(task_dir)`: the JSON the worker gets (`--config`): adapter,
  `task_dir`, the dataset `root` a file adapter must stay inside, `adapter_kwargs`,
  `env_id`, `env_kwargs`, `max_steps`, cameras and the instruction.
* `load_native_task_launch(task_dir)`: the `TaskLaunch` (`external = "native"`,
  `worker_command` = the local command).
* `native_worker_launch(task_dir, sandbox=...)`: the worker command and env:
  `local` (also trusted RL `auto` without an image): `<python> -m chamber.rollout.adapters.worker`.
  The interpreter is `world_python` (`--world-python`), else `$CHAMBER_WORLD_PYTHON`, else this
  interpreter (a cluster's benchmark venv, no Docker daemon needed); `bwrap`: the same in
  `chamber.rollout.launch.bwrap_argv`'s sandbox (the dataset root bound read-only at its
  own path); `docker`: `docker run -i` of `world.deps.docker_image` with Chamber's package
  at `/chamber/py` and the dataset root mounted read-only at their host paths.

Auto with an image probes Docker availability before choosing Docker or OCI.
Without an image, auto eval requires bwrap with private procfs.
"""

import json
import os
import shlex
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Mapping
from importlib import import_module
from pathlib import Path
from typing import Any

from chamber.rollout.adapters import GYMNASIUM, adapter_file
from chamber.sdk.subprocess_env import subprocess_env, validate_runtime_env
from chamber.spec.dataset import DATASET_FILE, dataset_runtime
from chamber.spec.resolve import AdapterWorld, TaskInput, resolve_task

WORKER_MODULE = "chamber.rollout.adapters.worker"
OCI_BACKEND = "chamber.environments.oci_worker"
WORLD_PYTHON_ENV = "CHAMBER_WORLD_PYTHON"
DOCKER_ENV = "CHAMBER_DOCKER_CLI"
SANDBOX_PY = "/chamber/py"
NATIVE_ENGINE = "native"
NATIVE_SANDBOXES = ("auto", "local", "bwrap", "oci", "docker")
DEFAULT_CAMERA = "agentview"


def native_meta(task_dir: TaskInput) -> tuple[dict[str, Any], Any] | None:
    """The expanded task data and validated metadata of a native adapter."""
    try:
        task = resolve_task(task_dir)
    except (OSError, tomllib.TOMLDecodeError):
        return None
    return (task.source.data, task.meta) if isinstance(task, AdapterWorld) else None


def is_native_adapter_task(task_dir: TaskInput) -> bool:
    try:
        return native_meta(task_dir) is not None
    except ValueError:
        return False


def _native(task_dir: TaskInput) -> AdapterWorld:
    task = resolve_task(task_dir)
    if not isinstance(task, AdapterWorld):
        raise ValueError(f"{task.path}: not a native adapter task")
    return task


def _cameras(meta: Any) -> list[str]:
    observe = meta.world.observe
    explicit = "observe" in meta.world.model_fields_set and "cameras" in observe.model_fields_set
    return list(observe.cameras) if explicit else [DEFAULT_CAMERA]


BOUND_KEYS = ("allowed_init_range", "allowed_seed_range")


def merge_adapter_kwargs(
    defaults: Mapping[str, Any], overrides: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Merge local launch settings without relaxing a dataset's inclusive bounds."""
    if overrides is not None and not isinstance(overrides, Mapping):
        raise ValueError("adapter_kwargs must be a mapping")
    result = {}
    for source in (defaults, overrides or {}):
        for key in BOUND_KEYS:
            if key not in source:
                continue
            parent = result.get(key)
            bounds = source[key]
            if (
                not isinstance(bounds, (tuple, list))
                or len(bounds) != 2
                or any(type(i) is not int for i in bounds)
                or bounds[0] > bounds[1]
                or (parent and (bounds[0] < parent[0] or bounds[1] > parent[1]))
            ):
                raise ValueError(f"{key} must be an inclusive range within the existing bounds")
        result.update(source)
    return result


def native_world_config(
    task_dir: TaskInput,
    *,
    adapter: str | None = None,
    adapter_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The worker's `--config` (host paths)."""
    task = _native(task_dir)
    source, root, meta = task.path, task.source.root, task.meta
    w = meta.world
    ref = w.adapter if adapter is None else adapter
    path = adapter_file(ref, source, root, allow_module=adapter is not None)
    kwargs = merge_adapter_kwargs(w.adapter_kwargs, adapter_kwargs)
    if ref == GYMNASIUM and (kwargs or not w.env_id):
        raise ValueError("gymnasium requires env_id and does not accept adapter_kwargs")
    return {
        "adapter": ref,
        "allow_module": path is None and ref != GYMNASIUM,
        "max_envs": task.runtime.get("max_envs", 1),
        "warm_reset": task.runtime.get("warm_reset", True),
        "vram_per_env_gb": task.runtime.get("vram_per_env_gb", 0.0),
        "vector_kwargs": task.runtime.get("vector_kwargs"),
        "render_pace_ms": task.runtime.get("render_pace_ms", 0.0),
        "isolation": task.runtime.get("isolation"),
        "cpu_threads": task.runtime.get("cpu_threads"),
        "task_dir": str(source),
        "root": str(root),
        "adapter_kwargs": kwargs,
        "env_id": w.env_id,
        "env_kwargs": dict(w.env_kwargs),
        "max_steps": int(w.max_steps),
        "cameras": _cameras(meta),
        "instruction": task.instruction,
        "engine": meta.engine or NATIVE_ENGINE,
        "vram_gb": float(meta.resources.vram_gb),
    }


def check_native_task(task_dir: TaskInput) -> list[str]:
    """Lint problems of a native adapter task (empty when it is clean)."""
    try:
        task = _native(task_dir)
        adapter = task.meta.world.adapter
        path = adapter_file(adapter, task.path, task.source.root)
    except ValueError as exc:
        return [str(exc)]
    if path is not None and not path.is_file():
        return [f"world.adapter {adapter!r}: {path} does not exist"]
    return []


def world_python(explicit: str | os.PathLike[str] | None = None) -> str:
    """`explicit` > `$CHAMBER_WORLD_PYTHON` > this interpreter (a venv dir means its python)."""
    raw = str(explicit) if explicit else os.environ.get(WORLD_PYTHON_ENV)
    if not raw:
        return sys.executable
    path = Path(raw).expanduser()
    return str(path / "bin" / "python") if path.is_dir() else str(path)


def _worker_args(python: str, config: Mapping[str, Any], stop_on_success: bool) -> list[str]:
    argv = [python, "-m", WORKER_MODULE, "--config", json.dumps(dict(config), sort_keys=True)]
    argv += ["--num-envs", str(config.get("num_envs", 1))]
    return argv + (["--stop-on-success"] if stop_on_success else [])


def _local_args(python: str, config: Mapping[str, Any], stop_on_success: bool) -> list[str]:
    from chamber.rollout.launch import chamber_package_dir

    argv = _worker_args(python, config, stop_on_success)
    parent = chamber_package_dir().parent
    if parent.name in {"site-packages", "dist-packages"} and python != sys.executable:
        # Import only Chamber from the host wheel. Leaving the host site-packages
        # on sys.path could shadow the simulator's own (possibly ABI-specific) deps.
        # Keep -c's empty __main__ so spawn children need not re-import the host wheel.
        bootstrap = (
            "import sys; sys.path.insert(0, sys.argv.pop(1)); "
            "import chamber; sys.path.pop(0); "
            f"from {WORKER_MODULE} import main; main()"
        )
        argv[1:3] = ["-c", bootstrap, str(parent)]
    return argv


def _docker_available() -> bool:
    exe = shlex.split(os.environ.get(DOCKER_ENV) or "docker")
    try:
        return (
            subprocess.run(
                [*exe, "info"],
                env=subprocess_env(),
                timeout=3,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


def native_worker_launch(
    task_dir: TaskInput,
    *,
    adapter: str | None = None,
    adapter_kwargs: Mapping[str, Any] | None = None,
    sandbox: str = "auto",
    python: str | os.PathLike[str] | None = None,
    unshare_net: bool = False,
    stop_on_success: bool = False,
    max_steps: int | None = None,
    gpus: int = 0,
    num_envs: int = 1,
    environ: Mapping[str, str] | None = None,
) -> Any:
    """The `WorkerLaunch` of a native adapter task (see the module docstring)."""
    from chamber.rollout.launch import (
        WorkerLaunch,
        bwrap_argv,
        bwrap_proc_mode,
        chamber_package_dir,
        chamber_pythonpath,
    )

    if sandbox not in NATIVE_SANDBOXES:
        raise ValueError(
            f"sandbox must be one of {NATIVE_SANDBOXES} for native adapter tasks, got {sandbox!r}"
        )
    task = _native(task_dir)
    validate_runtime_env(task.runtime)
    config = native_world_config(task, adapter=adapter, adapter_kwargs=adapter_kwargs)
    if not 1 <= num_envs <= config["max_envs"]:
        raise ValueError(f"num_envs must be in [1, {config['max_envs']}], got {num_envs}")
    config["num_envs"] = num_envs
    if max_steps:
        config["max_steps"] = int(max_steps)
    root = config["root"]
    base_env = {"PYTHONUNBUFFERED": "1", "CHAMBER_ENGINE": str(config["engine"])}
    threads = os.environ.get("CHAMBER_WORKER_CPU_THREADS") or config["cpu_threads"]
    if threads is not None:
        if int(threads) < 1:
            raise ValueError("cpu_threads must be positive")
        for key in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "PXR_WORK_THREAD_LIMIT",
            "TORCH_NUM_THREADS",
        ):
            base_env[key] = str(int(threads))
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        base_env.setdefault(key, "1")
    deps = task.meta.world.deps
    if sandbox == "auto" and deps and deps.docker_image:
        sandbox = "docker" if _docker_available() else "oci"
    if sandbox == "auto" and unshare_net:
        sandbox = "bwrap"
    if sandbox == "oci":
        return import_module(OCI_BACKEND).native_oci_worker_launch(
            task=task,
            config=config,
            env=base_env,
            gpus=gpus,
            unshare_net=unshare_net,
            worker_args=_worker_args("python", config, stop_on_success),
        )
    if sandbox == "docker":
        image = _docker_image(task)
        exe = shlex.split(os.environ.get(DOCKER_ENV) or "docker")
        argv = [*exe, "run", "-i", "--rm", "--name", "chamber-native-{worker_id}"]
        for key, value in base_env.items():
            argv += ["-e", f"{key}={value}"]
        argv += ["-e", "CHAMBER_GPU_INDEX={gpu}"]
        if unshare_net:
            argv += ["--network", "none"]
        if gpus:
            argv += ["--gpus", "device={gpu}"]
        argv += ["-e", f"PYTHONPATH={SANDBOX_PY}", "-e", "PYTHONUNBUFFERED=1", "-w", "/"]
        argv += ["-v", f"{chamber_package_dir()}:{SANDBOX_PY}/chamber:ro"]
        argv += ["-v", f"{root}:{root}:ro"]
        argv += [image, *_worker_args("python", config, stop_on_success)]
        return WorkerLaunch(tuple(argv), base_env, "docker")
    interpreter = world_python(python)
    worker = _worker_args(interpreter, config, stop_on_success)
    if sandbox == "bwrap":
        exe = shutil.which("bwrap") or "bwrap"
        env = base_env | {"PYTHONPATH": SANDBOX_PY, "CUDA_VISIBLE_DEVICES": "0"}
        prefix = bwrap_argv(
            package_dir=chamber_package_dir(),
            task_dir=Path(config["task_dir"]),
            bwrap=exe,
            ro_paths=[root],
            proc_mode=bwrap_proc_mode(exe, unshare_net=unshare_net),
            python=interpreter,
            unshare_net=unshare_net,
            env=env,
        )
        return WorkerLaunch((*prefix, *worker), env, "bwrap")
    local = _local_args(interpreter, config, stop_on_success)
    if path := chamber_pythonpath(environ, overlay=base_env.get("PYTHONPATH", "")):
        base_env["PYTHONPATH"] = path
    return WorkerLaunch(tuple(local), base_env, "local")


def _docker_image(task: AdapterWorld) -> str:
    deps = task.meta.world.deps
    if deps is None or not deps.docker_image:
        raise ValueError(
            f"{task.path}: --sandbox docker needs [metadata.chamber.world.deps] docker_image"
        )
    return str(deps.docker_image)


def load_native_task_launch(
    task_dir: TaskInput, *, mount: str | os.PathLike[str] | None = None
) -> Any:
    """The `TaskLaunch` of a native adapter task (raises `ValueError` when it is none)."""
    from chamber.rollout.task_env import TaskLaunch

    task = _native(task_dir)
    source, meta = task.path, task.meta
    config = native_world_config(task)
    root = Path(mount) if mount is not None else source
    return TaskLaunch(
        task_dir=root,
        engine_id=str(config["engine"]),
        kind="world",
        max_steps=int(config["max_steps"]),
        world_config=config,
        reward_keys=tuple(meta.verify.reward_keys),
        verify_entry=root / meta.verify.entry,
        scene_config=None,
        gpus=int(meta.resources.gpus),
        vram_gb=float(meta.resources.vram_gb),
        instruction=str(config["instruction"]),
        verify_timeout_s=task.verify_timeout_s,
        external=NATIVE_ENGINE,
        worker_command=tuple(_local_args(world_python(), config, False)),
        worker_env={"PYTHONPATH": _pythonpath()},
    )


def _pythonpath() -> str:
    from chamber.rollout.launch import chamber_pythonpath

    return chamber_pythonpath()


__all__ = [
    "DATASET_FILE",
    "NATIVE_ENGINE",
    "NATIVE_SANDBOXES",
    "WORKER_MODULE",
    "WORLD_PYTHON_ENV",
    "check_native_task",
    "dataset_runtime",
    "is_native_adapter_task",
    "load_native_task_launch",
    "native_meta",
    "native_world_config",
    "native_worker_launch",
    "world_python",
]
