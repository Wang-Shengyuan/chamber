"""Task resolution, launch recipes and subprocess factory."""

import contextlib
import dataclasses
import os
import shutil
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chamber.gpu.pool import GpuLease, GpuPool
from chamber.rollout.protocol import RolloutError, WorldWorker
from chamber.sdk.subprocess_env import subprocess_env, validate_runtime_env
from chamber.spec.resolve import AdapterWorld, EngineWorld, ExternalEFE, TaskInput, resolve_task


def task_key(task_dir: Any) -> str:
    """The routing key of a task dir (what `RolloutRequest.task_dir` is matched on)."""
    return os.path.realpath(os.fspath(task_dir))


@dataclass(frozen=True)
class WorkerSpec:
    """How to boot one simulator worker and what it costs on a GPU.

    `vram_gb` is one worker's demand at its `num_envs`; a vectorized worker (`max_envs >
    1`) adds `vram_per_env_gb` per extra env (`with_num_envs`).
    """

    name: str
    command: tuple[str, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict)
    cwd: str | None = None
    vram_gb: float = 0.0
    gpus: int = 1
    startup_timeout_s: float = 300.0
    reset_timeout_s: float | None = None
    verify_timeout_s: float | None = None
    episode_timeout_s: float | None = None
    options: Mapping[str, Any] = field(default_factory=dict)
    num_envs: int = 1
    max_envs: int = 1
    vram_per_env_gb: float = 0.0
    task_dir: str | None = None
    engine: str | None = None
    sandbox: str | None = None
    warm_reset: bool = True
    graphics: str = "none"
    required_env: tuple[str, ...] = ()
    world_python: str | None = None
    native: bool = False
    prepend_path: Mapping[str, list[str]] = field(default_factory=dict)
    # Dataset and adapter identity, independent of per-task instructions and seeds.
    boot_group: tuple[str, ...] | None = None

    @classmethod
    def from_task(
        cls,
        task_dir: TaskInput,
        *,
        name: str | None = None,
        sandbox: str = "auto",
        num_envs: int = 1,
        physics: str = "auto",
        engine_python: str | os.PathLike[str] | None = None,
        bridge: bool = False,
        max_steps: int | None = None,
        gl: Sequence[str] = (),
        assets: Mapping[str, str] | None = None,
        vram_per_env_gb: float = 0.0,
        unshare_net: bool = False,
        stop_on_success: bool = False,
        allow_shared_proc: bool = False,
        world_python: str | os.PathLike[str] | None = None,
        world_python_map: Mapping[str, str] | None = None,
        adapter: str | None = None,
        adapter_kwargs: Mapping[str, Any] | None = None,
        reset_timeout_s: float | None = None,
        verify_timeout_s: float | None = None,
        episode_timeout_s: float | None = None,
        **overrides: Any,
    ) -> "WorkerSpec":
        """The `chamber.rollout.task_worker` recipe of a task, with its VRAM demand.

        VRAM comes from the task's `[metadata.chamber].resources` (a chamber/0.4 task fills
        the keys it omits from its engine manifest). For world tasks, `command` / `env`
        launch the task worker (`chamber.rollout.launch.worker_launch`: engine Python from
        `$CHAMBER_ENGINE_VENV_<SLUG>`, `sandbox="auto" | "bwrap" | "local"`); `max_envs`
        is the engine's `capabilities.max_envs` (`bridge=True`: no limit) and `warm_reset`
        its `capabilities.warm_reset`. `unshare_net` / `stop_on_success`: see
        `worker_launch`. An upstream EFE task dir (`chamber.rollout.external_efe`) gets its
        `TaskLaunch.worker_command` (`chamber.rollout.workers.efe` in the task's image). A
        native adapter task (`chamber.rollout.adapters.task`) runs
        `chamber.rollout.adapters.worker` in `world_python` (else `$CHAMBER_WORLD_PYTHON`,
        else this interpreter), `sandbox="docker"` in its `world.deps.docker_image`.
        Capacity comes from task or dataset defaults. Explicit reset timeouts win over
        `$CHAMBER_RESET_TIMEOUT_S`, then dataset `[runtime]` defaults. Native and EFE tasks
        default to 300 seconds for reset, other tasks use the worker's call timeout.

        Trusted local callers can select a native `adapter` (task-relative file or
        installed `pkg.mod:factory`) and override `adapter_kwargs` at launch. Ranges
        may only narrow. For RL trajectories beyond the official horizon, pass
        `WorkerSpec.from_task(task_dir, max_steps=2500)` directly.
        """
        from chamber.rollout.wire import resolve_reset_timeout, resolve_verify_timeout

        task = resolve_task(task_dir)
        task_dir, runtime = task.path, task.runtime
        validate_runtime_env(runtime)
        validate_runtime_env(overrides)
        overrides.setdefault("prepend_path", runtime.get("prepend_path", {}))
        overrides["episode_timeout_s"] = (
            task.episode_timeout_s if episode_timeout_s is None else episode_timeout_s
        )
        for key in ("graphics", "startup_timeout_s", "warm_reset"):
            if key in runtime:
                overrides.setdefault(key, runtime[key])
        overrides.setdefault("required_env", tuple(runtime.get("required_env", ())))
        if (adapter is not None or adapter_kwargs is not None) and not isinstance(
            task, AdapterWorld
        ):
            raise ValueError("adapter overrides require a native adapter task")
        external = isinstance(task, (ExternalEFE, AdapterWorld))
        if external or "reset_timeout_s" in runtime:
            default = runtime.get("reset_timeout_s", 300.0 if external else 120.0)
            overrides["reset_timeout_s"] = resolve_reset_timeout(reset_timeout_s, default)
        if verify_timeout_s is not None or "verify_timeout_s" in runtime:
            overrides["verify_timeout_s"] = resolve_verify_timeout(
                verify_timeout_s, runtime.get("verify_timeout_s", 120.0)
            )
        if isinstance(task, ExternalEFE):
            # An upstream EFE task: its own image runs `chamber.rollout.workers.efe`.
            from chamber.rollout.task_env import load_task_launch

            launch = load_task_launch(task)
            efe: dict[str, Any] = {
                "name": name or task_dir.name,
                "command": launch.worker_command,
                "env": {**runtime.get("env", {}), "PYTHONUNBUFFERED": "1", **launch.worker_env},
                "vram_gb": launch.vram_gb,
                "gpus": max(1, launch.gpus) if launch.vram_gb > 0 else launch.gpus,
                "startup_timeout_s": 600.0,
                "task_dir": str(task_dir),
                "engine": launch.engine_id,
                "sandbox": "docker",
                "warm_reset": True,
            }
            return cls(**{**efe, **overrides})
        if isinstance(task, AdapterWorld):
            return cls._native(
                task,
                adapter=adapter,
                adapter_kwargs=adapter_kwargs,
                name=name,
                sandbox=sandbox,
                num_envs=num_envs,
                vram_per_env_gb=vram_per_env_gb,
                python=(world_python_map or {}).get(task.dataset) or world_python or engine_python,
                max_steps=max_steps,
                unshare_net=unshare_net,
                stop_on_success=stop_on_success,
                overrides=overrides,
            )
        if sandbox == "docker":
            raise ValueError(
                f"{task_dir.name}: sandbox 'docker' is for native adapter tasks "
                "(world.adapter + world.deps.docker_image); engine tasks use auto | bwrap | local"
            )
        meta = task.meta
        profile, res = task.profile, task.resources
        caps = profile.capabilities
        fields: dict[str, Any] = {
            "name": name or task_dir.name,
            "reset_timeout_s": reset_timeout_s,
            "verify_timeout_s": verify_timeout_s,
            "vram_gb": res.vram_gb + vram_per_env_gb * (num_envs - 1),
            "gpus": max(1, res.gpus) if res.vram_gb > 0 else res.gpus,
            "num_envs": num_envs,
            "max_envs": max(num_envs, caps.max_envs) if bridge else caps.max_envs,
            "vram_per_env_gb": vram_per_env_gb,
            "task_dir": str(task_dir),
            "engine": meta.engine,
            "warm_reset": bool(caps.warm_reset),
        }
        if isinstance(task, EngineWorld):
            from chamber.rollout.launch import worker_launch

            launch = worker_launch(
                task_dir,
                venv=profile.venv or profile.name,
                engine_id=meta.engine,
                sandbox=sandbox,
                num_envs=num_envs,
                physics=physics,
                engine_python_path=engine_python,
                bridge=bridge,
                max_steps=max_steps,
                gl=gl,
                assets=assets,
                world_env=profile.world_env,
                unshare_net=unshare_net,
                stop_on_success=stop_on_success,
                allow_shared_proc=allow_shared_proc,
            )
            env = {**runtime.get("env", {}), **launch.env}
            fields |= {
                "command": launch.command,
                "env": env,
                "cwd": "/",
                "sandbox": launch.sandbox,
                "boot_group": (str(task.source.root),),
            }
            if "env" in overrides:
                overrides["env"] = {**env, **overrides["env"]}
        return cls(**{**fields, **overrides})

    @classmethod
    def _native(
        cls,
        task: AdapterWorld,
        *,
        adapter: str | None,
        adapter_kwargs: Mapping[str, Any] | None,
        name: str | None,
        sandbox: str,
        num_envs: int,
        vram_per_env_gb: float,
        python: str | os.PathLike[str] | None,
        max_steps: int | None,
        unshare_net: bool,
        stop_on_success: bool,
        overrides: Mapping[str, Any],
    ) -> "WorkerSpec":
        """A native adapter task's recipe (`chamber.rollout.adapters.task`)."""
        from chamber.rollout.adapters import adapter_file
        from chamber.rollout.adapters.task import (
            BOUND_KEYS,
            NATIVE_ENGINE,
            merge_adapter_kwargs,
            native_worker_launch,
            world_python,
        )

        task_dir = task.path
        cost = vram_per_env_gb or task.runtime.get("vram_per_env_gb", 0.0)
        res = task.meta.resources
        gpus = max(1, res.gpus) if res.vram_gb > 0 else res.gpus
        kwargs = merge_adapter_kwargs(task.meta.world.adapter_kwargs, adapter_kwargs)
        bounds = {key: kwargs[key] for key in BOUND_KEYS if key in kwargs}
        options = merge_adapter_kwargs(bounds, overrides.get("options"))
        # A narrower probe range must also constrain the actual constructor.
        for key in bounds:
            kwargs[key] = options[key] = list(options[key])
        launch = native_worker_launch(
            task,
            adapter=adapter,
            adapter_kwargs=kwargs,
            sandbox=sandbox,
            python=python,
            unshare_net=unshare_net,
            stop_on_success=stop_on_success,
            max_steps=max_steps,
            gpus=gpus,
            num_envs=num_envs,
            environ={},  # Merge the worker's actual environment at spawn time.
        )
        # Dataset path defaults cannot replace launcher-owned settings.
        env = {**task.runtime.get("env", {}), **launch.env}
        if launch.sandbox in ("local", "bwrap") and "env" in overrides:
            overrides["env"] = {**env, **overrides["env"]}
        ref = adapter or task.meta.world.adapter
        path = adapter_file(ref, task_dir, task.source.root, allow_module=adapter is not None)
        deps = task.meta.world.deps
        fields: dict[str, Any] = {
            "name": name or task_dir.name,
            "command": launch.command,
            "env": env,
            "cwd": "/",
            "native": True,
            "boot_group": (
                str(task.source.root),
                str(path or ref),
                ref.rpartition(":")[2],
                str(deps.docker_image if deps else ""),
            ),
            "vram_gb": res.vram_gb + cost * (num_envs - 1),
            "num_envs": num_envs,
            "max_envs": task.runtime.get("max_envs", 1),
            "vram_per_env_gb": cost,
            "gpus": gpus,
            "world_python": None if launch.sandbox in ("docker", "oci") else world_python(python),
            "task_dir": str(task_dir),
            "engine": task.meta.engine or NATIVE_ENGINE,
            "sandbox": launch.sandbox,
            "warm_reset": True,
        }
        fields.update(overrides)
        fields["options"] = options
        return cls(**fields)

    def cpu_only(self) -> "WorkerSpec":
        """This recipe with no GPU demand (a host without GPUs runs it on CPU)."""
        if self.vram_gb <= 0 and self.gpus == 0 and self.vram_per_env_gb <= 0:
            return self
        return dataclasses.replace(self, vram_gb=0.0, gpus=0, vram_per_env_gb=0.0)

    def for_pool(self, gpu_pool: GpuPool) -> "WorkerSpec":
        """`cpu_only()` when `gpu_pool` has no device, else this recipe."""
        return self if gpu_pool.devices else self.cpu_only()

    def with_num_envs(self, num_envs: int) -> "WorkerSpec":
        """This recipe hosting `num_envs` envs per worker (command and VRAM follow)."""
        num_envs = int(num_envs)
        if num_envs == self.num_envs:
            return self
        if num_envs < 1 or num_envs > max(self.max_envs, 1):
            raise ValueError(f"num_envs must be in [1, {self.max_envs}], got {num_envs}")
        command = list(self.command)
        if "--num-envs" in command:
            command[command.index("--num-envs") + 1] = str(num_envs)
        elif command:
            raise ValueError(f"{self.name}: its command takes no --num-envs")
        return dataclasses.replace(
            self,
            command=tuple(command),
            num_envs=num_envs,
            vram_gb=self.vram_gb + self.vram_per_env_gb * (num_envs - self.num_envs),
        )


WorkerFactory = Callable[[WorkerSpec, GpuLease, str], WorldWorker]


def expand(value: str, gpu: str, worker_id: str) -> str:
    """Literal `{gpu}` / `{worker_id}` substitution (other braces, e.g. inline code, stay)."""
    return value.replace("{gpu}", gpu).replace("{worker_id}", worker_id)


def subprocess_worker_factory(
    *,
    log_dir: str | Path | None = None,
    base_env: Mapping[str, str] | None = None,
    private_shm: bool = False,
) -> WorkerFactory:
    """Workers as `chamber.rollout.wire.serve_worker` child processes, pinned to their lease.

    By default the child sees only its leased GPU (`CUDA_VISIBLE_DEVICES`). `{gpu}` in a
    `spec.command` argument or `spec.env` value expands to the host GPU index (an EGL
    device id, a `/dev/nvidia{gpu}` device bind, ...), and `spec.env` overrides the
    defaults (e.g. `CUDA_VISIBLE_DEVICES=0` inside a sandbox exposing one device node).
    `{worker_id}` expands too (per-worker cache or scratch dirs).
    """
    from chamber.rollout.wire import SubprocessWorldWorker
    from chamber.runtime.gl import configure_worker_graphics

    bwrap = shutil.which("bwrap") if private_shm else None
    if private_shm and not bwrap:
        raise RolloutError("--private-shm requires bwrap and user namespaces")

    def make(spec: WorkerSpec, lease: GpuLease, worker_id: str) -> WorldWorker:
        gpu = ",".join(str(i) for i in lease.gpu_indices)
        # Directly constructed specs and mutable overlays also cross this boundary.
        validate_runtime_env(vars(spec))
        env = subprocess_env(base_env)
        if lease.gpu_indices:
            env["CUDA_VISIBLE_DEVICES"] = gpu
            env["CHAMBER_GPU_INDEX"] = gpu
        env["CHAMBER_WORKER_ID"] = worker_id
        for key in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        ):
            env[key] = "1"
        overlay = {k: expand(v, gpu, worker_id) for k, v in spec.env.items()}
        if spec.native and spec.sandbox == "local":
            from chamber.rollout.launch import chamber_pythonpath

            overlay["PYTHONPATH"] = chamber_pythonpath(env, overlay=overlay.get("PYTHONPATH", ""))
        env.update(overlay)
        if spec.sandbox in ("local", "bwrap"):
            # Resolve optional dependencies against the worker environment before
            # exec. Setting LD_LIBRARY_PATH inside an adapter is too late for dlopen.
            from string import Template

            for key, templates in spec.prepend_path.items():
                paths = []
                for template in templates:
                    with contextlib.suppress(KeyError):
                        path = Template(template).substitute(env)
                        if path:
                            paths.append(path)
                if paths:
                    paths.extend(env.get(key, "").split(os.pathsep))
                    env[key] = os.pathsep.join(dict.fromkeys(filter(None, paths)))
            missing = [name for name in spec.required_env if not env.get(name)]
            if missing:
                warnings.warn(
                    f"{spec.name}: missing required environment variables: {', '.join(missing)}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        if lease.gpu_indices and spec.graphics != "none":
            configure_worker_graphics(spec.graphics, env)
        command = [expand(arg, gpu, worker_id) for arg in spec.command]
        if spec.sandbox == "bwrap":
            from chamber.rollout.launch import bind_bwrap_env

            # The private /tmp hides host scratch directories and home may be hidden.
            inner = dict(env, HOME="/tmp", TMPDIR="/tmp", TMP="/tmp", TEMP="/tmp")
            inner["CHAMBER_WORKER_SCRATCH"] = "/tmp"
            inner.setdefault("XDG_CACHE_HOME", "/tmp/.cache")
            command = bind_bwrap_env(command, inner)
        if bwrap:
            from chamber.rollout.launch import bwrap_env_args

            if spec.sandbox != "local":
                raise RolloutError("--private-shm is for local workers only")
            prefix = [
                bwrap,
                *bwrap_env_args(env),
                "--unshare-user",
                "--die-with-parent",
                "--dev-bind",
                "/",
                "/",
                "--tmpfs",
                "/dev/shm",
            ]
            # A RAM-backed installation may contain the task, interpreter and packages.
            roots = set()
            for path in (spec.task_dir, spec.cwd, command[0], os.getcwd()):
                parts = Path(path or "").resolve().parts
                if len(parts) >= 4 and parts[:3] == ("/", "dev", "shm"):
                    root = Path(*parts[:4])
                    if root.is_dir():
                        roots.add(str(root))
            for root in sorted(roots):
                prefix.extend(["--bind", root, root])
            command = [*prefix, "--chdir", str(spec.cwd or os.getcwd()), "--", *command]
        log = Path(log_dir) / f"{worker_id}.log" if log_dir is not None else None
        return SubprocessWorldWorker(
            worker_id,
            command,
            env=env,
            cwd=spec.cwd,
            log_path=log,
            startup_timeout_s=spec.startup_timeout_s,
            reset_timeout_s=spec.reset_timeout_s,
            verify_timeout_s=spec.verify_timeout_s,
            private_shm=private_shm,
        )

    return make
