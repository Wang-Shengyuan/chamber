"""Upstream EFE (Embodied First Exam) task dirs as `chamber run --mode rl` tasks.

An upstream EFE task is a Harbor task, not a chamber/0.x one: `task.toml` with
`schema_version = "1.3"` and `[metadata] task_type = "trajectory"` (or a
`embodied-first-exam/...` task name), the agent image in `environment/Dockerfile`, and the
grader plus the frozen instance in `tests/` (`test.sh`, `instance.npz|json`). This adapter
recognizes such a dir and lowers it to a `TaskLaunch` (`kind = "world"`) via
`chamber.spec.resolve`: the world is EFE's own tooling, served by `chamber.rollout.workers.efe` in
the task's own image (`docker run -i`, Chamber's package and the task's `tests/` mounted
read-only, no network), so `WarmWorldPool` / `AsyncRolloutPool` drive it like any warm
Chamber world.

* `is_external_efe_task(task_dir)`: the detection above (never a dir with
  `[metadata.chamber]`).
* `load_efe_task_launch(task_dir)`: the `TaskLaunch`: engine `efe-<[metadata] simulator>`,
  the worker's `--kind` from the frozen instance's format (`efe_kind`), the worker command
  (`worker_command`), the image (`efe_image`: `$CHAMBER_EFE_IMAGE` >
  `[environment] docker_image` > the task's own `environment/` image under a
  content-hash tag, `efe_image_tag`), `gpus` / `vram_gb` from `[environment]` /
  `[metadata]`, and the step budget (`[metadata] max_steps`, default
  `DEFAULT_MAX_STEPS`). Loading is pure (no Docker call), so `--print-config` boots
  nothing.
* `ensure_efe_image(task_dir)`: before a rollout boots its workers, make sure that
  content-hash image exists: `docker image inspect <tag>` (a cache hit costs nothing),
  else `docker build -t <tag> <task>/environment`. The raw `FROM` base image lacks the
  task's tooling (`/opt/tools/mw_tool.py`, ...), so it is never used in its place.

Harbor-free.
"""

import hashlib
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from chamber.spec.compat.efe import EFE_NAME_PREFIX, EFE_SCHEMA_VERSION, EFE_TASK_TYPE
from chamber.spec.resolve import ExternalEFE, TaskInput, resolve_task

WORKER_MODULE = "chamber.rollout.workers.efe"
IMAGE_ENV = "CHAMBER_EFE_IMAGE"
DOCKER_ENV = "CHAMBER_EFE_DOCKER"
SANDBOX_PY = "/chamber/py"
SANDBOX_TESTS = "/tests"
DEFAULT_MAX_STEPS = 500
#: The frozen instance file in `tests/` -> the worker's `--kind` (its tooling's format).
INSTANCE_KINDS = (("instance.npz", "mw"), ("instance.json", "lmx"))
#: Repository prefix of the auto-built task images (`chamber-efe-<slug>:<sha12>`).
IMAGE_REPO_PREFIX = "chamber-efe-"
_SLUG = re.compile(r"[^a-z0-9_.-]+")
_FROM = re.compile(r"^\s*FROM\s+(?:--\S+\s+)*(\S+)", re.IGNORECASE)
_ENV_PYTHONPATH = re.compile(r"^\s*ENV\s+PYTHONPATH[=\s]\s*(\S+)", re.IGNORECASE)


def is_external_efe_task(task_dir: TaskInput) -> bool:
    """Whether this directory contains an upstream EFE trajectory task."""
    try:
        return isinstance(resolve_task(task_dir), ExternalEFE)
    except (ValueError, OSError):
        return False


def efe_kind(task_dir: TaskInput) -> str:
    """The worker's `--kind`: which frozen instance format the task's `tests/` holds.

    `[metadata] chamber_worker_kind` overrides it."""
    task = resolve_task(task_dir)
    task_dir = task.path
    meta = task.source.data.get("metadata") or {}
    if meta.get("chamber_worker_kind"):
        return str(meta["chamber_worker_kind"])
    for name, kind in INSTANCE_KINDS:
        if (task_dir / "tests" / name).is_file():
            return kind
    known = ", ".join(name for name, _ in INSTANCE_KINDS)
    raise ValueError(f"{task_dir}: no frozen EFE instance in tests/ (expected one of: {known})")


def dockerfile_image(dockerfile: Path) -> str | None:
    """The base image of a Dockerfile's last `FROM` (None: no file, or no `FROM`)."""
    try:
        lines = dockerfile.read_text().splitlines()
    except OSError:
        return None
    images = [m.group(1) for line in lines if (m := _FROM.match(line))]
    return images[-1] if images else None


def dockerfile_pythonpath(dockerfile: Path) -> str | None:
    """The last `ENV PYTHONPATH` of a Dockerfile (where the task image puts its tooling, e.g.
    EFE's `/opt/tools` with `mw_tool.py`), or None."""
    try:
        lines = dockerfile.read_text().splitlines()
    except OSError:
        return None
    paths = [m.group(1).strip("\"'") for line in lines if (m := _ENV_PYTHONPATH.match(line))]
    return paths[-1] if paths else None


def efe_image_tag(task_dir: str | Path) -> str:
    """`chamber-efe-<slug>:<sha12>` of a task's `environment/` build context.

    The hash covers every file's relative path and bytes (sorted), so an edited
    Dockerfile or tool script gets a new tag and an unchanged one reuses the image."""
    context = Path(task_dir) / "environment"
    digest = hashlib.sha256()
    for path in sorted(p for p in context.rglob("*") if p.is_file()):
        rel = path.relative_to(context).as_posix()
        if "__pycache__" in rel.split("/"):
            continue
        digest.update(rel.encode("utf-8") + b"\0")
        digest.update(path.read_bytes() + b"\0")
    slug = _SLUG.sub("-", Path(task_dir).resolve().name.lower()).strip("-._")[:64] or "task"
    return f"{IMAGE_REPO_PREFIX}{slug}:{digest.hexdigest()[:12]}"


def efe_image(task_dir: str | Path, env: Mapping[str, Any] | None = None) -> tuple[str, bool]:
    """The task's worker image and whether Chamber builds it (`ensure_efe_image`).

    `$CHAMBER_EFE_IMAGE` > `[environment] docker_image` > the content-hash tag of
    `environment/Dockerfile`; raises `ValueError` when there is none of them."""
    task_dir = Path(task_dir)
    if env is None:
        env = resolve_task(task_dir).source.data.get("environment") or {}
    override = os.environ.get(IMAGE_ENV)
    if override:
        return override, False
    if env.get("docker_image"):
        return str(env["docker_image"]), False
    if (task_dir / "environment" / "Dockerfile").is_file():
        return efe_image_tag(task_dir), True
    raise ValueError(
        f"{task_dir}: no EFE image (set ${IMAGE_ENV}, [environment] docker_image or "
        "add environment/Dockerfile)"
    )


#: `runner(argv) -> returncode`; injectable so tests need no Docker CLI.
DockerRunner = Callable[[Sequence[str]], int]


def _default_runner(argv: Sequence[str]) -> int:
    quiet = "inspect" in argv
    out = subprocess.DEVNULL if quiet else sys.stderr
    try:
        return subprocess.run(list(argv), stdout=out, stderr=out, check=False).returncode
    except FileNotFoundError as exc:
        raise RuntimeError(f"docker CLI not found ({argv[0]}): {exc}") from None


def ensure_efe_image(
    task_dir: str | Path,
    *,
    runner: DockerRunner | None = None,
    docker: str | None = None,
    log: Callable[[str], None] | None = None,
) -> str:
    """Return the task's worker image, building `environment/` first when it is missing.

    A no-op for `$CHAMBER_EFE_IMAGE` / `[environment] docker_image`. Otherwise
    `docker image inspect <tag>` decides: present -> reuse (no build), absent ->
    `docker build -t <tag> <task>/environment` (a failure raises `RuntimeError`)."""
    task_dir = Path(task_dir).resolve()
    image, build = efe_image(task_dir)
    if not build:
        return image
    run = runner or _default_runner
    say = log or (lambda m: print(m, file=sys.stderr, flush=True))
    exe = shlex.split(docker or os.environ.get(DOCKER_ENV) or "docker")
    if run([*exe, "image", "inspect", image]) == 0:
        return image
    context = task_dir / "environment"
    say(f"efe: building {image} from {context}")
    code = run([*exe, "build", "-t", image, str(context)])
    if code != 0:
        raise RuntimeError(f"docker build of {context} failed (exit {code}); tag {image}")
    return image


def _memory(env: Mapping[str, Any]) -> str | None:
    mb = env.get("memory_mb")
    if mb:
        return f"{int(mb)}m"
    raw = env.get("memory")
    return str(raw).lower() if raw else None


def worker_command(
    task_dir: Path,
    *,
    kind: str,
    image: str,
    cpus: float | int | None = None,
    memory: str | None = None,
    docker: str | None = None,
    pythonpath: str | None = None,
) -> tuple[str, ...]:
    """`docker run -i` of `chamber.rollout.workers.efe` in the task's image (no network)."""
    from chamber.rollout.launch import chamber_package_dir

    exe = docker or os.environ.get(DOCKER_ENV) or "docker"
    argv = [*shlex.split(exe), "run", "-i", "--rm", "--name", "chamber-efe-{worker_id}"]
    argv += ["--network", "none", "--pids-limit", "1024"]
    if cpus:
        argv += ["--cpus", str(cpus)]
    if memory:
        argv += ["--memory", memory]
    # Chamber's package first, then the image's own tooling path (its `ENV PYTHONPATH`).
    path = ":".join(p for p in (SANDBOX_PY, pythonpath) if p)
    argv += ["-e", "LP_NUM_THREADS=0", "-e", f"PYTHONPATH={path}", "-e", "PYTHONSAFEPATH=1"]
    argv += ["-v", f"{chamber_package_dir()}:{SANDBOX_PY}/chamber:ro"]
    argv += ["-v", f"{task_dir / 'tests'}:{SANDBOX_TESTS}:ro"]
    argv += [image, "python", "-m", WORKER_MODULE, "--kind", kind, "--tests", SANDBOX_TESTS]
    return tuple(argv)


def load_efe_task_launch(task_dir: TaskInput, *, mount: str | Path | None = None) -> Any:
    """The `TaskLaunch` of an upstream EFE task dir (raises `ValueError` when it is none)."""
    from chamber.rollout.task_env import TaskLaunch

    task = resolve_task(task_dir)
    source, data = task.path, task.source.data
    if not isinstance(task, ExternalEFE):
        raise ValueError(f"{source}: not an upstream EFE trajectory task")
    meta = data.get("metadata") or {}
    env = data.get("environment") or {}
    simulator = str(meta.get("simulator") or meta.get("benchmark") or "")
    if not simulator:
        raise ValueError(f"{source}: EFE task.toml has no [metadata] simulator")
    kind = efe_kind(task)
    image, _ = efe_image(source, env)
    root = Path(mount) if mount is not None else source
    return TaskLaunch(
        task_dir=root,
        engine_id=f"efe-{simulator}",
        kind="world",
        max_steps=int(meta.get("max_steps") or DEFAULT_MAX_STEPS),
        world_config={"efe_kind": kind, "simulator": simulator, "image": image},
        reward_keys=("success",),
        verify_entry=root / "tests" / "test.sh",
        scene_config=None,
        gpus=int(env.get("gpus") or meta.get("gpus") or 0),
        vram_gb=float(meta.get("vram_gb") or env.get("vram_gb") or 0.0),
        instruction=task.instruction,
        verify_timeout_s=task.verify_timeout_s,
        external="efe",
        worker_command=worker_command(
            root,
            kind=kind,
            image=image,
            cpus=env.get("cpus"),
            memory=_memory(env),
            pythonpath=dockerfile_pythonpath(source / "environment" / "Dockerfile"),
        ),
    )


__all__ = [
    "EFE_NAME_PREFIX",
    "EFE_SCHEMA_VERSION",
    "EFE_TASK_TYPE",
    "WORKER_MODULE",
    "dockerfile_image",
    "dockerfile_pythonpath",
    "efe_image",
    "efe_image_tag",
    "efe_kind",
    "ensure_efe_image",
    "is_external_efe_task",
    "load_efe_task_launch",
    "worker_command",
]
