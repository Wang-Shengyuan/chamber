"""`chamber` CLI, aligned with Harbor's: run / datasets / tasks / engines / export / rollout.

* `chamber run -d <dataset> | -p <task> [-t <glob>] -a <agent> -m <model> -e <env> -n N -k K
  -o <jobs dir>` drives Harbor as a library (`Job.create(JobConfig)` ->
  `attach_job_plugins` -> `job.run()`), with telemetry off and Harbor's quiet progress
  display. chamber/0.4 tasks are staged on the fly (`chamber.format.stage`); nothing is
  patched into Harbor and nothing is written into a task source.
* `chamber datasets list|show`, `chamber tasks init|check` (`chamber init` / `chamber lint`
  are short aliases), `chamber engines list|show`, `chamber export --harbor`,
  `chamber rollout` (the warm-pool rollout plan of a dataset), `chamber build` (chamber/0.3
  tasks only: render their committed Harbor files).
"""

import asyncio
import dataclasses
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp
from typing import Annotated, Any, Literal

import typer

from chamber import __version__
from chamber.cli.cloud import blsc_client, cloud_app
from chamber.cli.common import (
    EpisodeTimeoutOpt,
    FilterErrorTypeOpt,
    MaxIdleTurnsOpt,
    RequestTimeoutOpt,
)
from chamber.cli.common import fail as _fail
from chamber.cli.run_config import (
    EVAL_KEYS,
    POLICIES,
    RolloutJobConfig,
    RunConfigError,
    default_job_name,
    shard_tasks,
)
from chamber.cli.tunnel import tunnel_app
from chamber.generate.cli import generate_app, validate_scene_command
from chamber.registry import public_metadata
from chamber.spec.resolve import AdapterWorld, resolution_scope, resolve_task

app = typer.Typer(
    name="chamber",
    help="Chamber: physical-world agent evaluation on Harbor.",
    no_args_is_help=False,
    add_completion=False,
)
engines_app = typer.Typer(help="Inspect registered engine profiles.", no_args_is_help=False)
app.add_typer(engines_app, name="engines")
datasets_app = typer.Typer(help="Benchmark datasets (benchmarks/*/dataset.toml).")
app.add_typer(datasets_app, name="datasets")
registry_app = typer.Typer(help="Build a Harbor-compatible Hub registry.")
app.add_typer(registry_app, name="registry")
assets_app = typer.Typer(
    help="Declared store assets (hf:// / https://): list and pull.", no_args_is_help=True
)
app.add_typer(assets_app, name="assets")
tasks_app = typer.Typer(help="Author and check Chamber tasks.", no_args_is_help=True)
app.add_typer(tasks_app, name="tasks")
app.add_typer(generate_app, name="generate")
app.command("validate-scene")(validate_scene_command)
app.add_typer(cloud_app, name="cloud")
app.add_typer(tunnel_app, name="tunnel")

ENVIRONMENTS: dict[str, str] = {
    "bwrap": "chamber.environments.bwrap:BwrapEnvironment",
    "docker": "chamber.environments.docker:ChamberDockerEnvironment",
}
# Not Harbor environments: `blsc` is a cloud VM that runs the whole job with `--env docker`,
# `blsc-ackcs` a cloud vGPU container that runs it with `--env bwrap`.
CLOUD_ENVIRONMENTS = {"blsc", "blsc-ackcs"}
# Per-backend `chamber run` option prefixes (rejected unless their --env is selected).
CLOUD_OPTION_PREFIXES = {"blsc": "blsc_", "blsc-ackcs": "ackcs_"}
BUILTIN_AGENTS = {"oracle", "nop"}
# Short names for Chamber's host-side agents (the import paths keep working).
AGENT_ALIASES: dict[str, str] = {
    "policy": "chamber.agents.policy_agent:PolicyServerAgent",
    "vlm": "chamber.agents.vlm:EmbodiedVLMAgent",
    "build": "chamber.agents.build_agent:ChamberBuildAgent",
}
# Agent track the world enforces and signs into the record (`chamber.sdk.track`).
AGENT_TRACKS: dict[str, str] = {
    "chamber.agents.policy_agent:PolicyServerAgent": "policy",
    "chamber.agents.vlm:EmbodiedVLMAgent": "vlm",
    "oracle": "oracle",
}
GPU_PLUGIN = "chamber.plugins.gpu:GpuSlotPlugin"
JUDGE_PLUGIN = "chamber.plugins.judge:JudgePlugin"


def _raise_interrupt(signum: int, frame: Any) -> None:
    raise KeyboardInterrupt


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    version: bool = typer.Option(False, "--version", help="Print the Chamber version."),
) -> None:
    if version:
        typer.echo(__version__)
        raise typer.Exit()
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        return
    from chamber.cli.update_check import maybe_notify_update

    ctx.call_on_close(maybe_notify_update)


@app.command("version")
def version_cmd() -> None:
    """Print the Chamber version."""
    typer.echo(__version__)


# --------------------------------------------------------------------------- init


def init_task(name: str, kind: str, engine: str | None, out: Path) -> Path:
    """Scaffold a chamber/0.4 task (author files only; nothing generated)."""
    from chamber.authoring.templates import (
        build_task_files_v04,
        native_task_files_v04,
        task_files_v04,
    )
    from chamber.format.runtime_spec import UnknownEngineError, resolve_engine_profile

    default_engines = {"world": "dummy@0.1", "build": "blender@4.2"}
    if kind not in default_engines:
        _fail(f'Unknown kind {kind!r}; choose "world" or "build".')
    engine = engine or default_engines[kind]
    if not name or "/" in name or name.startswith("."):
        _fail(f"Invalid task name {name!r}.")
    try:
        profile = resolve_engine_profile(engine)
    except UnknownEngineError as exc:
        _fail(str(exc))
    if kind not in profile.kinds:
        _fail(f"Engine {engine} supports kind(s) {list(profile.kinds)}, not {kind!r}.")
    scaffold_builders = {
        ("world", "dummy_world"): task_files_v04,
        ("world", "native_world"): native_task_files_v04,
        ("build", "blender_build"): build_task_files_v04,
    }
    scaffold_key = profile.capabilities.scaffold
    if (
        scaffold_key is None
        and kind == "world"
        and (profile.default_adapter or "").startswith("chamber.engines.")
    ):
        scaffold_key = "native_world"
    files_for = scaffold_builders.get((kind, scaffold_key or ""))
    if files_for is None:
        _fail(f"Engine {engine} declares no {kind!r} scaffold template.")
    task_dir = out / name
    if task_dir.exists() and any(task_dir.iterdir()):
        _fail(f"{task_dir} already exists and is not empty.")
    for rel, (content, mode) in files_for(name, engine).items():
        path = task_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        path.chmod(mode)
    typer.echo(f"Created {task_dir} (chamber/0.4; `chamber run -p {task_dir}` stages it)")
    return task_dir


KindOpt = Annotated[str, typer.Option(help='Task kind: "world" (embodied) or "build" (3D coding).')]
EngineOpt = Annotated[
    str | None,
    typer.Option(help="Engine id (name@version); default dummy@0.1 / blender@4.2 by kind."),
]
OutOpt = Annotated[Path, typer.Option(help="Parent directory for the new task.")]
NameArg = Annotated[str, typer.Argument(help="Task name (directory name and task.name).")]


@tasks_app.command("init")
def tasks_init_cmd(
    name: NameArg, kind: KindOpt = "world", engine: EngineOpt = None, out: OutOpt = Path(".")
) -> None:
    """Scaffold a chamber/0.4 task: task.toml, instruction.md, world/, verify/, solution/."""
    init_task(name, kind, engine, out)


@app.command("init")
def init_cmd(
    name: NameArg,
    kind: KindOpt = "world",
    engine: EngineOpt = None,
    out: OutOpt = Path("."),
    build: Annotated[
        bool, typer.Option(hidden=True, help="Deprecated no-op (chamber/0.4 is never built).")
    ] = False,
) -> None:
    """Alias of `chamber tasks init`."""
    init_task(name, kind, engine, out)


# --------------------------------------------------------------------------- build


def _build_one(path: Path) -> None:
    from chamber.format.build import build_task_dir

    try:
        result = build_task_dir(path)
    except Exception as exc:  # noqa: BLE001 - report any lowering error per task
        _fail(f"{path}: build failed: {type(exc).__name__}: {exc}")
    changes = [*result.written, *(f"{p} (removed)" for p in result.removed)]
    if result.lower.written:
        changes.insert(0, "task.toml (engine_lock)")
    status = "updated" if changes else "up to date"
    typer.echo(f"{path}: {status}; engine_lock = {result.engine_lock}")
    for change in changes:
        typer.echo(f"  wrote {change}")


@app.command("build")
def build_cmd(
    paths: Annotated[list[Path], typer.Argument(help="Chamber task directories.")],
) -> None:
    """chamber/0.3: render each task's committed Harbor files (environment/, tests/) + lock.

    Deprecated for new tasks: chamber/0.4 tasks are staged on the fly by `chamber run` and
    exported with `chamber export --harbor`.
    """
    from chamber.format.stage import is_v04_task

    for path in paths:
        if is_v04_task(path):
            _fail(
                f"{path}: chamber/0.4 tasks are never built in place; `chamber run -p {path}` "
                f"stages them, `chamber export -p {path} --harbor --out DIR` writes a bundle"
            )
        _build_one(path)


# --------------------------------------------------------------------------- lint


@resolution_scope()
def lint_paths(paths: list[Path]) -> tuple[int, list[dict[str, Any]]]:
    from harbor.lint.compose import ComposeLoadError

    from chamber.format.build import BUILD_RULES
    from chamber.format.lint import lint_chamber_task

    findings: list[dict[str, Any]] = []
    for path in paths:
        try:
            for f in lint_chamber_task(path, extra_rules=BUILD_RULES):
                findings.append(
                    {"rule": str(f.rule), "path": f.path, "line": f.line, "message": f.message}
                )
        except ComposeLoadError as exc:
            findings.append(
                {
                    "rule": "chamber/lint-error",
                    "path": str(path),
                    "line": None,
                    "message": f"{exc} (Harbor lints docker-compose.yaml with `docker compose "
                    "config`; install the Docker CLI and Compose plugin, no daemon needed.)",
                }
            )
        except NotADirectoryError:
            findings.append(
                {
                    "rule": "chamber/lint-error",
                    "path": str(path),
                    "line": None,
                    "message": "not a directory",
                }
            )
    return len(findings), findings


def _check(paths: list[Path], output_json: bool) -> None:
    from chamber.format.lint import has_compose_cli

    count, findings = lint_paths(paths)
    if output_json:
        typer.echo(json.dumps(findings, indent=2))
    else:
        for f in findings:
            where = f["path"] + (f":{f['line']}" if f["line"] else "")
            typer.echo(f"{where}: [{f['rule']}] {f['message']}")
        typer.echo(f"{count} finding(s) in {len(paths)} task(s)")
        if not has_compose_cli():
            typer.echo(
                "note: no docker CLI, so Harbor's Compose lint skipped Chamber's generated "
                "docker-compose.yaml files of chamber/0.4 tasks",
                err=True,
            )
    if count:
        raise typer.Exit(1)


PathsArg = Annotated[list[Path] | None, typer.Argument(help="Chamber task directories.")]
DatasetOpt = Annotated[
    list[str] | None, typer.Option("--dataset", "-d", help="Dataset name[@version] (repeatable).")
]
PathOpt = Annotated[
    list[Path] | None, typer.Option("--path", "-p", help="Task directory (repeatable).")
]
TaskNameOpt = Annotated[
    list[str] | None,
    typer.Option("--task-name", "-t", help="Only tasks whose dir or task.name match (glob)."),
]
JsonOpt = Annotated[bool, typer.Option("--json", help="Print findings as JSON.")]
RegistryOpt = Annotated[
    str | None,
    typer.Option(
        "--registry",
        help="Chamber Hub registry.json (file, dir or http(s) URL) that -d names fall back "
        "to (default: $CHAMBER_REGISTRY, then the public Hub; empty disables lookup).",
    ),
]


TagOpt = Annotated[
    list[str] | None, typer.Option("--tag", help="Require a task tag (repeat for all).")
]


def resolve_tasks(
    paths: list[Path] | None = None,
    path_opts: list[Path] | None = None,
    datasets: list[str] | None = None,
    task_names: list[str] | None = None,
    registry: str | None = None,
    tags: list[str] | None = None,
) -> list[Path]:
    """Task dirs from positional paths, `-p`, and `-d` datasets, filtered by `-t` globs.

    A path to a dataset dir or its `dataset.toml` (e.g. from `benchmarks/*/*`) selects that
    dataset's tasks. A `-d` name not found locally falls back to the hub `registry`
    (else `$CHAMBER_REGISTRY`, then the public Hub).
    """
    from chamber.cli.task_sources import unique_tasks
    from chamber.datasets import DATASET_FILE, DatasetError, DatasetRegistry, load_dataset
    from chamber.spec.dataset import _matches, filter_tags

    out: list[Path] = []
    selectors: dict[Path, list[str]] = {}

    def add_suite(dirs: list[Path], ref: str) -> None:
        for task in map(Path.resolve, dirs):
            selectors.setdefault(task, []).append(ref)
            out.append(task)

    explicit = [*(paths or []), *(path_opts or [])]
    for path in map(Path, explicit):
        suite = path if path.name == DATASET_FILE else path / DATASET_FILE
        if suite.is_file() and not (path / "task.toml").is_file():
            try:
                config = load_dataset(suite)
                add_suite(config.task_dirs(task_names), config.ref)
            except DatasetError as exc:
                _fail(str(exc))
            continue
        if not (path / "task.toml").is_file():
            _fail(f"{path}: not a Chamber task directory (no task.toml)")
        if not task_names or _matches(path, task_names):
            out.append(path)
    if datasets:
        found = DatasetRegistry(registry=registry)
        for ref in datasets:
            try:
                add_suite(found.task_dirs(ref, task_names), ref)
            except DatasetError as exc:
                _fail(str(exc))
    try:
        out = filter_tags(out, tags or ())
        if not out:
            _fail("no task selected: pass task paths, -p <task> or -d <dataset> (and check -t)")
        return unique_tasks(out, selectors=selectors, registry=registry)
    except (DatasetError, ValueError, OSError) as exc:
        _fail(str(exc))


@tasks_app.command("check")
def tasks_check_cmd(
    paths: PathsArg = None,
    path: PathOpt = None,
    dataset: DatasetOpt = None,
    task_name: TaskNameOpt = None,
    tag: TagOpt = None,
    output_json: JsonOpt = False,
) -> None:
    """Run Harbor's built-in lint rules plus Chamber's rules; exit 1 on any finding."""
    _check(resolve_tasks(paths, path, dataset, task_name, tags=tag), output_json)


@app.command("lint")
def lint_cmd(
    paths: PathsArg = None,
    path: PathOpt = None,
    dataset: DatasetOpt = None,
    task_name: TaskNameOpt = None,
    tag: TagOpt = None,
    output_json: JsonOpt = False,
) -> None:
    """Alias of `chamber tasks check`."""
    _check(resolve_tasks(paths, path, dataset, task_name, tags=tag), output_json)


# --------------------------------------------------------------------------- run


def _parse_kv(items: list[str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items or []:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise typer.BadParameter(f"Expected key=value, got {item!r}")
        try:
            out[key] = json.loads(raw)
        except json.JSONDecodeError:
            out[key] = raw
    return out


def default_agent(datasets: list[str] | None, registry_ref: str | None = None) -> str:
    """The `default_agent` the selected dataset(s) agree on, else `oracle`."""
    from chamber.datasets import DatasetError, DatasetRegistry

    if not datasets:
        return "oracle"
    registry = DatasetRegistry(registry=registry_ref)
    try:
        agents = {registry.resolve(ref).default_agent for ref in datasets}
    except DatasetError as exc:
        _fail(str(exc))
    agents.discard(None)
    return agents.pop() if len(agents) == 1 else "oracle"


def stage_paths(paths: list[Path]) -> list[Path]:
    """What Harbor runs: chamber/0.4 tasks staged on the fly, other tasks as they are."""
    from chamber.format.stage import StageError, runnable_task_dir

    staged = []
    for path in paths:
        try:
            staged.append(runnable_task_dir(path))
        except (StageError, ValueError, OSError) as exc:
            _fail(f"{path}: cannot stage: {exc}")
    return staged


def resolve_agent(agent: str) -> str:
    return AGENT_ALIASES.get(agent, agent)


def agent_track(agent: str) -> str:
    """`policy` / `vlm` / `oracle` for those agents; every other agent is a `coding` agent."""
    return AGENT_TRACKS.get(resolve_agent(agent), "coding")


def policy_agent_kwargs(
    *,
    url: str | None,
    protocol: str | None,
    family: str | None,
    api_key_env: str | None,
    chunk_size: int | None,
    max_chunks: int | None,
) -> dict[str, Any]:
    """`--policy-*` options as `PolicyServerAgent` kwargs (unset options omitted)."""
    values = {
        "policy_url": url,
        "policy_protocol": protocol,
        "policy_family": family,
        "policy_api_key_env": api_key_env,
        "chunk_size": chunk_size,
        "max_chunks": max_chunks,
    }
    return {k: v for k, v in values.items() if v is not None}


def _model_spec(spec: str) -> str:
    """`replay:<relative path>` -> absolute path (the server does not run in our cwd)."""
    scheme, sep, target = spec.partition(":")
    if sep and scheme == "replay" and target:
        return f"replay:{Path(target).expanduser().resolve()}"
    if sep and scheme == "torch" and target.rpartition(":")[0].endswith(".py"):
        module, _, fn = target.rpartition(":")
        return f"torch:{Path(module).expanduser().resolve()}:{fn}"
    return spec


def managed_policy_config(
    *,
    url: str | None,
    serve_cmd: str | None,
    model: str | None,
    model_args: dict[str, Any],
    python: str | None,
    protocol: str | None,
    family: str | None,
    gpus: int | None,
    vram_gb: float | None,
    share_gpu: bool,
    exclusive_gpu: bool,
    ready_timeout: float,
    health_path: str | None,
):
    """The Mode 2 `PolicyHostConfig`, or None for Mode 1 (`--policy-url`). Raises BadParameter."""
    from chamber.agents.policy_host import PolicyHostConfig, PolicyHostError

    managed = bool(serve_cmd or model)
    mode2_only = {
        "--policy-python": python,
        "--policy-gpus": gpus,
        "--policy-vram-gb": vram_gb,
        "--policy-share-gpu": share_gpu or None,
        "--policy-exclusive-gpu": exclusive_gpu or None,
        "--policy-health-path": health_path,
        "--policy-model-arg": model_args or None,
    }
    if url and managed:
        flag = "--policy-serve-cmd" if serve_cmd else "--policy-model"
        raise typer.BadParameter(
            f"--policy-url (Mode 1: an external server) conflicts with {flag} (Mode 2: a "
            "Chamber-managed server); pass one of them",
            param_hint="--policy-url",
        )
    if serve_cmd and model:
        raise typer.BadParameter(
            "pass either --policy-serve-cmd or --policy-model, not both",
            param_hint="--policy-model",
        )
    if not managed:
        used = [k for k, v in mode2_only.items() if v is not None]
        if used:
            raise typer.BadParameter(
                f"{', '.join(used)} need --policy-model or --policy-serve-cmd",
                param_hint=used[0],
            )
        return None
    if share_gpu and exclusive_gpu:
        raise typer.BadParameter(
            "--policy-share-gpu and --policy-exclusive-gpu are mutually exclusive",
            param_hint="--policy-exclusive-gpu",
        )
    if model and protocol not in (None, "http"):
        raise typer.BadParameter(
            "--policy-model serves the http protocol; use --policy-serve-cmd for openpi",
            param_hint="--policy-protocol",
        )
    if gpus is None:
        # Replays need no GPU; model / custom servers get one GPU by default.
        gpus = 0 if (model or "").startswith("replay:") else 1
    try:
        return PolicyHostConfig(
            serve_cmd=serve_cmd,
            model=_model_spec(model) if model else None,
            model_kwargs=model_args,
            python=python,
            protocol=protocol or "http",
            family=family or "raw",
            gpus=gpus,
            vram_gb=8.0 if vram_gb is None else vram_gb,
            placement="exclusive" if exclusive_gpu else "shared" if share_gpu else "auto",
            ready_timeout_s=ready_timeout,
            health_path=health_path,
        )
    except PolicyHostError as exc:
        raise typer.BadParameter(str(exc)) from exc


def agent_config(agent: str, model: str | None, kwargs: dict[str, Any]):
    from harbor.models.trial.config import AgentConfig

    if agent.startswith("chamber.agents.") and "base_url" in kwargs:
        # Chamber's host-side agents talk to their LLM endpoint themselves; Harbor's
        # model-connection resolver would reject `base_url` for them.
        kwargs = {**kwargs, "llm_base_url": kwargs["base_url"]}
        del kwargs["base_url"]
    if ":" in agent:
        return AgentConfig(import_path=agent, model_name=model, kwargs=kwargs)
    return AgentConfig(name=agent, model_name=model, kwargs=kwargs)


def build_job_config(
    paths: list[Path],
    *,
    agent: str,
    env: str,
    model: str | None = None,
    jobs_dir: Path = Path("jobs"),
    job_name: str | None = None,
    n_concurrent: int = 1,
    env_kwargs: dict[str, Any] | None = None,
    agent_kwargs: dict[str, Any] | None = None,
    n_attempts: int = 1,
):
    """The `JobConfig` `chamber run` hands to Harbor (pure; no side effects)."""
    from harbor.models.job.config import JobConfig
    from harbor.models.trial.config import EnvironmentConfig, TaskConfig

    if env not in ENVIRONMENTS:
        raise typer.BadParameter(f"--env must be one of {sorted(ENVIRONMENTS)}")
    agent = resolve_agent(agent)
    env_kwargs = dict(env_kwargs or {})
    # The host decides the track from the agent; the world enforces and signs it.
    env_kwargs.setdefault("track", agent_track(agent))
    fields: dict[str, Any] = {
        "jobs_dir": jobs_dir,
        "n_concurrent_trials": n_concurrent,
        "n_samples": n_attempts,
        "quiet": True,
        "agents": [agent_config(agent, model, agent_kwargs or {})],
        "environment": EnvironmentConfig(import_path=ENVIRONMENTS[env], kwargs=env_kwargs),
        "tasks": [TaskConfig(path=Path(p).resolve()) for p in paths],
    }
    if job_name:
        fields["job_name"] = job_name
    return JobConfig(**fields)


def tasks_need_gpus(paths: list[Path]) -> bool:
    """True when any task asks for a GPU (agent or separate verifier)."""
    from chamber.gpu.demand import task_gpu_demand

    for path in paths:
        try:
            if task_gpu_demand(path).any:
                return True
        except (OSError, ValueError):
            continue
    return False


def gpu_plugin_configs(
    paths: list[Path],
    *,
    gpu_ids: str | None,
    vram_headroom_gb: float,
    no_gpu_scheduler: bool,
    policy_gpus: int = 0,
) -> list:
    """The `GpuSlotPlugin` config when a task requests GPUs or `--gpu-ids` is set."""
    from harbor.cli.job_plugins import PluginConfig

    from chamber.gpu.pool import GPU_IDS_ENV, parse_gpu_ids

    if no_gpu_scheduler:
        return []
    ids = parse_gpu_ids(gpu_ids or os.environ.get(GPU_IDS_ENV))
    if ids is None and not policy_gpus and not tasks_need_gpus(paths):
        return []
    kwargs: dict[str, Any] = {"headroom_gb": vram_headroom_gb}
    if ids is not None:
        kwargs["gpu_ids"] = ids
    return [PluginConfig(import_path=GPU_PLUGIN, kwargs=kwargs)]


def judge_plugin_configs(paths: list[Path], *, no_judge: bool = False) -> list:
    """The `JudgePlugin` config when a task declares `[metadata.chamber.verify.judge]`."""
    from harbor.cli.job_plugins import PluginConfig

    from chamber.plugins.judge import task_declares_judge

    if no_judge or not any(task_declares_judge(path) for path in paths):
        return []
    return [PluginConfig(import_path=JUDGE_PLUGIN)]


def max_trial_vram_gb(paths: list[Path]) -> float | None:
    """Largest per-GPU VRAM a trial asks for (None: some trial takes whole GPUs)."""
    from chamber.gpu.demand import task_gpu_demand

    best = 0.0
    for path in paths:
        try:
            demand = task_gpu_demand(path)
        except (OSError, ValueError):
            continue
        for req in demand.requests():
            if req.exclusive:
                return None
            best = max(best, req.vram_gb)
    return best


async def _run_job(config, plugin_configs=(), policy_host=None, trial_vram_gb=0.0):
    """Run the job; a Mode 2 `ManagedPolicyHost` lives exactly as long as the job's trials."""
    from harbor.cli.job_plugins import attach_job_plugins, finalize_job_plugins
    from harbor.job import Job

    from chamber.gpu.broker import get_broker

    job = await Job.create(config)
    plugins = await attach_job_plugins(job, list(plugin_configs))
    result = None
    try:
        if policy_host is not None:
            # After the GPU plugin built the pool (nvidia-smi baseline) and before any trial.
            pool = get_broker().active_pool() if plugins else None
            await policy_host.start(job.job_dir, pool, trial_vram_gb=trial_vram_gb)
        result = await job.run()
    finally:
        if policy_host is not None:
            # Released before the GPU plugin writes chamber-gpu-scheduler.json.
            await policy_host.stop()
        if policy_host is not None or result is not None:
            await finalize_job_plugins(plugins, result)
    return job, result


def summarize(result) -> list[dict[str, Any]]:
    rows = []
    for trial in result.trial_results:
        exc = trial.exception_info
        rows.append(
            {
                "trial": trial.trial_name,
                "task": trial.task_name,
                "rewards": (trial.verifier_result.rewards if trial.verifier_result else None),
                "exception": f"{exc.exception_type}: {exc.exception_message}" if exc else None,
            }
        )
    return rows


# `chamber run` options that stay local with --env blsc / blsc-ackcs (the host sets them).
_BLSC_LOCAL_PARAMS = {
    "paths", "path", "dataset", "task_name", "tag", "eval_lifecycle",
    "env", "jobs_dir", "job_name", "n_concurrent",
    "config", "print_config", "mode", "registry", "world_python", "shard",
}  # fmt: skip


def _explicit(ctx: typer.Context, name: str) -> bool:
    source = ctx.get_parameter_source(name)
    return source is not None and source.name in ("COMMANDLINE", "ENVIRONMENT")


def remote_run_args(ctx: typer.Context) -> list[str]:
    """The explicitly passed `chamber run` flags, re-emitted for the remote `chamber run`.

    Drops the task selection (paths, `-p`, `-d`, `-t`: the host gets the staged task dirs),
    `--env`, `--jobs-dir`, `--job-name`, `--n-concurrent` (the BLSC host sets those) and
    every `--blsc-*` / `--ackcs-*` option.
    """
    out: list[str] = []
    for param in ctx.command.params:
        name = param.name or ""
        if param.param_type_name != "option" or name in _BLSC_LOCAL_PARAMS:
            continue
        if name.startswith(tuple(CLOUD_OPTION_PREFIXES.values())) or not _explicit(ctx, name):
            continue
        value = ctx.params.get(name)
        opt = max((o for o in param.opts if o.startswith("--")), key=len)
        if getattr(param, "is_flag", False):
            if value:
                out.append(opt)
            elif param.secondary_opts:
                out.append(param.secondary_opts[0])
            continue
        for item in value if param.multiple else [value]:
            if item is not None:
                out += [opt, str(item)]
    return out


def _run_blsc(
    ctx: typer.Context,
    paths: list[Path],
    *,
    job_name: str | None,
    jobs_dir: Path,
    n_concurrent: int,
    config_kwargs: dict[str, Any],
    credentials_file: Path | None,
    extra_args: list[str] | None = None,
) -> None:
    """`chamber run --env blsc`: one PostPaid BLSC GPU VM runs the job with `--env docker`."""
    from datetime import datetime

    from chamber.cloud.blsc import BlscError
    from chamber.cloud.blsc_host import BlscEcsHost, BlscHostConfig

    for path in paths:
        if not (Path(path) / "task.toml").is_file():
            _fail(f"{path}: not a Chamber task directory (no task.toml)")
    policy_model = ctx.params.get("policy_model") or ""
    if policy_model.startswith(("replay:", "torch:")):
        raise typer.BadParameter(
            "--env blsc does not sync local --policy-model files to the VM yet; use hf:<repo> "
            "or --policy-url",
            param_hint="--policy-model",
        )
    forward = list(config_kwargs.pop("forward_env", None) or [])
    if ctx.params.get("policy_api_key_env"):
        forward.append(ctx.params["policy_api_key_env"])
    try:
        config = BlscHostConfig(**config_kwargs, forward_env=tuple(dict.fromkeys(forward)))
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    client = blsc_client(credentials_file)
    job_name = job_name or datetime.now().strftime("%Y-%m-%d__%H-%M-%S")
    host = BlscEcsHost(
        client, config, job_name=job_name, jobs_dir=jobs_dir, log=lambda m: typer.echo(m, err=True)
    )
    try:
        result = host.run(
            paths, remote_run_args(ctx) + list(extra_args or []), n_concurrent=n_concurrent
        )
    except BlscError as exc:
        _fail(f"blsc: {host.redact(str(exc))}")
    except KeyboardInterrupt:
        _fail("blsc: interrupted; the VM was torn down", 130)
    if result.dry_run:
        typer.echo(json.dumps(result.plan.as_dict(), indent=2))
        return
    typer.echo(f"job_dir: {result.job_dir}")
    typer.echo(f"blsc_host: {result.record_path}")
    if result.exit_code:
        raise typer.Exit(result.exit_code)


def _run_ackcs(
    ctx: typer.Context,
    paths: list[Path],
    *,
    job_name: str | None,
    jobs_dir: Path,
    n_concurrent: int,
    config_kwargs: dict[str, Any],
    credentials_file: Path | None,
    extra_args: list[str] | None = None,
) -> None:
    """`chamber run --env blsc-ackcs`: one PostPaid ACKCS vGPU container, `--env bwrap` inside."""
    from datetime import datetime

    from chamber.cloud.blsc import BlscError
    from chamber.cloud.blsc_ackcs import BlscAckcsConfig, BlscAckcsHost

    for path in paths:
        if not (Path(path) / "task.toml").is_file():
            _fail(f"{path}: not a Chamber task directory (no task.toml)")
    policy_model = ctx.params.get("policy_model") or ""
    if policy_model.startswith(("replay:", "torch:")):
        raise typer.BadParameter(
            "--env blsc-ackcs does not sync local --policy-model files to the container yet; "
            "use hf:<repo> or --policy-url",
            param_hint="--policy-model",
        )
    forward = list(config_kwargs.pop("forward_env", None) or [])
    if ctx.params.get("policy_api_key_env"):
        forward.append(ctx.params["policy_api_key_env"])
    if not config_kwargs.pop("shared_cache", True):
        config_kwargs["shared_cache_dir"] = None
    try:
        config = BlscAckcsConfig(**config_kwargs, forward_env=tuple(dict.fromkeys(forward)))
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    client = blsc_client(credentials_file)
    job_name = job_name or datetime.now().strftime("%Y-%m-%d__%H-%M-%S")
    host = BlscAckcsHost(
        client, config, job_name=job_name, jobs_dir=jobs_dir, log=lambda m: typer.echo(m, err=True)
    )
    try:
        result = host.run(
            paths, remote_run_args(ctx) + list(extra_args or []), n_concurrent=n_concurrent
        )
    except (BlscError, ValueError) as exc:
        _fail(f"ackcs: {host.redact(str(exc))}")
    except KeyboardInterrupt:
        _fail("ackcs: interrupted; the container was torn down", 130)
    if result.dry_run:
        typer.echo(json.dumps(result.plan.as_dict(), indent=2, ensure_ascii=False))
        return
    typer.echo(f"job_dir: {result.job_dir}")
    typer.echo(f"blsc_ackcs_host: {result.record_path}")
    if result.exit_code:
        raise typer.Exit(result.exit_code)


# `chamber run` flags that map onto `RolloutJobConfig` keys, per mode. With `--mode rl` the
# Harbor-style `-a/-m/-k` name the rollout's policy, its model and the episodes per task.
_RUN_FLAG_KEYS = {
    "eval": {k: k for k in (
        *EVAL_KEYS, "eval_lifecycle", "registry", "world_python", "policy_url"
    )},
    "rl": {"agent": "policy", "model": "policy_model", "policy_url": "policy_url",
           "n_attempts": "episodes", "jobs_dir": "jobs_dir", "job_name": "job_name",
           "env": "env", "calibrate_vram": "calibrate_vram", "registry": "registry",
           "world_python": "world_python"},
}  # fmt: skip


def resolve_run_config(ctx: typer.Context, files: list[Path] | None) -> RolloutJobConfig:
    """Defaults < `-c` files (in order) < explicit `chamber run` flags -> `RolloutJobConfig`."""
    params = ctx.params
    try:
        config = RolloutJobConfig.from_files(files or [])
        mode = str(params.get("mode") or config.mode)
        overrides: dict[str, Any] = {"mode": mode}
        cli_tasks = [*(params.get("paths") or []), *(params.get("path") or [])]
        if cli_tasks or params.get("dataset"):  # CLI task selection replaces the files'.
            overrides |= {"paths": [str(p) for p in cli_tasks], "dataset": params.get("dataset")}
        if params.get("tag"):
            overrides["tag"] = params["tag"]
        if params.get("task_name"):
            overrides["task_name"] = params["task_name"]
        for flag, key in _RUN_FLAG_KEYS.get(mode, {}).items():
            if _explicit(ctx, flag):
                value = params[flag]
                overrides[key] = str(value) if isinstance(value, Path) else value
        common = (
            "workers",
            "shard",
            "gpu_vram_gb",
            "harness_runtime",
            "codex_multi_agent",
            "policy_max_chunks",
            "reasoning_effort",
            "api_key_file",
            "provider_concurrency",
            "request_timeout_s",
            "episode_timeout_s",
            "max_turns",
            "max_idle_turns",
            "max_output_tokens",
            "max_episode_tokens",
            "sandbox",
            "all_episodes",
            "resume",
            "filter_error_types",
        )
        for key in common:
            if _explicit(ctx, key):
                overrides[key] = params[key]
        if _explicit(ctx, "out"):
            overrides["out"] = str(params["out"])
        elif _explicit(ctx, "job_name"):
            overrides["out"] = None
        if mode == "rl" and "policy" in overrides:
            overrides.update(agent=None, harness=None)
        if _explicit(ctx, "gpu_ids"):
            overrides["sim_gpus"] = params["gpu_ids"]
        if _explicit(ctx, "n_concurrent") and "workers" not in overrides:
            overrides["workers"] = str(params["n_concurrent"])
        if "world_python" in overrides:
            overrides["world_python_map"] = {}
        cfg = config.merge(overrides).validate()
        if cfg.workers == "auto" and cfg.n_concurrent != 1 and "workers" not in overrides:
            cfg.workers = str(cfg.n_concurrent)
        return cfg
    except RunConfigError as exc:
        raise typer.BadParameter(str(exc), param_hint="--config") from exc


def _config_tasks(cfg: Any, *, required: bool = True) -> list[Path]:
    if not required and not (cfg.paths or cfg.dataset):
        return []
    tasks = resolve_tasks(
        [Path(p) for p in cfg.paths],
        None,
        cfg.dataset,
        cfg.task_name,
        registry=cfg.registry,
        tags=cfg.tag,
    )
    return shard_tasks(tasks, cfg.shard)


def _native_eval_tasks(paths: list[Path]) -> bool:
    """Planning and execution must agree on which eval backend can host this job."""
    try:
        native = {isinstance(resolve_task(path), AdapterWorld) for path in paths}
    except (ValueError, OSError) as exc:
        _fail(f"cannot resolve task: {exc}")
    if len(native) > 1:
        _fail(
            "native adapter tasks cannot share a --mode eval job with Harbor tasks; "
            "run them separately (or use --mode rl)"
        )
    return True in native


def _print_run_config(ctx: typer.Context, cfg: RolloutJobConfig) -> None:
    """`--print-config`: the resolved config and the warm-pool VRAM packing plan (no boot)."""
    tasks = _config_tasks(cfg, required=False)
    try:
        cfg = cfg.with_task_defaults(tasks)
        if cfg.mode == "eval" and _native_eval_tasks(tasks):
            cfg = _native_eval_config(ctx, cfg)
        plan = rollout_plan(tasks, config=cfg) if tasks or cfg.shard else None
    except (ValueError, RuntimeError, OSError) as exc:
        _fail(f"rollout plan failed: {exc}")
    report = public_metadata({"config": cfg.to_dict(), "plan": plan})
    typer.echo(json.dumps(report, indent=2, default=str))


def _run_rl(
    cfg: Any,
    env: str,
    *,
    ctx: typer.Context | None = None,
    blsc_kwargs: dict[str, Any] | None = None,
    credentials_file: Path | None = None,
    ackcs_kwargs: dict[str, Any] | None = None,
    ackcs_credentials_file: Path | None = None,
) -> None:
    """`chamber run --mode rl`: warm-pool rollouts -> stats + ATIF-v1.6 trajectories.

    `--env blsc` runs the same rollout on one PostPaid BLSC GPU VM (`_run_rl_blsc`),
    `--env blsc-ackcs` in one PostPaid ACKCS vGPU container (`_run_rl_ackcs`)."""
    from chamber.cli.rollout import run_rollout_job

    if ctx is not None:
        names = [p.name or "" for p in ctx.command.params]
        for backend, prefix in CLOUD_OPTION_PREFIXES.items():
            flags = [
                "--" + n.replace("_", "-")
                for n in names
                if n.startswith(prefix) and _explicit(ctx, n)
            ]
            if flags and env != backend:
                raise typer.BadParameter(f"{', '.join(flags)} need --env {backend}")
    tasks = _config_tasks(cfg)
    if not tasks:
        typer.echo(json.dumps({"tasks": [], "shard": cfg.shard}))
        return
    try:
        cfg = cfg.with_task_defaults(tasks)
    except (ValueError, OSError) as exc:
        _fail(f"cannot resolve task: {exc}")
    if not cfg.job_name and (not cfg.out or env in CLOUD_ENVIRONMENTS):
        cfg.job_name = default_job_name(cfg.shard)
    if env == "blsc":
        _run_rl_blsc(cfg, tasks, blsc_kwargs or {}, credentials_file)
        return
    if env == "blsc-ackcs":
        _run_rl_ackcs(cfg, tasks, ackcs_kwargs or {}, ackcs_credentials_file)
        return
    if not cfg.out:
        cfg.out = str(Path(cfg.jobs_dir) / cfg.job_name)
    payload = run_rollout_job(cfg, tasks)
    typer.echo(json.dumps(payload, indent=2, default=str))


def _run_rl_blsc(
    cfg: Any, tasks: list[Path], config_kwargs: dict[str, Any], credentials_file: Path | None
) -> None:
    """`chamber run --mode rl --env blsc`: the rollout on one PostPaid BLSC GPU VM.

    The same `BlscEcsHost` lifecycle as `--env blsc` eval jobs (price cap, ledger, SSH
    bootstrap, guaranteed teardown); the VM runs `chamber run --mode rl -c <config.json>`
    on the synced tasks and its rollout dir is pulled back to `<jobs_dir>/<job_name>`."""
    from chamber.cloud.blsc import BlscError
    from chamber.cloud.blsc_host import BlscEcsHost, BlscHostConfig

    forward = tuple(dict.fromkeys(config_kwargs.pop("forward_env", None) or []))
    try:
        config = BlscHostConfig(**config_kwargs, forward_env=forward)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    client = blsc_client(credentials_file)
    host = BlscEcsHost(
        client,
        config,
        job_name=cfg.job_name,
        jobs_dir=Path(cfg.jobs_dir),
        log=lambda m: typer.echo(m, err=True),
    )
    try:
        # The source task dirs, exactly as a local `--mode rl` run loads them.
        result = host.run(tasks, rollout_config={**cfg.to_dict(), "shard": None})
    except BlscError as exc:
        _fail(f"blsc: {host.redact(str(exc))}")
    except KeyboardInterrupt:
        _fail("blsc: interrupted; the VM was torn down", 130)
    if result.dry_run:
        typer.echo(json.dumps(result.plan.as_dict(), indent=2))
        return
    typer.echo(f"rollout_dir: {result.job_dir}")
    typer.echo(f"blsc_host: {result.record_path}")
    if result.exit_code:
        raise typer.Exit(result.exit_code)


def _run_rl_ackcs(
    cfg: Any, tasks: list[Path], config_kwargs: dict[str, Any], credentials_file: Path | None
) -> None:
    """`chamber run --mode rl --env blsc-ackcs`: the rollout in one PostPaid ACKCS container.

    The same `BlscAckcsHost` lifecycle as `--env blsc-ackcs` eval jobs (vGPU tier from the
    tasks' VRAM, price cap, ledger, SSH bootstrap, guaranteed `DeleteServices`); the
    container runs `chamber run --mode rl -c <config.json>` on the synced tasks and its
    rollout dir (`stats.json`, `trajectories/`) is pulled back to `<jobs_dir>/<job_name>`."""
    from chamber.cloud.blsc import BlscError
    from chamber.cloud.blsc_ackcs import BlscAckcsConfig, BlscAckcsHost

    forward = tuple(dict.fromkeys(config_kwargs.pop("forward_env", None) or []))
    if not config_kwargs.pop("shared_cache", True):
        config_kwargs["shared_cache_dir"] = None
    try:
        config = BlscAckcsConfig(**config_kwargs, forward_env=forward)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    client = blsc_client(credentials_file)
    host = BlscAckcsHost(
        client,
        config,
        job_name=cfg.job_name,
        jobs_dir=Path(cfg.jobs_dir),
        log=lambda m: typer.echo(m, err=True),
    )
    try:
        result = host.run(tasks, rollout_config={**cfg.to_dict(), "shard": None})
    except (BlscError, ValueError) as exc:
        _fail(f"ackcs: {host.redact(str(exc))}")
    except KeyboardInterrupt:
        _fail("ackcs: interrupted; the container was torn down", 130)
    if result.dry_run:
        typer.echo(json.dumps(result.plan.as_dict(), indent=2, ensure_ascii=False))
        return
    typer.echo(f"rollout_dir: {result.job_dir}")
    typer.echo(f"blsc_ackcs_host: {result.record_path}")
    if result.exit_code:
        raise typer.Exit(result.exit_code)


def _run_native_eval(
    ctx: typer.Context,
    sources: list[Path],
    cfg: RolloutJobConfig,
    *,
    skip_lint: bool,
) -> None:
    """`chamber run --mode eval` on native adapter tasks: cold by default.

    Native adapter tasks have no Harbor bundle, so eval runs them through the rollout
    kernel with configurable reuse (no network for sandboxed
    workers): `-a` is a rollout policy (default `random`), `-k` the episodes per task,
    `--env docker` the task's `world.deps.docker_image`, `--env bwrap` the bwrap sandbox
    with private procfs, and `--env local` the trusted host interpreter."""
    from chamber.cli.rollout import run_rollout_job

    if not skip_lint:
        count, findings = lint_paths(sources)
        if count:
            for f in findings:
                typer.echo(f"{f['path']}: [{f['rule']}] {f['message']}", err=True)
            _fail(f"Lint failed with {count} finding(s); fix them or pass --skip-lint.")
    cfg = _native_eval_config(ctx, cfg.with_task_defaults(sources))
    payload = run_rollout_job(cfg, sources, world_mode="eval")
    typer.echo(json.dumps(payload, indent=2, default=str))


def _native_eval_config(ctx: typer.Context, cfg: RolloutJobConfig) -> RolloutJobConfig:
    policy = cfg.agent or cfg.policy
    if policy not in POLICIES:
        raise typer.BadParameter(
            f"native adapter tasks run rollout policies in eval: one of {list(POLICIES)}",
            param_hint="--agent",
        )
    if cfg.env in CLOUD_ENVIRONMENTS:
        _fail(f"native adapter eval runs on this host; --env {cfg.env} is not supported for them")
    sandbox = cfg.sandbox
    if (
        _explicit(ctx, "env")
        and _explicit(ctx, "sandbox")
        and "bwrap" in (cfg.env, sandbox)
        and sandbox not in ("auto", cfg.env)
    ):
        raise typer.BadParameter("Conflicting --env and --sandbox settings for bwrap evaluation")
    if _explicit(ctx, "env") or sandbox == "auto":
        sandbox = cfg.env
    name = cfg.job_name
    out = cfg.out
    if not out or (not cfg.resume and not _explicit(ctx, "out") and _explicit(ctx, "jobs_dir")):
        name = name or default_job_name(cfg.shard)
        out = str(Path(cfg.jobs_dir) / name)
    # The Harbor defaults of one trial and one attempt are not explicit rollout limits.
    episodes = cfg.episodes
    if (
        _explicit(ctx, "n_attempts")
        or cfg.n_attempts != 1
        or (episodes is None and not cfg.groups and not cfg.all_episodes)
    ):
        episodes = cfg.n_attempts
    try:
        cfg = dataclasses.replace(
            cfg,
            policy=policy,
            policy_model=cfg.model or cfg.policy_model,
            episodes=episodes,
            sandbox=sandbox,
            job_name=name,
            out=out,
        ).validate()
    except RunConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc
    return cfg


@app.command("score")
def score_cmd(
    run_dirs: Annotated[list[Path], typer.Argument(exists=True, file_okay=False)],
    dataset: Annotated[
        str | None, typer.Option("--dataset", help="Trusted dataset ref or path.")
    ] = None,
    metric_timeout_s: Annotated[
        float, typer.Option("--metric-timeout-s", help="Time limit for the dataset metric.")
    ] = 120.0,
    out: Annotated[Path | None, typer.Option("--out")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Recompute official metrics from one or more runs (last record wins)."""
    from chamber.scoring import score_runs
    from chamber.spec.dataset import DatasetError

    try:
        report = score_runs(run_dirs, dataset, metric_timeout_s=metric_timeout_s)
        result = json.dumps(report, indent=2, allow_nan=False)
        if out:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(result + "\n")
        if as_json:
            typer.echo(result)
        else:
            typer.echo(json.dumps(report["official_score"], indent=2))
            typer.echo(json.dumps(report["coverage"]))
            for warning in report["warnings"]:
                typer.echo(warning, err=True)
    except (ValueError, OSError, DatasetError) as exc:
        _fail(str(exc))


@app.command("run")
@resolution_scope()
def run_cmd(
    ctx: typer.Context,
    paths: Annotated[
        list[Path] | None,
        typer.Argument(help="Chamber task directories (same as -p; chamber/0.4 is staged)."),
    ] = None,
    path: PathOpt = None,
    dataset: DatasetOpt = None,
    task_name: TaskNameOpt = None,
    tag: TagOpt = None,
    registry: RegistryOpt = None,
    eval_lifecycle: Annotated[
        str,
        typer.Option(
            "--eval-lifecycle",
            help="Native eval: cold per episode or warm reuse for verified tasks.",
        ),
    ] = "cold",
    workers: Annotated[str | None, typer.Option(help="Global rollout worker cap or auto.")] = None,
    shard: Annotated[str | None, typer.Option(help="Zero-based task shard, e.g. 0/8.")] = None,
    gpu_vram_gb: Annotated[
        float | None, typer.Option(min=0.0, help="Per-GPU VRAM instead of discovery.")
    ] = None,
    world_python: Annotated[
        str | None,
        typer.Option(
            "--world-python",
            help="Native adapter tasks: the worker's interpreter or venv dir (default: "
            "$CHAMBER_WORLD_PYTHON, else this Python).",
        ),
    ] = None,
    config: Annotated[
        list[Path] | None,
        typer.Option(
            "--config",
            "-c",
            help="Job config YAML/JSON (repeatable; later files win, explicit flags win "
            "over files). See chamber.cli.run_config.RolloutJobConfig.",
        ),
    ] = None,
    print_config: Annotated[
        bool,
        typer.Option(
            "--print-config",
            help="Print the resolved config and VRAM packing plan as JSON, then exit.",
        ),
    ] = False,
    mode: Annotated[
        str | None,
        typer.Option(
            "--mode",
            help="eval (Harbor trials; default) | rl (warm-pool rollouts writing ATIF-v1.6 "
            "trajectories; -a/-m/-k then name the policy, its model and episodes per task; "
            "runners include direct, mini-swe-agent, open-rua, agent2act and vlm-tools).",
        ),
    ] = None,
    calibrate_vram: Annotated[
        bool,
        typer.Option(
            "--calibrate-vram",
            help="--mode rl: size the warm pool from one probe worker's measured VRAM "
            "(kept as worker #1) instead of the task's declared vram_gb.",
        ),
    ] = False,
    agent: Annotated[
        str | None,
        typer.Option(
            "--agent",
            "-a",
            help="oracle | nop | policy | vlm | build | a Harbor agent name | module:Class "
            "(default: the dataset's default_agent, else oracle).",
        ),
    ] = None,
    env: Annotated[
        str,
        typer.Option(
            "--env",
            "-e",
            help="Sandbox backend: bwrap (dev), docker, blsc (a BLSC cloud GPU VM that "
            "runs the job with docker) or blsc-ackcs (a BLSC vGPU container that runs it "
            "with bwrap).",
        ),
    ] = "bwrap",
    model: Annotated[
        str | None, typer.Option("--model", "-m", help="Model name for LLM agents.")
    ] = None,
    jobs_dir: Annotated[
        Path, typer.Option("--jobs-dir", "-o", help="Harbor jobs directory.")
    ] = Path("jobs"),
    job_name: Annotated[str | None, typer.Option(help="Job name (default: generated).")] = None,
    n_concurrent: Annotated[
        int, typer.Option("--n-concurrent", "-n", help="Concurrent trials.")
    ] = 1,
    n_attempts: Annotated[int, typer.Option("--n-attempts", "-k", help="Trials per task.")] = 1,
    out: Annotated[Path | None, typer.Option("--out", help="Rollout directory.")] = None,
    resume: Annotated[
        bool, typer.Option("--resume", help="Run missing episodes and retry CancelledError.")
    ] = False,
    filter_error_types: FilterErrorTypeOpt = None,
    all_episodes: Annotated[
        bool, typer.Option("--all-episodes", help="Run every seed in each finite episode space.")
    ] = False,
    ek: Annotated[
        list[str] | None, typer.Option("--ek", help="Environment kwarg key=value (repeatable).")
    ] = None,
    ak: Annotated[
        list[str] | None, typer.Option("--ak", help="Agent kwarg key=value (repeatable).")
    ] = None,
    skip_lint: Annotated[bool, typer.Option(help="Skip the pre-run lint gate.")] = False,
    gpu_ids: Annotated[
        str | None,
        typer.Option(
            "--gpu-ids",
            help="Host GPU indices the scheduler may use, e.g. 0,3 (default: "
            "$CHAMBER_GPU_IDS, else every GPU nvidia-smi lists).",
        ),
    ] = None,
    vram_headroom_gb: Annotated[
        float,
        typer.Option(
            "--vram-headroom-gb", min=0.0, help="VRAM kept free per GPU on top of current usage."
        ),
    ] = 1.0,
    no_gpu_scheduler: Annotated[
        bool,
        typer.Option(
            "--no-gpu-scheduler",
            help="Do not attach GpuSlotPlugin (pin GPUs yourself with --ek pinned_gpu_ids=...).",
        ),
    ] = False,
    no_judge: Annotated[
        bool,
        typer.Option(
            "--no-judge",
            help="Do not attach JudgePlugin (tasks with verify.judge then keep only the "
            "verifier's own reward keys).",
        ),
    ] = False,
    harness_runtime: Annotated[
        str | None,
        typer.Option(
            "--harness-runtime",
            help="Agent runtime, direct-vlm plugin, or vlm-tools: chat, responses, responses-sync.",
        ),
    ] = None,
    codex_multi_agent: Annotated[
        bool, typer.Option("--codex-multi-agent", help="Allow Codex subagents in Open-RUA.")
    ] = False,
    reasoning_effort: Annotated[
        str | None, typer.Option("--reasoning-effort", help="low | medium | high | xhigh | max")
    ] = None,
    api_key_file: Annotated[
        str | None, typer.Option("--api-key-file", help="Host API key file for vlm-tools.")
    ] = None,
    provider_concurrency: Annotated[
        int | None, typer.Option("--provider-concurrency", min=1, help="Model request concurrency.")
    ] = None,
    request_timeout_s: RequestTimeoutOpt = None,
    episode_timeout_s: EpisodeTimeoutOpt = None,
    max_turns: Annotated[int | None, typer.Option(min=1, help="Policy turns per episode.")] = None,
    max_idle_turns: MaxIdleTurnsOpt = None,
    max_output_tokens: Annotated[
        int | None, typer.Option(min=1, help="Output tokens per vlm-tools request (default 16384).")
    ] = None,
    max_episode_tokens: Annotated[
        int | None, typer.Option(min=1, help="Stop at this input + output total between turns.")
    ] = None,
    sandbox: Annotated[
        str | None, typer.Option("--sandbox", help="Native worker isolation.")
    ] = None,
    policy_url: Annotated[
        str | None,
        typer.Option(help="--agent policy: policy server URL (http(s):// or ws(s)://)."),
    ] = None,
    policy_protocol: Annotated[
        str | None, typer.Option(help="--agent policy: http (default) | openpi.")
    ] = None,
    policy_family: Annotated[
        str | None,
        typer.Option(help="--agent policy: PolicyIO family, e.g. raw (default) | openpi_osc."),
    ] = None,
    policy_api_key_env: Annotated[
        str | None,
        typer.Option(help="--agent policy: host env var holding the policy API key."),
    ] = None,
    policy_chunk_size: Annotated[
        int | None,
        typer.Option(min=1, help="--agent policy: execute at most N actions of each chunk."),
    ] = None,
    policy_max_chunks: Annotated[
        int | None, typer.Option(min=1, help="--agent policy: max policy calls per episode.")
    ] = None,
    policy_serve_cmd: Annotated[
        str | None,
        typer.Option(
            help="Mode 2: shell command Chamber starts once per job as the policy server; "
            "{host} / {port} / {token} placeholders, or $CHAMBER_POLICY_HOST/PORT/TOKEN.",
        ),
    ] = None,
    policy_model: Annotated[
        str | None,
        typer.Option(
            help="Mode 2: built-in managed server for replay:<demo.json> | "
            "torch:<module:callable> | hf:<repo_id>.",
        ),
    ] = None,
    policy_model_arg: Annotated[
        list[str] | None,
        typer.Option(help="Mode 2: --policy-model backend kwarg key=value (repeatable)."),
    ] = None,
    policy_python: Annotated[
        str | None,
        typer.Option(help="Mode 2: interpreter for --policy-model (e.g. a dedicated venv)."),
    ] = None,
    policy_gpus: Annotated[
        int | None,
        typer.Option(
            min=0, help="Mode 2: GPUs leased to the policy server (default 1; 0 for replay:)."
        ),
    ] = None,
    policy_vram_gb: Annotated[
        float | None,
        typer.Option(min=0.0, help="Mode 2: VRAM reserved per policy GPU (default 8.0)."),
    ] = None,
    policy_share_gpu: Annotated[
        bool, typer.Option(help="Mode 2: co-locate the policy with trials on shared GPUs.")
    ] = False,
    policy_exclusive_gpu: Annotated[
        bool, typer.Option(help="Mode 2: give the policy whole GPU(s); trials use the rest.")
    ] = False,
    policy_ready_timeout: Annotated[
        float, typer.Option(min=1.0, help="Mode 2: seconds to wait for GET /health.")
    ] = 180.0,
    policy_health_path: Annotated[
        str | None,
        typer.Option(help="Mode 2: readiness path (default /health; /healthz for openpi)."),
    ] = None,
    blsc_zone: Annotated[
        str | None, typer.Option(help="--env blsc: zone code (default: per-GPU default zones).")
    ] = None,
    blsc_model: Annotated[
        str, typer.Option(help="--env blsc: 4090 | 5090 | an exact BLSC ecsModel.")
    ] = "4090",
    blsc_image: Annotated[
        str | None, typer.Option(help="--env blsc: image id or name (default: Ubuntu).")
    ] = None,
    blsc_disk_gb: Annotated[int, typer.Option(min=20, help="--env blsc: root disk GB.")] = 100,
    blsc_max_hourly_cny: Annotated[
        float,
        typer.Option(min=0.01, help="--env blsc: refuse VMs quoted above this CNY/hour."),
    ] = 10.0,
    blsc_max_minutes: Annotated[
        int, typer.Option(min=1, help="--env blsc: hard wall-clock limit; then teardown.")
    ] = 60,
    blsc_dry_run: Annotated[
        bool, typer.Option(help="--env blsc: resolve + quote only; never create a VM.")
    ] = False,
    blsc_gpu_exclusive: Annotated[
        bool, typer.Option(help="--env blsc: at most one concurrent trial per VM GPU.")
    ] = False,
    blsc_forward_env: Annotated[
        list[str] | None,
        typer.Option(help="--env blsc: local env var to forward to the VM (repeatable)."),
    ] = None,
    blsc_credentials_file: Annotated[
        Path | None,
        typer.Option(help="--env blsc: file with BLSC_ACCESS_KEY / BLSC_SECRET_KEY."),
    ] = None,
    blsc_wheel: Annotated[
        Path | None,
        typer.Option(
            help="--env blsc: chamber_framework-*.whl to install on the VM (default: "
            "$CHAMBER_WHEEL, else this checkout, else the installed Chamber re-zipped)."
        ),
    ] = None,
    ackcs_zone: Annotated[
        str | None,
        typer.Option(help="--env blsc-ackcs: ACKCS zone code, e.g. cn-zhongwei-ec (default: all)."),
    ] = None,
    ackcs_model: Annotated[
        str | None,
        typer.Option(
            help="--env blsc-ackcs: serviceModel substring (5090 | 4090 | "
            "vgpu.split10.rtx5090) or an exact serviceModel."
        ),
    ] = None,
    ackcs_gpus: Annotated[
        float | None,
        typer.Option(
            min=0.01,
            help="--env blsc-ackcs: GPU fraction (exact, else the smallest above). Default: "
            "auto, the cheapest tier whose vGPU memory fits the tasks' declared VRAM.",
        ),
    ] = None,
    ackcs_image: Annotated[
        str | None,
        typer.Option(help="--env blsc-ackcs: image uuid or name substring (default: Ubuntu)."),
    ] = None,
    ackcs_max_hourly_cny: Annotated[
        float,
        typer.Option(min=0.01, help="--env blsc-ackcs: refuse containers quoted above CNY/hour."),
    ] = 5.0,
    ackcs_max_minutes: Annotated[
        int, typer.Option(min=1, help="--env blsc-ackcs: hard wall-clock limit; then teardown.")
    ] = 30,
    ackcs_dry_run: Annotated[
        bool, typer.Option(help="--env blsc-ackcs: resolve + quote only; never create.")
    ] = False,
    ackcs_forward_env: Annotated[
        list[str] | None,
        typer.Option(help="--env blsc-ackcs: local env var to forward (repeatable)."),
    ] = None,
    ackcs_shared_cache: Annotated[
        bool,
        typer.Option(
            help="--env blsc-ackcs: keep uv's caches on the zone's persistent "
            "/root/shared-nvme volume when it is mounted (falls back to local)."
        ),
    ] = True,
    ackcs_credentials_file: Annotated[
        Path | None,
        typer.Option(help="--env blsc-ackcs: file with BLSC_ACCESS_KEY / BLSC_SECRET_KEY."),
    ] = None,
    ackcs_wheel: Annotated[
        Path | None,
        typer.Option(
            help="--env blsc-ackcs: chamber_framework-*.whl to install in the container "
            "(default: $CHAMBER_WHEEL, else this checkout, else the installed Chamber re-zipped)."
        ),
    ] = None,
) -> None:
    """Run tasks through Harbor programmatically and print each trial's rewards.

    Tasks come from `-d <dataset>` (`benchmarks/*/dataset.toml`), `-p <task dir>` or
    positional dirs, filtered by `-t <glob>`. chamber/0.4 tasks are linted from their
    source and staged on the fly into `$CHAMBER_CACHE_DIR/staged/` (default
    /tmp/chamber-stage); the source tree is never written.

    When a task requests GPUs (or `--gpu-ids` is set) `GpuSlotPlugin` is attached:
    trials wait until their VRAM fits and each sandbox sees only its leased GPUs.
    `--env blsc` runs the whole job with `--env docker` on one PostPaid BLSC GPU VM
    that is always deleted afterwards; `--env blsc-ackcs` runs it with `--env bwrap`
    in one PostPaid BLSC Container Cloud vGPU container, likewise always deleted.

    `-c job.yaml` loads a job config (like `harbor run -c`); `--mode rl` (or `mode: rl`)
    runs warm-pool rollouts instead and writes Harbor ATIF-v1.6 `trajectories/*.atif.json`
    (plus `verl.jsonl` / `lerobot/` with `export_verl` / `export_lerobot`);
    `--print-config` prints the resolved config and VRAM plan without booting anything.
    """
    blsc_kwargs = {
        "zone": blsc_zone,
        "model": blsc_model,
        "image": blsc_image,
        "disk_gb": blsc_disk_gb,
        "max_hourly_cny": blsc_max_hourly_cny,
        "max_minutes": blsc_max_minutes,
        "dry_run": blsc_dry_run,
        "gpu_exclusive": blsc_gpu_exclusive,
        "forward_env": blsc_forward_env,
        "wheel": blsc_wheel,
    }
    ackcs_kwargs = {
        "zone": ackcs_zone,
        "model": ackcs_model,
        "gpus": ackcs_gpus,
        "image": ackcs_image,
        "max_hourly_cny": ackcs_max_hourly_cny,
        "max_minutes": ackcs_max_minutes,
        "dry_run": ackcs_dry_run,
        "forward_env": ackcs_forward_env,
        "shared_cache": ackcs_shared_cache,
        "wheel": ackcs_wheel,
    }
    extra_args: list[str] = []
    cfg = None
    if (
        config
        or print_config
        or episode_timeout_s is not None
        or mode is not None
        or shard is not None
        or all_episodes
        or resume
        or filter_error_types
        or out
    ):
        cfg = resolve_run_config(ctx, config)
        if print_config:
            _print_run_config(ctx, cfg)
            return
        if cfg.mode == "rl":
            _run_rl(
                cfg,
                cfg.env,
                ctx=ctx,
                blsc_kwargs=blsc_kwargs,
                credentials_file=blsc_credentials_file,
                ackcs_kwargs=ackcs_kwargs,
                ackcs_credentials_file=ackcs_credentials_file,
            )
            return
        # --mode eval with a config file: its task selection and Harbor job keys apply.
        paths, path = [Path(p) for p in cfg.paths] or None, None
        dataset, task_name = cfg.dataset or None, cfg.task_name or None
        registry = cfg.registry
        env, model, job_name = cfg.env, cfg.model, cfg.job_name
        jobs_dir, n_concurrent, n_attempts = Path(cfg.jobs_dir), cfg.n_concurrent, cfg.n_attempts
        for flag, value in (("--agent", cfg.agent), ("--model", cfg.model)):
            if value is not None and not _explicit(ctx, flag[2:]):
                extra_args += [flag, value]
        if n_attempts != 1 and not _explicit(ctx, "n_attempts"):
            extra_args += ["--n-attempts", str(n_attempts)]
        agent = cfg.agent
    if calibrate_vram:
        raise typer.BadParameter("--calibrate-vram needs --mode rl", param_hint="--calibrate-vram")
    cloud_flags = {
        backend: [
            "--" + p.name.replace("_", "-")
            for p in ctx.command.params
            if (p.name or "").startswith(prefix) and _explicit(ctx, p.name or "")
        ]
        for backend, prefix in CLOUD_OPTION_PREFIXES.items()
    }
    for backend, flags in cloud_flags.items():
        if flags and env != backend:
            raise typer.BadParameter(f"{', '.join(flags)} need --env {backend}")
    sources = resolve_tasks(
        paths, path, dataset, task_name, registry=registry, tags=cfg.tag if cfg else tag
    )
    if cfg and cfg.shard:
        sources = shard_tasks(sources, cfg.shard)
        if not sources:
            typer.echo(json.dumps({"tasks": [], "shard": cfg.shard}))
            return
    if _native_eval_tasks(sources):
        _run_native_eval(
            ctx,
            sources,
            cfg or resolve_run_config(ctx, config),
            skip_lint=skip_lint,
        )
        return
    if cfg and cfg.all_episodes:
        _fail("--all-episodes requires native adapter eval or --mode rl")
    if cfg and cfg.resume:
        _fail("--resume requires native adapter eval or --mode rl")
    if cfg and cfg.shard and not job_name:
        job_name = default_job_name(cfg.shard)
    if agent is None:
        agent = default_agent(dataset, registry)
        extra_args = [*extra_args, "--agent", agent]
    if env not in CLOUD_ENVIRONMENTS and not skip_lint:
        # Locally the lint gate runs on the sources; cloud hosts lint the staged bundles.
        count, findings = lint_paths(sources)
        if count:
            for f in findings:
                typer.echo(f"{f['path']}: [{f['rule']}] {f['message']}", err=True)
            _fail(f"Lint failed with {count} finding(s); fix them or pass --skip-lint.")
    paths = stage_paths(sources)
    if env == "blsc-ackcs":
        _run_ackcs(
            ctx,
            paths,
            job_name=job_name,
            jobs_dir=jobs_dir,
            n_concurrent=n_concurrent,
            config_kwargs=ackcs_kwargs,
            credentials_file=ackcs_credentials_file,
            extra_args=extra_args,
        )
        return
    if env == "blsc":
        _run_blsc(
            ctx,
            paths,
            job_name=job_name,
            jobs_dir=jobs_dir,
            n_concurrent=n_concurrent,
            config_kwargs=blsc_kwargs,
            credentials_file=blsc_credentials_file,
            extra_args=extra_args,
        )
        return
    os.environ["HARBOR_TELEMETRY"] = "0"
    agent_kwargs = _parse_kv(ak)
    policy_kwargs = policy_agent_kwargs(
        url=policy_url,
        protocol=policy_protocol,
        family=policy_family,
        api_key_env=policy_api_key_env,
        chunk_size=policy_chunk_size,
        max_chunks=policy_max_chunks,
    )
    host_config = None
    mode2_flags = [
        policy_serve_cmd, policy_model, policy_model_arg, policy_python, policy_gpus,
        policy_vram_gb, policy_health_path, policy_share_gpu or None,
        policy_exclusive_gpu or None,
    ]  # fmt: skip
    if resolve_agent(agent) == AGENT_ALIASES["policy"]:
        host_config = managed_policy_config(
            url=policy_url or agent_kwargs.get("policy_url"),
            serve_cmd=policy_serve_cmd,
            model=policy_model,
            model_args=_parse_kv(policy_model_arg),
            python=policy_python,
            protocol=policy_protocol,
            family=policy_family,
            gpus=policy_gpus,
            vram_gb=policy_vram_gb,
            share_gpu=policy_share_gpu,
            exclusive_gpu=policy_exclusive_gpu,
            ready_timeout=policy_ready_timeout,
            health_path=policy_health_path,
        )
        agent_kwargs = {**policy_kwargs, **agent_kwargs}
        if host_config is None and not agent_kwargs.get("policy_url"):
            raise typer.BadParameter(
                "--agent policy needs --policy-url (Mode 1) or --policy-model / "
                "--policy-serve-cmd (Mode 2)",
                param_hint="--policy-url",
            )
        if host_config is not None and no_gpu_scheduler and host_config.gpus:
            raise typer.BadParameter(
                "--policy-gpus needs the GPU scheduler; drop --no-gpu-scheduler or pass "
                "--policy-gpus 0",
                param_hint="--policy-gpus",
            )
    elif policy_kwargs or any(v is not None for v in mode2_flags):
        raise typer.BadParameter("--policy-* options need --agent policy")
    policy_host = None
    if host_config is not None:
        from chamber.agents.policy_host import ManagedPolicyHost

        policy_host = ManagedPolicyHost(host_config, job_id=job_name or "chamber-run")
        # url / protocol / family / policy_managed; the token never enters kwargs.
        agent_kwargs = {**agent_kwargs, **policy_host.agent_kwargs()}
    config = build_job_config(
        paths,
        agent=agent,
        env=env,
        model=model,
        jobs_dir=jobs_dir,
        job_name=job_name,
        n_concurrent=n_concurrent,
        env_kwargs=_parse_kv(ek),
        agent_kwargs=agent_kwargs,
        n_attempts=n_attempts,
    )
    try:
        gpu_plugins = gpu_plugin_configs(
            paths,
            gpu_ids=gpu_ids,
            vram_headroom_gb=vram_headroom_gb,
            no_gpu_scheduler=no_gpu_scheduler,
            policy_gpus=host_config.gpus if host_config else 0,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="--gpu-ids") from exc
    plugins = [*gpu_plugins, *judge_plugin_configs(paths, no_judge=no_judge)]
    if policy_host is None:
        job, result = asyncio.run(_run_job(config, plugins))
    else:
        from chamber.agents.policy_host import PolicyHostError

        previous = signal.getsignal(signal.SIGTERM)
        # SIGTERM -> KeyboardInterrupt, so asyncio cancels the job and the host's
        # `finally` tears the policy server down.
        signal.signal(signal.SIGTERM, _raise_interrupt)
        try:
            job, result = asyncio.run(
                _run_job(config, plugins, policy_host, max_trial_vram_gb(paths))
            )
        except PolicyHostError as exc:
            _fail(f"managed policy server: {exc}")
        finally:
            signal.signal(signal.SIGTERM, previous)
        typer.echo(f"policy_host: {Path(job.job_dir) / 'chamber-policy-host.json'}")
    rows = summarize(result)
    for row in rows:
        typer.echo(json.dumps(row))
    typer.echo(f"job_dir: {job.job_dir}")
    if gpu_plugins:
        typer.echo(f"gpu_scheduler: {Path(job.job_dir) / 'chamber-gpu-scheduler.json'}")
    if env == "bwrap":
        typer.echo(
            "dev_only: bwrap trials share the host OS and have no PID namespace; "
            "use --env docker for release/leaderboard runs."
        )
    if any(row["exception"] for row in rows):
        raise typer.Exit(1)


# --------------------------------------------------------------------------- view


def harbor_view_argv(folder: Path, port: str, host: str) -> list[str]:
    harbor = Path(sys.executable).parent / "harbor"
    exe = str(harbor) if harbor.exists() else (shutil.which("harbor") or "harbor")
    return [exe, "view", str(folder), "--port", port, "--host", host]


@app.command("view")
def view_cmd(
    folder: Annotated[Path, typer.Argument(help="Jobs directory.")] = Path("jobs"),
    port: Annotated[str, typer.Option("--port", "-p", help="Port or range.")] = "8080-8089",
    host: Annotated[str, typer.Option(help="Bind host.")] = "127.0.0.1",
) -> None:
    """Open Harbor's viewer on a jobs directory (shows rewards, frames and videos)."""
    raise typer.Exit(subprocess.call(harbor_view_argv(folder, port, host)))


# --------------------------------------------------------------------------- engines


@engines_app.callback(invoke_without_command=True)
def engines_main(ctx: typer.Context) -> None:
    if ctx.invoked_subcommand is None:
        engines_list()


@engines_app.command("list")
def engines_list(
    sources: Annotated[
        bool, typer.Option("--sources", help="Also show each engine's manifest file.")
    ] = False,
) -> None:
    """List registered engines (built-in manifests, then `$CHAMBER_ENGINE_PATH`)."""
    from chamber.format.runtime_spec import BUILTIN_ENGINES
    from chamber.spec.engines import ENGINE_SOURCES

    for engine_id, profile in sorted(BUILTIN_ENGINES.items()):
        image = profile.image or "(chamber package)"
        line = f"{engine_id}\tkinds={','.join(profile.kinds)}\timage={image}"
        if sources:
            line += f"\tmanifest={ENGINE_SOURCES.get(engine_id, '(registered in code)')}"
        typer.echo(line)


@engines_app.command("show")
def engines_show(engine_id: Annotated[str, typer.Argument(help="Engine id.")]) -> None:
    """Show one engine profile as JSON."""
    from chamber.format.runtime_spec import UnknownEngineError, resolve_engine_profile

    try:
        profile = resolve_engine_profile(engine_id)
    except UnknownEngineError as exc:
        _fail(str(exc))
    typer.echo(json.dumps(profile.model_dump(mode="json"), indent=2))


# --------------------------------------------------------------------------- datasets


@datasets_app.callback(invoke_without_command=True)
def datasets_main(ctx: typer.Context) -> None:
    if ctx.invoked_subcommand is None:
        datasets_list()


@registry_app.command("build")
@datasets_app.command("registry")
def registry_build(
    hub_root: Annotated[Path, typer.Argument()] = Path("."),
    output: Path | None = None,
    check: bool = False,
    commit: Annotated[str | None, typer.Option(help="Pin entries to a release commit SHA.")] = None,
) -> None:
    """Expand dataset manifests and optional registry.toml into registry.json, or check drift."""
    from chamber.registry import HubError, write_registry

    try:
        typer.echo(write_registry(hub_root, output, check=check, commit=commit))
    except (HubError, OSError) as exc:
        _fail(str(exc))


def _registry(registry: str | None = None):
    from chamber.datasets import DatasetError, DatasetRegistry

    found = DatasetRegistry(registry=registry)
    try:
        found.datasets  # noqa: B018 - discover now, so a broken dataset.toml fails cleanly
        found.hub  # noqa: B018 - and an unreadable registry.json
    except DatasetError as exc:
        _fail(str(exc))
    return found


@datasets_app.command("list")
def datasets_list(
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False,
    registry: RegistryOpt = None,
) -> None:
    """List local datasets and the Hub catalog without downloading benchmarks."""
    from chamber.datasets import DATASETS_DIR_ENV

    found = _registry(registry)
    hub_rows = found.hub.rows() if found.hub is not None else []
    if as_json:
        rows = [c.summary() | {"source": "local"} for c in found.datasets.values()]
        typer.echo(json.dumps(rows + hub_rows, indent=2))
        return
    if not found.datasets and not hub_rows:
        # An installed wheel ships no `benchmarks/`: point at where datasets come from.
        searched = ", ".join(str(r) for r in found.roots) or "nothing"
        typer.echo(
            f"no datasets found (searched: {searched}); run inside a checkout with "
            f"benchmarks/*/dataset.toml, set ${DATASETS_DIR_ENV} or pass --registry",
            err=True,
        )
        return
    for config in found.datasets.values():
        typer.echo(
            f"{config.ref}\tkind={config.kind}\ttasks={len(config.all_task_dirs())}\t"
            f"engines={','.join(config.engines)}\tmetric={config.primary_metric}\tsource=local"
        )
    for row in hub_rows:
        where = row["path"] or (
            f"not pulled ({row['git_url']})" if row["git_url"] else "no git_url"
        )
        typer.echo(f"{row['name']}@{row['version']}\tsource=hub\t{where}")


def _dataset_info(name: str, registry: str | None, tags: list[str] | None) -> None:
    from chamber.datasets import DatasetError, DatasetRegistry

    try:
        config = DatasetRegistry(registry=registry).resolve(name)
        dirs = config.task_dirs(tags=tags or ())
    except DatasetError as exc:
        _fail(str(exc))
    data = config.summary() | {"n_tasks": len(dirs), "task_dirs": [str(d) for d in dirs]}
    typer.echo(json.dumps(data, indent=2))


@datasets_app.command("show")
def datasets_show(
    name: Annotated[str, typer.Argument(help="Dataset name[@version].")],
    registry: RegistryOpt = None,
    tag: TagOpt = None,
) -> None:
    """Show one dataset and its tasks as JSON (a hub dataset is fetched first)."""
    _dataset_info(name, registry, tag)


@datasets_app.command("info")
def datasets_info(
    name: Annotated[str, typer.Argument(help="Dataset name[@version].")],
    registry: RegistryOpt = None,
    tag: TagOpt = None,
) -> None:
    """Same as `chamber datasets show`."""
    _dataset_info(name, registry, tag)


@datasets_app.command("pull")
def datasets_pull(
    name: Annotated[str, typer.Argument(help="Dataset name[@version] of the hub registry.")],
    registry: RegistryOpt = None,
    assets: Annotated[
        bool, typer.Option("--assets", help="Also download the dataset's [[assets]].")
    ] = False,
    force: Annotated[bool, typer.Option("--force", help="Re-fetch a cached checkout.")] = False,
) -> None:
    """Print a dataset's local directory, fetching it into the cache if needed."""
    from chamber.datasets import DatasetError, hub_dataset
    from chamber.registry import HubError

    found = _registry(registry)
    hub = found.hub
    if hub is None:
        _fail(
            "no hub registry: pass --registry <registry.json | dir | URL> or set $CHAMBER_REGISTRY"
        )
    try:
        entry = hub.entry(name)
        path = hub.pull(entry, force=force)
        config = hub_dataset(hub, name)
        count = len(config.all_task_dirs())
    except (HubError, DatasetError) as exc:
        _fail(str(exc))
    typer.echo(f"{entry.ref}\t{path}\ttasks={count}")
    if assets:
        from chamber.assets import AssetError, dataset_assets, pull

        failed = 0
        for decl in dataset_assets(config):
            if decl.source is None:
                continue
            try:
                typer.echo(f"{decl.name}@{decl.version}\tok\t{pull(decl)}")
            except (AssetError, OSError) as exc:
                typer.secho(
                    f"{decl.name}@{decl.version}\tfailed\t{exc}", fg=typer.colors.RED, err=True
                )
                failed += not decl.optional
        if failed:
            raise typer.Exit(1)


# --------------------------------------------------------------------------- assets


def _declared_assets(dataset: list[str] | None, path: list[Path] | None) -> list:
    from chamber.assets import AssetError, dataset_assets, task_assets, unique
    from chamber.datasets import DatasetError, DatasetRegistry

    if not dataset and not path:
        _fail("give -d/--dataset or -p/--path")
    decls = []
    try:
        if dataset:
            registry = DatasetRegistry()
            for ref in dataset:
                decls += dataset_assets(registry.resolve(ref))
        for task_dir in path or []:
            if not (task_dir / "task.toml").is_file():
                _fail(f"{task_dir}: no task.toml")
            decls += task_assets(task_dir)
    except (AssetError, DatasetError, OSError) as exc:
        _fail(str(exc))
    return unique(decls)


@assets_app.command("list")
def assets_list(
    dataset: DatasetOpt = None,
    path: PathOpt = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print JSON.")] = False,
) -> None:
    """List declared store assets and whether each is available on this host."""
    from chamber.assets import store_path

    rows = []
    for d in _declared_assets(dataset, path):
        where = store_path(d.name, d.version)
        local = where if where.exists() else None
        rows.append(
            {
                "name": d.name,
                "version": d.version,
                "source": d.source,
                "optional": d.optional,
                "cached": local is not None,
                "path": str(where),
                "origin": d.origin,
            }
        )
    if as_json:
        typer.echo(json.dumps(rows, indent=2))
        return
    for r in rows:
        state = "cached" if r["cached"] else "missing"
        flag = "\toptional" if r["optional"] else ""
        typer.echo(f"{r['name']}@{r['version']}\t{state}\t{r['source'] or '-'}\t{r['path']}{flag}")


@assets_app.command("pull")
def assets_pull(
    dataset: DatasetOpt = None,
    path: PathOpt = None,
    name: Annotated[
        list[str] | None, typer.Option("--name", "-n", help="Only these asset names.")
    ] = None,
    force: Annotated[bool, typer.Option("--force", help="Re-download cached assets.")] = False,
) -> None:
    """Download declared `hf://` / `https://` assets into the asset cache."""
    from chamber.assets import AssetError, local_path, pull

    failed = 0
    for d in _declared_assets(dataset, path):
        if name and d.name not in name:
            continue
        if d.source is None:
            local = local_path(d.name, d.version)
            state = "cached" if local else "no source"
            typer.echo(f"{d.name}@{d.version}\t{state}\t{local or '-'}")
            failed += local is None and not d.optional
            continue
        try:
            typer.echo(f"{d.name}@{d.version}\tok\t{pull(d, force=force)}")
        except (AssetError, OSError) as exc:
            typer.secho(f"{d.name}@{d.version}\tfailed\t{exc}", fg=typer.colors.RED, err=True)
            failed += 1
    if failed:
        raise typer.Exit(1)


# --------------------------------------------------------------------------- export


@app.command("export")
def export_cmd(
    paths: PathsArg = None,
    path: PathOpt = None,
    dataset: DatasetOpt = None,
    task_name: TaskNameOpt = None,
    tag: TagOpt = None,
    out: Annotated[Path, typer.Option("--out", help="Directory for the exported bundles.")] = Path(
        "harbor-export"
    ),
    harbor: Annotated[
        bool, typer.Option("--harbor/--no-harbor", help="Write standalone Harbor task bundles.")
    ] = True,
) -> None:
    """Materialize standalone Harbor task bundles (`<out>/<task>`); sources stay untouched."""
    from chamber.format.stage import StageError, export_task

    if not harbor:
        _fail("only --harbor bundles are supported")
    for source in resolve_tasks(paths, path, dataset, task_name, tags=tag):
        try:
            dest = export_task(source, out)
        except (StageError, ValueError, OSError) as exc:
            _fail(f"{source}: export failed: {exc}")
        typer.echo(f"{source} -> {dest}")


# --------------------------------------------------------------------------- rollout


@resolution_scope()
def rollout_plan(task_dirs: list[Path], *, config: RolloutJobConfig) -> dict:
    """Resolve the same worker recipes, devices and admission limits as execution."""
    from chamber.cli.rollout import _episode_count, _job_gpu_pool, _world_pool, _world_specs
    from chamber.cli.task_sources import task_sources
    from chamber.format.build import load_runtime_spec
    from chamber.rollout.task_env import load_task_launch
    from chamber.rollout.warm_pool import MultiTaskWorldPool

    opts = config.rollout_opts(Path("."), world_mode=config.mode)
    workers = _world_specs(task_dirs, opts)
    rows = []
    worlds = []
    for source, worker in zip(task_dirs, workers, strict=True):
        launch = load_task_launch(source)
        row = {
            "task": str(source),
            "staged": str(source),
            "engine": launch.engine_id,
            "engine_lock": None,
            "kind": launch.kind,
            "warm_reset": worker.warm_reset,
            "worker": {"gpus": worker.gpus, "vram_gb": worker.vram_gb},
        }
        if config.all_episodes:
            row["episodes"] = _episode_count(source, opts)
        if launch.external:
            row.update(
                external=launch.external, max_steps=launch.max_steps, command=list(worker.command)
            )
            if launch.external == "native":
                row.update(
                    adapter=launch.world_config["adapter"],
                    sandbox=worker.sandbox,
                    world_python=worker.world_python,
                    graphics=worker.graphics,
                    startup_timeout_s=worker.startup_timeout_s,
                    reset_timeout_s=worker.reset_timeout_s,
                    verify_timeout_s=worker.verify_timeout_s,
                    episode_timeout_s=worker.episode_timeout_s,
                    required_env=worker.required_env,
                )
            else:
                row["image"] = launch.world_config.get("image")
        else:
            staged = stage_paths([source])[0]
            _, lock = load_runtime_spec(staged)
            caps = launch.capabilities
            row.update(
                staged=str(staged),
                engine_lock=lock,
                paradigm=caps.paradigm,
                parallelism=caps.parallelism,
                max_envs=caps.max_envs,
            )
        if launch.kind == "build":
            row["build"] = {
                "episode": "mini-swe-agent",
                "deliverables": list(launch.deliverables),
                "inputs": {name: path is not None for name, path in launch.inputs},
                "reward_keys": list(launch.reward_keys),
            }
        else:
            worlds.append(worker)
        rows.append(row)
    plan = {
        "tasks": rows,
        "task_sources": task_sources(task_dirs),
        "total_tasks": len(rows),
        "max_resident_workers": 0,
        "will_evict": False,
        "shard": config.shard,
    }
    if worlds:
        pool = _world_pool(worlds, opts, _job_gpu_pool(opts), Path("."))
        plan.update(max_resident_workers=pool.size, sim_gpus=list(pool.gpu_pool.devices))
        if isinstance(pool, MultiTaskWorldPool):
            plan.update(pool.capacity_plan())
        for row in rows:
            if row["kind"] == "build":
                continue
            child = pool.pool_for(row["task"]) if isinstance(pool, MultiTaskWorldPool) else pool
            if child.decision and child.decision.workers_per_gpu:
                row["workers_per_gpu"] = child.decision.workers_per_gpu
    return plan


from chamber.cli.rollout import rollout_cmd  # noqa: E402 - deprecated `chamber rollout`

# Hidden compatibility alias of `chamber run --mode rl` (and of `--print-config` plans).
app.command("rollout", hidden=True)(rollout_cmd)


@app.command("verify-warm-reset")
def verify_warm_reset(
    task: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
    actions: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="JSON array of actions.")
    ],
    seed: int = 0,
    other_seed: int = 1,
    reset_options: Annotated[
        str, typer.Option(help="Physical reset options as a JSON object.")
    ] = "{}",
    other_init_state_idx: int | None = None,
    adapter: Annotated[
        str | None, typer.Option(help="Trusted local adapter file or pkg.mod:factory.")
    ] = None,
    adapter_kwargs: Annotated[
        str, typer.Option(help="Trusted adapter constructor overrides as a JSON object.")
    ] = "{}",
    world_python: Path | None = None,
    sandbox: str = "auto",
    log_dir: Annotated[
        Path | None,
        typer.Option(
            file_okay=False,
            help="Keep a private run directory here. By default only failed probes keep logs.",
        ),
    ] = None,
) -> None:
    """Run a simulator and compare warm replays to an independent cold episode."""
    from chamber.cli.rollout import _gpu_pool
    from chamber.rollout.equivalence import probe_reset_equivalence
    from chamber.rollout.warm_pool import WarmWorldPool, WorkerSpec, subprocess_worker_factory

    async def probe(logs: Path):
        sequence = json.loads(actions.read_text())
        options = json.loads(reset_options)
        if not isinstance(sequence, list) or not isinstance(options, dict):
            raise ValueError("expected an action array and a reset options object")
        kwargs = json.loads(adapter_kwargs)
        if not isinstance(kwargs, dict):
            raise ValueError("--adapter-kwargs must be a JSON object")
        spec = WorkerSpec.from_task(
            task,
            world_python=world_python,
            sandbox=sandbox,
            adapter=adapter,
            adapter_kwargs=kwargs or None,
        )
        devices = _gpu_pool(None, 1, None)
        # Both pools start at worker ID 1. Keep their stderr separate.
        cold = WarmWorldPool(
            spec, subprocess_worker_factory(log_dir=logs / "cold"), devices, mode="eval"
        )
        warm = WarmWorldPool(spec, subprocess_worker_factory(log_dir=logs / "warm"), devices)
        # Boot warm only after the cold process has released its GPU lease.
        async with cold:
            try:
                return await probe_reset_equivalence(
                    cold,
                    warm,
                    seed,
                    other_seed,
                    sequence,
                    reset_options=options,
                    other_init_state_idx=other_init_state_idx,
                )
            finally:
                await warm.close()

    logs = None
    keep_logs = True
    try:
        if log_dir is not None:
            log_dir = log_dir.resolve()
            log_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Worker stderr is raw. Isolate each run even under a shared --log-dir.
        logs = Path(mkdtemp(prefix="chamber-reset-", dir=log_dir))
        for phase in ("cold", "warm"):
            (logs / phase).mkdir(mode=0o700)
        result = asyncio.run(probe(logs))
        keep_logs = log_dir is not None or not result["passed"]
    except (OSError, ValueError, RuntimeError) as exc:
        _fail(str(exc))
    finally:
        if logs is not None:
            if keep_logs and any(logs.glob("*/*.log")):
                typer.echo(f"Worker logs: {logs}", err=True)
            else:
                shutil.rmtree(logs, ignore_errors=True)
    typer.echo(json.dumps(result))
    raise typer.Exit(int(not result["passed"]))


@app.command("serve-rollout")
def serve_rollout_command(
    registry: Annotated[Path, typer.Option(exists=True)],
    gpu_ids: Annotated[
        str | None,
        typer.Option("--gpu-ids", "--sim-gpus", help="Simulator GPU indices, else detect"),
    ] = None,
    host: str = "127.0.0.1",
    port: Annotated[int, typer.Option(min=1, max=65535)] = 8765,
    shards: Annotated[
        int, typer.Option(min=1, help="Supervise independent servers on consecutive ports")
    ] = 1,
    shard_weights: Annotated[
        str | None, typer.Option(help="Comma-separated relative worker and reset capacities")
    ] = None,
    workers: Annotated[
        str, typer.Option(help="auto sizes by GPU VRAM, CPU cores and RAM, or set a positive cap")
    ] = "auto",
    auth_token: Annotated[str | None, typer.Option(envvar="CHAMBER_ROLLOUT_TOKEN")] = None,
    max_parallel_boots: Annotated[
        int, typer.Option(min=1, help="Concurrent cold simulator boots")
    ] = 4,
    max_parallel_boots_per_gpu: Annotated[
        int | None, typer.Option(min=1, help="Concurrent cold boots sharing each simulator GPU")
    ] = None,
    max_parallel_resets: Annotated[
        int | None,
        typer.Option(
            min=1, envvar="CHAMBER_MAX_PARALLEL_RESETS", help="Concurrent resets across tasks"
        ),
    ] = None,
    max_parallel_harness_starts: Annotated[
        int | None,
        typer.Option(
            min=1,
            envvar="CHAMBER_MAX_PARALLEL_HARNESS_STARTS",
            help="Concurrent harness launches until first policy request",
        ),
    ] = None,
    private_shm: Annotated[
        bool, typer.Option("--private-shm", help="Private local /dev/shm via bwrap")
    ] = False,
    calibrate_vram: Annotated[
        bool,
        typer.Option("--calibrate-vram", help="Size leases from sampled worker peaks after reset"),
    ] = False,
    strict: Annotated[
        bool, typer.Option(help="Require exact selectors, versions and fields")
    ] = False,
    callback_allowlist: Annotated[
        list[str] | None, typer.Option(help="Allowed HTTP(S) origin, repeatable")
    ] = None,
    max_queue: Annotated[
        int | None, typer.Option(min=0, help="Queue before HTTP 429 (default 2 × workers)")
    ] = None,
    lease_timeout_s: Annotated[
        float, typer.Option(help="Seconds to wait for a slot and hard limit on a running episode")
    ] = 900.0,
    per_episode_ram_gb: Annotated[
        float, typer.Option(help="GiB per simulator and harness combined for auto sizing")
    ] = 4.0,
    scalar: Annotated[
        bool, typer.Option("--scalar", help="Use one environment per worker for agent sessions")
    ] = False,
    sandbox: Annotated[
        Literal["local", "oci"],
        typer.Option(envvar="CHAMBER_SANDBOX", help="Simulator isolation on this node"),
    ] = "local",
) -> None:
    """Serve registered worlds on a trusted network. Set CHAMBER_ROLLOUT_TOKEN for bearer auth.

    On the trainer, set stop_on_length=true to stop Open-RUA before a truncated tool call.
    """
    from chamber.gpu.pool import parse_gpu_ids
    from chamber.rollout.remote import serve_rollout
    from chamber.rollout.server_config import IsolationConfig, ResourceLimits, ServerConfig

    try:
        limits = ResourceLimits(
            workers=int(workers) if workers.isdecimal() else workers,
            max_parallel_boots=max_parallel_boots,
            max_parallel_boots_per_gpu=max_parallel_boots_per_gpu,
            max_parallel_resets=max_parallel_resets,
            max_parallel_harness_starts=max_parallel_harness_starts,
            calibrate_vram=calibrate_vram,
            max_queue=max_queue,
            lease_timeout_s=lease_timeout_s,
            per_episode_ram_gb=per_episode_ram_gb,
            scalar=scalar,
        )
        isolation = IsolationConfig(
            sandbox=sandbox,
            private_shm=private_shm,
            strict=strict,
            callback_allowlist=tuple(callback_allowlist or ()),
        )
        config = ServerConfig(
            host,
            port,
            tuple(parse_gpu_ids(gpu_ids) or ()),
            registry,
            auth_token,
            limits,
            isolation,
            shards,
            tuple(map(float, shard_weights.split(","))) if shard_weights is not None else None,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    asyncio.run(serve_rollout(config))


if __name__ == "__main__":  # pragma: no cover
    app()
