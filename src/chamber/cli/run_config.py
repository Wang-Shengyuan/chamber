"""`chamber run -c job.yaml`: the job config of `chamber run` (eval or RL rollout).

One flat schema, loadable from YAML or JSON and mergeable (later files win, explicit CLI
flags win over every file), like `harbor run -c`:

    mode: rl                 # eval (Harbor trials, default) | rl (warm-pool rollouts)
    paths: [benchmarks/maniskill3/push-cube]
    episodes: 8              # or: groups: 4, group_size: 8 (GRPO)
    policy: openai-vlm
    policy_url: http://localhost:8000/v1
    export_atif: true        # trajectories/*.atif.json (Harbor ATIF-v1.6, the default)
    export_verl: false       # verl.jsonl / verl.parquet
    export_lerobot: false    # lerobot/ (LeRobot v3.0)

`policy: mini-swe-agent` (`chamber run --mode rl -a mini-swe-agent`) runs every world
task's episodes as upstream mini-swe-agent physical-coding episodes on warm workers
(`chamber.rollout.harness.run_mini_swe_agent_episode`), with the same harness settings as
build tasks. `calibrate_vram: true` (`--calibrate-vram`) sizes a `workers: auto` single-task
pool from one probe worker's measured VRAM instead of the task's declared `vram_gb`.

Build tasks (`kind = "build"`) in an `rl` job run upstream mini-swe-agent
(`harness_version`, or the binary `harness_bin`) per episode against `policy_url` /
`policy_model` (an OpenAI-compatible endpoint), `max_turns` steps and `episode_timeout_s`
seconds at most, graded by the task's verifier.

`registry` (`--registry`, else `$CHAMBER_REGISTRY`, else the public Hub) is the `registry.json`
that `dataset` names fall back to (`chamber.registry`). Native adapter tasks
(`chamber.rollout.adapters`) run their worker in `world_python` (`--world-python`, else
`$CHAMBER_WORLD_PYTHON`, else this interpreter), or with `sandbox: docker` in their
`world.deps.docker_image`.

`chamber run -c job.yaml --print-config` prints the resolved config and the warm-pool
VRAM packing plan as JSON without booting any simulator.
"""

import dataclasses
import json
import math
import secrets
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from chamber.rollout.harnesses import HARNESSES, RUNNERS

MODES = ("eval", "rl")
TOPOLOGIES = ("collocated", "disaggregated")
PHYSICS = ("auto", "native", "reference")
# `docker`: native adapter tasks only (their `world.deps.docker_image`).
SANDBOXES = ("auto", "local", "bwrap", "oci", "docker")
POLICIES = ("random", "openai-vlm", "local-vlm", "vla-http", "vla-lerobot", *HARNESSES)
# These policies own the whole episode rather than sampling individual actions.
EPISODE_HARNESSES = (*RUNNERS, "direct-vlm")
#: The `policy` that runs world episodes through the upstream coding harness.
HARNESS_POLICY = "mini-swe-agent"
# Keys `--mode eval` takes from a config file (the rest are rollout knobs).
EVAL_KEYS = (
    "agent", "env", "model", "jobs_dir", "job_name", "n_concurrent", "n_attempts",
)  # fmt: skip
_LISTS = ("paths", "dataset", "task_name", "tag")
_VLM_TOOL_LIMITS = ("max_output_tokens", "max_episode_tokens", "max_idle_turns")


class RunConfigError(ValueError):
    """A config file or value `chamber run` cannot use."""


def parse_shard(value: str) -> tuple[int, int]:
    parts = str(value).split("/")
    if len(parts) == 2 and all(p.isdecimal() for p in parts):
        index, total = map(int, parts)
        if 0 <= index < total:
            return index, total
    raise RunConfigError("--shard must be index/total with 0 <= index < total (e.g. 0/8)")


def default_job_name(shard: str | None) -> str:
    """Keep simultaneous launches distinct, including retries of the same shard."""
    stamp = time.strftime("%Y-%m-%d__%H-%M-%S")
    part = f"__shard-{shard.replace('/', '-of-')}" if shard else ""
    return f"{stamp}{part}__{secrets.token_hex(6)}"


def shard_tasks(tasks: list[Path], shard: str | None) -> list[Path]:
    """Stripe the resolved inventory before scheduling or sampling."""
    if shard is None:
        return tasks
    from chamber.cli.task_sources import TaskSelection, unique_tasks

    index, total = parse_shard(shard)
    if isinstance(tasks, TaskSelection) or all((t / "task.toml").is_file() for t in tasks):
        return unique_tasks(tasks).shard(index, total)
    # Also support callers striping an inventory of names before materialization.
    return sorted(tasks)[index::total]


@dataclass
class RolloutJobConfig:
    """Everything `chamber run` needs, with the CLI's defaults."""

    mode: str = "eval"
    eval_lifecycle: Literal["cold", "warm"] = "cold"
    guard_host_processes: bool = True
    tag: list[str] = field(default_factory=list)
    # Task selection (same as positional paths / -p / -d / -t).
    paths: list[str] = field(default_factory=list)
    dataset: list[str] = field(default_factory=list)
    task_name: list[str] = field(default_factory=list)
    registry: str | None = None  # Chamber Hub registry.json (path, dir or URL).
    shard: str | None = None
    # --mode eval: the Harbor job.
    agent: str | None = None
    env: str = "bwrap"
    model: str | None = None
    jobs_dir: str = "jobs"
    job_name: str | None = None
    n_concurrent: int = 1
    n_attempts: int = 1
    # --mode rl: the warm-pool rollout.
    out: str | None = None
    episodes: int | None = None
    all_episodes: bool = False
    resume: bool = False
    filter_error_types: list[str] | None = None
    groups: int | None = None
    group_size: int = 4
    topology: str = "collocated"
    sim_gpus: str | None = None
    policy_gpus: str | None = None
    gpu_vram_gb: float | None = None
    gpus: int = 1
    workers: str = "auto"
    num_envs: int = 1
    bridge: bool = False
    vram_per_env_gb: float = 0.0
    target_vram_util: float = 0.85
    calibrate_vram: bool = False
    policy_reserved_gb: float = 0.0
    max_staleness: int | None = None
    max_turns: int | None = None
    stop_on_success: bool = False
    policy: str = "random"
    policy_url: str | None = None
    policy_model: str | None = None
    policy_max_chunks: int | None = None
    chunk: int = 1
    physics: str = "auto"
    sandbox: str = "auto"
    world_python: str | None = None  # Native adapter tasks: the worker's interpreter.
    world_python_map: dict[str, str] = field(default_factory=dict)
    seed: int = 0
    price_per_gpu_hour: float = 2.0
    keep_images: bool = False
    # --mode rl build tasks: the upstream coding harness of each episode.
    harness_version: str = "2.4.6"
    harness_bin: str | None = None
    harness: str | None = None
    harness_runtime: str | None = None
    codex_multi_agent: bool = False
    reasoning_effort: str | None = None
    api_key_file: str | None = field(default=None, repr=False)
    provider_concurrency: int | None = None
    request_timeout_s: float | None = None
    episode_timeout_s: float = 900.0
    # An explicit 900 must also override a different dataset default.
    _episode_timeout_explicit: bool = field(default=False, kw_only=True, repr=False)
    # The harness' sampling (None: `ChamberSkycapConfig`'s defaults).
    temperature: float | None = None
    max_tokens: int | None = None
    max_output_tokens: int | None = None
    max_episode_tokens: int | None = None
    max_idle_turns: int | None = None
    max_history_images: int = 4
    export_atif: bool = True
    export_verl: bool = False
    export_lerobot: bool = False

    # ------------------------------------------------------------------ building

    @classmethod
    def field_names(cls) -> set[str]:
        return {f.name for f in dataclasses.fields(cls) if not f.name.startswith("_")}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RolloutJobConfig":
        return cls().merge(data)

    @classmethod
    def from_files(cls, files: Iterable[Path]) -> "RolloutJobConfig":
        """Read the file layer once. CLI overrides may still supply required options."""
        config = cls()
        for path in files:
            config = config.merge(read_config_file(path))
        return config

    def merge(self, data: Mapping[str, Any]) -> "RolloutJobConfig":
        """A copy with `data` applied (keys may use `-` or `_`; unknown keys fail)."""
        known = self.field_names()
        values = dataclasses.asdict(self)
        for raw, value in data.items():
            key = str(raw).replace("-", "_")
            if key not in known:
                raise RunConfigError(
                    f"unknown config key {raw!r} (known: {', '.join(sorted(known))})"
                )
            if key in _LISTS:
                value = [] if value is None else [value] if isinstance(value, str) else value
                value = [str(v) for v in value]
            if key == "episode_timeout_s":
                values["_episode_timeout_explicit"] = True
            values[key] = value
        return RolloutJobConfig(**values)

    def with_task_defaults(self, tasks: Iterable[Path]) -> "RolloutJobConfig":
        """Resolve across the full selected shard, before resume filters completed tasks."""
        from chamber.spec.resolve import resolve_task

        if self._episode_timeout_explicit or self.episode_timeout_s != type(self).episode_timeout_s:
            return self
        timeouts = (resolve_task(task).episode_timeout_s for task in tasks)
        timeout = max((t for t in timeouts if t is not None), default=self.episode_timeout_s)
        return dataclasses.replace(self, episode_timeout_s=timeout)

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in dataclasses.asdict(self).items() if not k.startswith("_")}

    # ------------------------------------------------------------------ checks

    def validate(self) -> "RolloutJobConfig":
        """Raise `RunConfigError` naming the offending `--flag` / key."""
        if self.mode not in MODES:
            raise RunConfigError(f"--mode must be one of {list(MODES)}, got {self.mode!r}")
        choices = (
            ("eval-lifecycle", self.eval_lifecycle, ("cold", "warm")),
            ("topology", self.topology, TOPOLOGIES),
            ("physics", self.physics, PHYSICS),
            ("sandbox", self.sandbox, SANDBOXES),
            ("policy", self.policy, POLICIES),
        )
        for name, value, allowed in choices:
            if value not in allowed:
                raise RunConfigError(f"--{name} must be one of {list(allowed)}, got {value!r}")
        workers = str(self.workers)
        if self.harness is not None and self.harness not in HARNESSES:
            raise RunConfigError(f"harness must be one of {HARNESSES}")
        if self.reasoning_effort is not None:
            from chamber.rollout.episode import REASONING_EFFORTS, RESPONSES_RUNTIMES

            if self.reasoning_effort not in REASONING_EFFORTS:
                raise RunConfigError(f"--reasoning-effort must be one of {REASONING_EFFORTS}")
            if self.harness_runtime not in RESPONSES_RUNTIMES:
                raise RunConfigError("--reasoning-effort requires responses or responses-sync")
        if self.provider_concurrency is not None and (
            type(self.provider_concurrency) is not int or self.provider_concurrency < 1
        ):
            raise RunConfigError("--provider-concurrency must be >= 1")
        if self.shard is not None:
            parse_shard(self.shard)
        if not isinstance(self.world_python_map, dict) or not all(
            isinstance(x, str) and x.strip() for pair in self.world_python_map.items() for x in pair
        ):
            raise RunConfigError("world_python_map must map dataset names to interpreter paths")
        if workers != "auto" and (not workers.isdecimal() or int(workers) < 1):
            raise RunConfigError(f"--workers must be 'auto' or a count, got {self.workers!r}")
        if not isinstance(self.all_episodes, bool):
            raise RunConfigError("all_episodes must be a boolean")
        if not isinstance(self.resume, bool):
            raise RunConfigError("resume must be a boolean")
        if self.resume and not (self.out or self.job_name):
            raise RunConfigError("--resume needs the --out or --job-name of the run to continue")
        if self.filter_error_types is not None:
            if not self.resume:
                raise RunConfigError("--filter-error-type requires --resume")
            if not isinstance(self.filter_error_types, list) or not all(
                isinstance(name, str) and name.strip() for name in self.filter_error_types
            ):
                raise RunConfigError("filter_error_types must be a list of error type names")
        if self.all_episodes and (self.episodes is not None or self.groups is not None):
            raise RunConfigError("--all-episodes cannot be combined with --episodes/-k or --groups")
        for name in ("episodes", "groups", "policy_max_chunks"):
            value = getattr(self, name)
            if value is not None and int(value) < 1:
                raise RunConfigError(f"--{name.replace('_', '-')} must be >= 1, got {value}")
        for name in ("group_size", "num_envs", "chunk", "gpus", "n_concurrent", "n_attempts"):
            if int(getattr(self, name)) < 1:
                raise RunConfigError(f"--{name.replace('_', '-')} must be >= 1")
        if (
            type(self.episode_timeout_s) not in (int, float)
            or not math.isfinite(self.episode_timeout_s)
            or self.episode_timeout_s <= 0
        ):
            raise RunConfigError("--episode-timeout-s (episode_timeout_s) must be finite and > 0")
        if self.request_timeout_s is not None and (
            type(self.request_timeout_s) not in (int, float)
            or not math.isfinite(self.request_timeout_s)
            or self.request_timeout_s <= 0
        ):
            raise RunConfigError("--request-timeout (request_timeout_s) must be finite and > 0")
        if self.temperature is not None and float(self.temperature) < 0:
            raise RunConfigError(f"temperature must be >= 0, got {self.temperature}")
        if self.max_tokens is not None and int(self.max_tokens) < 1:
            raise RunConfigError(f"max_tokens must be >= 1, got {self.max_tokens}")
        for key in ("max_turns", *_VLM_TOOL_LIMITS):
            limit = getattr(self, key)
            if limit is not None and (type(limit) is not int or limit < 1):
                raise RunConfigError(f"--{key.replace('_', '-')} must be >= 1")
        if self.max_history_images < 0:
            raise RunConfigError("max_history_images must be >= 0")
        return self

    # ------------------------------------------------------------------ views

    def rollout_opts(self, out: Path, world_mode: str = "rl") -> dict[str, Any]:
        """The options dict of `chamber.cli.rollout.run_rollout`.

        `world_mode` is the warm pool's lifecycle: `rl` reuses warm worlds, `eval` boots a
        fresh world per episode unless warm native evaluation was requested."""
        opts: dict[str, Any] = {
            k: getattr(self, k)
            for k in (
                "gpu_vram_gb", "gpus", "topology", "sim_gpus", "policy_gpus", "num_envs",
                "bridge", "vram_per_env_gb", "target_vram_util", "policy_reserved_gb",
                "max_staleness", "max_turns", "max_idle_turns", "policy", "policy_url",
                "policy_model", "policy_max_chunks", "chunk",
                "physics", "sandbox", "seed", "episodes", "all_episodes", "groups", "group_size",
                "export_verl", "export_atif", "export_lerobot", "keep_images",
                "price_per_gpu_hour", "stop_on_success", "harness_version", "harness_bin",
                "episode_timeout_s", "request_timeout_s", "calibrate_vram",
                "temperature", "max_tokens", "max_episode_tokens", "harness_runtime",
                "codex_multi_agent", "reasoning_effort", "api_key_file",
                "provider_concurrency", "resume", "filter_error_types", "max_history_images",
                "registry",
                "world_python", "world_python_map", "eval_lifecycle", "guard_host_processes",
            )
        }  # fmt: skip
        if self.harness in EPISODE_HARNESSES:
            opts["policy"] = self.harness
        if self.agent in HARNESSES:
            opts["policy"] = self.agent
        if opts["policy"] in RUNNERS:
            opts["stop_on_success"] = opts["policy"] == "vlm-tools"
        if opts["policy"] != "vlm-tools":
            for key in _VLM_TOOL_LIMITS:
                if getattr(self, key) is not None:
                    raise RunConfigError(f"--{key.replace('_', '-')} requires vlm-tools")
        if self.max_output_tokens is not None:
            if self.max_tokens not in (None, self.max_output_tokens):
                raise RunConfigError("Conflicting max_tokens and max_output_tokens")
            opts["max_tokens"] = self.max_output_tokens
        return {**opts, "mode": world_mode, "workers": str(self.workers), "out": out}


def read_config_file(path: Path) -> dict[str, Any]:
    """A YAML (`.yaml` / `.yml`) or JSON config file as a mapping."""
    path = Path(path)
    try:
        text = path.read_text()
    except OSError as exc:
        raise RunConfigError(f"{path}: {exc.strerror or exc}") from exc
    data = _parse(path, text)
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise RunConfigError(f"{path}: a config file must be a mapping, got {type(data).__name__}")
    return dict(data)


def _parse(path: Path, text: str) -> Any:
    if path.suffix.lower() == ".json":
        try:
            return json.loads(text)
        except ValueError as exc:
            raise RunConfigError(f"{path}: invalid JSON: {exc}") from exc
    import yaml

    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise RunConfigError(f"{path}: invalid YAML: {exc}") from exc


def load_run_config(
    files: Iterable[Path] = (), overrides: Mapping[str, Any] | None = None
) -> RolloutJobConfig:
    """Defaults < each config file in order < `overrides` (explicit CLI flags)."""
    config = RolloutJobConfig.from_files(files)
    if overrides:
        config = config.merge(overrides)
    return config.validate()


__all__ = [
    "EVAL_KEYS",
    "HARNESS_POLICY",
    "MODES",
    "POLICIES",
    "RolloutJobConfig",
    "RunConfigError",
    "default_job_name",
    "load_run_config",
    "read_config_file",
]
