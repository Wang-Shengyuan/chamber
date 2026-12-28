"""The warm-pool rollout runner behind `chamber run --mode rl` (and `chamber rollout`).

`chamber run -c job.yaml --mode rl` is the primary entry point (`run_rollout` below);
`chamber rollout` is kept as a hidden, deprecated compatibility alias of it. Without
`--run` / `--episodes` / `--groups` (or with `--plan-only`) the alias prints the warm-pool
plan of each staged task, exactly as before. With them it boots the rollout stack:

    WorkerSpec.from_task -> WarmWorldPool.auto_size | MultiTaskWorldPool.auto_size
      -> AsyncRolloutPool (+ policy, VramMonitor) -> RolloutBenchmarkStats

and writes `stats.json`, Harbor ATIF-v1.6 `trajectories/*.atif.json` (`export_atif`, the
default of `chamber run --mode rl`), veRL `AgentLoopOutput` records (`export_verl`) and a
LeRobot v3.0 dataset (`export_lerobot`) to the run dir.

`kind = "build"` tasks have no world to pool: `run_build_rollout` runs each episode as
`chamber.rollout.harness.run_build_episode` (upstream mini-swe-agent, installed once per
job by `EphemeralHarnessInstall` and deleted afterwards, against `--policy-url` /
`--model`), graded by the task's verifier, and writes one ATIF-v1.6 trajectory per episode
next to the world episodes'.

`-a mini-swe-agent` (`policy: mini-swe-agent`) runs the world tasks the same way:
`run_world_harness_rollout` boots the warm pool, and every episode is one
`chamber.rollout.harness.run_mini_swe_agent_episode` on a checked-out warm worker (the
harness writes and runs code against the live world, the world's own verifier grades the
submitted trajectory). World and build tasks of one job share one harness install.

`calibrate_vram` (`--calibrate-vram`) sizes a `workers: auto` single-task pool from one
probe worker's measured VRAM (`WarmWorldPool.auto_size(calibrate_vram=True)`).
"""

import asyncio
import hmac
import json
import math
import os
import secrets
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from typing import Annotated, Any

import typer

from chamber.cli.common import (
    EpisodeTimeoutOpt,
    FilterErrorTypeOpt,
    MaxIdleTurnsOpt,
    RequestTimeoutOpt,
)
from chamber.cli.run_config import (
    EPISODE_HARNESSES,
    HARNESS_POLICY,
    POLICIES,
    RolloutJobConfig,
    default_job_name,
)
from chamber.rollout.harnesses import controller_options, run_agent_episode
from chamber.rollout.session_bridge import agent_options
from chamber.scoring import rates
from chamber.spec.resolve import ChamberTask, resolution_scope, resolve_task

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


def _ids(raw: str | None) -> list[int] | None:
    from chamber.gpu.pool import parse_gpu_ids

    return parse_gpu_ids(raw)


def build_policy(name: str, *, url: str | None, model: str | None, chunk: int, seed: int) -> Any:
    """The `PolicyClient` behind `--policy` (optional dependencies imported on demand)."""
    from chamber.rollout import policies

    if name == "random":
        return policies.RandomActionPolicy(chunk=chunk, seed=seed)
    if name in ("direct", "openai-vlm"):
        if not url:
            raise typer.BadParameter("--policy openai-vlm needs --policy-url")
        return policies.OpenAICompatVlmPolicy(url, model or "default")
    if name == "local-vlm":
        if not model:
            raise typer.BadParameter("--policy local-vlm needs --policy-model")
        return policies.LocalTorchVlmPolicy.from_pretrained(model)
    if name == "vla-http":
        if not url:
            raise typer.BadParameter("--policy vla-http needs --policy-url")
        return policies.VlaPolicyClient(server_url=url)
    if name == "vla-lerobot":
        if not model:
            raise typer.BadParameter("--policy vla-lerobot needs --policy-model")
        return policies.VlaPolicyClient.from_lerobot_pretrained(model)
    if name in EPISODE_HARNESSES:
        raise typer.BadParameter(
            f"--policy {name} is an episode harness, not a PolicyClient "
            "(run_rollout drives it through run_world_harness_rollout)"
        )
    raise typer.BadParameter(f"--policy must be one of {POLICIES}, got {name!r}")


def _gpu_pool(gpu_vram_gb: float | None, gpus: int, ids: list[int] | None) -> Any:
    from chamber.gpu.pool import GpuDevice, GpuDiscoveryError, GpuPool

    if gpu_vram_gb is not None:
        return GpuPool([GpuDevice(i, None, gpu_vram_gb) for i in (ids or range(gpus))])
    try:
        return GpuPool.discover(ids)
    except GpuDiscoveryError:
        return GpuPool([])


def default_max_turns(task_dir: str | Path | None, chunk: int = 1) -> int:
    """Policy turns that cover a task's whole step budget: `ceil(max_steps / chunk)`."""
    from chamber.rollout.task_env import load_task_launch

    return max(1, math.ceil(load_task_launch(task_dir).max_steps / max(1, chunk)))


async def run_rollout(task_dirs: list[Path], opts: dict[str, Any]) -> dict[str, Any]:
    """Run the world tasks' warm-pool rollout and the build tasks' harness episodes.

    Writes `stats.json` and returns its payload."""
    with resolution_scope():
        return await _run_rollout(task_dirs, opts)


def _archive_reports(out: Path) -> Path | None:
    """Retire the old generation before a retry can append to its journal."""
    reports = [out / name for name in ("summary.json", "metric.json", "stats.json")]
    existing = [path for path in reports if path.is_file() or path.is_symlink()]
    if not existing:
        return None
    archive = out / "stale_reports"
    archive.mkdir(exist_ok=True)
    snapshot = Path(mkdtemp(dir=archive))
    for path in existing:
        path.replace(snapshot / path.name)
    return snapshot


def _publish_reports(out: Path, summary: dict, payload: dict) -> None:
    """Stage all JSON before publishing any file. Publish the summary last."""
    reports = {"metric": summary["official_score"], "stats": payload, "summary": summary}
    with TemporaryDirectory(dir=out) as stage:
        for name, data in reports.items():
            text = json.dumps(data, indent=2, allow_nan=False, default=str)
            (Path(stage) / f"{name}.json").write_text(text + "\n")
        for name in reports:
            path = Path(stage) / f"{name}.json"
            path.replace(out / path.name)


async def _run_rollout(task_dirs: list[Path], opts: dict[str, Any]) -> dict[str, Any]:
    from chamber.cli.checkpoint import Checkpoint
    from chamber.cli.task_sources import unique_tasks
    from chamber.registry import public_metadata
    from chamber.rollout.task_env import load_task_launch
    from chamber.scoring import score_runs

    # Validate the entire selection before starting any worker or building images.
    task_dirs = unique_tasks(task_dirs, registry=opts.get("registry"))
    if opts.get("all_episodes"):
        for task in task_dirs:
            _episode_count(task, opts)
    out: Path = opts["out"]
    out.mkdir(parents=True, exist_ok=True)
    launches = {task: load_task_launch(task) for task in task_dirs}
    opts = {"seed": 0, "episodes": None, "groups": None, **opts}
    planned = _episode_requests([str(t) for t in task_dirs], opts)
    checkpoint = opts["checkpoint"] = Checkpoint({**opts, "selection": task_dirs}, planned)
    pending = {Path(req.task_dir) for req in planned if checkpoint.pending(req)}
    task_dirs = [t for t in task_dirs if t in pending]
    for task, launch in launches.items():
        if task in pending and launch.external == "efe":
            from chamber.rollout.external_efe import ensure_efe_image

            ensure_efe_image(task)
    worlds = [t for t in task_dirs if launches[t].kind != "build"]
    builds = [t for t in task_dirs if launches[t].kind == "build"]
    harness_worlds = bool(worlds) and opts.get("policy") in EPISODE_HARNESSES
    if builds and opts.get("policy") in EPISODE_HARNESSES and opts["policy"] != HARNESS_POLICY:
        raise ValueError("build tasks need the mini-swe-agent harness")
    install = (
        _harness_install(opts)
        if (worlds and opts.get("policy") == HARNESS_POLICY) or builds
        else None
    )
    try:
        previous = _archive_reports(out)
        if harness_worlds:
            payload: dict[str, Any] = {"stats": None, "out": str(out)}
            payload["world"] = await run_world_harness_rollout(worlds, opts, install=install)
        elif worlds:
            payload = await run_world_rollout(worlds, opts)
        else:
            payload = {"stats": None, "out": str(out)}
        if builds:
            payload["build"] = await run_build_rollout(
                [launches[t] for t in builds], opts, install=install
            )
    finally:
        if install is not None:
            install.close()
    summary = public_metadata(score_runs([out], trusted_datasets=checkpoint.datasets))
    if not pending and previous and (previous / "stats.json").is_file():
        payload = json.loads((previous / "stats.json").read_text())
    payload["task_sources"] = checkpoint.task_sources
    payload["dataset"] = checkpoint.context["dataset"]
    payload["dataset_commit"] = checkpoint.dataset_commit
    payload["official_score"] = summary["official_score"]
    payload.pop("official_score_error", None)
    payload.pop("official_score_available", None)
    if "official_score_available" in summary:
        payload["official_score_available"] = summary["official_score_available"]
    payload["coverage"] = summary["coverage"]
    payload["warnings"] = summary["warnings"]
    payload = public_metadata(payload)
    _publish_reports(out, summary, payload)
    return payload


def _harness_cfg(opts: dict[str, Any]) -> Any:
    """Resolve the job's per-episode harness settings."""
    from chamber.rollout.episode import RESPONSES_RUNTIMES, EpisodeConfig

    sampling = {
        k: cast(opts[k])
        for k, cast in (("temperature", float), ("max_tokens", int))
        if opts.get(k) is not None
    }
    episode_timeout = float(opts.get("episode_timeout_s", RolloutJobConfig.episode_timeout_s))
    request_timeout = opts.get("request_timeout_s")
    if request_timeout is None:
        responses = (
            opts.get("policy") == "vlm-tools" and opts.get("harness_runtime") in RESPONSES_RUNTIMES
        )
        request_timeout = episode_timeout if responses else EpisodeConfig.request_timeout_s
    return EpisodeConfig(
        harness=opts["policy"] if opts.get("policy") in EPISODE_HARNESSES else HARNESS_POLICY,
        harness_runtime=opts.get("harness_runtime"),
        codex_multi_agent=opts.get("codex_multi_agent", False),
        reasoning_effort=opts.get("reasoning_effort"),
        guard_host_processes=opts.get("guard_host_processes", True),
        max_turns=opts["max_turns"],
        max_episode_tokens=opts.get("max_episode_tokens"),
        max_idle_turns=opts.get("max_idle_turns"),
        max_history_images=opts.get("max_history_images", 4),
        harness_version=opts.get("harness_version") or EpisodeConfig.harness_version,
        harness_bin=opts.get("harness_bin"),
        episode_timeout_s=episode_timeout,
        request_timeout_s=float(request_timeout),
        **sampling,
    )


def _harness_install(opts: dict[str, Any]) -> Any:
    """The job's one `EphemeralHarnessInstall` (nothing installed until an episode needs it)."""
    from chamber.rollout.harness import EphemeralHarnessInstall, HarnessSpec

    return EphemeralHarnessInstall(HarnessSpec.from_config(_harness_cfg(opts)))


def _harness_endpoint(opts: dict[str, Any], what: str) -> str:
    """`--policy-url`, else `$OPENAI_BASE_URL`: the OpenAI-compatible endpoint of the harness."""
    url = opts.get("policy_url") or os.environ.get("OPENAI_BASE_URL")
    if not url:
        raise ValueError(
            f"{what} require an OpenAI-compatible endpoint: "
            "pass --policy-url <base url> (or set OPENAI_BASE_URL) and --model <served model name>"
        )
    return url


@asynccontextmanager
async def _episode_route(base_url: str):
    """Keep a long-lived CLI credential on the host, including for build episodes."""
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        yield base_url, None
        return
    from aiohttp import web

    from chamber.rollout.transport import proxy_post, proxy_session

    token = secrets.token_urlsafe(32)
    async with proxy_session() as client:

        async def forward(request):
            auth = request.headers.get("Authorization", "")
            if not hmac.compare_digest(auth.encode(), f"Bearer {token}".encode()):
                raise web.HTTPUnauthorized()
            async with proxy_post(
                client,
                base_url.rstrip("/") + "/chat/completions",
                data=await request.read(),
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                allow_redirects=False,
            ) as response:
                if response.status >= 300:
                    return web.Response(
                        status=response.status, text="upstream model request failed"
                    )
                return web.Response(body=await response.read(), content_type=response.content_type)

        app = web.Application(client_max_size=64 << 20)
        app.router.add_post("/v1/chat/completions", forward)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            yield f"http://127.0.0.1:{runner.addresses[0][1]}/v1", token
        finally:
            await runner.cleanup()


def _harness_atif(opts, req, episode, kind: str) -> str:
    """One Harbor ATIF-v1.6 `trajectories/<session>.atif.json` per finished episode."""
    from chamber.rollout.atif import harness_episode_atif_dict, safe_id

    root = opts["out"] / "trajectories"
    root.mkdir(parents=True, exist_ok=True)
    doc = harness_episode_atif_dict(
        episode,
        session_id=req.session_id,
        task_dir=req.task_dir,
        seed=req.seed,
        model_name=opts.get("policy_model") or "default",
        agent_name=HARNESS_POLICY if kind == "build" else opts["policy"],
        extra={"group_id": req.group_id, "kind": kind},
    )
    path = root / f"{safe_id(req.session_id)}.atif.json"
    path.write_text(json.dumps(doc, indent=2) + "\n")
    return str(path)


def _tag_summary(episodes: Iterable[tuple[str | Path, bool | None, float]]) -> dict[str, Any]:
    """Count every attempt once per distinct tag. None marks an error, False a completed loss."""
    tags: dict[str | Path, set[str]] = {}
    totals: Counter[str] = Counter()
    wins: Counter[str] = Counter()
    # Sum completed rewards in one pass, as score_runs does for fractional scores.
    rewards: dict[str, list[float]] = defaultdict(list)
    for path, success, reward in episodes:
        if path not in tags:
            task = resolve_task(path)
            tags[path] = set(task.meta.tags) if isinstance(task, ChamberTask) else set()
        for tag in tags[path]:
            totals[tag] += 1
            if success is not None:
                wins[tag] += int(success)
                rewards[tag].append(reward)
    if not totals:
        return {}
    by_tag = {
        tag: {"episodes": n, **rates(n, len(rewards[tag]), wins[tag], sum(rewards[tag]))}
        for tag, n in sorted(totals.items())
    }
    macro = math.fsum(row["success_rate"] for row in by_tag.values()) / len(by_tag)
    return {"by_tag": by_tag, "tag_macro_success_rate": macro}


def _harness_summary(results: list[dict[str, Any]], wall: float) -> dict[str, Any]:
    """Rewards, failures and per-episode timings of harness episodes."""
    # Use the journal's completion rule for counts, tags and detail rows alike.
    completed = []
    failed = []
    tagged = []
    for row in results:
        req, episode = row["request"], row["episode"]
        if episode is not None and row["error"] is None:
            completed.append(row)
            tagged.append((req.task_dir, episode.success, episode.reward))
        else:
            tagged.append((req.task_dir, None, 0.0))
            failed.append(
                {
                    "task": str(req.task_dir),
                    "seed": req.seed,
                    "session_id": getattr(req, "session_id", None),
                    "group_index": getattr(req, "metadata", {}).get("group_index"),
                    "status": "error",
                    "error": row["error"],
                    "error_info": row.get("error_info")
                    or {"type": None, "message": row["error"] or "missing episode"},
                }
            )
    done = [r["episode"] for r in completed]
    return {
        "episodes": len(results),
        "failed": failed,
        **rates(len(results), len(done), sum(e.success for e in done), sum(e.reward for e in done)),
        **_tag_summary(tagged),
        "wall_sec": round(wall, 3),
        "episodes_detail": [
            {
                "task": str(r["request"].task_dir),
                "seed": r["request"].seed,
                "session_id": r["request"].session_id,
                "status": "ok",
                "reward": r["episode"].reward,
                "success": r["episode"].success,
                "breakdown": r["episode"].breakdown,
                **r["episode"].metrics(),
                "turns": r["episode"].turns,
                "reset_sec": round(r["episode"].reset_sec, 3),
                "policy_sec": round(r["episode"].policy_sec, 3),
                "verify_sec": round(r["episode"].verify_sec, 3),
            }
            for r in completed
        ],
    }


def _episode_count(path: str | Path, opts: dict[str, Any]) -> int:
    if not opts.get("all_episodes"):
        return opts["episodes"] or (0 if opts["groups"] else 1)
    task = resolve_task(path)
    space = task.meta.episode_space if isinstance(task, ChamberTask) else None
    if space is None or space.kind != "finite" or space.count is None:
        raise ValueError(f"--all-episodes requires a finite episode_space with count for {path}")
    return space.count


def _episode_requests(task_dirs: list[str], opts: dict[str, Any]) -> list[Any]:
    """`episodes` per task, plus `groups` x `group_size` GRPO siblings."""
    from chamber.rollout.protocol import GrpoGroupRequest, RolloutRequest

    seed, requests = opts["seed"], []
    for task in task_dirs:
        for i in range(opts["groups"] or 0):
            group = GrpoGroupRequest(task_dir=task, seed=seed + i, group_size=opts["group_size"])
            requests += group.expand()
        n = _episode_count(task, opts)
        requests += [RolloutRequest(task_dir=task, seed=seed + i) for i in range(n)]
    if checkpoint := opts.get("checkpoint"):
        return [r for r in requests if checkpoint.pending(r)]
    return requests


def _record_result(opts, request, episode, error: BaseException | None, started, *, kind="world"):
    result = {"request": request, "episode": episode, "error": None}
    if error is not None:
        from chamber.rollout.harness import HarnessFailure

        kind, message = type(error).__name__, str(error)
        result["error"] = f"{kind}: {message}"
        result["error_info"] = {"type": kind, "message": message}
        if isinstance(error, HarnessFailure):
            result["error_info"].update(error.diagnostics())
    elif episode is not None and not episode.reward_valid:
        result["error"] = episode.error_type or "InvalidRewardError"
        result["error_info"] = {"type": result["error"], "error_kind": episode.error_kind}
    if checkpoint := opts.get("checkpoint"):
        checkpoint.record(request, episode, error, time.monotonic() - started)
    if episode is not None:
        if opts.get("export_atif"):
            result["atif_path"] = _harness_atif(opts, request, episode, kind)
        # gather retains completed results until the last worker finishes.
        episode.messages.clear()
        episode.texts.clear()
        episode.reasoning.clear()
        episode.reset_info.clear()
        episode.harness_log = ""
    return result


async def run_build_rollout(
    launches: list[Any], opts: dict[str, Any], *, install: Any = None
) -> dict[str, Any]:
    """Build-task episodes through upstream mini-swe-agent (see the module docstring).

    `install` is the job's `EphemeralHarnessInstall` (the caller closes it); without one a
    job-scoped install is made and closed here."""
    from chamber.rollout.harness import run_build_episode

    base_url = _harness_endpoint(opts, "build tasks")
    cfg = _harness_cfg(opts)
    out: Path = opts["out"]
    model = opts.get("policy_model") or "default"
    requests = _episode_requests([str(launch.task_dir) for launch in launches], opts)
    by_task = {str(launch.task_dir): launch for launch in launches}
    workers = str(opts.get("workers") or "auto")
    limit = asyncio.Semaphore(int(workers) if workers.isdigit() else min(4, len(requests) or 1))
    owned = install is None
    install = install if install is not None else _harness_install(opts)

    async def one(request: Any) -> dict[str, Any]:
        started = time.monotonic()
        try:
            async with limit, _episode_route(base_url) as (route, api_key):
                episode = await run_build_episode(
                    by_task[str(request.task_dir)],
                    request,
                    base_url=route,
                    api_key=api_key,
                    model=model,
                    cfg=cfg,
                    harness_install=install,
                )
        except asyncio.CancelledError as exc:
            _record_result(opts, request, None, exc, started)
            raise
        except Exception as exc:  # noqa: BLE001 - one failed episode ends no run
            return _record_result(opts, request, None, exc, started)
        return _record_result(opts, request, episode, None, started, kind="build")

    t0 = time.monotonic()
    try:
        results = await asyncio.gather(*(one(r) for r in requests))
    finally:
        if owned:
            install.close()
    wall = time.monotonic() - t0
    paths = [r["atif_path"] for r in results if "atif_path" in r]
    return {
        "tasks": [str(launch.task_dir) for launch in launches],
        **_harness_summary(results, wall),
        "harness": _harness_meta(install),
        "atif": {"dir": str(out / "trajectories"), "files": len(paths)},
        "atif_paths": paths,
    }


def _harness_meta(install: Any) -> dict[str, Any]:
    spec = install.spec
    return {
        "name": spec.name,
        "version": spec.version,
        "bin": str(install.bin) if install.bin is not None else spec.bin,
        "source": install.source,
        "install_sec": round(install.install_sec, 3),
    }


def _world_specs(task_dirs: list[Path], opts: dict[str, Any]) -> list[Any]:
    from chamber.rollout.warm_pool import WorkerSpec

    return [
        WorkerSpec.from_task(
            task,
            sandbox=opts["sandbox"],
            num_envs=1 if opts["mode"] == "eval" else opts["num_envs"],
            physics=opts["physics"],
            bridge=opts["bridge"],
            vram_per_env_gb=opts["vram_per_env_gb"],
            # Eval workers need no network: the policy runs on the host.
            unshare_net=opts["mode"] == "eval",
            stop_on_success=opts.get("stop_on_success", False),
            world_python=opts.get("world_python"),
            world_python_map=opts.get("world_python_map"),
        )
        for task in task_dirs
    ]


def _world_pool(specs: list[Any], opts: dict[str, Any], gpu_pool: Any, out: Path) -> Any:
    """The warm pool of `specs`: VRAM auto-packed (`workers: auto`) or a fixed count.

    `calibrate_vram` re-plans an auto-packed single-task pool from a probe worker."""
    from chamber.rollout.warm_pool import (
        MultiTaskWorldPool,
        WarmWorldPool,
        subprocess_worker_factory,
    )

    # Native workers may expose only lockstep batching. Keep the requested
    # width (especially scalar agent sessions) when packing replicas.
    specs = [
        replace(s, max_envs=s.num_envs) if s.native or opts["mode"] == "eval" else s for s in specs
    ]
    factory = subprocess_worker_factory(log_dir=out / "workers")
    pack = {
        # Keep eval scheduling and network isolation independent of worker reuse.
        "mode": "rl"
        if opts.get("eval_lifecycle") == "warm" and all(s.native for s in specs)
        else opts["mode"],
        "topology": opts["topology"],
        "target_vram_utilization": opts["target_vram_util"],
        "policy_reserved_gb": opts["policy_reserved_gb"],
        "sim_gpus": _ids(opts["sim_gpus"]) if gpu_pool.devices else None,
        "policy_gpus": _ids(opts["policy_gpus"]) if gpu_pool.devices else None,
    }
    workers = opts["workers"]
    cap = None if workers == "auto" else int(workers)
    if len(specs) == 1:
        return WarmWorldPool.auto_size(
            specs[0],
            factory,
            gpu_pool,
            max_workers=cap,
            calibrate_vram=cap is None and bool(opts.get("calibrate_vram")),
            **pack,
        )
    return MultiTaskWorldPool.auto_size(specs, factory, gpu_pool, max_resident_workers=cap, **pack)


def _job_gpu_pool(opts: dict[str, Any]) -> Any:
    sim_ids, policy_ids = _ids(opts["sim_gpus"]), _ids(opts["policy_gpus"])
    all_ids = sorted(set(sim_ids or []) | set(policy_ids or [])) or None
    # No GPU on this host: an empty pool runs every worker on CPU (the pools adapt).
    return _gpu_pool(opts["gpu_vram_gb"], opts["gpus"], all_ids)


async def run_world_harness_rollout(
    task_dirs: list[Path], opts: dict[str, Any], *, install: Any = None
) -> dict[str, Any]:
    """Run one agent or direct VLM session per worker lease."""
    from chamber.rollout.episode import run_episode, world_broken
    from chamber.rollout.scheduler import execution_order

    cfg = _harness_cfg(opts)
    base_url = _harness_endpoint(opts, f"-a {cfg.harness} world episodes")
    out: Path = opts["out"]
    out.mkdir(parents=True, exist_ok=True)
    model = opts.get("policy_model") or "default"
    specs = _world_specs(task_dirs, opts)
    direct = cfg.harness == "direct-vlm"
    tool_endpoint = None
    if cfg.harness == "vlm-tools":
        from chamber.rollout.harnesses.responses_client import resolve_api_key

        # This loop runs entirely on the host. Never forward credentials to a worker.
        limit = opts.get("provider_concurrency")
        tool_endpoint = dict(
            base_url=base_url,
            api_key=resolve_api_key(opts.get("api_key_file")),
            model=model,
            semaphore=asyncio.Semaphore(limit) if limit else None,
        )
    requests = _episode_requests([s.task_dir for s in specs], opts)
    if direct:
        requests = [
            replace(r, metadata={**r.metadata, **controller_options(cfg)}) for r in requests
        ]
    else:
        requests = [
            replace(r, metadata=agent_options(r.metadata, stop_on_success=cfg.stop_on_success))
            for r in requests
        ]
    owned = install is None and cfg.harness == HARNESS_POLICY
    if owned:
        install = _harness_install(opts)
    worlds = _world_pool(specs, opts, _job_gpu_pool(opts), out)
    requests = execution_order(requests, worlds)

    async def one(request: Any) -> dict[str, Any]:
        started = time.monotonic()
        slot = None
        broken, episode, error = True, None, None
        try:
            slot = await worlds.acquire(request)
            if tool_endpoint is not None:
                episode = await run_agent_episode(slot.worker, request, cfg=cfg, **tool_endpoint)
            else:
                async with _episode_route(base_url) as (route, api_key):
                    endpoint = {"base_url": route, "api_key": api_key, "model": model}
                    if direct:
                        episode = await run_episode(slot.worker, request, config=cfg, **endpoint)
                    else:
                        episode = await run_agent_episode(
                            slot.worker, request, cfg=cfg, harness_install=install, **endpoint
                        )
            broken = False
        except Exception as exc:  # noqa: BLE001 - report one failed episode and keep running
            broken, error = world_broken(exc), exc
        except BaseException as exc:
            if slot is not None:
                await worlds.release(slot, broken=True)
            if isinstance(exc, asyncio.CancelledError):
                _record_result(opts, request, None, exc, started)
            raise
        try:
            return _record_result(opts, request, episode, error, started)
        finally:
            if slot is not None:
                await worlds.release(slot, broken=broken)

    t0 = time.monotonic()
    try:
        async with worlds:
            # Hide the first reset behind harness provisioning where a warm
            # scalar worker is already idle. Lazy multi-task pools stay lazy.
            if all(s.num_envs == 1 for s in specs):
                for request in requests[: worlds.size]:
                    await worlds.prefetch(request.task_dir, request.seed, request.physical_options)
            if install is not None:
                await install.ensure()
            results = await asyncio.gather(*(one(r) for r in requests))
            wall = time.monotonic() - t0
        pool = worlds.summary()  # After close(): its teardowns are counted.
    finally:
        if owned:
            install.close()
    paths = [r["atif_path"] for r in results if "atif_path" in r]
    return {
        "tasks": [str(s.task_dir) for s in specs],
        "agent": cfg.harness,
        **_harness_summary(results, wall),
        "pool": pool,
        "harness": _harness_meta(install)
        if install
        else {"name": cfg.harness, "runtime": cfg.harness_runtime},
        "atif": {"dir": str(out / "trajectories"), "files": len(paths)},
        "atif_paths": paths,
    }


async def run_world_rollout(task_dirs: list[Path], opts: dict[str, Any]) -> dict[str, Any]:
    """Boot pools, run the episodes / GRPO groups, return the stats payload."""
    from chamber.gpu.vram_monitor import VramMonitor
    from chamber.rollout.protocol import GrpoGroupRequest, RolloutRequest
    from chamber.rollout.scheduler import AsyncRolloutPool, RolloutBenchmarkStats
    from chamber.rollout.verl_adapter import (
        GrpoStepRunner,
        export_verl_parquet,
        export_verl_records,
    )

    out: Path = opts["out"]
    out.mkdir(parents=True, exist_ok=True)
    gpu_pool = _job_gpu_pool(opts)
    specs = _world_specs(task_dirs, opts)
    turns = {
        s.task_dir: opts["max_turns"] or default_max_turns(s.task_dir, opts["chunk"]) for s in specs
    }
    worlds = _world_pool(specs, opts, gpu_pool, out)
    policy = build_policy(
        opts["policy"], url=opts["policy_url"], model=opts["policy_model"],
        chunk=opts["chunk"], seed=opts["seed"],
    )  # fmt: skip
    checkpoint = opts.get("checkpoint")
    rollout = AsyncRolloutPool(
        worlds,
        policy,
        on_episode=checkpoint.trajectory if checkpoint else None,
        mode=opts["mode"],
        topology=opts["topology"],
        max_turns=max(turns.values()),
        max_staleness=opts["max_staleness"],
        # LeRobot needs the frames; ATIF references them when kept.
        keep_images=bool(opts.get("keep_images") or opts.get("export_lerobot")),
    )
    seed = opts["seed"]
    groups = [
        GrpoGroupRequest(
            task_dir=s.task_dir,
            seed=seed + i,
            group_size=opts["group_size"],
            max_turns=turns[s.task_dir],
        )
        for s in specs
        for i in range(opts["groups"] or 0)
    ]
    episodes = [
        RolloutRequest(task_dir=s.task_dir, seed=seed + i, max_turns=turns[s.task_dir])
        for s in specs
        for i in range(_episode_count(s.task_dir, opts))
    ]
    if checkpoint:
        episodes = [r for r in episodes if checkpoint.pending(r)]
    monitor = VramMonitor(sorted(gpu_pool.devices) or None, interval_s=0.25)
    batch = None
    async with rollout:
        with monitor:
            t0 = time.monotonic()
            trajectories = await rollout.run(episodes) if episodes else []
            if groups:
                done = [
                    g
                    async for g in rollout.stream_groups(
                        groups, include=checkpoint.pending if checkpoint else None
                    )
                ]
                batch = GrpoStepRunner.build_batch(done)
                # Training filters invalid rewards. Evaluation still accounts for every request.
                trajectories.extend(t for group in done for t in group)
            wall = time.monotonic() - t0
    summary = rollout.summary()
    stale = summary["staleness"]
    stats = RolloutBenchmarkStats.from_run(
        out.name,
        trajectories,
        wall_sec=wall,
        mode=opts["mode"],
        gpu_count=max(1, len(gpu_pool.devices)),
        pool_summary=summary["worlds"],
        price_per_gpu_hour=opts["price_per_gpu_hour"],
        vram_stats=monitor.stats(),
        dropped_stale=stale["dropped_stale"],
        max_staleness_seen=stale["max_staleness_seen"],
        extra={"tasks": [str(t) for t in task_dirs], "rollout": summary},
    )
    payload: dict[str, Any] = {"stats": stats.to_dict(), "out": str(out)}
    done = [t for t in trajectories if t.error is None]
    payload["stats"].update(
        rates(
            len(trajectories),
            len(done),
            sum(t.success for t in done),
            sum(t.episode_reward for t in done),
        )
    )
    payload["stats"].update(
        _tag_summary(
            (t.request.task_dir, t.success if t.error is None else None, t.episode_reward)
            for t in trajectories
        )
    )
    if opts["mode"] == "eval":
        payload["stats"]["episodes_detail"] = [
            {
                "session_id": t.request.session_id,
                "task": str(t.request.task_dir),
                "seed": t.request.seed,
                "status": "ok" if t.error is None else "error",
                "reward": t.episode_reward if t.error is None else 0.0,
                "success": t.error is None and t.success,
                **(
                    {"raw_reward": t.episode_reward}
                    if t.error is not None and t.episode_reward
                    else {}
                ),
                "turns": t.num_turns,
                **t.episode_metrics(),
            }
            for t in trajectories
        ]
    if opts.get("export_atif"):
        from chamber.rollout.atif import export_rollout_atif

        files = export_rollout_atif(trajectories, out, model_name=opts.get("policy_model"))
        payload["atif"] = {"dir": str(out / "trajectories"), "files": len(files)}
    if opts.get("export_lerobot"):
        payload["lerobot"] = export_rollout_lerobot(trajectories, out / "lerobot")
    if opts["export_verl"]:
        source = batch if batch is not None and not episodes else trajectories
        payload["verl_jsonl"] = str(export_verl_records(source, out / "verl.jsonl"))
        try:
            payload["verl_parquet"] = str(export_verl_parquet(source, out / "verl.parquet"))
        except ImportError:
            payload["verl_parquet"] = None
    return payload


def export_rollout_lerobot(trajectories: list[Any], out_dir: Path) -> dict[str, Any]:
    """Rollout episodes as a LeRobot v3.0 dataset (`chamber.trajectories.lerobot_v3`).

    Frame `t` pairs the observation the policy saw at turn `t` with that turn's action;
    camera frames exist only when the pool kept them (`keep_images`).
    """
    from chamber.rollout.atif import safe_id
    from chamber.sdk.frames import frame_png
    from chamber.trajectories.collector import Episode
    from chamber.trajectories.lerobot_v3 import export_lerobot_v3

    frames_root = out_dir.parent / "lerobot-frames"
    episodes = []
    for traj in trajectories:
        sid = safe_id(traj.request.session_id)
        base = frames_root / sid
        frame_sets: list[list[str]] = []
        for turn in traj.turns:
            rels = []
            for cam, frame in sorted(turn.multi_modal.items()):
                if getattr(frame, "ndim", 0) != 3:
                    continue
                rel = f"step_{turn.turn:04d}_{safe_id(cam)}.png"
                base.mkdir(parents=True, exist_ok=True)
                (base / rel).write_bytes(frame_png(frame))
                rels.append(rel)
            frame_sets.append(rels)
        # The collector's layout: the initial frames, then each call's post-call frames.
        steps = [
            {
                "executed": True,
                "tool": "act",
                "action": turn.action,
                "reward_delta": float(turn.reward),
                "frame_paths": frame_sets[i + 1] if i + 1 < len(frame_sets) else [],
            }
            for i, turn in enumerate(traj.turns)
        ]
        failed = traj.error is not None
        episodes.append(
            Episode(
                trial_id=sid,
                trial_dir=base,
                job_dir=None,
                task_id=Path(str(traj.request.task_dir)).name,
                outcome="error" if failed else "success" if traj.success else "failure",
                success=traj.success,
                reward=float(traj.episode_reward),
                rewards=dict(traj.reward_breakdown),
                reward_source="verifier",
                task_dir=Path(str(traj.request.task_dir)),
                seed=traj.request.seed,
                trajectory_dir=base,
                steps=steps,
                meta={"initial_observation": {"frame_paths": frame_sets[0] if frame_sets else []}},
            )
        )
    result = export_lerobot_v3(episodes, out_dir, video="image")
    return {
        "dir": str(result.out_dir),
        "episodes": result.total_episodes,
        "frames": result.total_frames,
        "cameras": result.cameras,
        "skipped": len(result.skipped),
    }


def run_rollout_job(config: RolloutJobConfig, tasks: list[Path], *, world_mode: str = "rl") -> dict:
    """Run a validated config's rollout on `tasks`; `RunConfigError`/runtime errors fail."""
    from chamber.cli.common import fail

    try:
        if config.out:
            out = Path(config.out)
        elif config.job_name:
            out = Path(config.jobs_dir) / config.job_name
        else:
            config.validate()
            out = Path("rollouts") / default_job_name(config.shard)
        return asyncio.run(run_rollout(tasks, config.rollout_opts(out, world_mode=world_mode)))
    except (ValueError, RuntimeError, OSError) as exc:
        fail(f"rollout failed: {type(exc).__name__}: {exc}")
        raise  # pragma: no cover - fail() exits


@resolution_scope()
def rollout_cmd(
    paths: PathsArg = None,
    path: PathOpt = None,
    dataset: DatasetOpt = None,
    task_name: TaskNameOpt = None,
    gpu_vram_gb: Annotated[
        float | None,
        typer.Option(min=0.0, help="Per-GPU VRAM to pack warm workers into (no discovery)."),
    ] = None,
    gpus: Annotated[int, typer.Option(min=1, help="GPUs to plan for (with --gpu-vram-gb).")] = 1,
    shard: Annotated[str | None, typer.Option(help="Zero-based task shard, e.g. 0/8.")] = None,
    plan_only: Annotated[bool, typer.Option("--plan-only", help="Only print the plan.")] = False,
    run: Annotated[bool, typer.Option("--run", help="Run the rollout, not just plan it.")] = False,
    resume: Annotated[
        bool, typer.Option("--resume", help="Run missing episodes and retry CancelledError.")
    ] = False,
    filter_error_types: FilterErrorTypeOpt = None,
    episodes: Annotated[int | None, typer.Option(min=1, help="Episodes per task.")] = None,
    all_episodes: Annotated[
        bool, typer.Option("--all-episodes", help="Run every seed in each finite episode space.")
    ] = False,
    groups: Annotated[int | None, typer.Option(min=1, help="GRPO groups per task.")] = None,
    group_size: Annotated[int, typer.Option(min=1, help="Siblings per GRPO group.")] = 4,
    mode: Annotated[str, typer.Option(help="eval (fresh world per episode) | rl (warm).")] = "rl",
    topology: Annotated[str, typer.Option(help="collocated | disaggregated.")] = "collocated",
    sim_gpus: Annotated[str | None, typer.Option(help="Simulator GPU ids, e.g. 0,1.")] = None,
    policy_gpus: Annotated[str | None, typer.Option(help="Policy GPU ids.")] = None,
    workers: Annotated[str, typer.Option(help="auto (VRAM auto-pack) or a worker count.")] = "auto",
    num_envs: Annotated[int, typer.Option(min=1, help="Envs per worker (vectorized).")] = 1,
    bridge: Annotated[
        bool, typer.Option(help="N copies of a single-env world per worker.")
    ] = False,
    vram_per_env_gb: Annotated[float, typer.Option(min=0.0, help="Extra VRAM per env.")] = 0.0,
    target_vram_util: Annotated[float, typer.Option(min=0.05, max=1.0)] = 0.85,
    calibrate_vram: Annotated[
        bool, typer.Option("--calibrate-vram", help="Size workers from a probe's measured VRAM.")
    ] = False,
    policy_reserved_gb: Annotated[
        float, typer.Option(min=0.0, help="Collocated policy VRAM.")
    ] = 0.0,
    max_staleness: Annotated[
        int | None, typer.Option(min=0, help="Drop older trajectories.")
    ] = None,
    max_turns: Annotated[
        int | None,
        typer.Option(
            min=1, help="Policy turns per episode (default: the task's max_steps / chunk)."
        ),
    ] = None,
    stop_on_success: Annotated[
        bool, typer.Option("--stop-on-success", help="End an episode once it succeeds.")
    ] = False,
    policy: Annotated[str, typer.Option("--policy", "-a", help=" | ".join(POLICIES))] = "random",
    harness_runtime: Annotated[str | None, typer.Option("--harness-runtime")] = None,
    reasoning_effort: Annotated[str | None, typer.Option("--reasoning-effort")] = None,
    api_key_file: Annotated[str | None, typer.Option("--api-key-file")] = None,
    provider_concurrency: Annotated[int | None, typer.Option(min=1)] = None,
    request_timeout_s: RequestTimeoutOpt = None,
    episode_timeout_s: EpisodeTimeoutOpt = None,
    max_idle_turns: MaxIdleTurnsOpt = None,
    max_output_tokens: Annotated[int | None, typer.Option(min=1)] = None,
    max_episode_tokens: Annotated[int | None, typer.Option(min=1)] = None,
    policy_url: Annotated[str | None, typer.Option(help="Policy server URL.")] = None,
    policy_model: Annotated[str | None, typer.Option(help="Policy model id / path.")] = None,
    chunk: Annotated[int, typer.Option(min=1, help="Random policy action-chunk length.")] = 1,
    physics: Annotated[str, typer.Option(help="auto | native | reference.")] = "auto",
    sandbox: Annotated[
        str, typer.Option(help="auto | bwrap | local | oci | docker (native adapter tasks).")
    ] = "auto",
    seed: Annotated[int, typer.Option(help="First episode seed.")] = 0,
    export_verl: Annotated[bool, typer.Option(help="Write veRL AgentLoopOutput records.")] = False,
    export_atif: Annotated[
        bool, typer.Option(help="Write Harbor ATIF-v1.6 trajectories/*.atif.json.")
    ] = False,
    price_per_gpu_hour: Annotated[float, typer.Option(min=0.0)] = 2.0,
    out: Annotated[Path | None, typer.Option(help="Run dir (default rollouts/<time>).")] = None,
) -> None:
    """Deprecated alias: use `chamber run --mode rl` / `chamber run -c job.yaml`.

    Plans `chamber.rollout` warm world pools for tasks or a dataset, or runs a rollout.

    Prints each staged task's engine capabilities, per-worker GPU demand and (with
    `--gpu-vram-gb`) the warm-pool packing. `--run` / `--episodes` / `--groups` boot the
    warm pools and a policy, run the episodes (or GRPO groups) and print the run's stats.
    """
    from chamber.cli.common import fail
    from chamber.cli.main import resolve_tasks, rollout_plan
    from chamber.cli.run_config import shard_tasks

    try:
        if resume and out is None:
            raise ValueError("rollout --resume needs the --out of the run to continue")
        config = RolloutJobConfig(
            mode=mode, shard=shard, gpu_vram_gb=gpu_vram_gb, gpus=gpus, topology=topology,
            sim_gpus=sim_gpus, policy_gpus=policy_gpus, workers=workers, num_envs=num_envs,
            bridge=bridge, vram_per_env_gb=vram_per_env_gb, target_vram_util=target_vram_util,
            calibrate_vram=calibrate_vram,
            policy_reserved_gb=policy_reserved_gb, max_staleness=max_staleness,
            max_turns=max_turns, policy=policy, policy_url=policy_url,
            harness_runtime=harness_runtime, reasoning_effort=reasoning_effort,
            api_key_file=api_key_file, provider_concurrency=provider_concurrency,
            request_timeout_s=request_timeout_s, max_output_tokens=max_output_tokens,
            max_episode_tokens=max_episode_tokens, max_idle_turns=max_idle_turns,
            policy_model=policy_model, chunk=chunk, physics=physics, sandbox=sandbox,
            seed=seed, episodes=episodes, all_episodes=all_episodes, resume=resume,
            filter_error_types=filter_error_types,
            groups=groups, group_size=group_size,
            export_verl=export_verl, export_atif=export_atif,
            price_per_gpu_hour=price_per_gpu_hour, stop_on_success=stop_on_success,
            out=str(out) if out else None,
        )  # fmt: skip
        if episode_timeout_s is not None:
            config = config.merge({"episode_timeout_s": episode_timeout_s})
        config.validate()
        tasks = shard_tasks(resolve_tasks(paths, path, dataset, task_name), shard)
        config = config.with_task_defaults(tasks)
        if plan_only or not tasks or not (run or resume or episodes or all_episodes or groups):
            typer.echo(json.dumps(rollout_plan(tasks, config=config), indent=2))
            return
    except (ValueError, RuntimeError, OSError) as exc:
        fail(str(exc))
    payload = run_rollout_job(config, tasks, world_mode=mode)
    typer.echo(json.dumps(payload, indent=2, default=str))


__all__ = [
    "POLICIES",
    "build_policy",
    "default_max_turns",
    "export_rollout_lerobot",
    "rollout_cmd",
    "run_build_rollout",
    "run_rollout",
    "run_rollout_job",
    "run_world_harness_rollout",
    "run_world_rollout",
]
