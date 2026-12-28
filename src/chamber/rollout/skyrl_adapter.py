"""Chamber worlds as SkyRL rollouts, captured by skycap (`ChamberSkycapGenerator`).

The Chamber twin of SkyRL's `HarborSkycapGenerator`
(`skyrl/integration/harbor_skycap/harbor_generator.py`): same constructor shape, same
`generate(input_batch) -> GeneratorOutput` contract, same retry / masking / first-batch
rules, and the output is built by the same `compose`. What differs is the trial: instead
of a Harbor trial booting a sandbox per rollout, each rollout checks out a *warm*
simulator worker from a `WarmWorldPool` / `MultiTaskWorldPool` (a `reset(seed)` of a few
milliseconds, no cold boot) and drives it with a multi-turn VLM conversation against its
skycap trajectory's OpenAI route (`trajectory.base_url`). skycap renders every prompt
(images included, with `skycap.include_images`), calls the engine with token ids and
keeps a context graph, so the exact tokens, loss masks and `pixel_values` /
`image_grid_thw` of every path come back from `trajectory.finish(...)`.

* `ChamberSkycapConfig`: the conversation and world knobs (turn budget, action chunk,
  image history bound, sampling, warm-pool sizing for the entrypoint).
* `run_skycap_episode(worker, request, ...)`: one episode on a checked-out worker:
  `reset(seed)` -> `system` / `user(images + text)` -> `assistant(raw text)` -> `step`
  -> `user(next images + text)` ... -> the worker's own `verify()` (the tamper-proof
  verdict: the model never reports its own reward). Only the newest
  `max_history_images` user turns keep their camera frames; older turns keep a short text
  stand-in (skycap records the edited history as a branch of its graph). A thinking
  model's `<think>...</think>` text is replayed verbatim (skycap's `use_raw_content`) and
  never shadows the action. A malformed reply gets a short format-error message (or, with
  `on_malformed="noop"`, a zero action) within the turn budget; it never breaks the world.
* `ChamberSkycapGenerator`: the SkyRL generator. Workers are released `broken=True` only
  when the world itself failed (crash, timeout, cancellation, a failed `reset`), never on
  bad model text, an unreachable model server or a failed coding harness.

Two tracks share the one warm pool, picked by `ChamberSkycapConfig.harness`:

* `"direct"` (default; VLA / direct visuomotor VLM): `run_skycap_episode` above, one
  action (chunk) per model reply.
* `"mini-swe-agent"` (VLM physical coding / code-as-policy): `chamber.rollout.harness`
  runs upstream mini-swe-agent (`harness_version`, never vendored) in a fresh process and
  workspace per episode, driving the warm world over a per-episode `WarmWorldBridge`
  (`chamber.rollout.session_bridge`); its model calls go to the same skycap trajectory
  route, and the reward is the same tamper-proof `worker.verify()`.
* `kind = "build"` tasks (3D / 4D / CAD artifacts, no world) run on the
  `"mini-swe-agent"` track only: `chamber.rollout.harness.run_build_episode` (a fresh
  ephemeral workspace with the task's inputs, the same harness install and skycap route,
  graded by `chamber.runtime.verify_runner`); no warm world is checked out for them, so
  `worlds` may be None when every task is a build task.
* `ChamberTaskDataset`: the SkyRL train/eval dataset of Chamber task dirs (rows shaped as
  `HarborTaskDataset`'s), from task dirs, `.jsonl` or `.parquet` files
  (`examples/rl_skyrl/prepare_chamber_dataset.py`).

Nothing here imports SkyRL, skycap or Harbor at module level: `SkyrlHooks.load()` imports
SkyRL's pieces when a generator is built without injected hooks, so a Chamber install
without `skyrl` / `skycap` imports this module (and unit-tests it) unchanged.
"""

import asyncio
import contextlib
import datetime as _dt
import json
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from chamber.rollout.episode import DEFAULT_SYSTEM_PROMPT as DEFAULT_SYSTEM_PROMPT
from chamber.rollout.episode import MAX_NUM_RETRIES_PER_TRIAL as MAX_NUM_RETRIES_PER_TRIAL
from chamber.rollout.episode import OMITTED_IMAGES_TEXT as OMITTED_IMAGES_TEXT
from chamber.rollout.episode import PLACEHOLDER_API_KEY as PLACEHOLDER_API_KEY
from chamber.rollout.episode import EpisodeConfig
from chamber.rollout.episode import EpisodeResult as SkycapEpisode
from chamber.rollout.episode import OnMalformed as OnMalformed
from chamber.rollout.episode import apply_verdict as apply_verdict
from chamber.rollout.episode import bound_history_images as bound_history_images
from chamber.rollout.episode import count_images as count_images
from chamber.rollout.episode import parse_action as parse_skycap_action
from chamber.rollout.episode import run_episode as run_skycap_episode
from chamber.rollout.episode import world_broken as world_broken
from chamber.rollout.protocol import RolloutRequest
from chamber.rollout.transport import CONTEXT_LENGTH_CODES as CONTEXT_LENGTH_CODES
from chamber.rollout.transport import PostJson as PostJson
from chamber.rollout.transport import post_json as post_json

# --------------------------------------------------------------------------- SkyRL pieces


class ChamberSkycapConfig(EpisodeConfig):
    """Legacy configuration name for the SkyRL entrypoint."""


@dataclass
class SkyrlHooks:
    """The SkyRL / skycap pieces the generator uses, imported lazily (or injected in tests)."""

    CapturePool: Any
    PathRuleError: type[BaseException]
    load_rule: Callable[[str], Any]
    compose: Callable[..., Any]
    split: Callable[[Any], Any]
    TrialOutcome: Any
    TrialAttempts: Any
    trial_metrics: Callable[[Any], dict[str, Any]]
    build_vllm_cache_salt: Callable[..., str]
    create_rate_limiter: Callable[[Any], Any]

    @classmethod
    def load(cls) -> "SkyrlHooks":
        return import_module("chamber.plugins.skyrl").load_hooks(cls)


@dataclass
class _Phase:
    started_at: _dt.datetime | None
    finished_at: _dt.datetime | None


@dataclass
class _EpisodeResult:
    """A Harbor `TrialResult` look-alike, so SkyRL's `TrialAttempts.record` times phases."""

    environment_setup: _Phase
    agent_execution: _Phase
    verifier: _Phase
    exception_info: None = None

    @classmethod
    def of(cls, ep: SkycapEpisode) -> "_EpisodeResult":
        return cls(
            environment_setup=_Phase(ep.started_at, ep.reset_done_at),
            agent_execution=_Phase(ep.reset_done_at, ep.agent_done_at),
            verifier=_Phase(ep.agent_done_at, ep.finished_at),
        )


def _task_info(extras: Mapping[str, Any] | None) -> Mapping[str, Any]:
    info = (extras or {}).get("extra_info") or {}
    if isinstance(info, str):
        with contextlib.suppress(json.JSONDecodeError):
            info = json.loads(info)
    return info if isinstance(info, Mapping) else {}


def _task_and_seed(prompt: Any, extras: Mapping[str, Any] | None) -> tuple[str, int]:
    """A row's task dir and seed: `env_extras["extra_info"]`, else the prompt (a path)."""
    extras = dict(extras or {})
    info = _task_info(extras)
    task = info.get("task_dir") or extras.get("task_dir")
    if not task:
        task = prompt if isinstance(prompt, str | Path) else None
    if not task:
        raise ValueError(f"no Chamber task dir in prompt {prompt!r} / env_extras {extras!r}")
    seed = info.get("seed", extras.get("seed", 0))
    return str(task), int(seed or 0)


def policy_route(trajectory: Any, cfg: EpisodeConfig) -> str:
    if cfg.skycap_public_base_url:
        return cfg.skycap_public_base_url.rstrip("/") + urlsplit(trajectory.base_url).path
    return getattr(trajectory, "exposed_base_url", None) or trajectory.base_url


def _mean(values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


class ChamberSkycapGenerator:
    """SkyRL's `HarborSkycapGenerator`, with warm Chamber worlds in place of Harbor trials.

    Use it from SkyRL as a `GeneratorInterface` (the entrypoint mixes the ABC in:
    `examples/rl_skyrl/main_chamber_skycap.py`); this class itself imports no SkyRL.
    """

    def __init__(
        self,
        generator_cfg: Any,
        chamber_cfg: ChamberSkycapConfig | Mapping[str, Any] | None,
        capture_urls: list[str],
        worlds: Any,
        inference_engine_client: Any = None,
        train_paths: str = "all",
        records: Any = None,
        include_images: bool = False,
        check_first_batch: bool = True,
        *,
        hooks: SkyrlHooks | None = None,
        post: PostJson = post_json,
        harness_install: Any = None,
    ) -> None:
        """
        Args:
            generator_cfg: the run's generator config.
            chamber_cfg: the conversation and world knobs (`ChamberSkycapConfig` or a mapping).
            capture_urls: the skycap servers to spread trajectories over.
            worlds: a `WarmWorldPool` or `MultiTaskWorldPool` serving the dataset's tasks.
            inference_engine_client: its `weight_version` keys the prefix-cache salt.
            train_paths: the skycap path rule every trajectory is finished with.
            records: where every trajectory opened is logged, per phase, for the W&B record index.
            include_images: the model takes images (rows carry `pixel_values`, `image_grid_thw`).
            check_first_batch: raise when the first `generate` has nothing to train.
            hooks: SkyRL's pieces (default: imported from `skyrl` / `skycap`).
            post: the HTTP client of the model calls (tests inject one).
            harness_install: the job's coding harness (`harness="mini-swe-agent"`; default:
                an `EphemeralHarnessInstall` of `harness_version` / `harness_bin`, resolved
                at the first episode and cleaned up by `close()`).
        """
        self._closed = False
        self.hooks = hooks or SkyrlHooks.load()
        self.hooks.load_rule(train_paths)
        self.train_paths = train_paths
        if not getattr(generator_cfg, "step_wise_trajectories", False):
            raise ValueError(
                "ChamberSkycapGenerator emits one row per captured path, grouped per rollout the "
                "step-wise way. Set generator.step_wise_trajectories=true."
            )
        if getattr(generator_cfg, "merge_stepwise_output", False):
            raise ValueError(
                "Set generator.merge_stepwise_output=false: each row is already a complete "
                "multi-turn path, and prefix merging could fuse two paths sharing a prefix."
            )
        self.generator_cfg = generator_cfg
        self.config: ChamberSkycapConfig = ChamberSkycapConfig.from_mapping(chamber_cfg)
        ie = generator_cfg.inference_engine
        self._routed_experts = bool(getattr(ie, "enable_return_routed_experts", False))
        self.capture_urls = list(capture_urls)
        self.pool = self.hooks.CapturePool(self.capture_urls)
        from chamber.rollout.coalescing import EpisodePool
        from chamber.rollout.remote import RemoteClient

        # Per-node prefetch here only batches the usual hash route. Preserve
        # pre-admission overload failover for online sampling.
        self.remote = (
            RemoteClient(self.config, pin_prefetch=False)
            if self.config.remote_rollout_urls
            else None
        )
        self.worlds = None if self.remote else worlds
        self.episodes = EpisodePool(self.worlds)
        self.inference_engine_client = inference_engine_client
        self.records = records
        served = ie.served_model_name
        if served is None or "/" in served:
            raise ValueError(
                "generator.inference_engine.served_model_name must be set, without '/'"
            )
        self._served_model_name = served
        self.include_images = include_images
        self._check_first_batch = check_first_batch
        self._first_batch_done = False
        self._rate_limiter = self.hooks.create_rate_limiter(
            getattr(generator_cfg, "rate_limit", None)
        )
        self._post = post
        self.harness_install = None
        if not self.remote and self.config.harness == "mini-swe-agent":
            from chamber.rollout.harness import EphemeralHarnessInstall, HarnessSpec

            self.harness_install = harness_install or EphemeralHarnessInstall(
                HarnessSpec.from_config(self.config)
            )
        self._launches: dict[str, Any] = {}

    def task_launch(self, task_dir: str) -> Any:
        """The task's `TaskLaunch` (lowered once per task dir by `load_task_launch`)."""
        if task_dir not in self._launches:
            from chamber.rollout.task_env import load_task_launch

            self._launches[task_dir] = load_task_launch(task_dir)
        return self._launches[task_dir]

    async def close(self) -> None:
        """Close the capture pool's HTTP session, the warm worlds and the job's harness.

        Also safe on another event loop than the one the worlds ran on (SkyRL closes the
        generator after its training loop ended): a world that can't be closed there is
        killed by process group."""
        if self._closed:
            return
        self._closed = True
        try:
            await self.pool.close()
        finally:
            try:
                if self.worlds is not None:
                    try:
                        await asyncio.wait_for(self.worlds.close(), timeout=60.0)
                    except Exception as exc:  # noqa: BLE001 - fall back to killing the processes
                        _log(
                            f"closing the warm worlds failed ({type(exc).__name__}: {exc}); killing"
                        )
                        self.worlds.abort_all()
            finally:
                if self.harness_install is not None:
                    self.harness_install.close()

    async def _run_episode(
        self,
        worker: Any,
        request: RolloutRequest,
        trajectory: Any,
        cache_salt: str | None,
        launch: Any = None,
    ) -> SkycapEpisode:
        """One episode of the configured track on `trajectory`'s skycap route.

        A build task's `launch` (no `worker`) runs `run_build_episode`."""
        if self.remote:
            return await self.remote.run_episode(
                request,
                policy_route(trajectory, self.config),
                self._served_model_name,
                trajectory.api_key,
                cache_salt,
            )
        if launch is not None and launch.kind == "build":
            from chamber.rollout.harness import run_build_episode

            if self.harness_install is None:
                raise ValueError(
                    f"{request.task_dir}: kind='build' tasks need harness='mini-swe-agent'"
                )
            return await run_build_episode(
                launch,
                request,
                base_url=trajectory.base_url,
                api_key=trajectory.api_key,
                model=self._served_model_name,
                cfg=self.config,
                harness_install=self.harness_install,
                cache_salt=cache_salt,
            )
        from chamber.rollout.harnesses import DIRECT_HARNESSES

        if self.config.harness not in DIRECT_HARNESSES:
            from chamber.rollout.harnesses import run_agent_episode

            return await run_agent_episode(
                worker,
                request,
                base_url=trajectory.base_url,
                api_key=trajectory.api_key,
                model=self._served_model_name,
                cfg=self.config,
                harness_install=self.harness_install,
                cache_salt=cache_salt,
            )
        return await run_skycap_episode(
            worker,
            request,
            base_url=trajectory.base_url,
            model=self._served_model_name,
            config=self.config,
            api_key=trajectory.api_key,
            cache_salt=cache_salt,
            post=self._post,
        )

    def _cache_salt(self) -> str | None:
        if not getattr(self.generator_cfg, "use_cache_salt", False):
            return None
        weight_version = getattr(self.inference_engine_client, "weight_version", None)
        if weight_version is None:
            return None
        return self.hooks.build_vllm_cache_salt(weight_version, self._served_model_name)

    async def prefetch(self, batch: Mapping[str, Any]) -> None:
        """Submit one intent per repetition without advancing the rollout cursor."""
        remote = self.remote
        if remote is None:
            raise ValueError("prefetch requires remote_rollout_urls")
        targets = []
        for prompt, extras in zip(batch["prompts"], batch["env_extras"], strict=True):
            info = _task_info(extras)
            if not info.get("dataset") or not info.get("task_id") or info.get("task_dir"):
                raise ValueError("remote prefetch requires dataset and task_id, not task_dir")
            _, seed = _task_and_seed(prompt, extras)
            targets.append(dict(dataset=info["dataset"], task_id=info["task_id"], seed=seed))
        batch_id = uuid.uuid4().hex

        async def submit(node, tasks):
            try:
                reply = await asyncio.wait_for(
                    remote.prefetch(
                        tasks,
                        node=node,
                        queue=True,
                        batch_id=batch_id,
                        request_id=batch_id,
                        ttl_s=self.config.prefetch_ttl_s,
                    ),
                    3,
                )
                _log(
                    f"Chamber prefetch node={node} batch={batch_id} requested={len(tasks)} {reply}",
                    warning=bool(reply.skipped),
                )
            except Exception as exc:
                _log(f"Chamber prefetch node={node} failed ({type(exc).__name__})")

        await asyncio.gather(
            *(submit(node, group) for node, group in remote.group_tasks(targets).items())
        )

    async def generate(self, input_batch: Mapping[str, Any], disable_tqdm: bool = False) -> Any:
        prompts = input_batch["prompts"]
        trajectory_ids = input_batch["trajectory_ids"]
        if trajectory_ids is None:
            raise ValueError("`trajectory_ids` is required in the input batch")
        if len(prompts) != len(trajectory_ids):
            raise ValueError(
                f"Prompt count ({len(prompts)}) doesn't match "
                f"trajectory_ids ({len(trajectory_ids)})"
            )
        extras = input_batch.get("env_extras") or [None] * len(prompts)
        metadata = input_batch.get("batch_metadata")
        step = getattr(metadata, "global_step", None)
        phase = getattr(metadata, "training_phase", "train")
        cache_salt = self._cache_salt()

        outcomes: list[Any] = [None] * len(prompts)
        attempts = [self.hooks.TrialAttempts() for _ in prompts]
        episodes: list[SkycapEpisode] = []
        progress = _progress(disable_tqdm, len(prompts))

        async def worker(index: int, prompt: Any, trajectory_id: Any) -> None:
            outcomes[index] = await self._trial(
                prompt,
                extras[index],
                trajectory_id,
                cache_salt,
                step,
                phase,
                attempts[index],
                episodes,
            )
            progress.update(1)

        try:
            async with asyncio.TaskGroup() as group:
                for index, (prompt, trajectory_id) in enumerate(
                    zip(prompts, trajectory_ids, strict=True)
                ):
                    group.create_task(worker(index, prompt, trajectory_id))
        finally:
            progress.close()

        if self._check_first_batch and not self._first_batch_done:
            self._first_batch_done = True
            if not any(o is not None and o.samples for o in outcomes):
                raise RuntimeError(
                    f"No trajectory in the first batch ({len(outcomes)}) has anything to train: "
                    "the model never got a usable reply from skycap, or the path rule kept no "
                    "rows (see the warnings above). "
                    "skycap.check_first_batch=false skips this check."
                )

        cfg = self.generator_cfg
        output = self.hooks.compose(
            outcomes,
            overlong_filtering=cfg.apply_overlong_filtering,
            timeout_mask_instance_fraction=cfg.timeout_mask_instance_fraction,
            top_k=cfg.sampling_params.top_k,
            sample_support=getattr(cfg.inference_engine, "enable_return_sample_support_set", False),
            routed_experts=self._routed_experts,
            include_images=self.include_images,
        )
        output["rollout_metrics"].update(self.hooks.trial_metrics(attempts))
        output["rollout_metrics"].update(self.chamber_metrics(episodes))
        return output

    def chamber_metrics(self, episodes: Sequence[SkycapEpisode]) -> dict[str, Any]:
        """The warm pool's lifetime counters plus this batch's episode timings."""
        summary = (
            self.worlds.summary()
            if self.worlds is not None and hasattr(self.worlds, "summary")
            else {}
        )
        pool_metrics = (
            {
                "chamber/worker_boots": int(summary.get("boots", 0)),
                "chamber/worker_reuses": int(summary.get("reuses", 0)),
                "chamber/worker_restarts": int(summary.get("restarts", 0)),
                "chamber/pool_size": int(summary.get("size", 0)),
            }
            if not self.remote
            else {}
        )
        for stage in {k for e in episodes for k in e.timings_ms or {}}:
            values = [
                e.timings_ms[stage] for e in episodes if (e.timings_ms or {}).get(stage) is not None
            ]
            if values:
                pool_metrics[f"chamber/{stage}_mean"] = _mean(values)
        return {
            **pool_metrics,
            "chamber/episodes": len(episodes),
            **{
                f"chamber/{key}_mean": _mean(values)
                for key in ("sim_step_sec", "reset_sec", "policy_sec")
                if (values := [getattr(e, key) for e in episodes if getattr(e, key) is not None])
            },
            "chamber/sim_steps_mean": _mean([e.sim_steps for e in episodes]),
            "chamber/format_errors": sum(e.format_errors for e in episodes),
            "chamber/success_rate": _mean([float(e.success) for e in episodes]),
            "chamber/harness_failures": sum(
                1 for e in episodes if e.harness_exit_code not in (None, 0)
            ),
            "chamber/submit_rate": _mean([float(e.submitted) for e in episodes]),
        }

    async def _trial(
        self,
        prompt: Any,
        extras: Mapping[str, Any] | None,
        trajectory_id: Any,
        cache_salt: str | None,
        step: int | None,
        phase: str,
        attempts: Any,
        episodes: list[SkycapEpisode],
    ) -> Any:
        """One rollout, retried on unknown errors; never raises, so one failure ends no batch."""
        TrialOutcome = self.hooks.TrialOutcome
        started = time.monotonic()
        missing_routes = False
        retries = self.config.max_retries
        for attempt in range(retries):
            prefix = f"Trajectory {trajectory_id} attempt {attempt + 1}/{retries}"
            attempts.start()
            try:
                outcome = await self._attempt(
                    prompt,
                    extras,
                    trajectory_id,
                    cache_salt,
                    step,
                    phase,
                    attempt,
                    attempts,
                    episodes,
                )
            except self.hooks.PathRuleError as error:
                _log(f"{prefix}: path rule {self.train_paths!r} failed, not retrying: {error}")
                attempts.fail(error)
                break
            except Exception as error:  # noqa: BLE001 - retried, then masked
                _log(f"{prefix} failed: {type(error).__name__}: {error}")
                attempts.fail(error)
                if self.remote and getattr(error, "retryable", True) is False:
                    break
                continue
            outcome.e2e_time = time.monotonic() - started
            if outcome.stop_reason != "error":
                return outcome
            missing_routes = missing_routes or outcome.missing_routes
            _log(f"{prefix} produced nothing to train on")
        return TrialOutcome(
            trajectory_id=trajectory_id,
            stop_reason="error",
            e2e_time=time.monotonic() - started,
            missing_routes=missing_routes,
        )

    async def _attempt(
        self,
        prompt: Any,
        extras: Mapping[str, Any] | None,
        trajectory_id: Any,
        cache_salt: str | None,
        step: int | None,
        phase: str,
        attempt: int,
        attempts: Any,
        episodes: list[SkycapEpisode],
    ) -> Any:
        """One attempt on its own trajectory and a warm world checked out for it."""
        TrialOutcome = self.hooks.TrialOutcome
        task_dir, seed = _task_and_seed(prompt, extras)
        meta = {
            "task": task_dir,
            "seed": seed,
            "instance_id": str(trajectory_id.instance_id),
            "repetition_id": trajectory_id.repetition_id,
            "step": step,
            "phase": phase,
            "attempt": attempt,
        }
        request = RolloutRequest(
            task_dir=task_dir,
            seed=seed,
            prompt_id=str(trajectory_id.instance_id),
            group_id=str(trajectory_id.instance_id),
            max_turns=self.config.max_turns,
            session_id=f"{trajectory_id.instance_id}/{trajectory_id.repetition_id}/{attempt}",
            metadata={**_task_info(extras), "attempt": attempt} if self.remote else {},
        )
        launch = None if self.remote else self.task_launch(task_dir)
        if launch is not None and launch.kind == "build" and self.harness_install is None:
            raise ValueError(f"{task_dir}: kind='build' tasks need harness='mini-swe-agent'")
        trajectory = None

        async def episode_on(worker: Any) -> tuple[Any, float, str]:
            nonlocal trajectory
            async with self.pool.trajectory(meta, paths=self.train_paths) as trajectory:
                episode = await self._run_episode(worker, request, trajectory, cache_salt, launch)
                episodes.append(episode)
                attempts.record(_EpisodeResult.of(episode))
                reward, stop_reason = episode.reward, episode.stop_reason
                if not episode.reward_valid or not episode.trainable:
                    stop_reason = "error"
                if stop_reason in ("context_length", "agent_timeout"):
                    reward = 0.0  # As Harbor's sibling does.
                finished = await trajectory.finish(
                    {
                        "reward": reward,
                        **episode.metrics(),
                        "harness_exit_code": episode.harness_exit_code,
                        "success": episode.success,
                        "breakdown": episode.breakdown,
                    }
                )
            return finished, reward, stop_reason

        try:
            async with self._rate_limiter:
                if self.harness_install is not None:
                    # Resolved (installed once per job) before a world is held for it.
                    await self.harness_install.ensure()
                if launch is None or launch.kind == "build":
                    # No world: the episode's own workspace is its environment.
                    finished, reward, stop_reason = await episode_on(None)
                else:
                    # The world first: the trajectory opens only once its rollout can run, so
                    # a wait for a busy pool never idles it past skycap.ttl.
                    finished, reward, stop_reason = await self.episodes.run(request, episode_on)
        finally:
            if self.records is not None and trajectory is not None:
                self.records.add(phase, trajectory_id, attempt, trajectory)

        split = self.hooks.split
        if stop_reason == "error":
            return TrialOutcome(trajectory_id=trajectory_id, stop_reason="error")
        if stop_reason == "agent_timeout":
            # Masked by compose whatever skycap captured (Harbor's sibling: not retried).
            return TrialOutcome(
                trajectory_id=trajectory_id,
                samples=finished.samples,
                stop_reason=stop_reason,
                unbridged_calls=finished.unbridged_calls,
            )
        if finished.status != "finished":
            _log(
                f"Trajectory {trajectory_id}: skycap status {finished.status!r}, not training on it"
            )
            return TrialOutcome(trajectory_id=trajectory_id, stop_reason="error")
        if not any(split(sample) is not None for sample in finished.samples):
            _log(f"Trajectory {trajectory_id}: skycap captured no trainable tokens")
            return TrialOutcome(trajectory_id=trajectory_id, stop_reason="error")
        filtered = stop_reason == "context_length" and self.generator_cfg.apply_overlong_filtering
        if (
            self._routed_experts
            and not filtered
            and any(
                (row := split(sample)) is not None and row.routes is None
                for sample in finished.samples
            )
        ):
            _log(f"Trajectory {trajectory_id}: a trained path has no routed experts")
            return TrialOutcome(
                trajectory_id=trajectory_id, stop_reason="error", missing_routes=True
            )
        return TrialOutcome(
            trajectory_id=trajectory_id,
            samples=finished.samples,
            reward=reward,
            stop_reason=stop_reason,
            unbridged_calls=finished.unbridged_calls,
        )


def _log(message: str, *, warning=True) -> None:
    try:
        from loguru import logger
    except ImportError:
        import logging

        logger = logging.getLogger(__name__)
    (logger.warning if warning else logger.info)(message)


class _NoProgress:
    def update(self, n: int = 1) -> None:
        pass

    def close(self) -> None:
        pass


def _progress(disable: bool, total: int) -> Any:
    try:
        from tqdm import tqdm
    except ImportError:
        return _NoProgress()
    return tqdm(
        disable=disable,
        total=total,
        desc="Generating Trajectories",
        miniters=max(1, total // 10),
        mininterval=5,
    )


# --------------------------------------------------------------------------- dataset


class ChamberTaskDataset:
    """Chamber tasks as SkyRL prompts, row for row like SkyRL's `HarborTaskDataset`.

    `data_files` are task dirs (or dirs of them: any dir with a `task.toml`), `.jsonl`
    files or `.parquet` files (`pyarrow`, imported only then) with `prompt` (the task dir),
    `data_source`, `env_class` and `extra_info` (`{"task_dir", "seed"}`) columns, as
    `examples/rl_skyrl/prepare_chamber_dataset.py` writes them."""

    def __init__(self, data_files: Sequence[str] | str) -> None:
        self.data_files = [data_files] if isinstance(data_files, str) else list(data_files)
        self.rows = self._load()

    def _load(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for source in self.data_files:
            path = Path(source).expanduser()
            if path.is_dir():
                tasks = (
                    [path]
                    if (path / "task.toml").is_file()
                    else sorted(p for p in path.iterdir() if (p / "task.toml").is_file())
                )
                rows += [task_row(t, data_source=t.parent.name) for t in tasks]
            elif path.suffix == ".jsonl":
                rows += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            elif path.suffix == ".parquet":
                import pyarrow.parquet as pq

                rows += pq.read_table(path).to_pylist()
            else:
                raise ValueError(f"not a task dir, .jsonl or .parquet file: {source}")
        return rows

    def validate_prefetch(self):
        for row in self:
            info = row["env_extras"]["extra_info"]
            if info.get("task_dir") or not info.get("dataset") or not info.get("task_id"):
                raise ValueError("remote prefetch requires dataset and task_id, not task_dir")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        info = row.get("extra_info") or {}
        if isinstance(info, str):
            info = json.loads(info)
        return {
            "prompt": str(row["prompt"]),
            "env_class": row.get("env_class") or "chamber",
            "env_extras": {"data_source": row.get("data_source"), "extra_info": dict(info)},
            "uid": str(index),
        }

    def __iter__(self) -> Any:
        for index in range(len(self)):
            yield self[index]

    def collate_fn(self, item_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return item_list


def task_row(task_dir: str | Path, *, seed: int = 0, data_source: str | None = None) -> dict:
    """One dataset row for a Chamber task at `seed`."""
    task = str(Path(task_dir).resolve())
    return {
        "prompt": task,
        "data_source": data_source or Path(task).parent.name,
        "env_class": "chamber",
        "extra_info": {"task_dir": task, "seed": int(seed)},
    }


__all__ = [
    "ChamberSkycapConfig",
    "ChamberSkycapGenerator",
    "ChamberTaskDataset",
    "SkycapEpisode",
    "SkyrlHooks",
    "apply_verdict",
    "bound_history_images",
    "count_images",
    "parse_skycap_action",
    "post_json",
    "run_skycap_episode",
    "task_row",
    "world_broken",
]
