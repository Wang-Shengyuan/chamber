"""Drop-in glue for veRL-style agent loops and GRPO trainers (no veRL import).

* `to_agent_loop_output(traj)` maps a `RolloutTrajectory` onto veRL's `AgentLoopOutput`
  fields: `prompt_ids` (the first observation's tokens), `response_ids` (every later
  token: sampled action tokens *and* interleaved observation tokens), `response_mask`
  (1 only on sampled tokens), `response_logprobs`, `multi_modal_data`, `reward_score`,
  `num_turns`, `metrics`, and `extra_fields` (turn rewards, reward breakdown, policy
  versions for staleness-aware losses).
* `ChamberVerlAgentLoop.run(sampling_params, **kwargs)` follows `AgentLoopBase.run()`:
  the dataset row's `task_dir` / `seed` (plus optional `group_id`) select the world; the
  episode runs on Chamber's `AsyncRolloutPool`; the result is an `AgentLoopOutput`.
  Register it in veRL with a thin subclass of `AgentLoopBase` that delegates to it.
* `ChamberRemoteVerlAgentLoop` uses a registry identity and a trainer-side capture
  route to run the same interface without a simulator on the training host.
* `GrpoStepRunner` collects `GrpoGroupRequest`s and attaches group-relative advantages
  (`compute_grpo_advantages`: `(r - mean_g) / (std_g + eps)`, Dr.GRPO-style mean-only
  when `scale="none"`).
* `AsyncGrpoPipeline` (AReaL / slime-style one-step-off-policy loop): a background task
  collects the GRPO batches of steps `k+1 .. k+prefetch_steps` while the trainer runs
  backward + optimizer on batch `k`; then the new weights are hot-reloaded into the
  policy (`AsyncRolloutPool.reload_weights`) without restarting any simulator. Batches
  carry their policy versions, so the trainer sees exactly how off-policy each one is.
* `export_verl_records` / `export_verl_parquet` write `AgentLoopOutput` rows (plus GRPO
  advantages) as `.jsonl` / `.parquet` (needs `pyarrow`) for veRL's offline data path.
"""

import asyncio
import contextlib
import inspect
import json
import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from chamber.rollout.protocol import (
    GrpoGroupRequest,
    RolloutRequest,
    RolloutTrajectory,
    finite_rewards,
    reward_flags,
)
from chamber.rollout.scheduler import AsyncRolloutPool


@dataclass
class AgentLoopOutput:
    """Field-compatible with `verl.experimental.agent_loop.AgentLoopOutput`."""

    prompt_ids: list[int]
    response_ids: list[int]
    response_mask: list[int]
    response_logprobs: list[float] | None = None
    multi_modal_data: dict[str, Any] = field(default_factory=dict)
    reward_score: float | None = None
    num_turns: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)
    extra_fields: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _reward_status(traj: RolloutTrajectory) -> tuple[bool, bool]:
    """Recheck at consumption, including trajectories from older or external workers."""
    valid, trainable = reward_flags(
        traj.native_scores,
        traj.reward_breakdown,
        traj.reset_info,
        *(t.info for t in traj.turns),
    )
    valid = (
        traj.error is None
        and traj.reward_valid
        and valid
        and finite_rewards(
            (traj.episode_reward, *traj.reward_breakdown.values(), *traj.turn_rewards)
        )
    )
    return valid, valid and trainable and traj.trainable


def _trainable(traj: RolloutTrajectory) -> bool:
    return _reward_status(traj)[1]


def to_agent_loop_output(traj: RolloutTrajectory) -> AgentLoopOutput:
    valid, trainable = _reward_status(traj)
    first = traj.turns[0] if traj.turns else None
    n_prompt = len(first.prompt_ids) if first is not None else 0
    timing = traj.timing
    return AgentLoopOutput(
        prompt_ids=traj.input_ids[:n_prompt],
        response_ids=traj.input_ids[n_prompt:],
        response_mask=traj.assistant_loss_mask[n_prompt:]
        if trainable
        else [0] * (len(traj.input_ids) - n_prompt),
        response_logprobs=traj.logprobs[n_prompt:],
        multi_modal_data={"turns": traj.multi_modal_data},
        reward_score=traj.episode_reward if trainable else None,
        num_turns=traj.num_turns,
        metrics={
            "generate_sequences": timing.policy_infer_sec,
            "tool_calls": timing.sim_step_sec,
            "reset": timing.reset_sec,
            "verify": timing.verify_sec,
            "boot": timing.boot_sec,
        },
        extra_fields={
            "turn_rewards": list(traj.turn_rewards) if valid else [],
            "reward_breakdown": dict(traj.reward_breakdown) if valid else {},
            "success": valid and traj.success,
            "policy_versions": list(traj.policy_versions),
            "session_id": traj.request.session_id,
            "group_id": traj.request.group_id,
            "error": traj.error,
            "error_kind": traj.error_kind or (None if valid else "infra_error"),
            "error_type": traj.error_type,
            "reward_valid": valid,
            "trainable": trainable,
            **(
                {"turn_reasoning": [t.info.get("reasoning", "") for t in traj.turns]}
                if any(t.info.get("reasoning") for t in traj.turns)
                else {}
            ),
            **(
                {"turn_texts": [t.info.get("policy_text", "") for t in traj.turns]}
                if any(t.info.get("policy_text") for t in traj.turns)
                else {}
            ),
        },
    )


class ChamberVerlAgentLoop:
    """`AgentLoopBase.run()`-shaped entry point backed by an `AsyncRolloutPool`."""

    def __init__(self, pool: AsyncRolloutPool, *, default_task_dir: str | None = None) -> None:
        self.pool = pool
        self.default_task_dir = default_task_dir

    async def run(
        self, sampling_params: Mapping[str, Any] | None = None, **kwargs: Any
    ) -> AgentLoopOutput:
        task_dir = kwargs.get("task_dir") or self.default_task_dir
        if task_dir is None:
            raise ValueError(
                "ChamberVerlAgentLoop.run needs task_dir (dataset column or default_task_dir)"
            )
        metadata = {
            k: v
            for k, v in kwargs.items()
            if k not in {"task_dir", "seed", "group_id", "prompt_id"}
        }
        if sampling_params:
            metadata["sampling_params"] = dict(sampling_params)
        req = RolloutRequest(
            task_dir=task_dir,
            seed=int(kwargs.get("seed", 0)),
            prompt_id=str(kwargs.get("prompt_id", "")),
            group_id=kwargs.get("group_id"),
            metadata=metadata,
        )
        [traj] = await self.pool.run([req])
        return to_agent_loop_output(traj)


class ChamberRemoteVerlAgentLoop:
    """Run a registered world via HTTP. Capture stays on the training host.

    Pass a unique policy_base_url per concurrent trajectory to run(). The optional
    sync or async capture(url) returns token fields for that route after verification.
    Without capture, token arrays are empty and the output is for scoring only.
    """

    def __init__(
        self,
        config,
        *,
        model_name: str,
        policy_base_url: str | None = None,
        api_key: str | None = None,
        capture: Callable[[str], Any] | None = None,
    ) -> None:
        from chamber.rollout.episode import EpisodeConfig
        from chamber.rollout.remote import RemoteClient

        self.client = RemoteClient(EpisodeConfig.from_mapping(config))
        self.model_name = model_name
        self.policy_base_url = policy_base_url
        self.api_key = api_key
        self.capture = capture

    async def run(
        self, sampling_params: Mapping[str, Any] | None = None, **kwargs: Any
    ) -> AgentLoopOutput:
        route = kwargs.get("policy_base_url") or self.policy_base_url
        if not route:
            raise ValueError("a reachable policy_base_url is required")
        dataset, task_id = kwargs.get("dataset"), kwargs.get("task_id")
        task_dir = kwargs.get("task_dir")
        if not task_dir and not (dataset and task_id):
            raise ValueError("provide dataset and task_id or task_dir")
        request = RolloutRequest(
            task_dir=task_dir or task_id,
            seed=int(kwargs.get("seed", 0)),
            group_id=kwargs.get("group_id"),
            metadata={
                k: kwargs[k] for k in ("dataset", "task_id", "request_id", "attempt") if k in kwargs
            },
        )
        ep = await self.client.run_episode(
            request,
            route,
            self.model_name,
            self.api_key,
            kwargs.get("cache_salt"),
            sampling_params=sampling_params,
        )
        tokens = {}
        if self.capture is not None:
            tokens = self.capture(route)
            if inspect.isawaitable(tokens):
                tokens = await tokens
        output = AgentLoopOutput(
            prompt_ids=tokens.get("prompt_ids", []),
            response_ids=tokens.get("response_ids", []),
            response_mask=tokens.get("response_mask", []),
            response_logprobs=tokens.get("response_logprobs"),
            multi_modal_data=tokens.get("multi_modal_data", {}),
            reward_score=ep.reward if ep.reward_valid and ep.trainable else None,
            num_turns=ep.turns,
            metrics={
                "generate_sequences": ep.policy_sec,
                "tool_calls": ep.sim_step_sec,
                "reset": ep.reset_sec,
                "verify": ep.verify_sec,
                "sim_steps": ep.sim_steps,
                "format_errors": ep.format_errors,
            },
            extra_fields={
                **ep.metrics(),
                "reward_breakdown": ep.breakdown,
                "success": ep.success,
                "stop_reason": ep.stop_reason,
                "session_id": request.session_id,
                "group_id": request.group_id,
                "error": None,
            },
        )
        if len(output.response_mask) != len(output.response_ids) or (
            output.response_logprobs is not None
            and len(output.response_logprobs) != len(output.response_ids)
        ):
            raise ValueError("captured response masks and logprobs must align with response_ids")
        if not ep.reward_valid or not ep.trainable:
            output.response_mask = [0] * len(output.response_ids)
        return output


def compute_grpo_advantages(
    rewards: Sequence[float],
    group_ids: Sequence[str],
    *,
    scale: Literal["std", "none"] = "std",
    eps: float = 1e-6,
) -> list[float]:
    """Group-relative advantages: each reward minus its group's mean (over the group std)."""
    if len(rewards) != len(group_ids):
        raise ValueError("rewards and group_ids must have the same length")
    if not finite_rewards(rewards):
        raise ValueError("GRPO rewards must be finite")
    groups: dict[str, list[float]] = {}
    for r, g in zip(rewards, group_ids, strict=True):
        groups.setdefault(g, []).append(float(r))
    moments = {}
    for g, rs in groups.items():
        mean = sum(rs) / len(rs)
        std = math.sqrt(sum((r - mean) ** 2 for r in rs) / len(rs))
        moments[g] = (mean, std)
    out = []
    for r, g in zip(rewards, group_ids, strict=True):
        mean, std = moments[g]
        out.append((r - mean) / (std + eps) if scale == "std" else r - mean)
    return out


def compute_turn_advantages(
    trajectories: Sequence[RolloutTrajectory], *, gamma: float = 1.0, eps: float = 1e-6
) -> list[list[float]]:
    """VAGEN-style turn-level advantages from dense `turn_rewards`.

    The return-to-go of turn `t` is normalized against the same turn of the other
    siblings in its GRPO group (they start from the identical `(task, seed)`).
    Invalid episodes retain an empty row and contribute to no group's moments.
    """
    rtg: list[list[float]] = []
    for traj in trajectories:
        if not _trainable(traj):
            rtg.append([])
            continue
        acc, out = 0.0, []
        for r in reversed(traj.turn_rewards):
            acc = r + gamma * acc
            out.append(acc)
        rtg.append(out[::-1])
    keyed: dict[tuple[str, int], list[float]] = {}
    for traj, rs in zip(trajectories, rtg, strict=True):
        for t, r in enumerate(rs):
            keyed.setdefault((traj.request.group_id or traj.request.session_id, t), []).append(r)
    moments = {}
    for k, rs in keyed.items():
        mean = sum(rs) / len(rs)
        moments[k] = (mean, math.sqrt(sum((r - mean) ** 2 for r in rs) / len(rs)))
    result = []
    for traj, rs in zip(trajectories, rtg, strict=True):
        gid = traj.request.group_id or traj.request.session_id
        result.append(
            [(r - moments[gid, t][0]) / (moments[gid, t][1] + eps) for t, r in enumerate(rs)]
        )
    return result


@dataclass
class GrpoSample:
    trajectory: RolloutTrajectory
    advantage: float


@dataclass
class GrpoBatch:
    samples: list[GrpoSample]
    groups: int
    mean_reward: float
    success_rate: float
    policy_versions: list[str]

    @property
    def trajectories(self) -> list[RolloutTrajectory]:
        return [s.trajectory for s in self.samples]


class GrpoStepRunner:
    """Collect whole GRPO groups from the pool and attach group-relative advantages."""

    def __init__(self, pool: AsyncRolloutPool, *, scale: Literal["std", "none"] = "std") -> None:
        self.pool = pool
        self.scale: Literal["std", "none"] = scale

    @staticmethod
    def build_batch(
        groups: Iterable[Sequence[RolloutTrajectory]], *, scale: Literal["std", "none"] = "std"
    ) -> GrpoBatch:
        trajs = [t for g in groups for t in g if _trainable(t)]
        gids = [t.request.group_id or t.request.session_id for t in trajs]
        adv = compute_grpo_advantages([t.episode_reward for t in trajs], gids, scale=scale)
        versions = sorted({v for t in trajs for v in t.policy_versions})
        n = len(trajs)
        return GrpoBatch(
            samples=[GrpoSample(t, a) for t, a in zip(trajs, adv, strict=True)],
            groups=len(set(gids)),
            mean_reward=sum(t.episode_reward for t in trajs) / n if n else 0.0,
            success_rate=sum(t.success for t in trajs) / n if n else 0.0,
            policy_versions=versions,
        )

    async def collect(self, groups: Sequence[GrpoGroupRequest]) -> GrpoBatch:
        done = [g async for g in self.pool.stream_groups(groups)]
        return self.build_batch(done, scale=self.scale)


# --------------------------------------------------------------------------- async pipeline

GroupSource = Callable[[int], Sequence[GrpoGroupRequest]]
# `train_step(batch, step)` -> `(version, state_ref)` to hot-reload, or None (no reload).
TrainStep = Callable[[GrpoBatch, int], Any]


@dataclass
class PipelineStep:
    step: int
    groups: int
    samples: int
    mean_reward: float
    success_rate: float
    policy_versions: list[str]
    staleness: int
    wait_sec: float
    train_sec: float
    reload_sec: float
    reloaded_to: str | None

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class PipelineReport:
    steps: list[PipelineStep]
    wall_sec: float
    train_sec: float
    wait_sec: float
    worker_boots: int
    worker_restarts: int

    @property
    def overlap_fraction(self) -> float:
        """Share of the trainer's time that rollout collection was hidden behind."""
        busy = self.train_sec + self.wait_sec
        return round(self.train_sec / busy, 4) if busy > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": [s.to_dict() for s in self.steps],
            "wall_sec": round(self.wall_sec, 4),
            "train_sec": round(self.train_sec, 4),
            "wait_sec": round(self.wait_sec, 4),
            "overlap_fraction": self.overlap_fraction,
            "worker_boots": self.worker_boots,
            "worker_restarts": self.worker_restarts,
        }


class AsyncGrpoPipeline:
    """Overlap rollout collection of the next steps with training on the current one.

    `groups(step)` returns the GRPO groups of RL step `step`. A producer task collects up to
    `prefetch_steps` steps ahead of the trainer (so a batch is at most `prefetch_steps`
    reloads off-policy;
    set `AsyncRolloutPool(max_staleness=...)` to also filter individual trajectories).
    `train_step(batch, step)` may be sync (it then runs in a thread, so rollouts keep
    going) or async; it returns `(version, state_ref)` to hot-reload, or None.
    `sleep_policy_during_train=True` offloads a `SleepablePolicy` while training (for a
    collocated policy that shares the trainer's GPU; collection pauses meanwhile).
    """

    def __init__(
        self,
        pool: AsyncRolloutPool,
        groups: GroupSource,
        *,
        prefetch_steps: int = 1,
        scale: Literal["std", "none"] = "std",
        sleep_policy_during_train: bool = False,
    ) -> None:
        if prefetch_steps < 0:
            raise ValueError(f"prefetch_steps must be >= 0, got {prefetch_steps}")
        self.pool = pool
        self.groups = groups
        self.prefetch_steps = prefetch_steps
        self.runner = GrpoStepRunner(pool, scale=scale)
        self.sleep_policy_during_train = sleep_policy_during_train

    async def _train(self, train_step: TrainStep, batch: GrpoBatch, step: int) -> Any:
        if inspect.iscoroutinefunction(train_step):
            return await train_step(batch, step)
        result = await asyncio.to_thread(train_step, batch, step)
        return await result if inspect.isawaitable(result) else result

    async def run(self, train_step: TrainStep, *, steps: int) -> PipelineReport:
        """Run `steps` RL steps; returns per-step timing, rewards and versions."""
        await self.pool.start()
        queue: asyncio.Queue[tuple[int, GrpoBatch]] = asyncio.Queue()
        # Step k is collected only once step k - 1 - prefetch_steps has been trained (and its
        # weights reloaded): collection runs at most `prefetch_steps` steps ahead.
        trained = asyncio.Condition()
        progress = {"trained": 0}

        async def produce() -> None:
            for k in range(steps):
                async with trained:
                    await trained.wait_for(
                        lambda k=k: k - progress["trained"] <= self.prefetch_steps
                    )
                batch = await self.runner.collect(self.groups(k))
                await queue.put((k, batch))

        producer = asyncio.create_task(produce(), name="chamber-grpo-producer")
        records: list[PipelineStep] = []
        t_start = time.monotonic()
        try:
            for _ in range(steps):
                t0 = time.monotonic()
                getter = asyncio.ensure_future(queue.get())
                done, _ = await asyncio.wait(
                    {getter, producer}, return_when=asyncio.FIRST_COMPLETED
                )
                if getter not in done:
                    getter.cancel()
                    producer.result()  # Re-raise the producer's error.
                    raise RuntimeError("rollout producer ended early")
                k, batch = getter.result()
                wait = time.monotonic() - t0
                if self.sleep_policy_during_train:
                    await self.pool.sleep_policy()
                t1 = time.monotonic()
                try:
                    update = await self._train(train_step, batch, k)
                finally:
                    if self.sleep_policy_during_train:
                        await self.pool.wake_policy()
                train = time.monotonic() - t1
                reload_sec, reloaded = 0.0, None
                if update is not None:
                    version, state_ref = update
                    reload_sec = await self.pool.reload_weights(str(version), state_ref)
                    reloaded = str(version)
                async with trained:
                    progress["trained"] += 1
                    trained.notify_all()
                records.append(
                    PipelineStep(
                        step=k,
                        groups=batch.groups,
                        samples=len(batch.samples),
                        mean_reward=batch.mean_reward,
                        success_rate=batch.success_rate,
                        policy_versions=batch.policy_versions,
                        staleness=max((s.trajectory.staleness for s in batch.samples), default=0),
                        wait_sec=wait,
                        train_sec=train,
                        reload_sec=reload_sec,
                        reloaded_to=reloaded,
                    )
                )
        finally:
            if not producer.done():
                producer.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await producer
        summary = self.pool.worlds.summary()
        return PipelineReport(
            steps=records,
            wall_sec=time.monotonic() - t_start,
            train_sec=sum(r.train_sec for r in records),
            wait_sec=sum(r.wait_sec for r in records),
            worker_boots=int(summary.get("boots", 0)),
            worker_restarts=int(summary.get("restarts", 0)),
        )


# --------------------------------------------------------------------------- export


def _jsonable(value: Any) -> Any:
    if hasattr(value, "tolist") and hasattr(value, "shape"):
        return {"shape": list(value.shape), "dtype": str(getattr(value, "dtype", ""))}
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, bytes):
        return {"bytes": len(value)}
    return value


def verl_records(
    items: "GrpoBatch | Iterable[RolloutTrajectory]",
) -> list[dict[str, Any]]:
    """`AgentLoopOutput` dicts (images as shapes), with `advantage` for a `GrpoBatch`."""
    if isinstance(items, GrpoBatch):
        pairs = [(s.trajectory, s.advantage) for s in items.samples]
    else:
        pairs = [(t, None) for t in items]
    rows = []
    for traj, advantage in pairs:
        if not _trainable(traj):
            continue
        row = _jsonable(to_agent_loop_output(traj).as_dict())
        row["extra_fields"]["staleness"] = traj.staleness
        row["extra_fields"]["min_policy_version_id"] = traj.min_policy_version_id
        if advantage is not None:
            row["advantage"] = advantage
        rows.append(row)
    return rows


def export_verl_records(items: "GrpoBatch | Iterable[RolloutTrajectory]", path: str | Path) -> Path:
    """Write one `AgentLoopOutput` JSON object per line; returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in verl_records(items):
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
    return path


def export_verl_parquet(items: "GrpoBatch | Iterable[RolloutTrajectory]", path: str | Path) -> Path:
    """Write the records as Parquet (nested columns; `ImportError` without `pyarrow`)."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("export_verl_parquet needs pyarrow (pip install pyarrow)") from exc
    rows = verl_records(items)
    for row in rows:  # Free-form dicts as JSON strings: one stable Parquet schema.
        for key in ("multi_modal_data", "metrics", "extra_fields"):
            row[key] = json.dumps(row[key], separators=(",", ":"))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


__all__ = [
    "AgentLoopOutput",
    "AsyncGrpoPipeline",
    "ChamberRemoteVerlAgentLoop",
    "ChamberVerlAgentLoop",
    "GrpoBatch",
    "GrpoSample",
    "GrpoStepRunner",
    "PipelineReport",
    "PipelineStep",
    "compute_grpo_advantages",
    "compute_turn_advantages",
    "export_verl_parquet",
    "export_verl_records",
    "to_agent_loop_output",
    "verl_records",
]
