"""Bounded staleness, sleep / wake, the overlapped `AsyncGrpoPipeline` and veRL exports."""

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from chamber.rollout.policies import RandomActionPolicy
from chamber.rollout.protocol import (
    GrpoGroupRequest,
    ModeViolationError,
    SleepablePolicy,
)
from chamber.rollout.scheduler import AsyncRolloutPool, RolloutBenchmarkStats
from chamber.rollout.verl_adapter import (
    AsyncGrpoPipeline,
    GrpoStepRunner,
    export_verl_parquet,
    export_verl_records,
)
from tests.unit.test_rollout_pool import FakePolicy, FakeWorld, make_pool, requests


class SleepyPolicy(FakePolicy):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[str] = []
        self.asleep = False

    async def infer_batch(self, requests: Any, *, routing_key: str | None = None) -> list:
        assert not self.asleep, "inference on a sleeping policy"
        return await super().infer_batch(requests, routing_key=routing_key)

    async def sleep(self, level: int = 1) -> None:
        self.events.append(f"sleep{level}")
        self.asleep = True

    async def wake_up(self) -> None:
        self.events.append("wake")
        self.asleep = False


def slow_pool(size: int, slow: frozenset[int] = frozenset(), delay_s: float = 0.002) -> Any:
    return make_pool(
        "rl",
        size=size,
        factory=lambda s, lease, wid: FakeWorld(wid, delay_s=delay_s, slow_seeds=slow),
    )


# --------------------------------------------------------------------------- versions


def test_turns_carry_monotonic_policy_version_ids() -> None:
    async def main() -> None:
        async with AsyncRolloutPool(slow_pool(2), FakePolicy(), max_turns=2) as rollout:
            assert (rollout.policy_version, rollout.policy_version_id) == ("v0", 0)
            [a] = await rollout.run(requests(1))
            await rollout.reload_weights("v1", 0.5)
            await rollout.reload_weights("v2", 1.0)
            [b] = await rollout.run(requests(1))
            assert rollout.policy_version_id == 2 and rollout.policy_version == "v2"
        assert [t.policy_version_id for t in a.turns] == [0, 0] and a.staleness == 0
        assert (b.min_policy_version_id, b.max_policy_version_id, b.staleness) == (2, 2, 0)
        assert b.staleness_at(5) == 3

    asyncio.run(main())


def test_max_staleness_drops_long_tail_episodes_that_span_reloads() -> None:
    """AReaL's max_head_offpolicyness: a slow episode sampled 3 reloads ago is dropped."""

    async def main(drop: bool) -> tuple[list, dict]:
        pool = slow_pool(4, slow=frozenset({0}), delay_s=0.01)  # Seed 0: 0.2 s per turn.
        rollout = AsyncRolloutPool(
            pool, FakePolicy(), max_turns=4, max_staleness=1, drop_stale=drop
        )
        async with rollout:

            async def trainer() -> None:
                await asyncio.sleep(0.15)
                for v in range(1, 4):
                    await rollout.reload_weights(f"v{v}", 0.0)

            reload = asyncio.create_task(trainer())
            trajs = await rollout.run(requests(4))
            await reload
            return trajs, rollout.summary()["staleness"]

    kept, stats = asyncio.run(main(drop=True))
    assert sorted(t.request.seed for t in kept) == [1, 2, 3]
    assert all(t.staleness <= 1 and not t.stale for t in kept)
    assert stats == {"max_staleness": 1, "flagged_stale": 1, "dropped_stale": 1,
                     "max_staleness_seen": 3}  # fmt: skip
    flagged, stats = asyncio.run(main(drop=False))
    [stale] = [t for t in flagged if t.request.seed == 0]
    assert len(flagged) == 4 and stale.stale and stale.staleness == 3
    assert stats["dropped_stale"] == 0 and stats["flagged_stale"] == 1
    bench = RolloutBenchmarkStats.from_run("s", flagged, wall_sec=1.0, mode="rl", dropped_stale=1)
    assert (bench.dropped_stale, bench.max_staleness_seen) == (1, 3)


def test_stale_siblings_leave_their_grpo_group_without_blocking_it() -> None:
    async def main() -> list:
        pool = slow_pool(4, slow=frozenset({7}), delay_s=0.01)
        rollout = AsyncRolloutPool(pool, FakePolicy(), max_turns=4, max_staleness=0)
        groups = [GrpoGroupRequest("t", seed=7, group_size=2), GrpoGroupRequest("t", 1, 2)]
        async with rollout:

            async def trainer() -> None:
                await asyncio.sleep(0.1)
                await rollout.reload_weights("v1", 0.0)

            task = asyncio.create_task(trainer())
            done = [g async for g in rollout.stream_groups(groups)]
            await task
        return done

    done = asyncio.run(main())
    assert [len(g) for g in done] == [2]  # The seed-7 group was entirely stale.
    assert done[0][0].request.seed == 1


# --------------------------------------------------------------------------- sleep / wake


def test_sleep_offloads_between_batches_and_queued_turns_wait_for_wake() -> None:
    async def main() -> None:
        policy = SleepyPolicy()
        assert isinstance(policy, SleepablePolicy)
        async with AsyncRolloutPool(slow_pool(2), policy, max_turns=3) as rollout:
            assert await rollout.sleep_policy(level=2) >= 0.0
            assert rollout.batcher.asleep and await rollout.sleep_policy() == 0.0  # idempotent
            run = asyncio.create_task(rollout.run(requests(2)))
            await asyncio.sleep(0.05)
            assert not run.done() and rollout.batcher.stats.batches == 0
            await rollout.wake_policy()
            trajs = await run
            stats = rollout.summary()["batcher"]
        assert all(t.error is None and t.num_turns == 3 for t in trajs)
        assert policy.events == ["sleep2", "wake"]
        assert stats["sleeps"] == 1 and stats["asleep_sec"] >= 0.04

    asyncio.run(main())


def test_sleep_needs_a_sleepable_policy() -> None:
    async def main() -> None:
        async with AsyncRolloutPool(slow_pool(1), FakePolicy()) as rollout:
            with pytest.raises(TypeError, match="SleepablePolicy"):
                await rollout.sleep_policy()

    asyncio.run(main())
    assert isinstance(RandomActionPolicy(3), SleepablePolicy)


# --------------------------------------------------------------------------- pipeline


def _groups(step: int) -> list[GrpoGroupRequest]:
    return [GrpoGroupRequest("t", seed=step * 10 + g, group_size=4) for g in range(2)]


def test_async_grpo_pipeline_overlaps_collection_with_training() -> None:
    """Collection of step k+1 runs while the (blocking, threaded) trainer works on step k."""
    train_s = 0.12

    def train_step(batch: Any, step: int) -> tuple[str, float]:
        time.sleep(train_s)  # A blocking backward + optimizer step: runs in a thread.
        assert len(batch.samples) == 8 and batch.groups == 2
        return f"v{step + 1}", 1.0

    async def run(prefetch: int) -> Any:
        pool = slow_pool(8, delay_s=0.02)  # One step's collection: 4 turns x ~20 ms.
        rollout = AsyncRolloutPool(pool, FakePolicy(), max_turns=4)
        async with rollout:
            report = await AsyncGrpoPipeline(rollout, _groups, prefetch_steps=prefetch).run(
                train_step, steps=4
            )
            batcher = rollout.batcher.stats
        return report, pool, batcher

    overlapped, pool, batcher = asyncio.run(run(1))
    serial, _, _ = asyncio.run(run(0))
    assert [s.step for s in overlapped.steps] == [0, 1, 2, 3]
    assert [s.reloaded_to for s in overlapped.steps] == ["v1", "v2", "v3", "v4"]
    assert batcher.reloads == 4 and pool.counters.boots == 8 and pool.counters.restarts == 0
    assert overlapped.worker_boots == 8 and overlapped.worker_restarts == 0
    # Collection hides behind training: the trainer waits less than the serial loop does.
    assert sum(s.wait_sec for s in overlapped.steps[1:]) < sum(s.wait_sec for s in serial.steps[1:])
    assert overlapped.wall_sec < serial.wall_sec
    # One-step-off-policy at most; prefetch 0 is strictly on-policy.
    for s in overlapped.steps:
        assert set(s.policy_versions) <= {f"v{s.step - 1}", f"v{s.step}"} | (
            {"v0"} if s.step <= 1 else set()
        )
    assert [s.policy_versions for s in serial.steps] == [["v0"], ["v1"], ["v2"], ["v3"]]
    assert overlapped.overlap_fraction > serial.overlap_fraction


def test_pipeline_supports_async_trainers_no_reload_and_sleep_during_train() -> None:
    async def main() -> None:
        policy = SleepyPolicy()
        rollout = AsyncRolloutPool(slow_pool(4), policy, max_turns=2)
        seen: list[bool] = []

        async def train_step(batch: Any, step: int) -> None:
            seen.append(policy.asleep)
            return None

        async with rollout:
            pipe = AsyncGrpoPipeline(
                rollout, _groups, prefetch_steps=0, sleep_policy_during_train=True
            )
            report = await pipe.run(train_step, steps=2)
        assert seen == [True, True] and policy.events == ["sleep1", "wake"] * 2
        assert [s.reloaded_to for s in report.steps] == [None, None]
        assert rollout.policy_version_id == 0

    asyncio.run(main())


def test_pipeline_surfaces_trainer_errors_and_eval_forbids_reloads() -> None:
    def boom(batch: Any, step: int) -> None:
        raise RuntimeError("nan loss")

    async def main() -> None:
        async with AsyncRolloutPool(slow_pool(2), FakePolicy(), max_turns=1) as rollout:
            with pytest.raises(RuntimeError, match="nan loss"):
                await AsyncGrpoPipeline(rollout, _groups).run(boom, steps=3)
        async with AsyncRolloutPool(make_pool("eval", size=2), FakePolicy(), max_turns=1) as ev:
            with pytest.raises(ModeViolationError):
                await AsyncGrpoPipeline(ev, _groups).run(lambda b, s: ("v1", 1.0), steps=1)

    asyncio.run(main())


# --------------------------------------------------------------------------- export


def test_export_verl_records_jsonl_and_parquet(tmp_path: Path) -> None:
    async def main() -> Any:
        async with AsyncRolloutPool(slow_pool(4), FakePolicy(), max_turns=2) as rollout:
            return await GrpoStepRunner(rollout).collect(_groups(0))

    batch = asyncio.run(main())
    batch.samples[0].trajectory.multi_modal_data[0]["cam"] = np.zeros((4, 4, 3), np.uint8)
    path = export_verl_records(batch, tmp_path / "out" / "verl.jsonl")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 8
    row = rows[0]
    assert set(row) >= {"prompt_ids", "response_ids", "response_mask", "response_logprobs",
                        "reward_score", "num_turns", "advantage", "extra_fields"}  # fmt: skip
    assert len(row["response_ids"]) == len(row["response_mask"]) == len(row["response_logprobs"])
    assert row["extra_fields"]["staleness"] == 0 and row["extra_fields"]["group_id"]
    assert row["multi_modal_data"]["turns"][0]["cam"] == {"shape": [4, 4, 3], "dtype": "uint8"}
    assert sum(r["advantage"] for r in rows) == pytest.approx(0.0, abs=1e-6)
    plain = export_verl_records(batch.trajectories, tmp_path / "plain.jsonl")
    assert "advantage" not in json.loads(plain.read_text().splitlines()[0])
    try:
        import pyarrow.parquet as pq
    except ImportError:
        with pytest.raises(ImportError, match="pyarrow"):
            export_verl_parquet(batch, tmp_path / "verl.parquet")
    else:
        table = pq.read_table(export_verl_parquet(batch, tmp_path / "verl.parquet"))
        assert table.num_rows == 8 and "advantage" in table.column_names
