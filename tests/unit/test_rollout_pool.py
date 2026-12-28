"""`chamber.rollout`: the unified eval/RL rollout kernel (no simulator, no GPU needed)."""

import asyncio
import json
import os
import re
import signal
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from chamber.gpu.pool import GpuDevice, GpuLease, GpuPool
from chamber.rollout.adapters.worker import AdapterHandler
from chamber.rollout.protocol import (
    GrpoGroupRequest,
    ModeViolationError,
    PolicyClient,
    PolicyError,
    PolicyRequest,
    PolicyResponse,
    RolloutError,
    RolloutRequest,
    RolloutTrajectory,
    StepResult,
    TrajectoryError,
    TurnRecord,
    VerifyResult,
    WorkerCapabilities,
    WorldWorker,
)
from chamber.rollout.scheduler import (
    AsyncRolloutPool,
    MicroBatcher,
    RolloutBenchmarkStats,
    breaks_world,
    sticky_batches,
)
from chamber.rollout.verl_adapter import (
    ChamberVerlAgentLoop,
    GrpoStepRunner,
    compute_grpo_advantages,
    compute_turn_advantages,
    to_agent_loop_output,
    verl_records,
)
from chamber.rollout.warm_pool import (
    MultiTaskWorldPool,
    WarmWorldPool,
    WorkerSpec,
    packing_plan,
    subprocess_worker_factory,
)
from chamber.rollout.wire import (
    SubprocessWorldWorker,
    WorkerCallError,
    WorkerCrashedError,
    decode,
    encode,
    pack_frame,
)

REPO = Path(__file__).resolve().parents[2]
ROLLOUT_SRC = REPO / "src" / "chamber" / "rollout"
TASK = REPO / "benchmarks" / "maniskill3" / "pick-cube"  # chamber/0.4: vram from the engine


# --------------------------------------------------------------------------- fakes


class FakeWorld:
    """A 1-D reach: the state moves by the action; reward = closeness to the seed's goal."""

    instances: list["FakeWorld"] = []

    def __init__(
        self, worker_id: str, *, delay_s: float = 0.0, slow_seeds: frozenset[int] = frozenset()
    ) -> None:
        self.worker_id = worker_id
        self.capabilities = WorkerCapabilities(warm_reset=True, step_chunk=True)
        self.boot_sec = 0.0
        self.delay_s = delay_s
        self.slow_seeds = slow_seeds
        self.started = self.closed = False
        self.resets: list[int] = []
        self.x = self.goal = 0.0
        self.seed = 0
        FakeWorld.instances.append(self)

    async def start(self) -> None:
        await asyncio.sleep(0)
        self.boot_sec = 0.01
        self.started = True

    async def reset(self, seed: int, options: Any = None) -> dict[str, Any]:
        self.resets.append(seed)
        self.seed, self.x, self.goal = seed, 0.0, float(seed % 5)
        return {"x": self.x, "goal": self.goal}

    async def step(self, action: Any) -> StepResult:
        return await self.step_chunk([action])

    async def step_chunk(self, actions: Any) -> StepResult:
        await asyncio.sleep(self.delay_s * (20 if self.seed in self.slow_seeds else 1))
        before = abs(self.goal - self.x)
        for a in actions:
            self.x += float(a[0])
        return StepResult(
            {"x": self.x, "goal": self.goal},
            reward=before - abs(self.goal - self.x),
            steps=len(actions),
        )

    async def verify(self) -> VerifyResult:
        err = abs(self.goal - self.x)
        return VerifyResult(-err, err < 0.5, {"distance": err})

    async def close(self) -> None:
        await asyncio.sleep(0.005)  # Teardown takes time; nothing may cancel it.
        self.closed = True


class FakeVectorWorld(FakeWorld):
    def __init__(self, worker_id: str, num_envs: int = 4) -> None:
        super().__init__(worker_id)
        self.capabilities = WorkerCapabilities(vectorized=True, num_envs=num_envs)
        self.envs = [FakeWorld(f"{worker_id}/{i}") for i in range(num_envs)]
        self.batch_calls = 0

    async def reset_batch(self, seeds: Any, options: Any = None) -> list[dict[str, Any]]:
        return [await e.reset(s) for e, s in zip(self.envs, seeds, strict=False)]

    async def step_batch(self, actions: Any) -> list[StepResult]:
        self.batch_calls += 1
        out = []
        for env, a in zip(self.envs, actions, strict=True):
            out.append(await env.step_chunk(a) if a is not None else StepResult({}, done=True))
        return out

    async def verify_batch(self) -> list[VerifyResult]:
        return [await e.verify() for e in self.envs]


class FakePolicy:
    """Moves toward the goal by `gain`; tokens: 2 obs tokens + 1 action token per turn."""

    def __init__(self) -> None:
        self._version = "v0"
        self.gain = 0.0
        self.batches: list[tuple[int, str | None]] = []

    @property
    def version(self) -> str:
        return self._version

    async def infer_batch(
        self, requests: Any, *, routing_key: str | None = None
    ) -> list[PolicyResponse]:
        await asyncio.sleep(0.001)
        self.batches.append((len(requests), routing_key))
        out = []
        for r in requests:
            delta = self.gain * (r.observation["goal"] - r.observation["x"])
            out.append(
                PolicyResponse(
                    action=[[delta], [0.0]],
                    prompt_ids=[1, 2],
                    response_ids=[7],
                    logprobs=[-0.5],
                    policy_version=self._version,
                )
            )
        return out

    async def reload_weights(self, version: str, state_ref: Any) -> None:
        self._version, self.gain = version, float(state_ref)


def gpu_pool(total_gb: float = 32.0, n: int = 1) -> GpuPool:
    return GpuPool([GpuDevice(i, None, total_gb) for i in range(n)], placement="pack")


def make_pool(
    mode: str = "rl", size: int = 4, vram_gb: float = 2.0, factory: Any = None, **kw: Any
) -> WarmWorldPool:
    spec = WorkerSpec(name="fake", vram_gb=vram_gb)
    factory = factory or (lambda spec, lease, wid: FakeWorld(wid))
    return WarmWorldPool(spec, factory, gpu_pool(), mode=mode, size=size, **kw)


def requests(n: int, **kw: Any) -> list[RolloutRequest]:
    return [RolloutRequest(task_dir="t", seed=i, **kw) for i in range(n)]


# --------------------------------------------------------------------------- protocol


def test_grpo_group_expands_to_siblings_sharing_one_routing_key() -> None:
    g = GrpoGroupRequest(task_dir="t", seed=3, group_size=8, prompt_id="p")
    reqs = g.expand()
    assert len(reqs) == 8 and {r.seed for r in reqs} == {3}
    assert {r.routing_key for r in reqs} == {g.group_id}
    assert len({r.session_id for r in reqs}) == 8
    assert [r.metadata["group_index"] for r in reqs] == list(range(8))
    with pytest.raises(ValueError):
        GrpoGroupRequest(task_dir="t", seed=0, group_size=0)


def test_group_consumes_both_prepared_replicas() -> None:
    async def run():
        worlds = make_pool(size=2)
        options = {"init_state_idx": 2}
        group = GrpoGroupRequest("t", 42, 2, metadata={"label": "pair"}, reset_options=options)
        async with AsyncRolloutPool(worlds, FakePolicy(), max_turns=1) as rollout:
            for _ in range(2):
                assert await rollout.prefetch("t", 42, options)
            results = await rollout.run(group.expand())
            assert {r.request.metadata["group_index"] for r in results} == {0, 1}
            assert all(r.error is None for r in results)
            assert worlds.counters.prefetched_resets == 2
            assert worlds.prefetch_queue.counts["displaced"] == 0

    asyncio.run(run())


def test_trajectory_mask_is_strict_and_aligned() -> None:
    req = RolloutRequest(task_dir="t", seed=0)
    traj = RolloutTrajectory(request=req)
    traj.append_turn(
        TurnRecord(0, prompt_ids=[1, 2, 3], response_ids=[9, 9], logprobs=[-0.1, -0.2], reward=0.5)
    )
    traj.append_turn(TurnRecord(1, prompt_ids=[4], response_ids=[8], logprobs=[-0.3], reward=0.25))
    traj.validate()
    assert traj.input_ids == [1, 2, 3, 9, 9, 4, 8]
    assert traj.assistant_loss_mask == [0, 0, 0, 1, 1, 0, 1]
    assert traj.logprobs == [0.0, 0.0, 0.0, -0.1, -0.2, 0.0, -0.3]
    assert traj.turn_rewards == [0.5, 0.25] and traj.assistant_tokens == 3
    with pytest.raises(TrajectoryError, match="same length"):
        RolloutTrajectory(request=req, input_ids=[1], assistant_loss_mask=[], logprobs=[])
    with pytest.raises(TrajectoryError, match="0/1"):
        RolloutTrajectory(request=req, input_ids=[1], assistant_loss_mask=[2], logprobs=[0.0])
    with pytest.raises(TrajectoryError, match="masked"):
        RolloutTrajectory(request=req, input_ids=[1], assistant_loss_mask=[0], logprobs=[-1.0])
    with pytest.raises(TrajectoryError, match="logprobs"):
        TurnRecord(0, prompt_ids=[], response_ids=[1, 2], logprobs=[-1.0])


def test_fakes_satisfy_the_protocols() -> None:
    assert isinstance(FakePolicy(), PolicyClient)
    assert isinstance(FakeWorld("w"), WorldWorker)


# --------------------------------------------------------------------------- warm pool


def test_packing_plan_is_pure_vram_arithmetic() -> None:
    devices = [
        GpuDevice(0, None, 32.0, reserved_vram_gb=0.5),
        GpuDevice(1, None, 32.0, reserved_vram_gb=9.0),
    ]
    assert packing_plan(devices, 2.0) == {0: 15, 1: 11}
    assert packing_plan(devices, 9.0, per_worker_headroom_gb=1.0) == {0: 3, 1: 2}
    assert packing_plan(devices, 2.0, reserved_gb={0: 8.0}) == {0: 11, 1: 11}


def test_worker_spec_reads_vram_demand_from_the_task() -> None:
    spec = WorkerSpec.from_task(TASK, command=("python", "-m", "w"))
    assert spec.vram_gb == 4.0 and spec.gpus == 1 and spec.name == TASK.name


def test_task_worker_reset_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "task.toml").write_text(
        '[task]\nname = "embodied-first-exam/example"\n'
        '[metadata]\nsimulator = "example"\nchamber_worker_kind = "mw"\n'
        '[environment]\ndocker_image = "example"\n'
    )
    lease = GpuLease("lease", "trial", "agent", (), 0.0)
    make = subprocess_worker_factory()
    for task, default in ((TASK, 120.0), (tmp_path, 300.0)):
        monkeypatch.delenv("CHAMBER_RESET_TIMEOUT_S", raising=False)
        worker = make(WorkerSpec.from_task(task), lease, "w")
        assert worker.reset_timeout_s == default
        monkeypatch.setenv("CHAMBER_RESET_TIMEOUT_S", "600.5")
        worker = make(WorkerSpec.from_task(task), lease, "w")
        assert worker.reset_timeout_s == 600.5 and worker.call_timeout_s == 120.0
        spec = WorkerSpec.from_task(task, reset_timeout_s=300.0)
        assert make(spec, lease, "w").reset_timeout_s == 300.0


def test_longest_first_preserves_return_order_and_task_clusters():
    from chamber.rollout.scheduler import execution_order

    def hint(request):
        return [1, 10, 10, 3][request.seed]

    async def main():
        pool = make_pool("rl", size=1, vram_gb=2.0)
        jobs = requests(4)
        async with AsyncRolloutPool(pool, FakePolicy(), duration_hint=hint) as rollout:
            results = await rollout.run(jobs)
        assert [t.request for t in results] == jobs
        assert FakeWorld.instances[-1].resets == [1, 2, 3, 0]

        specs = [WorkerSpec(name, task_dir=name) for name in ("a", "b")]
        async with MultiTaskWorldPool(specs, None, GpuPool([])) as worlds:
            mixed = [RolloutRequest(name, i) for i, name in enumerate("abba")]
            assert [r.seed for r in execution_order(mixed, worlds)] == [0, 3, 1, 2]
            ranked = execution_order(mixed, worlds, duration_hint=hint)
            assert [r.seed for r in ranked] == [1, 2, 3, 0]

    asyncio.run(main())


def test_group_lpt_keeps_siblings_and_singletons():
    from chamber.rollout.scheduler import execution_order

    groups = ["short", "long", None, "short", None, "long", "tie", "tie"]
    jobs = [
        RolloutRequest(task, i, group_id=group)
        for i, (task, group) in enumerate(zip("aabaaabb", groups, strict=True))
    ]

    def hint(request):
        return [2, 1, 8, 3, 4, 10, 10, 6][request.seed]

    def order(pool, estimate):
        result = execution_order(iter(jobs), pool, duration_hint=estimate)
        assert sorted(map(id, result)) == sorted(map(id, jobs))
        return [r.seed for r in result]

    pool = make_pool("rl", size=1)
    assert order(pool, None) == list(range(8))
    assert order(pool, hint) == [1, 5, 6, 7, 2, 4, 0, 3]
    specs = [WorkerSpec(name, task_dir=name) for name in ("a", "b")]
    worlds = MultiTaskWorldPool(specs, None, GpuPool([]))
    assert order(worlds, None) == [0, 1, 3, 4, 5, 2, 6, 7]
    assert order(worlds, hint) == [1, 5, 4, 0, 3, 6, 7, 2]
    jobs[5] = RolloutRequest("b", 5, group_id="long")
    assert order(worlds, hint) == [1, 5, 4, 0, 3, 6, 7, 2]


def test_rl_mode_boots_once_and_reuses_warm_workers() -> None:
    FakeWorld.instances.clear()

    async def main() -> None:
        pool = make_pool("rl", size=4, vram_gb=2.0)
        async with AsyncRolloutPool(pool, FakePolicy(), max_turns=3) as rollout:
            trajs = await rollout.run(requests(20))
        assert len(trajs) == 20 and all(t.error is None for t in trajs)
        s = pool.summary()
        assert s["boots"] == 4 and s["restarts"] == 0 and s["reuses"] == 16
        assert s["peak_reserved_vram_gb"] == pytest.approx(8.0)
        assert all(t.timing.boot_sec == 0.0 for t in trajs)
        assert sum(t.worker_reused for t in trajs) == 16
        assert all(w.closed for w in FakeWorld.instances)
        assert pool.gpu_pool.active_leases() == []

    asyncio.run(main())


def test_eval_mode_spawns_a_fresh_world_per_episode_and_forbids_reloads() -> None:
    FakeWorld.instances.clear()

    async def main() -> None:
        pool = make_pool("eval", size=2)
        async with AsyncRolloutPool(pool, FakePolicy(), max_turns=2) as rollout:
            trajs = await rollout.run(requests(6))
            # Every fresh world is fully torn down by the time run() returns.
            assert pool.counters.teardowns == 6 and pool.live_workers == 0
            with pytest.raises(ModeViolationError):
                await rollout.reload_weights("v1", 1.0)
        assert pool.summary()["boots"] == 6 and pool.summary()["teardowns"] == 6
        assert all(len(w.resets) == 1 and w.closed for w in FakeWorld.instances)
        assert all(t.timing.boot_sec > 0 and not t.worker_reused for t in trajs)
        assert pool.counters.peak_live_workers <= 2

    asyncio.run(main())


def test_vram_budget_packs_16_light_workers_on_one_gpu_and_rejects_the_17th() -> None:
    async def main() -> None:
        pool = make_pool("rl", size=16, vram_gb=1.9)
        await pool.start()
        assert pool.live_workers == 16 and {s.gpu_index for s in pool._live.values()} == {0}
        await pool.close()
        over = make_pool("rl", size=17, vram_gb=1.9, lease_timeout_s=0.05)
        with pytest.raises(Exception, match="failed to boot"):
            await over.start()
        assert over.gpu_pool.active_leases() == []

    asyncio.run(main())


def test_crashed_worker_is_replaced() -> None:
    class Flaky(FakeWorld):
        async def step_chunk(self, actions: Any) -> StepResult:
            if self.seed == 2:
                raise RuntimeError("sim exploded")
            return await super().step_chunk(actions)

    async def main() -> None:
        pool = make_pool("rl", size=2, factory=lambda s, lease, wid: Flaky(wid))
        async with AsyncRolloutPool(pool, FakePolicy(), max_turns=2) as rollout:
            trajs = await rollout.run(requests(5))
        assert [t.error is not None for t in trajs] == [False, False, True, False, False]
        assert pool.counters.restarts == 1

    asyncio.run(main())


# --------------------------------------------------------------------------- scheduler


def test_sticky_batches_keep_routing_keys_together() -> None:
    items = ["a", "b", "a", "c", "b", "a"]
    assert sticky_batches(items, 3, key=lambda x: x) == [["a", "a", "a"], ["b", "b", "c"]]


def test_zero_wait_batches_serialize_sessions_without_blocking_other_requests():
    calls = []

    class Policy:
        async def infer_batch(self, requests, routing_key):
            calls.append((routing_key, [r.turn for r in requests]))
            return [PolicyResponse(action=r.turn) for r in requests]

    async def main():
        batcher = MicroBatcher(Policy(), max_batch=3, max_wait_ms=0)
        await batcher.start()
        try:
            rows = [("a", "x"), ("b", "y"), ("a", "y"), ("", "x"), ("", "x")]
            rows += [("a", "x")] * 10
            requests = [
                PolicyRequest(session, i, {}, routing_key=key)
                for i, (session, key) in enumerate(rows)
            ]
            results = await asyncio.wait_for(asyncio.gather(*map(batcher.infer, requests)), 2)
            assert [r.action for r in results] == list(range(len(rows)))
            assert calls == [("x", [0, 3, 4]), ("y", [1]), ("y", [2])] + [
                ("x", [i]) for i in range(5, len(rows))
            ]
            assert batcher.stats.requests == len(rows)
        finally:
            await batcher.close()

    asyncio.run(main())


def test_deferred_session_turn_uses_weights_at_dispatch():
    async def main():
        entered = asyncio.Event()
        release = asyncio.Event()

        class Policy(FakePolicy):
            async def infer_batch(self, requests, *, routing_key=None):
                entered.set()
                await release.wait()
                return await super().infer_batch(requests, routing_key=routing_key)

        batcher = MicroBatcher(Policy(), max_batch=2, max_wait_ms=10)
        await batcher.start()
        try:
            obs = {"goal": 1, "x": 0}
            turns = asyncio.gather(*(batcher.infer(PolicyRequest("s", i, obs)) for i in (0, 1)))
            await entered.wait()
            # Queue the swap while the first batch owns the policy lock.
            asyncio.get_running_loop().call_soon(release.set)
            await batcher.reload_weights("v1", 1.0)
            assert [(r.policy_version, r.policy_version_id) for r in await turns] == [
                ("v0", 0),
                ("v1", 1),
            ]
        finally:
            await batcher.close()

    asyncio.run(asyncio.wait_for(main(), 2))


def test_micro_batcher_coalesces_concurrent_episodes_and_keeps_groups_sticky() -> None:
    async def main() -> None:
        policy = FakePolicy()
        pool = make_pool("rl", size=8)
        async with AsyncRolloutPool(
            pool, policy, max_turns=4, max_batch=8, max_wait_ms=20
        ) as rollout:
            groups = [
                g
                async for g in rollout.stream_groups([GrpoGroupRequest("t", seed=1, group_size=8)])
            ]
            stats = rollout.batcher.stats.to_dict()
        assert len(groups) == 1 and len(groups[0]) == 8
        assert stats["requests"] == 32 and stats["mean_batch"] >= 4
        assert stats["single_key_batch_fraction"] == 1.0
        assert all(key == groups[0][0].request.group_id for _, key in policy.batches)

    asyncio.run(main())


def test_streaming_does_not_wait_for_long_tail_episodes() -> None:
    async def main() -> None:
        factory = lambda s, lease, wid: FakeWorld(wid, delay_s=0.002, slow_seeds=frozenset({0}))  # noqa: E731
        pool = make_pool("rl", size=4, factory=factory)
        async with AsyncRolloutPool(pool, FakePolicy(), max_turns=3, max_wait_ms=1) as rollout:
            order = [t.request.seed async for t in rollout.stream(requests(8))]
        assert sorted(order) == list(range(8))
        assert order[-1] == 0  # The slow episode finishes last; the other 7 streamed past it.

    asyncio.run(main())


def test_hot_weight_reload_mid_training_restarts_no_simulator() -> None:
    async def main() -> None:
        policy = FakePolicy()
        pool = make_pool("rl", size=8)
        runner = None
        rewards = []
        async with AsyncRolloutPool(pool, policy, max_turns=3) as rollout:
            runner = GrpoStepRunner(rollout)
            for step in range(3):
                batch = await runner.collect([GrpoGroupRequest("t", seed=4, group_size=8)])
                rewards.append(batch.mean_reward)
                assert batch.policy_versions == [f"v{step}"]
                await rollout.reload_weights(f"v{step + 1}", 0.5 * (step + 1))
            stats = rollout.summary()
        assert rewards[0] < rewards[1] < rewards[2]
        assert stats["worlds"]["boots"] == 8 and stats["worlds"]["restarts"] == 0
        assert stats["batcher"]["reloads"] == 3

    asyncio.run(main())


def test_vectorized_workers_run_lockstep_through_the_same_pool() -> None:
    async def main() -> None:
        made: list[FakeVectorWorld] = []

        def factory(spec: Any, lease: Any, wid: str) -> FakeVectorWorld:
            made.append(FakeVectorWorld(wid, num_envs=4))
            return made[-1]

        pool = make_pool("rl", size=2, factory=factory)
        async with AsyncRolloutPool(pool, FakePolicy(), max_turns=3) as rollout:
            trajs = await rollout.run(requests(16))
        assert len(trajs) == 16 and all(t.error is None and t.num_turns == 3 for t in trajs)
        assert sum(w.batch_calls for w in made) == 12  # 4 checkouts x 3 turns, 4 envs each.

    asyncio.run(main())


@pytest.mark.parametrize("lanes", [[None], [None, None, None], [1, 0], [0, 0], [0, None]])
def test_batch_verification_rejects_ambiguous_or_misaligned_results(lanes):
    class BadBatch(FakeVectorWorld):
        async def verify_batch(self):
            return [VerifyResult(1, True, lane=lane) for lane in lanes]

    async def run():
        pool = make_pool(size=1, factory=lambda spec, lease, wid: BadBatch(wid, num_envs=2))
        async with AsyncRolloutPool(pool, FakePolicy(), max_turns=1) as rollout:
            return await rollout.run(GrpoGroupRequest("t", 0, 2).expand())

    results = asyncio.run(run())
    assert len(results) == 2
    assert all(t.error and t.error_kind and not t.success for t in results)
    assert all(not t.reward_valid and not t.trainable for t in results)
    assert not GrpoStepRunner.build_batch([results]).samples


@pytest.mark.parametrize(
    "bad",
    [
        {"valid": False},
        {"info": {"valid": False}},
        {"native_scores": {"valid": False}},
        {"progress": float("nan")},
        {"progress": float("inf")},
    ],
)
def test_invalid_native_lane_does_not_discard_or_bias_its_peer(bad):
    adapter = SimpleNamespace(
        reset_batch=lambda seeds, options: [{}, {}],
        step_batch=lambda actions: pytest.fail("no simulation needed"),
        verify_batch=lambda: [{"success": True}, {"success": True, **bad}],
    )
    handler = AdapterHandler(adapter, max_steps=1, num_envs=2)
    handler.reset_batch([2, 2])
    worker = SubprocessWorldWorker("w", [])
    worker.call = AsyncMock(return_value={"results": handler.verify_batch()})
    group = [RolloutTrajectory(r) for r in GrpoGroupRequest("t", 2, 2).expand()]
    for traj, result in zip(group, asyncio.run(worker.verify_batch()), strict=True):
        traj.record_verdict(result)
    win, invalid = group
    assert win.reward_valid and win.trainable and win.success
    assert not invalid.reward_valid and not invalid.trainable and invalid.error_kind
    assert not invalid.success and invalid.episode_reward == 0
    batch = GrpoStepRunner.build_batch([group])
    assert batch.trajectories == [win] and batch.samples[0].advantage == 0
    handler.reset_batch([2])
    assert [v["lane"] for v in handler.verify_batch()] == [0]


def test_batch_verification_uses_scalar_timeout_and_preserves_invalid_verdict():
    worker = SubprocessWorldWorker("w", [], call_timeout_s=2, verify_timeout_s=900)
    raw = dict(
        reward=0, success=False, reward_valid=False, trainable=False, error_kind="infra_error"
    )
    worker.call = AsyncMock(side_effect=[raw, {"results": [raw]}])
    scalar = asyncio.run(worker.verify())
    (batched,) = asyncio.run(worker.verify_batch())
    assert [call.kwargs.get("timeout_s") for call in worker.call.await_args_list] == [900, 900]
    for result in (scalar, batched):
        assert not result.reward_valid and not result.trainable
        assert result.error_kind == "infra_error"


def test_benchmark_stats() -> None:
    req = RolloutRequest(task_dir="t", seed=0)
    trajs = []
    for _ in range(10):
        t = RolloutTrajectory(request=req, sim_steps=100, episode_reward=1.0, success=True)
        t.timing.reset_sec, t.timing.sim_step_sec, t.timing.policy_infer_sec = 0.1, 0.6, 0.3
        t.timing.total_sec = 1.0
        trajs.append(t)
    s = RolloutBenchmarkStats.from_run(
        "x",
        trajs,
        wall_sec=36.0,
        mode="rl",
        gpu_count=1,
        pool_summary={"boot_sec_total": 1.0, "boots": 1},
        price_per_gpu_hour=2.0,
    )
    assert s.episodes_per_gpu_hour == 1000.0 and s.estimated_cost_per_1k_episodes == 2.0
    assert s.steps_per_sec == pytest.approx(27.78, abs=0.01)
    assert s.boot_fraction == pytest.approx(1 / 11, abs=1e-3) and s.sim_fraction == pytest.approx(
        6 / 11, abs=1e-3
    )
    assert json.loads(json.dumps(s.to_dict()))["label"] == "x"


# --------------------------------------------------------------------------- veRL / GRPO


def test_grpo_advantages_are_group_relative() -> None:
    adv = compute_grpo_advantages([1.0, 3.0, 10.0, 10.0], ["a", "a", "b", "b"])
    assert adv[0] == pytest.approx(-1.0, abs=1e-5) and adv[1] == pytest.approx(1.0, abs=1e-5)
    assert adv[2:] == [0.0, 0.0]
    assert compute_grpo_advantages([1.0, 3.0], ["a", "a"], scale="none") == [-1.0, 1.0]


@pytest.mark.parametrize(
    "flags",
    [
        {"reward_valid": False},
        {"trainable": False},
        {"native_scores": {"valid": False}},
        {"reward_breakdown": {"valid": 0.0}},
        {"reset_info": {"valid": False}},
        {"turns": [TurnRecord(0, [], [], [], info={"valid": False})]},
        {"episode_reward": float("nan")},
        {"reward_breakdown": {"progress": float("inf")}},
        {"turn_rewards": [float("-inf")]},
    ],
)
def test_grpo_excludes_bad_rewards_before_normalizing_peers(flags):
    first, second = GrpoGroupRequest("t", 0, 2).expand()
    good = RolloutTrajectory(first, episode_reward=1, success=True, turn_rewards=[1])
    bad = RolloutTrajectory(second, **{"turn_rewards": [0], **flags})
    group = [good, bad]
    batch = GrpoStepRunner.build_batch([group])
    assert batch.trajectories == [good] and batch.samples[0].advantage == 0
    assert batch.mean_reward == batch.success_rate == 1
    assert compute_turn_advantages(group) == [[0.0], []]
    assert len(verl_records(group)) == 1
    out = to_agent_loop_output(bad)
    assert out.reward_score is None and not out.extra_fields["trainable"]
    assert out.extra_fields["reward_valid"] == (flags == {"trainable": False})
    json.dumps(out.as_dict(), allow_nan=False)


def test_grpo_keeps_true_zero_and_rejects_nonfinite_raw_rewards():
    win, miss = GrpoGroupRequest("t", 0, 2).expand()
    group = [RolloutTrajectory(win, episode_reward=1), RolloutTrajectory(miss, episode_reward=0)]
    batch = GrpoStepRunner.build_batch([group])
    assert [sample.advantage for sample in batch.samples] == pytest.approx([1, -1], abs=1e-5)
    with pytest.raises(ValueError, match="finite"):
        compute_grpo_advantages([0, float("nan")], ["g", "g"])


def test_verl_agent_loop_output_contract() -> None:
    async def main() -> None:
        pool = make_pool("rl", size=1)
        async with AsyncRolloutPool(pool, FakePolicy(), max_turns=2) as rollout:
            out = await ChamberVerlAgentLoop(rollout, default_task_dir="t").run(
                {"temperature": 1.0}, seed=3
            )
        assert out.prompt_ids == [1, 2]
        assert out.response_ids == [7, 1, 2, 7] and out.response_mask == [1, 0, 0, 1]
        assert out.response_logprobs == [-0.5, 0.0, 0.0, -0.5]
        assert out.num_turns == 2 and len(out.multi_modal_data["turns"]) == 2
        assert set(out.as_dict()) >= {
            "prompt_ids",
            "response_ids",
            "response_mask",
            "multi_modal_data",
            "reward_score",
            "metrics",
        }

    asyncio.run(main())
    t = RolloutTrajectory(request=RolloutRequest(task_dir="t", seed=0))
    assert to_agent_loop_output(t).response_ids == []


# --------------------------------------------------------------------------- wire / subprocess


WORKER = textwrap.dedent(
    """
    import time, numpy as np
    from chamber.rollout.wire import serve_worker
    t0 = time.monotonic()
    print("engine chatter on stdout must not corrupt frames")
    class H:
        def reset(self, seed, options):
            self.x = 0.0
            return {"x": self.x, "rgb": np.full((4, 4, 3), seed, np.uint8)}
        def step(self, a):
            return self.step_chunk([a])
        def step_chunk(self, actions):
            self.x += sum(a[0] for a in actions)
            obs = {"x": self.x}
            return {"observation": obs, "reward": 1.0, "done": False, "steps": len(actions)}
        def verify(self):
            return {"reward": self.x, "success": self.x > 1, "breakdown": {"x": self.x}}
        def close(self):
            pass
    caps = {"warm_reset": True, "vram_gb": 0.5, "engine_hint": "x"}
    serve_worker(H(), capabilities=caps, boot_started=t0)
    """
)


def test_codec_roundtrips_arrays_and_bytes() -> None:
    np = pytest.importorskip("numpy")
    blobs: list[bytes] = []
    msg = encode(
        {"a": np.arange(6, dtype=np.float32).reshape(2, 3), "b": [b"xy", 1, np.float64(2.5)]}, blobs
    )
    back = decode(json.loads(json.dumps(msg)), blobs)
    assert (
        back["a"].shape == (2, 3) and back["a"].dtype == np.float32 and back["b"] == [b"xy", 1, 2.5]
    )


def test_no_hello_reports_only_the_current_safe_boot_diagnostic(tmp_path) -> None:
    log = tmp_path / "boot.log"
    log.write_text("RuntimeError: stale traceback from the previous attempt\n")
    code = """
import sys
print("x" * 20000, file=sys.stderr)
print("OPENAI_API_KEY=private-key", file=sys.stderr)
print("Authorization: Bearer private-token", file=sys.stderr)
print("\\x1b[31mModuleNotFoundError: No module named 'missing_ext'\\x1b[0m", file=sys.stderr)
print("shutting down", file=sys.stderr)
print(file=sys.stderr)
"""

    async def fail(script):
        worker = SubprocessWorldWorker("boot", [sys.executable, "-c", script], log_path=log)
        with pytest.raises(WorkerCrashedError, match="no hello from") as caught:
            await worker.start()
        assert not worker.alive
        return str(caught.value)

    message = asyncio.run(fail(code))
    assert f"(see {log})" in message
    assert "ModuleNotFoundError: No module named 'missing_ext'" in message
    assert "private-" not in message and "\x1b" not in message and "stale" not in message
    assert "shutting down" not in message and "\n" not in message
    assert "missing_ext" not in asyncio.run(fail("pass"))
    plain = asyncio.run(fail("import sys; sys.exit('python: No module named helper')"))
    assert "python: No module named helper" in plain
    assert "private-key" in log.read_text()  # Keep the operator's original log intact.


@pytest.mark.parametrize(
    "line",
    [
        "RuntimeError: OPENAI_API_KEY=opaque-key",
        "RuntimeError: Authorization: Bearer opaque-value",
        "RuntimeError: https://user:opaque-login@host/path",
        "RuntimeError: {'PATH': 'opaque-path'}",
        "RuntimeError: opaque-asset",
        "RuntimeError: opaque-host",
    ],
)
def test_no_hello_does_not_publish_environment_or_credentials(tmp_path, line, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "opaque-host")
    worker = SubprocessWorldWorker(
        "boot",
        [sys.executable, "-c", f"import sys; sys.stderr.write({line!r})"],
        env={"ASSET_DIR": "opaque-asset"},
        log_path=tmp_path / "boot.log",
    )
    with pytest.raises(WorkerCrashedError, match="no hello from") as caught:
        asyncio.run(worker.start())
    assert "opaque-" not in str(caught.value) and caught.value.boot_cause is None


def test_no_hello_bounds_a_long_diagnostic(tmp_path) -> None:
    log = tmp_path / "boot.log"
    worker = SubprocessWorldWorker(
        "boot",
        [sys.executable, "-c", "raise RuntimeError('missing extension ' + 'x' * 1000)"],
        log_path=log,
    )
    with pytest.raises(WorkerCrashedError, match="RuntimeError: missing extension") as caught:
        asyncio.run(worker.start())
    assert "x" * 300 not in str(caught.value) and str(caught.value).endswith(f"(see {log})")


def test_no_hello_ignores_a_replaced_log(tmp_path) -> None:
    log = tmp_path / "boot.log"
    script = """
import os, sys
from pathlib import Path
try:
    os.pread(2, 1, 0)
except OSError:
    print("stderr is write-only", file=sys.stderr)
log = Path(sys.argv[1])
log.rename(log.with_suffix(".old"))
log.write_text("RuntimeError: unrelated diagnostic")
"""
    worker = SubprocessWorldWorker("boot", [sys.executable, "-c", script, str(log)], log_path=log)
    with pytest.raises(WorkerCrashedError, match="no hello from") as caught:
        asyncio.run(worker.start())
    assert "unrelated" not in str(caught.value) and caught.value.boot_cause is None
    assert "stderr is write-only" in log.with_suffix(".old").read_text()


def test_reset_timeout_only_applies_to_reset_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CHAMBER_RESET_TIMEOUT_S", raising=False)
    assert SubprocessWorldWorker("w", [], call_timeout_s=15).reset_timeout_s == 15
    monkeypatch.setenv("CHAMBER_RESET_TIMEOUT_S", "600")
    worker = SubprocessWorldWorker("w", [], call_timeout_s=15, reset_timeout_s=240)
    calls = []

    async def capture(message: dict, timeout_s: float | None = None) -> dict:
        calls.append((message["op"], timeout_s))
        return {"observation": {}, "observations": [{}], "reward": 0, "done": False}

    monkeypatch.setattr(worker, "call", capture)
    asyncio.run(worker.reset(1))
    asyncio.run(worker.reset_batch([1]))
    asyncio.run(worker.step([]))
    assert calls == [("reset", 240), ("reset_batch", 240), ("step", None)]


@pytest.mark.parametrize("value", ["", "bad", "0", "-1", "inf", "-inf", "nan"])
def test_invalid_reset_timeout(value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHAMBER_RESET_TIMEOUT_S", value)
    with pytest.raises(ValueError, match="CHAMBER_RESET_TIMEOUT_S must be finite and > 0"):
        SubprocessWorldWorker("w", [])
    assert SubprocessWorldWorker("w", [], reset_timeout_s=1).reset_timeout_s == 1
    if value not in ("", "bad"):
        with pytest.raises(ValueError, match="reset_timeout_s must be finite and > 0"):
            SubprocessWorldWorker("w", [], reset_timeout_s=float(value))


def test_subprocess_worker_roundtrip_and_no_orphans(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}

    async def main() -> int:
        w = SubprocessWorldWorker(
            "w0", [sys.executable, "-c", WORKER], env=env, log_path=tmp_path / "w0.log"
        )
        await w.start()
        assert w.capabilities.vram_gb == 0.5 and w.capabilities.extra == {"engine_hint": "x"}
        obs = await w.reset(7)
        assert obs["rgb"].shape == (4, 4, 3) and int(obs["rgb"][0, 0, 0]) == 7
        res = await w.step_chunk([[1.0], [0.5]])
        assert res.steps == 2 and res.observation["x"] == 1.5
        v = await w.verify()
        assert v.success and v.breakdown == {"x": 1.5}
        pid = w.pid
        await w.close()
        return pid

    pid = asyncio.run(main())
    assert (
        not Path(f"/proc/{pid}").exists()
        or subprocess.run(["ps", "-p", str(pid)], capture_output=True).returncode
    )
    assert "engine chatter" in (tmp_path / "w0.log").read_text()


# --------------------------------------------------------------------------- design rules


def test_rollout_core_names_no_engine() -> None:
    banned = re.compile(
        r"\b(mujoco|isaac\w*|sapien|maniskill\w*|genesis|blender|robodojo|libero)\b", re.I
    )
    for path in ROLLOUT_SRC.glob("*.py"):
        code = "\n".join(
            line for line in path.read_text().splitlines() if not line.lstrip().startswith("#")
        )
        # Docstrings may cite engines as examples; branch-capable code may not.
        body = re.sub(r'"""(?:.|\n)*?"""', "", code)
        assert not banned.search(body), f"{path.name} names an engine outside docs"


def test_rollout_only_depends_on_spec_and_gpu_and_wire_is_light() -> None:
    from tests.unit.test_layering import import_graph

    # The task worker reuses the Harbor-free bottom layers (world_main, verify_runner,
    # the sdk's batched-world bridges); nothing above them, never the CLI.
    assert set(import_graph()["rollout"]) <= {"spec", "sdk", "runtime", "gpu"}
    code = (
        "import sys, chamber.rollout.wire\n"
        "names = ('pydantic', 'chamber.gpu', 'chamber.spec', 'harbor')\n"
        "heavy = [m for m in names if m in sys.modules]\n"
        "assert not heavy, heavy\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(REPO / "src")},
    )
    assert out.returncode == 0, out.stderr


# --------------------------------------------------------------------------- failure handling


class CrashingWorld(FakeWorld):
    """Its process dies on the first step (what `SubprocessWorldWorker` reports)."""

    async def step_chunk(self, actions: Any) -> StepResult:
        raise WorkerCrashedError(f"{self.worker_id} exited (rc=-9)")


class UnbootableWorld(FakeWorld):
    async def start(self) -> None:
        raise WorkerCrashedError(f"{self.worker_id}: no hello")


@pytest.mark.parametrize("multi", [False, True])
def test_identical_first_boot_crashes_stop_queued_launches(multi) -> None:
    attempts = []

    def factory(spec, lease, wid):
        attempts.append(wid)
        return UnbootableWorld(wid)

    async def run():
        spec = WorkerSpec("bad", vram_gb=1)
        devices = gpu_pool()
        options = dict(mode="eval", max_parallel_boots_per_gpu=1)
        pool = (
            MultiTaskWorldPool([spec], factory, devices, sizes=4, **options)
            if multi
            else WarmWorldPool(spec, factory, devices, size=4, **options)
        )
        async with pool:
            results = await asyncio.gather(
                *(pool.acquire(RolloutRequest("bad", i)) for i in range(20)), return_exceptions=True
            )
            assert all(type(e) is WorkerCrashedError and "no hello" in str(e) for e in results)
            assert sum("boot skipped" in str(e) for e in results) == 17
            assert pool.summary()["boot_failures"] == len(attempts) == 3
            assert pool.summary()["boots"] == 0 and not devices.active_leases()
        assert not devices.active_leases()

    asyncio.run(asyncio.wait_for(run(), 3))


def test_boot_guard_needs_consecutive_matches_and_no_success() -> None:
    outcomes = iter(["A", "A", "B", "A", "A", None, "A", "A", "A", None])

    def factory(spec, lease, wid):
        if cause := next(outcomes):
            raise WorkerCrashedError(f"{wid}: {cause} (see /logs/{wid}.log)")
        return FakeWorld(wid)

    async def run():
        pool = MultiTaskWorldPool([WorkerSpec("t")], factory, GpuPool([]), mode="eval")
        async with pool:
            for failures in (5, 3):
                for _ in range(failures):
                    with pytest.raises(WorkerCrashedError, match="see /logs"):
                        await pool.acquire("t")
                slot = await pool.acquire("t")
                await pool.release(slot)
        assert pool.summary()["boots"] == 2 and pool.summary()["boot_failures"] == 8

    asyncio.run(asyncio.wait_for(run(), 3))


def test_dataset_boot_guard_requires_a_shared_diagnosis() -> None:
    specs = [WorkerSpec(task, boot_group=("suite",)) for task in "abcde"]

    def factory(spec, lease, wid):
        if spec.name == "e":
            return FakeWorld(wid)
        error = WorkerCrashedError(f"{wid}: no hello from worker (see /logs/{wid}.log)")
        if spec.name == "a":
            error.boot_cause = "RuntimeError: missing adapter"
        raise error

    async def run():
        worlds = MultiTaskWorldPool(specs, factory, GpuPool([]), mode="eval")
        async with worlds:
            # A single bad task and three diagnostic-free EOFs are both insufficient
            # evidence to skip an untried sibling that happens to use this dataset.
            for task in "aaabcd":
                with pytest.raises(WorkerCrashedError, match="no hello from"):
                    await worlds.acquire(task)
            with pytest.raises(WorkerCrashedError, match="boot skipped"):
                await worlds.acquire("a")
            slot = await worlds.acquire("e")
            await worlds.release(slot)
        assert worlds.summary()["boots"] == 1 and worlds.summary()["boot_failures"] == 6

    asyncio.run(asyncio.wait_for(run(), 3))


def test_crash_plus_failed_replacement_raises_promptly_instead_of_hanging() -> None:
    """P0-2: a worker dies mid-episode and its replacement fails to boot."""
    booted: list[str] = []

    def factory(spec: Any, lease: Any, wid: str) -> FakeWorld:
        booted.append(wid)
        return CrashingWorld(wid) if len(booted) == 1 else UnbootableWorld(wid)

    async def main() -> None:
        pool = make_pool("rl", size=1, factory=factory)
        async with AsyncRolloutPool(pool, FakePolicy(), max_turns=2) as rollout:
            with pytest.raises(RolloutError, match="no live worker"):
                await asyncio.wait_for(rollout.run(requests(3)), 1.0)
        assert pool.counters.boot_failures == 1 and pool.size == 0
        assert pool.gpu_pool.active_leases() == []

    asyncio.run(main())


def test_failed_replacement_shrinks_the_pool_and_survivors_keep_serving() -> None:
    booted: list[str] = []

    def factory(spec: Any, lease: Any, wid: str) -> FakeWorld:
        booted.append(wid)
        if len(booted) == 1:
            return CrashingWorld(wid)
        return UnbootableWorld(wid) if len(booted) == 3 else FakeWorld(wid)

    async def main() -> None:
        pool = make_pool("rl", size=2, factory=factory)
        async with AsyncRolloutPool(pool, FakePolicy(), max_turns=2) as rollout:
            trajs = await asyncio.wait_for(rollout.run(requests(6)), 1.0)
        assert len(trajs) == 6 and sum(t.error is not None for t in trajs) == 1
        assert (pool.counters.restarts, pool.counters.boot_failures, pool.size) == (1, 1, 1)

    asyncio.run(main())


def test_stream_raises_when_every_lane_dies_before_all_trajectories_arrive() -> None:
    async def main() -> None:
        pool = make_pool("rl", size=2)
        rollout = AsyncRolloutPool(pool, FakePolicy(), max_turns=1)

        async def die(*args: Any, **kwargs: Any) -> None:
            raise RolloutError("lane died")

        rollout._episode = die  # type: ignore[method-assign]
        pool.release = die  # type: ignore[method-assign]  # The lane itself dies.
        async with rollout:
            with pytest.raises(RolloutError, match="lane died"):
                await asyncio.wait_for(rollout.run(requests(4)), 1.0)

    asyncio.run(main())


def test_only_confirmed_action_rejections_keep_the_warm_world() -> None:

    class Picky(FakeWorld):
        async def reset(self, seed: int, options: Any = None) -> dict[str, Any]:
            obs = await super().reset(seed, options)
            return {**obs, "info": {"scene_seed": seed + 1}}

        async def step_chunk(self, actions: Any) -> StepResult:
            if self.seed == 1:
                raise WorkerCallError("bad action dim", error_kind="invalid_action")
            if self.seed == 2:
                raise ValueError("action out of range")
            return await super().step_chunk(actions)

    class FlakyPolicy(FakePolicy):
        async def infer_batch(self, reqs: Any, *, routing_key: str | None = None) -> Any:
            if any(r.observation["goal"] == 3.0 for r in reqs):  # seed 3
                raise ConnectionError("policy server down")
            return await super().infer_batch(reqs, routing_key=routing_key)

    async def main() -> None:
        pool = make_pool("rl", size=1, factory=lambda s, lease, wid: Picky(wid))
        async with AsyncRolloutPool(pool, FlakyPolicy(), max_turns=2, max_batch=1) as rollout:
            trajs = await rollout.run(requests(5))
            stats = RolloutBenchmarkStats.from_run(
                "x", trajs, wall_sec=1.0, mode="rl", pool_summary=rollout.summary()["worlds"]
            )
        errors = [t.error for t in trajs]
        assert errors[0] is None and errors[4] is None
        assert "WorkerCallError" in errors[1] and "ValueError" in errors[2]
        assert errors[3].startswith("PolicyError: ConnectionError")
        for i, traj in enumerate(trajs):
            assert traj.reset_info == {"requested_seed": i, "scene_seed": i + 1}
        assert stats.worker_restarts == 2 and pool.counters.boots == 3
        assert {t.worker_id for t in trajs if t.error is None} == {"fake-w1", "fake-w3"}

    asyncio.run(main())


def test_breaks_world_classifies_failures() -> None:
    for exc in (
        WorkerCrashedError("x"),
        TimeoutError(),
        OSError(),
        asyncio.CancelledError(),
        PolicyError("x"),
        WorkerCallError("x"),
        ValueError("x"),
    ):
        assert breaks_world(exc), exc
    assert not breaks_world(WorkerCallError("x", error_kind="invalid_action"))


def test_direct_checkout_applies_the_same_reuse_rule():
    async def run():
        async with make_pool(size=1) as pool:
            with pytest.raises(WorkerCallError):
                async with pool.checkout() as first:
                    raise WorkerCallError("bad action", error_kind="invalid_action")
            with pytest.raises(WorkerCallError):
                async with pool.checkout() as second:
                    assert first is second
                    raise WorkerCallError(
                        "interrupted", error_kind="invalid_action", applied_steps=1
                    )
            async with pool.checkout() as third:
                assert third is not first and first.retired

    asyncio.run(run())


@pytest.mark.parametrize(
    "fields",
    [
        {"ok": 0},
        {"applied_steps": False},
        {"applied_steps": "0"},
        {"applied_steps": -1},
        {"applied_steps_by_env": None},
        {"applied_steps_by_env": [0]},
        {"applied_steps_by_env": [0, False]},
    ],
)
def test_wire_rejects_unconfirmed_batch_progress(fields):
    async def run():
        worker = SubprocessWorldWorker("batch", [])
        stream = asyncio.StreamReader()
        reply = dict(
            ok=False, error_kind="invalid_action", applied_steps=0, applied_steps_by_env=[0, 0]
        )
        stream.feed_data(pack_frame(reply | fields))
        worker._proc = SimpleNamespace(
            returncode=None,
            stdin=SimpleNamespace(write=lambda data: None, drain=AsyncMock()),
            stdout=stream,
        )
        worker.kill = AsyncMock()
        with pytest.raises(WorkerCrashedError) as caught:
            await worker.step_batch([[1], [2]])
        assert breaks_world(caught.value)
        worker.kill.assert_awaited_once()

    asyncio.run(run())


def test_batch_preflight_rejection_confirms_every_lane_and_keeps_process():
    script = """
import time
from chamber.rollout.wire import InvalidActionError, serve_worker
class World:
    def step_batch(self, actions):
        raise InvalidActionError("bad shape")
    def close(self):
        pass
caps = {"vectorized": True, "num_envs": 2}
serve_worker(World(), capabilities=caps, boot_started=time.monotonic())
"""

    async def run():
        worker = SubprocessWorldWorker(
            "batch", [sys.executable, "-c", script], env={"PYTHONPATH": str(REPO / "src")}
        )
        await worker.start()
        try:
            for _ in range(2):
                with pytest.raises(WorkerCallError) as caught:
                    await worker.step_batch([[1], [2]])
                assert caught.value.applied_steps_by_env == [0, 0]
                assert not breaks_world(caught.value) and worker.alive
        finally:
            await worker.close()

    asyncio.run(run())


def test_cancelled_lane_releases_its_world_as_broken() -> None:
    async def main() -> None:
        pool = make_pool("rl", size=1, factory=lambda s, lease, wid: FakeWorld(wid, delay_s=5))
        async with AsyncRolloutPool(pool, FakePolicy(), max_turns=2) as rollout:
            task = asyncio.create_task(rollout.run(requests(1)))
            await asyncio.sleep(0.05)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert pool.counters.restarts == 1 and FakeWorld.instances[-2].closed

    FakeWorld.instances.clear()
    asyncio.run(main())


SLOW_WORKER = textwrap.dedent(
    """
    import time
    from chamber.rollout.wire import serve_worker
    t0 = time.monotonic()
    class H:
        def reset(self, seed, options):
            self.seed = seed
            return {"seed": seed, "x": 0.0, "goal": 0.0}
        def step(self, a):
            if self.seed == 99:
                time.sleep(3)  # The reply lands after the caller gave up on it.
            return {"observation": {"seed": self.seed, "stale": True, "x": 0.0, "goal": 0.0},
                    "reward": 0.0, "done": False, "steps": 1}
        def step_chunk(self, actions):
            return self.step(actions[0])
        def verify(self):
            return {"reward": float(self.seed), "success": True, "breakdown": {}}
        def close(self):
            pass
    serve_worker(H(), capabilities={"warm_reset": True}, boot_started=t0)
    """
)


def _slow_worker(wid: str, log_dir: Path) -> SubprocessWorldWorker:
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    cmd = [sys.executable, "-c", SLOW_WORKER]
    return SubprocessWorldWorker(wid, cmd, env=env, log_path=log_dir / f"{wid}.log")


def test_worker_teardown_retries_transient_group_permission_errors(monkeypatch):
    signals = []

    def killpg(pid, sig):
        assert pid == 123
        signals.append(sig)
        if len(signals) in (1, 3):
            raise PermissionError
        if len(signals) == 4:
            raise ProcessLookupError

    monkeypatch.setattr(os, "killpg", killpg)

    async def run():
        worker = SubprocessWorldWorker("exiting", [])
        proc = SimpleNamespace(
            pid=123, returncode=-signal.SIGTERM, stdin=None, stdout=None, wait=AsyncMock()
        )
        worker._proc = proc
        await worker.kill()
        assert signals == [signal.SIGTERM, signal.SIGTERM, 0, 0]
        proc.wait.assert_awaited_once()
        assert worker._proc is None

    asyncio.run(run())


def test_cancel_mid_step_kills_the_worker_so_no_reply_goes_stale(tmp_path: Path) -> None:
    """P0-4: a request whose reply was never read poisons the pipe; the worker dies."""

    async def main() -> None:
        w = _slow_worker("w0", tmp_path)
        await w.start()
        await w.reset(99)
        step = asyncio.create_task(w.step([0.0]))
        await asyncio.sleep(0.2)
        step.cancel()
        with pytest.raises(asyncio.CancelledError):
            await step
        assert not w.alive
        with pytest.raises(WorkerCrashedError):
            await w.reset(1)  # Never the stale step reply.
        await w.close()

        t = _slow_worker("w1", tmp_path)
        await t.start()
        await t.reset(99)
        with pytest.raises(WorkerCrashedError, match="TimeoutError"):
            await t.call({"op": "step", "action": [0.0]}, timeout_s=0.2)
        assert not t.alive
        await t.close()

    asyncio.run(main())


def test_cancelled_episode_is_replaced_and_the_next_episode_reads_fresh_replies(
    tmp_path: Path,
) -> None:
    async def main() -> None:
        pool = WarmWorldPool(
            WorkerSpec(name="slow"),
            lambda spec, lease, wid: _slow_worker(wid, tmp_path),
            GpuPool([]),
            size=1,
        )
        policy = FakePolicy()
        async with AsyncRolloutPool(pool, policy, max_turns=1) as rollout:
            task = asyncio.create_task(rollout.run([RolloutRequest("t", seed=99)]))
            await asyncio.sleep(0.5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            [traj] = await asyncio.wait_for(rollout.run([RolloutRequest("t", seed=7)]), 10)
        assert traj.error is None and traj.episode_reward == 7.0  # verify() of seed 7
        assert traj.worker_id == "slow-w2" and pool.counters.restarts == 1

    asyncio.run(main())


def test_pool_close_closes_the_policy() -> None:
    class Closable(FakePolicy):
        closed = 0

        async def aclose(self) -> None:
            Closable.closed += 1

    async def main() -> None:
        async with AsyncRolloutPool(make_pool(size=1), Closable(), max_turns=1) as rollout:
            await rollout.run(requests(1))
        assert Closable.closed == 1

    asyncio.run(main())


def test_poisoned_world_recycles_on_reset_error_and_repeated_call_errors() -> None:
    """Opus re-audit P1-1: failed reset() or repeated sticky WorkerCallError reboots world."""
    from chamber.rollout.wire import WorkerCallError

    class ResetBrokenWorld(FakeWorld):
        async def reset(self, seed: int, options: Any = None) -> dict[str, Any]:
            if self.worker_id.endswith("-w1"):
                raise WorkerCallError("CUDA illegal memory access on reset")
            return await super().reset(seed, options)

    class StickyStepBrokenWorld(FakeWorld):
        async def step(self, action: Any) -> StepResult:
            if self.worker_id.endswith("-w1"):
                raise WorkerCallError("bad action", error_kind="invalid_action")
            return await super().step(action)

        async def step_chunk(self, actions: Any) -> StepResult:
            if self.worker_id.endswith("-w1"):
                raise WorkerCallError("bad action", error_kind="invalid_action")
            return await super().step_chunk(actions)

    async def main() -> None:
        # 1) A failed reset() immediately recycles the poisoned worker.
        p1 = WarmWorldPool(
            WorkerSpec(name="rst"),
            lambda spec, lease, wid: ResetBrokenWorld(wid),
            GpuPool([]),
            size=1,
        )
        async with AsyncRolloutPool(p1, FakePolicy(), max_turns=2) as r1:
            t1 = await r1.run(requests(2))
        assert t1[0].error is not None and t1[1].error is None
        assert p1.counters.restarts == 1 and t1[1].worker_id.endswith("-w2")

        # 2) Repeated sticky step WorkerCallError recycles after max_consecutive_call_errors=2.
        p2 = WarmWorldPool(
            WorkerSpec(name="sticky"),
            lambda spec, lease, wid: StickyStepBrokenWorld(wid),
            GpuPool([]),
            size=1,
        )
        async with AsyncRolloutPool(
            p2, FakePolicy(), max_turns=2, max_consecutive_call_errors=2
        ) as r2:
            t2 = await r2.run(requests(3))
        assert t2[0].error is not None and t2[1].error is not None and t2[2].error is None
        assert p2.counters.restarts == 1 and t2[2].worker_id.endswith("-w2")

    FakeWorld.instances.clear()
    asyncio.run(main())


def test_direct_acquire_waiter_wakes_when_pool_dies() -> None:
    """Opus re-audit P2: a direct pool.acquire() waiter raises instead of hanging on death."""
    boots = 0

    def factory(spec: WorkerSpec, lease: Any, wid: str) -> WorldWorker:
        nonlocal boots
        boots += 1
        if boots > 1:
            raise RuntimeError("replacement failed")
        return FakeWorld(wid)

    async def main() -> None:
        pool = WarmWorldPool(WorkerSpec(name="die"), factory, GpuPool([]), size=1)
        await pool.start()
        slot = await pool.acquire()
        waiter = asyncio.create_task(pool.acquire())
        await asyncio.sleep(0.02)
        with pytest.raises(RolloutError, match="no live worker"):
            await pool.release(slot, broken=True)
        with pytest.raises(RolloutError, match="no live worker"):
            await asyncio.wait_for(waiter, timeout=1.0)
        await pool.close()

    asyncio.run(main())
