"""Offline admission, coalescing and public wire regressions."""

import asyncio
import json
import subprocess
import sys
import time

import pytest

from chamber.gpu.pool import GpuPool
from chamber.rollout import remote
from chamber.rollout.coalescing import EpisodePool
from chamber.rollout.episode import EpisodeConfig, EpisodeResult
from chamber.rollout.harness import HarnessError
from chamber.rollout.protocol import PolicyError, RolloutRequest
from chamber.rollout.v1 import PrefetchInput, RolloutInput, RolloutOutput, Timings
from chamber.rollout.warm_pool import MultiTaskWorldPool, WorkerSpec
from tests.unit.test_rollout_pool import FakeVectorWorld, FakeWorld
from tests.unit.test_rollout_remote import PAYLOAD, TASK, serving


@pytest.mark.parametrize("enabled", [False, True])
def test_codex_multi_agent_wire(enabled):
    cfg = EpisodeConfig(harness="open-rua", remote_rollout_urls=("http://node",))
    assert cfg.codex_multi_agent is False
    cfg.codex_multi_agent = enabled
    options = remote.RemoteClient(cfg)._episode_options()
    prefetch = PrefetchInput(
        tasks=[dict(dataset="demo", task_id="one", seed=1)], config=options
    ).model_dump(exclude_unset=True)
    assert prefetch["config"] == options
    assert ("codex_multi_agent" in options) is enabled
    data = RolloutInput.model_validate_json(json.dumps({**PAYLOAD, "config": options}))
    assert remote.RolloutServer._episode_config(data.config).codex_multi_agent is enabled


def test_remote_rejects_launch_overrides_even_without_strict_mode(monkeypatch):
    async def run():
        async with serving(monkeypatch, None) as (server, url):
            assert not server.strict
            for override in ({"adapter": "pkg.mod:World"}, {"adapter_kwargs": {"x": 1}}):
                for extra in (override, {"config": override}, {"reset_options": override}):
                    status, body = await remote.post_json(
                        url + "/v1/rollout", PAYLOAD | extra, {}, 2
                    )
                    assert status == 400 and not body["admitted"]
            assert not server.pool.requests

    asyncio.run(run())


def test_framework_free():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
class Block:
    def find_spec(self,fullname,*args):
        if fullname.split('.')[0] in ('skyrl','verl','ray','torch'):
            raise AssertionError(fullname)
sys.meta_path.insert(0,Block())
from chamber.rollout import protocol, episode, v1, transport, remote, remote_client
from chamber.rollout import coalescing, warm_pool, harness
from chamber.rollout.harnesses import open_rua, agent2act
assert 'chamber.rollout.skyrl_adapter' not in sys.modules
assert 'chamber.rollout.verl_adapter' not in sys.modules
""",
        ],
        check=True,
    )


def make_pool(factory, size=12, width=1):
    spec = WorkerSpec("world", task_dir=str(TASK), num_envs=width, max_envs=width)
    return MultiTaskWorldPool([spec], factory, GpuPool([]), sizes=size, max_parallel_boots=4)


def test_parallel_scalar_boot():
    async def run():
        active = peak = 0
        starts = []

        class Slow(FakeWorld):
            async def start(self):
                nonlocal active, peak
                active += 1
                peak = max(peak, active)
                starts.append(time.monotonic())
                await asyncio.sleep(0.05)
                active -= 1

        async with make_pool(lambda spec, lease, w: Slow(w)) as pool:
            episodes = EpisodePool(pool)
            barrier = asyncio.Barrier(12)

            async def episode(worker):
                await barrier.wait()
                return worker.worker_id

            ids = await asyncio.gather(
                *(episodes.run(RolloutRequest(TASK, i), episode) for i in range(12))
            )
            assert len(set(ids)) == 12 and peak == 4
            assert starts[-1] - starts[0] < 0.40  # serial lower bound = 11 x 50 ms
            print(f"12 boots, peak {peak}, last start after {starts[-1] - starts[0]:.3f}s")

    asyncio.run(asyncio.wait_for(run(), 3))


@pytest.mark.parametrize("hint", [True, False])
def test_vector_still_coalesces(hint):
    async def run():
        async with make_pool(lambda spec, lease, w: FakeVectorWorld(w), width=4) as pool:
            if not hint:
                pool.scalar_hint = lambda _: None
            episodes = EpisodePool(pool, coalesce_window_ms=100)

            async def episode(worker):
                await worker.reset(0)
                return await worker.verify()

            results = await asyncio.gather(
                *(episodes.run(RolloutRequest(TASK, i), episode) for i in range(4))
            )
            assert len(results) == 4 and pool.summary()["acquires"] == 1

    asyncio.run(asyncio.wait_for(run(), 3))


def test_warmup_contract(tmp_path, monkeypatch):
    async def episode(worker, request, **kwargs):
        return EpisodeResult(harness_exit_code=0)

    monkeypatch.setattr(remote, "run_skycap_episode", episode)
    registry = [dict(name="demo", version="1", tasks=[dict(name="task", path="registered")])]
    (tmp_path / "registry.json").write_text(json.dumps(registry))
    pool = MultiTaskWorldPool(
        [WorkerSpec("world", task_dir=str(tmp_path / "registered"))],
        lambda spec, lease, w: FakeWorld(w),
        GpuPool([]),
        sizes=3,
        max_parallel_boots=2,
    )
    app = remote.RolloutServer(
        pool,
        remote.registry_tasks(tmp_path),
        token="test",
        strict=True,
        callback_allowlist=["http://127.0.0.1:18766"],
    )
    headers = {"Authorization": "Bearer test"}

    async def run():
        async with await asyncio.start_server(app.handle, "127.0.0.1", 0) as server:
            url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/"
            try:
                warm = {"tasks": [dict(dataset="demo@1", task_id="task", count=1000000)]}
                assert (await remote.post_json(url + "warmup", warm, {}, 2))[0] == 401
                for n in (3, 0):
                    assert await remote.post_json(url + "warmup", warm, headers, 2) == (
                        200,
                        {"started": n},
                    )
                args = dict(
                    PAYLOAD,
                    request_id="request-1",
                    attempt=2,
                    policy_base_url="http://127.0.0.1:18766/t/unique/v1",
                )
                for bad in (
                    dict(unknown=1),
                    dict(dataset="demo@2"),
                    dict(task_dir="/registered"),
                    dict(policy_base_url="http://127.0.0.1:18767/t"),
                    dict(config={"max_tokens": False}),
                ):
                    status, body = await remote.post_json(url + "rollout", args | bad, headers, 2)
                    assert status == 400 and not body["admitted"] and body["stage"] == "validation"
                    assert body["request_id"] == "request-1"
                status, body = await remote.post_json(url + "rollout", args, headers, 2)
                result = RolloutOutput.model_validate(body)
                assert status == 200 and result.resolved_dataset_version == "1"
                assert result.worker.reused and not result.worker.cold_boot
                assert result.episode().metrics()["request_id"] == "request-1"
                assert body["exit_code"] == body["harness_exit_code"] == 0
                spans = body["timings_ms"]
                assert (
                    spans.keys() == Timings.model_fields.keys() and spans["policy_http_ms"] is None
                )
                assert all(0 <= v <= spans["total_ms"] for v in spans.values() if v is not None)
                assert spans["slot_wait_ms"] >= spans["boot_ms"] == 0
            finally:
                await app.close()

    asyncio.run(asyncio.wait_for(run(), 5))


@pytest.mark.parametrize(
    ("error", "status", "stage"),
    [
        (ValueError, 500, "episode"),
        (HarnessError, 500, "harness"),
        (PolicyError, 502, "callback"),
        (TimeoutError, 504, "episode"),
    ],
)
def test_runtime_error(monkeypatch, error, status, stage):
    async def crash(*args, **kwargs):
        raise error("private prompt")

    async def run():
        async with serving(monkeypatch, crash) as (_, url):
            code, body = await remote.post_json(url + "/v1/rollout", PAYLOAD, {}, 2)
            assert code == status and body["admitted"] and body["stage"] == stage
            assert body["request_id"] and "private" not in str(body)
            assert body["sim_steps_executed"] == 0 and type(body["retryable"]) is bool

    asyncio.run(run())


def test_warmup_yields_to_rollouts():
    async def run():
        started = asyncio.Event()

        class Slow(FakeWorld):
            async def start(self):
                if not started.is_set():
                    started.set()
                    await asyncio.Event().wait()

        async with make_pool(lambda spec, lease, w: Slow(w), size=1) as pool:
            warm = asyncio.create_task(pool.warmup({TASK: 1}))
            await started.wait()
            slot = await pool.acquire(RolloutRequest(TASK, 1))
            try:
                assert await warm == 0
                assert pool.summary()["booting"] == 0
                assert pool.live_workers == 1 and await pool.warmup({TASK: 1}) == 0
            finally:
                await pool.release(slot)

    asyncio.run(asyncio.wait_for(run(), 2))
