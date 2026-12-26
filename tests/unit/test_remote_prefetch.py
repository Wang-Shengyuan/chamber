import asyncio
import sys
import time
from datetime import UTC, datetime

import numpy as np
import pytest
from aiohttp import ClientSession

from chamber.gpu.pool import GpuPool
from chamber.rollout import remote
from chamber.rollout.episode import EpisodeConfig, EpisodeResult
from chamber.rollout.harnesses import open_rua
from chamber.rollout.protocol import RolloutRequest
from chamber.rollout.warm_pool import MultiTaskWorldPool, WarmWorldPool, WorkerSpec
from tests.unit.test_rollout_pool import FakeWorld
from tests.unit.test_rollout_remote import PAYLOAD, TASK


def test_shared_reset_budget():
    async def run():
        active = peak = 0

        class Slow(FakeWorld):
            async def reset(self, seed, options=None):
                nonlocal active, peak
                active += 1
                peak = max(peak, active)
                await asyncio.sleep(0.025)
                active -= 1
                return await super().reset(seed, options)

        def factory(spec, lease, name):
            return Slow(name)

        specs = [WorkerSpec(name, task_dir=name) for name in ("a", "b")]
        with pytest.raises(ValueError):
            WarmWorldPool(specs[0], factory, GpuPool([]), max_parallel_resets=0)
        async with MultiTaskWorldPool(
            specs, factory, GpuPool([]), sizes=3, max_parallel_resets=2
        ) as pool:
            await pool.warmup({"a": 3, "b": 3})
            assert await pool.prefetch("a", 0)
            slots = [await pool.acquire(RolloutRequest("ab"[i % 2], i)) for i in range(6)]
            assert not await pool.prefetch("a", 7)
            await asyncio.gather(*(s.worker.reset(i) for i, s in enumerate(slots)))
            assert peak == 2 and pool.summary()["reset_wait_ms"] >= 25
            assert pool.summary()["prefetched_resets"] == 1
            await asyncio.gather(*(pool.release(s) for s in slots))

    asyncio.run(asyncio.wait_for(run(), 4))


def test_unrelated_checkout_keeps_prepared_slot():
    async def run():
        async with WarmWorldPool(
            WorkerSpec("demo"),
            lambda spec, lease, name: FakeWorld(name),
            GpuPool([]),
            size=2,
            max_parallel_resets=1,
        ) as pool:
            assert await pool.prefetch("demo", 2)
            for seed in (1, 2):
                slot = await pool.acquire(RolloutRequest("demo", seed))
                assert (await slot.worker.reset(seed))["goal"] == seed
                await pool.release(slot)
            assert pool.counters.prefetched_resets == 1

    asyncio.run(run())


@pytest.mark.parametrize("harness", ["direct", "direct-vlm", "open-rua"])
def test_http_prefetch(monkeypatch, harness):
    calls = []

    class Slow(FakeWorld):
        async def reset(self, seed, options=None):
            calls.append((seed, options))
            await asyncio.sleep(0.04)
            return dict(action_dim=1, instruction=str(seed), rgb=np.zeros((2, 2, 3), np.uint8))

    async def launch(python, runtime, workspace, bridge, cfg, episode, *args):
        assert runtime == "codex" and bridge.summary()["instruction"] == "42"
        episode.turns = 1

    async def direct(worker, request, **kwargs):
        start = time.monotonic()
        obs = await worker.reset(request.seed, request.metadata)
        assert obs["instruction"] == str(request.seed)
        return EpisodeResult(reset_sec=time.monotonic() - start, reset_done_at=datetime.now(UTC))

    monkeypatch.setattr(open_rua, "_install", lambda _: sys.executable)
    monkeypatch.setattr(open_rua, "_launch", launch)
    monkeypatch.setattr(remote, "run_skycap_episode", direct)

    async def run():
        pool = MultiTaskWorldPool(
            [WorkerSpec("world", task_dir=str(TASK))],
            lambda spec, lease, name: Slow(name),
            GpuPool([]),
            sizes=2,
            max_parallel_resets=1,
        )
        app = remote.RolloutServer(pool, {("demo", "task", "1"): TASK}, token="test")
        await pool.warmup({TASK: 2})
        headers = {"Authorization": "Bearer test"}
        config = dict(harness=harness, harness_runtime="codex")
        targets = [dict(dataset="demo@1", task_id="task", seed=i) for i in (9, 42, 7)]
        async with await asyncio.start_server(app.handle, "127.0.0.1", 0) as server:
            url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            try:
                path = url + "/v1/prefetch"
                assert (await remote.post_json(path, {}, {}, 2))[0] == 401
                bad = {"tasks": [targets[0], targets[1] | {"dataset": "missing"}]}
                assert (await remote.post_json(path, bad, headers, 2))[0] == 400
                assert not calls
                client = remote.RemoteClient(
                    EpisodeConfig(remote_rollout_urls=(url,), remote_rollout_token="test", **config)
                )
                busy = [await pool.acquire(TASK) for _ in range(2)]
                assert (await client.prefetch(targets)).skipped == 3
                for slot in busy:
                    await pool.release(slot)
                result = await client.prefetch(targets)
                assert (result.scheduled, result.skipped) == (2, 1)
                async with ClientSession(headers=headers) as http:

                    async def stats():
                        async with http.get(url + "/v1/stats") as response:
                            return await response.json()

                    while (await stats())["prefetch_pending"]:
                        await asyncio.sleep(0.005)
                    status, data = await remote.post_json(
                        url + "/v1/rollout", PAYLOAD | {"config": config}, headers, 2
                    )
                    assert status == 200, data
                    assert data["timings_ms"]["reset_ms"] < 10
                    assert data["timings_ms"]["reset_wait_ms"] == 0
                    summary = await stats()
                    assert summary["max_parallel_resets"] == summary["prefetched_resets"] == 1
                    assert summary["reset_wait_ms"] >= 20
                    assert [seed for seed, _ in calls] == [9, 42]
                    agent = calls[1][1].get("_chamber_agent_session", False)
                    assert agent == (harness == "open-rua")
                    if harness != "open-rua":

                        async def rollout(seed):
                            return await remote.post_json(
                                url + "/v1/rollout", PAYLOAD | {"seed": seed}, headers, 2
                            )

                        results = await asyncio.gather(rollout(3), rollout(4))
                        assert max(r["timings_ms"]["reset_wait_ms"] for _, r in results) >= 10
            finally:
                await app.close()

    asyncio.run(asyncio.wait_for(run(), 6))
