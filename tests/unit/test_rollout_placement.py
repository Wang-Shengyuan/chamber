import asyncio
from collections import Counter
from heapq import heapreplace
from math import ceil
from pathlib import Path

import pytest

from chamber.rollout import remote, remote_client, shards
from chamber.rollout.episode import EpisodeConfig
from chamber.rollout.placement import plan_slots, shares
from chamber.rollout.server_config import ResourceLimits, ServerConfig
from chamber.rollout.v1 import PrefetchResult, WarmResult

COSTS = [50.10, 65.74, 47.95, 38.02, 33.19, 54.74, 32.66, 36.56, 38.57, 36.08, 66.41, 52.55]
CAPACITY = (24, 39, 41, 40)


def test_batch_plan(monkeypatch):
    tasks = {("d", str(i)): (cost, 32) for i, cost in enumerate(COSTS)}
    plan = plan_slots(tasks, 144, floor=10, shard_weights=CAPACITY)
    assert plan == plan_slots(tasks, 144, floor=10, shard_weights=CAPACITY)
    assert [plan.slots[k] for k in tasks] == [13, 16, 12, 10, 10, 14, 10, 10, 10, 10, 16, 13]
    assert all(len(homes) == 1 for homes in plan.placement.values())
    assert [sum(h.get(i, 0) for h in plan.placement.values()) for i in range(4)] == list(CAPACITY)

    def replay(budgets):
        jobs = []
        finish = 0
        for key, (duration, count) in tasks.items():
            heap = [0.0] * budgets[key]
            for seed in range(count):
                jobs.append((key, seed))
                heapreplace(heap, heap[0] + duration)
            finish = max(finish, max(heap))
        assert len(set(jobs)) == len(jobs) == 384
        return finish

    assert replay(plan.slots) < 0.85 * replay(dict.fromkeys(tasks, 12))

    urls = tuple(f"http://node{i}" for i in range(4))
    client = remote.RemoteClient(EpisodeConfig(remote_rollout_urls=urls), placement=plan)
    received = []

    async def post(route, payload, *args):
        key = payload["dataset"], payload["task_id"]
        assert route == urls[next(iter(plan.placement[key]))] + "/v1/rollout"
        received.append((key, payload["seed"]))
        await asyncio.sleep(0)
        return 200, {}

    async def run():
        await asyncio.gather(
            *(
                client._post(dict(dataset=d, task_id=t, seed=seed), {})
                for d, t in tasks
                for seed in range(32)
            )
        )

    monkeypatch.setattr(remote, "post_json", post)
    asyncio.run(run())
    assert Counter(received) == Counter((key, seed) for key in tasks for seed in range(32))


def test_caps_work_and_floors():
    assert plan_slots({"a": (1, 0), "b": (2, 1)}, 12, floor=3).slots == {"b": 1}
    assert plan_slots({"a": (1, 8), "b": (1, 16)}, 6).slots == {"a": 2, "b": 4}
    assert shares(4, [1, 1, 1000]) == (1, 1, 2)
    with pytest.raises(ValueError, match="floor"):
        plan_slots({"a": (1, 3), "b": (2, 5)}, 3, floor=2)
    for weights in ([], [1, 0], [float("nan")], [-1], [1] * 5):
        with pytest.raises(ValueError):
            plan_slots({}, 4, shard_weights=weights)
    for values in [(1, -1), (1, 0.1), (0, 2), (float("inf"), 2)]:
        with pytest.raises(ValueError):
            plan_slots({"x": values}, 1)


@pytest.mark.parametrize("total", [71, 73])
def test_weighted_shards_preserve_hard_caps(total):
    config = ServerConfig(
        "localhost",
        8000,
        tuple(range(7)),
        Path("."),
        shards=4,
        shard_weights=CAPACITY,
        limits=ResourceLimits(workers=144, max_parallel_resets=total, max_parallel_boots_per_gpu=1),
    )
    children = shards.partition(config)
    assert tuple(c.limits.workers for c in children) == CAPACITY
    assert all(c.limits.max_parallel_boots_per_gpu == 1 for c in children)
    budgets = [c.limits.max_parallel_resets for c in children]
    assert sum(budgets) == total
    if total == 73:
        assert budgets == [12, 20, 21, 20]
        assert all(ceil(n / b) == 2 for n, b in zip(CAPACITY, budgets, strict=True))


def test_plan_controls_prefetch_warmup_and_concurrent_rollouts(monkeypatch):
    urls = ("http://a", "http://b")
    cfg = EpisodeConfig(remote_rollout_urls=urls)
    task = dict(dataset="d@1", task_id="t")
    targets = [dict(task, seed=i) for i in range(12)]
    plan = plan_slots({("d@1", "t"): (1, 12)}, 3, shard_weights=(2, 1))
    client = remote.RemoteClient(cfg, placement=plan)
    seen, rolled, warm = [], [], []
    peak, active = Counter(), Counter()

    async def prefetch(url, payload, **kwargs):
        seen.extend((t.seed, url) for t in payload.tasks)
        return PrefetchResult(queued=len(payload.tasks), scheduled=0, skipped=0)

    async def boot(url, payload, **kwargs):
        count = payload.tasks[0].count
        warm.append((url, count))
        return WarmResult(started=count)

    async def post(route, payload, *args):
        url = route.removesuffix("/v1/rollout")
        rolled.append((payload["seed"], url))
        active[url] += 1
        peak[url] = max(peak[url], active[url])
        await asyncio.sleep(0)
        active[url] -= 1
        return 200, {}

    monkeypatch.setattr(remote_client, "prefetch", prefetch)
    monkeypatch.setattr(remote_client, "warmup", boot)
    monkeypatch.setattr(remote, "post_json", post)

    async def run():
        assert (await client.prefetch(targets, warmup=True)).queued == 12
        assert (await client.warmup([dict(task, count=12)])).started == 3
        await asyncio.gather(*(client._post(t, {}) for t in targets))
        assert sorted(seen) == sorted(rolled)
        assert sorted(s for s, _ in rolled) == list(range(12))
        assert peak == {urls[0]: 2, urls[1]: 1}
        assert sorted(warm) == sorted(list(peak.items()) * 2)
        with pytest.raises(ValueError, match="conflicts"):
            await client.prefetch(targets, node=0)

    asyncio.run(run())


def test_explicit_node_survives_overload(monkeypatch):
    cfg = EpisodeConfig(remote_rollout_urls=("http://a", "http://b"))
    client = remote.RemoteClient(cfg)
    target = dict(dataset="d", task_id="t", seed=11)
    node = 1 - remote_client.task_node(target, 2)
    calls = []

    async def prefetch(url, *args, **kwargs):
        calls.append(url)
        return PrefetchResult(scheduled=1, skipped=0)

    async def post(url, *args):
        calls.append(url.removesuffix("/v1/rollout"))
        return 429, dict(admitted=False, retry_after=0)

    monkeypatch.setattr(remote_client, "prefetch", prefetch)
    monkeypatch.setattr(remote, "post_json", post)

    async def run():
        await client.prefetch([target], node=node)
        explicit = remote.RemoteClient(cfg, placement={("d", "t"): node})
        for instance in (client, explicit):
            with pytest.raises(remote.RemoteError):
                await instance._post(target, {})
        assert calls == [cfg.remote_rollout_urls[node]] * 3
        # Online sampling can batch prefetch by node without disabling failover.
        sampler = remote.RemoteClient(cfg, pin_prefetch=False)
        await sampler.prefetch([target], node=1 - node)
        with pytest.raises(remote.RemoteError):
            await sampler._post(target, {})
        assert set(calls[-2:]) == set(cfg.remote_rollout_urls)

    asyncio.run(run())
