import asyncio
import json
import os
import random
import signal
import socket
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from typer.testing import CliRunner

from chamber.cli.main import app
from chamber.gpu.pool import GpuPool
from chamber.rollout import remote, shards
from chamber.rollout.episode import EpisodeConfig
from chamber.rollout.protocol import RolloutRequest
from chamber.rollout.server_config import ResourceLimits, ServerConfig
from chamber.rollout.warm_pool import MultiTaskWorldPool, WorkerSpec
from tests.unit.test_native_adapter import make_slider_suite
from tests.unit.test_rollout_pool import FakeWorld


def test_partition_and_cli(monkeypatch, tmp_path):
    serve = AsyncMock()
    monkeypatch.setattr(remote, "serve_rollout", serve)
    args = [
        "serve-rollout",
        "--registry",
        str(tmp_path),
        "--sim-gpus",
        "7,1,3,5,4",
        "--shards",
        "2",
        "--workers",
        "9",
        "--max-queue",
        "1",
        "--max-parallel-resets",
        "5",
        "--max-parallel-harness-starts",
        "2",
    ]
    runner = CliRunner()
    assert runner.invoke(app, args).exit_code == 0
    cfg = serve.await_args.args[0]
    a, b = shards.partition(cfg)
    assert cfg.urls == ("http://127.0.0.1:8765", "http://127.0.0.1:8766")
    assert (a.gpu_ids, b.gpu_ids) == ((7, 1, 3), (5, 4))
    assert a.limits == ResourceLimits(
        workers=5,
        max_queue=1,
        max_parallel_boots=2,
        max_parallel_resets=3,
        max_parallel_harness_starts=1,
    )
    assert b.limits == replace(a.limits, workers=4, max_queue=0, max_parallel_resets=2)
    assert a.shards == b.shards == 1 and b.port == a.port + 1
    assert shards.partition(a) == [a]
    for bad in (["--port", "65535"], ["--workers", "1"], ["--shards", "6"], ["--shards", "0"]):
        assert runner.invoke(app, args + bad).exit_code == 2
    monkeypatch.setattr(shards, "host_worker_limit", lambda ram: 7)
    monkeypatch.setattr(GpuPool, "discover", lambda: SimpleNamespace(devices={2: None, 7: None}))
    auto = shards.partition(replace(cfg, limits=ResourceLimits(), gpu_ids=()))
    assert [s.limits.auto_worker_cap for s in auto] == [4, 3]
    assert [s.gpu_ids for s in auto] == [(2,), (7,)]


def test_affinity_across_clients_and_overload(monkeypatch):
    urls = ("http://a", "http://b", "http://c")
    config = EpisodeConfig(remote_rollout_urls=urls)
    calls = []
    task = dict(dataset="d@1", task_id="x")
    client = remote.RemoteClient(config)
    home = next(iter(client.group_tasks([task])))
    client.inflight[home] = 8

    async def post(url, *args):
        calls.append(url)
        if len(calls) == 3:
            return 429, {"admitted": False, "retry_after": 0}
        return 200, dict(
            reward=1, success=True, turns=1, sim_steps=1, stop_reason="ok", breakdown={}
        )

    async def run():
        for seed, instance in enumerate([client, remote.RemoteClient(config), client, client]):
            req = RolloutRequest("elsewhere", seed, metadata=task)
            await instance.run_episode(req, "http://policy", "m")
        assert client.inflight[home] == 8
        assert calls[:3] == [urls[home] + "/v1/rollout"] * 3
        assert calls[3] != calls[0] and calls[4] == calls[0]

    monkeypatch.setattr(remote, "post_json", post)
    asyncio.run(run())


def test_prefetch_overlaps_reset_with_second_boot():
    async def run():
        reset = asyncio.Event()
        calls = []

        class World(FakeWorld):
            async def start(self):
                if self.worker_id.endswith("w2"):
                    await reset.wait()

            async def reset(self, seed, options=None):
                calls.append(seed)
                reset.set()
                return await super().reset(seed, options)

        path = Path("/task")
        pool = MultiTaskWorldPool(
            [WorkerSpec("demo", task_dir=str(path))],
            lambda spec, lease, name: World(name),
            GpuPool([]),
            sizes=2,
            max_parallel_boots=1,
            max_parallel_resets=1,
        )
        server = remote.RolloutServer(pool, {("d", "x", "1"): path}, token="test")
        async with await asyncio.start_server(server.handle, "127.0.0.1", 0) as listener:
            url = f"http://127.0.0.1:{listener.sockets[0].getsockname()[1]}"
            cfg = EpisodeConfig(remote_rollout_urls=(url,), remote_rollout_token="test")
            client = remote.RemoteClient(cfg)
            try:
                targets = [dict(dataset="d", task_id="x", seed=i) for i in (1, 4)]
                assert (await client.prefetch(targets, warmup=True)).queued == 2
                assert pool.live_workers == 2 and reset.is_set()
                for seed in (4, 1):
                    options = remote._reset_options(cfg)
                    slot = await pool.acquire(RolloutRequest(path, seed, metadata=options))
                    assert (await slot.worker.reset(seed, options))["goal"] == seed
                    await pool.release(slot)
                assert calls == [1, 4] and pool.summary()["prefetched_resets"] == 2
            finally:
                await server.close()

    asyncio.run(asyncio.wait_for(run(), 5))


def port_pair():
    # Pick below macOS (49152+) and Linux (32768+) ephemeral ranges so concurrent
    # bind(..., 0) callers under pytest-xdist cannot steal port or port + 1.
    candidates = list(range(20000, 31998, 2))
    random.shuffle(candidates)
    for port in candidates[:100]:
        with socket.socket() as first, socket.socket() as second:
            try:
                first.bind(("127.0.0.1", port))
                second.bind(("127.0.0.1", port + 1))
            except OSError:
                continue
            return port
    raise AssertionError("no available port pair")


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT, None])
def test_real_siblings_reaped(tmp_path, sig):
    """Use fake GPU telemetry but real HTTP servers, workers and process groups."""
    task = make_slider_suite(tmp_path) / "slide-a"
    with (task.parent / "adapter.py").open("a") as fp:
        fp.write(
            f"\nimport os\nfrom pathlib import Path\nPath({str(tmp_path)!r}, "
            "f'worker-{os.getpid()}').touch()\n"
        )
    registry = [{"name": "demo", "tasks": [{"name": "slide", "path": str(task)}]}]
    (tmp_path / "registry.json").write_text(json.dumps(registry))
    smi = tmp_path / "nvidia-smi"
    smi.write_text("#!/bin/sh\necho '0, GPU-a, 24576, 0'\necho '1, GPU-b, 24576, 0'\n")
    smi.chmod(0o755)
    cfg = ServerConfig("127.0.0.1", port_pair(), (0, 1), tmp_path, shards=2)

    async def run():
        script = """
import asyncio, sys
from pathlib import Path
from chamber.rollout import shards
from chamber.rollout.server_config import ResourceLimits, ServerConfig
spawn = asyncio.create_subprocess_exec
async def track(*a, **kw):
    fake = '''
import runpy
from functools import partial
from chamber.rollout import remote
def read(devices, roots):
    return 128, {i: 24 for i in devices}, {}
remote.LiveAdmission = partial(remote.LiveAdmission, reader=read)
runpy.run_module("chamber.rollout.shards", run_name="__main__")
'''
    child = await spawn(sys.executable, "-c", fake, **kw)
    print(child.pid, flush=True)
    return child
asyncio.create_subprocess_exec = track
asyncio.run(shards.supervise(ServerConfig("127.0.0.1", int(sys.argv[1]), (0,1),
    Path(sys.argv[2]), limits=ResourceLimits(workers=3), shards=2)))
"""
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            script,
            str(cfg.port),
            str(tmp_path),
            stdout=asyncio.subprocess.PIPE,
            env={
                **os.environ,
                "PATH": f"{tmp_path}:{os.environ['PATH']}",
                "CHAMBER_ROLLOUT_TOKEN": "local-test",
            },
        )
        try:
            pids = [int(await proc.stdout.readline()) for _ in range(2)]
            assert json.loads(await proc.stdout.readline())["remote_rollout_urls"] == list(cfg.urls)
            async with httpx.AsyncClient(
                trust_env=False, headers={"Authorization": "Bearer local-test"}
            ) as client:
                for i, url in enumerate(cfg.urls):
                    while proc.returncode is None:
                        try:
                            response = await client.get(url + "/healthz")
                        except httpx.ConnectError:
                            await asyncio.sleep(0.03)
                            continue
                        assert response.json()["gpus"] == [i]
                        assert response.json()["effective_workers"] == 2 - i
                        warm = await client.post(
                            url + "/v1/warmup",
                            json={"tasks": [dict(dataset="demo", task_id="slide", count=1)]},
                        )
                        assert warm.json()["started"] == 1, warm.text
                        break
                    else:
                        pytest.fail("shard exited during startup")
            workers = [int(p.name.split("-")[1]) for p in tmp_path.glob("worker-*")]
            assert len(workers) == 2
            if sig:
                proc.send_signal(sig)
            else:
                os.kill(pids[0], signal.SIGTERM)
            assert (await proc.wait() == 0) == bool(sig)
            for pid in pids + workers:
                with pytest.raises(ProcessLookupError):
                    os.kill(pid, 0)
        finally:
            if proc.returncode is None:
                proc.terminate()
                await proc.wait()

    asyncio.run(asyncio.wait_for(run(), 20))
