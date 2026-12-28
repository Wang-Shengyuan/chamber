"""Remote episodes use registry identities and a routable harness URL."""

import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import ClientSession

from chamber.environments import oci_worker
from chamber.gpu.pool import GpuDevice, GpuLease, GpuPool
from chamber.rollout import ChamberRemoteVerlAgentLoop, packing, remote
from chamber.rollout.protocol import RolloutError, RolloutRequest, WorkerCapabilities
from chamber.rollout.server_config import IsolationConfig, ResourceLimits, ServerConfig
from chamber.rollout.skyrl_adapter import ChamberSkycapConfig, ChamberSkycapGenerator, SkycapEpisode
from chamber.rollout.warm_pool import WorkerSlot, WorkerSpec
from tests.unit import test_rollout_skyrl_skycap as sky
from tests.unit.test_native_adapter import make_slider_suite


def test_remote_identity_and_callback(monkeypatch):
    async def main(policy):
        pool = sky.libero_pool()
        app = remote.RolloutServer(pool, {("demo", "different-name"): sky.TASK}, token="test")
        async with await asyncio.start_server(app.handle, "127.0.0.1", 0) as server:
            url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            gen = ChamberSkycapGenerator(
                sky.generator_cfg(),
                dict(
                    remote_rollout_urls=[url],
                    remote_rollout_token="test",
                    skycap_public_base_url=policy.url + "/",
                    max_turns=2,
                    chunk=2,
                ),
                [policy.url],
                None,
                include_images=True,
                hooks=sky.fake_hooks(policy),
            )
            batch = sky.batch(1, 1)
            batch["prompts"] = ["remote-only"]
            batch["env_extras"][0]["extra_info"] = {
                "dataset": "demo@1.0",
                "task_id": "different-name",
                "seed": 0,
            }
            try:
                out = await gen.generate(batch, disable_tqdm=True)
                assert out["rollout_metrics"]["chamber/sim_steps_mean"] == 4
                assert len(out["pixel_values"][0]) == 2 * sky.CAMERAS
            finally:
                await gen.close()
                await app.close()

    monkeypatch.delenv("CHAMBER_ROLLOUT_TOKEN", raising=False)
    with sky.MockSkycap(sky.always(f"[{sky.ACTION},{sky.ACTION}]")) as policy:
        asyncio.run(asyncio.wait_for(main(policy), 20))


@pytest.mark.parametrize(
    ("public", "expected"),
    [(None, "https://relay/t/abc/v1"), ("https://sim/proxy/", "https://sim/proxy/t/abc/v1")],
)
def test_policy_route(monkeypatch, public, expected):
    async def post(url, payload, headers, timeout):
        assert payload["policy_base_url"] == expected
        assert payload["task_dir"] == "/remote/task"
        assert payload["config"]["stop_on_length"]
        return 200, dict(
            reward=1, success=True, turns=1, sim_steps=3, stop_reason="done", breakdown={}
        )

    monkeypatch.setattr(remote, "post_json", post)
    cfg = ChamberSkycapConfig(
        remote_rollout_urls=["http://worker"], skycap_public_base_url=public, stop_on_length=True
    )
    trajectory = SimpleNamespace(
        base_url="http://private/t/abc/v1", exposed_base_url="https://relay/t/abc/v1", api_key="k"
    )
    request = RolloutRequest("/remote/task", 42)
    from chamber.rollout.skyrl_adapter import policy_route

    route = policy_route(trajectory, cfg)
    assert asyncio.run(
        remote.RemoteClient(cfg).run_episode(request, route, "model", trajectory.api_key)
    ).success


@pytest.mark.parametrize(
    "kwargs",
    [{"skycap_port": 65536}, {"skycap_public_base_url": "file:///tmp"}, {"skycap_port": 0}],
)
def test_invalid_forwarding(kwargs):
    with pytest.raises(ValueError, match="skycap"):
        ChamberSkycapConfig(**kwargs)


@pytest.mark.parametrize("stop", [True, False])
def test_open_rua_length_budget(stop):
    from aiohttp import ClientSession, web
    from aiohttp.test_utils import TestServer

    from chamber.rollout.harnesses.open_rua import _gateway
    from chamber.rollout.skyrl_adapter import SkycapEpisode

    async def truncated(request):
        return web.json_response(
            {
                "choices": [
                    {"message": {"role": "assistant", "content": "part"}, "finish_reason": "length"}
                ]
            }
        )

    async def main():
        app = web.Application()
        app.router.add_post("/chat/completions", truncated)
        bridge = SimpleNamespace(render=lambda: {"images": []})
        cfg = ChamberSkycapConfig(harness="open-rua", stop_on_length=stop)
        ep = SkycapEpisode()
        async with (
            TestServer(app) as server,
            ClientSession() as client,
            _gateway(bridge, ep, cfg, str(server.make_url("/")), None, "m", None) as route,
        ):
            endpoint, limit = route
            body = {"messages": [{"role": "user", "content": "prompt"}]}
            request = asyncio.create_task(client.post(endpoint + "/chat/completions", json=body))
            if stop:
                await limit.wait()
                assert not request.done() and ep.stop_reason == "max_tokens"
                request.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await request
            else:
                assert (await request).status == 200 and not limit.is_set()
            assert ep.turns == ep.format_errors == 1

    asyncio.run(asyncio.wait_for(main(), 5))


def test_host_ram_budget(monkeypatch):
    files = {
        "memory.max": str(16 << 30),
        "memory.current": str(6 << 30),
        "meminfo": f"MemAvailable: {32 << 20} kB",
    }
    monkeypatch.setattr(Path, "read_text", lambda path: files[path.name])
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    assert packing.available_ram_gb() == 10
    assert packing.host_worker_limit(4) == 2
    files["memory.current"] = files["memory.max"]
    with pytest.raises(RolloutError, match="Insufficient RAM"):
        packing.host_worker_limit(4)
    files["memory.max"] = "max"
    assert packing.available_ram_gb() == 32
    files["meminfo"] = ""
    monkeypatch.setattr(os, "sysconf", {"SC_AVPHYS_PAGES": 1 << 20, "SC_PAGE_SIZE": 4096}.get)
    assert packing.available_ram_gb() == 4


@pytest.mark.parametrize(
    ("devices", "cores", "ram", "workers", "expected"),
    [
        (1, 64, 128, "auto", 3),
        (2, 64, 128, None, 6),
        (2, 4, 128, "auto", 2),
        (2, 64, 6, "auto", 1),
        (2, 4, 6, 5, 5),
    ],
)
def test_worker_capacity(monkeypatch, devices, cores, ram, workers, expected):
    monkeypatch.setattr(os, "cpu_count", lambda: cores)
    monkeypatch.setattr(packing, "available_ram_gb", lambda: ram)
    gpus = GpuPool(GpuDevice(i, None, 24, 2) for i in range(devices))
    spec = WorkerSpec("world", vram_gb=5)
    pool = remote._worker_pool(
        [spec], None, gpus, ResourceLimits(workers=workers, lease_timeout_s=12)
    )
    assert pool.size == expected
    assert remote.RolloutServer(pool, {}).max_queue == 2 * expected
    assert next(iter(pool.pools.values())).lease_timeout_s == 12
    if not isinstance(workers, int):
        plan = next(iter(pool.decisions.values()))
        assert plan.topology == "disaggregated" and not plan.policy_gpus
        assert plan.sim_gpus == tuple(range(devices))
        assert plan.vram_per_worker_gb == 5.5


@pytest.mark.parametrize("scalar", [False, True])
def test_remote_agent_packing(monkeypatch, tmp_path, scalar):
    monkeypatch.setattr(packing, "host_worker_limit", lambda _: 12)
    gpus = GpuPool([GpuDevice(0, None, 32, 0)])
    spec = WorkerSpec(
        "world",
        command=("python", "--num-envs", "1"),
        task_dir=str(tmp_path),
        vram_gb=5,
        max_envs=8,
        vram_per_env_gb=1,
    )
    pool = remote._worker_pool(
        [spec], None, gpus, ResourceLimits(lease_timeout_s=12, scalar=scalar)
    )
    app = remote.RolloutServer(pool, {("demo", "world"): tmp_path})
    payload = dict(
        dataset="demo",
        task_id="world",
        seed=1,
        model_name="test",
        policy_base_url="http://localhost:8080",
    )
    app._validate(payload)
    payload["config"] = {"harness": "open-rua"}
    assert pool.pool_for(tmp_path).spec.num_envs == (1 if scalar else 8)
    assert pool.size == (4 if scalar else 2)
    if scalar:
        app._validate(payload)
    else:
        with pytest.raises(ValueError, match="--scalar"):
            app._validate(payload)


def test_serve_cli(monkeypatch, tmp_path):
    from typer.testing import CliRunner

    from chamber.cli.main import app

    serve = AsyncMock()
    monkeypatch.setattr(remote, "serve_rollout", serve)
    monkeypatch.delenv("CHAMBER_SANDBOX", raising=False)
    monkeypatch.delenv("CHAMBER_MAX_PARALLEL_HARNESS_STARTS", raising=False)
    args = ["serve-rollout", "--registry", str(tmp_path), "--gpu-ids", "0,1"]
    runner = CliRunner()
    assert runner.invoke(app, args).exit_code == 0
    assert serve.await_args.args[0].limits.workers == "auto"
    assert serve.await_args.args[0].limits.scalar is False
    assert serve.await_args.args[0].isolation.sandbox == "local"
    assert runner.invoke(app, args + ["--sandbox", "auto"]).exit_code == 2
    assert serve.await_args.args[0].limits.max_parallel_resets is None
    assert runner.invoke(app, args + ["--max-parallel-resets", "0"]).exit_code == 2
    extra = [
        "--scalar",
        "--sandbox",
        "oci",
        "--workers",
        "16",
        "--max-queue",
        "0",
        "--lease-timeout-s",
        "30",
        "--strict",
        "--max-parallel-boots",
        "3",
        "--max-parallel-resets",
        "2",
        "--callback-allowlist",
        "http://localhost:8080",
    ]
    assert runner.invoke(app, args + extra).exit_code == 0
    assert serve.await_args.args[0].limits.workers == 16
    config = serve.await_args.args[0]
    assert config.limits == ResourceLimits(
        workers=16,
        scalar=True,
        max_queue=0,
        lease_timeout_s=30,
        max_parallel_boots=3,
        max_parallel_resets=2,
    )
    assert config.isolation == IsolationConfig(
        sandbox="oci", strict=True, callback_allowlist=("http://localhost:8080",)
    )
    for invalid in ("0", "-2", "many"):
        assert runner.invoke(app, args + ["--workers", invalid]).exit_code == 2
    for option in ("--lease-timeout-s", "--per-episode-ram-gb"):
        assert runner.invoke(app, args + [option, "nan"]).exit_code == 2
    assert serve.await_count == 2
    monkeypatch.setenv("CHAMBER_MAX_PARALLEL_RESETS", "5")
    monkeypatch.setenv("CHAMBER_MAX_PARALLEL_HARNESS_STARTS", "8")
    monkeypatch.setenv("CHAMBER_SANDBOX", "oci")
    assert runner.invoke(app, args).exit_code == 0
    assert serve.await_args.args[0].limits.max_parallel_resets == 5
    assert serve.await_args.args[0].limits.max_parallel_harness_starts == 8
    assert serve.await_args.args[0].isolation.sandbox == "oci"
    assert runner.invoke(app, args + ["--max-parallel-harness-starts", "0"]).exit_code == 2
    assert (
        runner.invoke(
            app,
            args
            + [
                "--sandbox",
                "local",
                "--private-shm",
                "--calibrate-vram",
                "--max-parallel-harness-starts",
                "3",
            ],
        ).exit_code
        == 0
    )
    assert (
        serve.await_args.args[0].isolation.private_shm
        and serve.await_args.args[0].limits.calibrate_vram
    )
    assert serve.await_args.args[0].limits.max_parallel_harness_starts == 3
    assert serve.await_args.args[0].isolation.sandbox == "local"


@pytest.fixture
def registered_world(tmp_path, monkeypatch):
    task = make_slider_suite(tmp_path) / "slide-a"
    registry = [{"name": "demo", "tasks": [{"name": "slide", "path": str(task)}]}]
    (tmp_path / "registry.json").write_text(json.dumps(registry))
    monkeypatch.setattr(GpuPool, "discover", lambda ids: GpuPool([GpuDevice(3, None, 32, 0)]))
    monkeypatch.setattr(oci_worker, "bwrap_proc_mode", lambda *a, **kw: "mount")
    monkeypatch.setattr(oci_worker, "_libraries", lambda: {"libcuda.so.1": "/host/libcuda.so.1"})
    monkeypatch.setenv("CHAMBER_OCI_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("CHAMBER_OCI_PYTHON", raising=False)
    image = tmp_path / "rootfs"
    python = image / "usr/bin/python"
    python.parent.mkdir(parents=True)
    python.touch(mode=0o755)
    monkeypatch.setenv("CHAMBER_OCI_ROOTFS", str(image))
    return task


def _declare_image(task):
    with (task / "task.toml").open("a") as f:
        f.write('deps = {docker_image = "example:1"}\n[metadata.chamber.resources]\n')
        f.write("gpus = 1\nvram_gb = 2.0\n")


@pytest.mark.parametrize("sandbox", ["local", "oci"])
def test_serve_worker_is_node_owned(tmp_path, monkeypatch, registered_world, sandbox):
    _declare_image(registered_world)
    monkeypatch.setenv("CHAMBER_ROLLOUT_TOKEN", "host-only")
    monkeypatch.setenv("OPENAI_API_KEY", "model-marker")
    monkeypatch.setenv("CHAMBER_POLICY_API_KEY", "service-marker")
    monkeypatch.setenv("CHAMBER_ASSET_MODELS", "/models")
    if sandbox == "oci":
        monkeypatch.setenv("CHAMBER_WORLD_PYTHON_MAP", "unused in OCI")
        (tmp_path / "config.json").write_text(
            json.dumps(
                {"config": {"Env": ["CHAMBER_ROLLOUT_TOKEN=image-value", "AWS_REGION=marker"]}}
            )
        )
    server = AsyncMock(side_effect=OSError("stop before bind"))
    monkeypatch.setattr(asyncio, "start_server", server)
    kwargs = {} if sandbox == "local" else {"sandbox": sandbox}
    with pytest.raises(OSError, match="stop before bind"):
        asyncio.run(
            remote.serve_rollout(
                ServerConfig(
                    "localhost",
                    0,
                    (3,),
                    tmp_path,
                    limits=ResourceLimits(workers=1, max_parallel_resets=2),
                    isolation=IsolationConfig(**kwargs),
                )
            )
        )
    app = server.await_args.args[0].__self__
    pool = app.pool.pool_for(registered_world)
    assert app.token == "host-only"
    assert pool.reset_limiter is app.pool.reset_limiter and pool.reset_limiter.limit == 2
    payload = dict(
        dataset="demo", task_id="slide", seed=1, model_name="test", policy_base_url="http://host"
    )
    for field in ("sandbox", "docker_image", "asset_mounts"):
        with pytest.raises(ValueError):
            app._validate({**payload, "config": {field: "untrusted"}})
        data, *_ = app._validate({**payload, field: "untrusted"})
        assert field not in data.model_dump()
    assert pool.spec.sandbox == sandbox
    worker = pool.factory(pool.spec, GpuLease("id", "t", "agent", (3,), 2), "worker")
    assert "CHAMBER_ROLLOUT_TOKEN" not in worker.env
    assert "CHAMBER_ROLLOUT_TOKEN" not in worker.command
    assert "marker" not in repr((worker.env, worker.command))
    assert "image-value" not in repr(worker.command)
    assert worker.env["CHAMBER_ASSET_MODELS"] == "/models"
    assert worker.env["CHAMBER_GPU_INDEX"] == "3"
    if sandbox == "oci":
        assert pool.spec.world_python is None
        assert Path(worker.command[0]).name == "bwrap"
        assert "--unshare-net" in worker.command and "--clearenv" in worker.command
        assert "/dev/nvidia3" in worker.command and "/usr/bin/python" in worker.command
    else:
        assert "--unshare-net" not in worker.command


@pytest.mark.parametrize(
    ("problem", "error", "match"),
    [
        ("image", ValueError, "docker_image"),
        ("bwrap", RolloutError, "bwrap"),
        ("asset", FileNotFoundError, "absent"),
        ("python", RolloutError, "No Python"),
        ("override", RolloutError, "CHAMBER_OCI_PYTHON"),
        ("non-native", ValueError, "native adapter"),
        ("auto", ValueError, "local or oci"),
    ],
)
def test_serve_oci_fails_before_listen(
    tmp_path, registered_world, monkeypatch, example_task, problem, error, match
):
    if problem != "image":
        _declare_image(registered_world)
    if problem == "bwrap":
        monkeypatch.setattr(oci_worker, "bwrap_proc_mode", lambda *a, **kw: None)
    elif problem == "asset":
        with (registered_world.parent / "dataset.toml").open("a") as f:
            f.write('[[assets]]\nname="models"\nversion="1"\n')
        monkeypatch.setenv("CHAMBER_ASSET_MODELS", str(tmp_path / "absent"))
        monkeypatch.setattr(oci_worker, "_image", lambda *a: pytest.fail("pulled before assets"))
    elif problem == "python":
        monkeypatch.setenv("CHAMBER_OCI_ROOTFS", str(tmp_path / "rootfs/usr/bin"))
    elif problem == "override":
        monkeypatch.setenv("CHAMBER_OCI_PYTHON", "/absent")
    elif problem == "non-native":
        monkeypatch.setattr(remote, "registry_tasks", lambda _: {("demo", "task"): example_task})
    server = AsyncMock(side_effect=AssertionError("unexpected listener"))
    monkeypatch.setattr(asyncio, "start_server", server)
    sandbox = "auto" if problem == "auto" else "oci"
    with pytest.raises(error, match=match):
        asyncio.run(
            remote.serve_rollout(
                ServerConfig(
                    "localhost", 0, (3,), tmp_path, isolation=IsolationConfig(sandbox=sandbox)
                )
            )
        )
    server.assert_not_awaited()


class StubPool:
    size = 1

    def scalar_hint(self, task_dir):
        return False

    def __init__(self):
        self.requests = []
        self.releases = []
        self.released = asyncio.Event()

    async def acquire(self, request):
        self.requests.append(request)
        return WorkerSlot(
            SimpleNamespace(worker_id="stub", capabilities=WorkerCapabilities()), None
        )

    async def release(self, slot, *, broken):
        self.releases.append(broken)
        self.released.set()

    async def close(self):
        pass

    def summary(self):
        return {"per_task": {"private": 1}, "acquires": len(self.requests)}


PAYLOAD = dict(
    dataset="demo@1", task_id="task", seed=42, policy_base_url="http://policy/v1", model_name="m"
)
TASK = Path("/node/registered")


@asynccontextmanager
async def serving(monkeypatch, run, **options):
    monkeypatch.delenv("CHAMBER_ROLLOUT_TOKEN", raising=False)
    monkeypatch.setattr(remote, "run_skycap_episode", run)
    app = remote.RolloutServer(StubPool(), {("demo", "task"): TASK}, gpus=[3], **options)
    async with await asyncio.start_server(app.handle, "127.0.0.1", 0) as server:
        try:
            yield app, f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        finally:
            await app.close()


async def open_episode(url, payload=PAYLOAD):
    reader, writer = await asyncio.open_connection("127.0.0.1", int(url.rsplit(":", 1)[1]))
    body = json.dumps(payload).encode()
    writer.write(
        f"POST /v1/rollout HTTP/1.1\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body
    )
    await writer.drain()
    return reader, writer


def test_disconnect_finalizes_before_releasing_worker(monkeypatch):
    from functools import partial

    from chamber.rollout.episode import run_episode
    from chamber.rollout.harnesses.direct_vlm import DirectVLM

    async def main():
        started = asyncio.Event()
        calls = []
        acquire = StubPool.acquire

        async def checkout(self, request):
            slot = await acquire(self, request)
            slot.worker.reset = AsyncMock(return_value={})
            return slot

        async def post(url, payload, headers, timeout):
            calls.append((url, payload))
            if url.endswith("/chat/completions"):
                started.set()
                await asyncio.Future()
            return 200, {}

        async def close(self, episode, *, post):
            payload = {"session": self.request.session_id, "reason": episode.stop_reason}
            await post("finish", payload)

        monkeypatch.setattr(StubPool, "acquire", checkout)
        monkeypatch.setattr(DirectVLM, "close", close)
        async with serving(monkeypatch, partial(run_episode, post=post)) as (app, url):
            _, writer = await open_episode(url, dict(PAYLOAD, config={"harness": "direct-vlm"}))
            await started.wait()
            writer.close()
            await writer.wait_closed()
            await app.pool.released.wait()
            assert app.pool.releases == [True] and app.cancelled_disconnect == 1
            assert [url for url, _ in calls] == [
                "http://policy/v1/chat/completions",
                "http://policy/v1/finish",
            ]
            assert calls[1][1] == {
                "session": app.pool.requests[0].session_id,
                "reason": "cancelled",
            }

    asyncio.run(asyncio.wait_for(main(), 3))


def test_admission_queue_and_disconnect(monkeypatch):
    async def main():
        started, finish = asyncio.Event(), asyncio.Event()

        async def run(*args, **kwargs):
            started.set()
            await finish.wait()
            return SkycapEpisode()

        async with serving(monkeypatch, run, max_queue=1) as (app, url), ClientSession() as http:
            reader, first = await open_episode(url)
            await started.wait()
            _, waiting = await open_episode(url)
            while not app.queued:
                await asyncio.sleep(0)
            response = await http.post(url + "/v1/rollout", json=PAYLOAD)
            assert response.status == 429 and response.headers["Retry-After"] == "1"
            body = await response.json()
            assert body["error"] == body["error_kind"] == "overloaded"
            assert body["request_id"] and not body["admitted"] and body["retryable"]
            assert body["stage"] == "admission" and body["sim_steps_executed"] == 0
            client = remote.RemoteClient(ChamberSkycapConfig(remote_rollout_urls=[url]))
            with pytest.raises(remote.RemoteError) as err:
                await client.run_episode(RolloutRequest(TASK, 0), "http://policy", "m")
            assert err.value.retryable and err.value.retry_after == 1
            assert err.value.error_kind == "overloaded" and err.value.detail == body["detail"]
            for route in ("/healthz", "/v1/stats"):
                stats = await (await http.get(url + route)).json()
                assert "per_task" not in stats and stats["gpus"] == [3]
                assert stats["effective_workers"] == stats["active_episodes"] == 1
                assert stats["max_queue"] == stats["queued_episodes"] == 1
                assert stats["rejected_overload"] == 2
                assert stats["completed"] == stats["cancelled_disconnect"] == stats["failed"] == 0
            waiting.close()
            await waiting.wait_closed()
            while app.queued:
                await asyncio.sleep(0)
            assert len(app.pool.requests) == app.cancelled_disconnect == 1
            finish.set()
            assert b"200 OK" in await reader.read()
            first.close()
            await first.wait_closed()
            assert app.completed == 1 and app.pool.releases == [False]

    asyncio.run(asyncio.wait_for(main(), 5))


def test_remote_session_limit_per_route(monkeypatch):
    async def main():
        cfg = ChamberSkycapConfig(remote_rollout_urls=["http://node"])
        for invalid in (0, -1, True, 1.5):
            with pytest.raises(ValueError, match="max_active_sessions"):
                remote.RemoteClient(cfg, max_active_sessions=invalid)
        client = remote.RemoteClient(cfg, max_active_sessions=1)
        started = asyncio.Event()
        calls = []

        async def post(url, payload, *args):
            calls.append(payload["seed"])
            if payload["seed"] == 0:
                started.set()
                await asyncio.Future()
            return 200, dict(
                reward=1, success=True, turns=1, sim_steps=1, stop_reason="ok", breakdown={}
            )

        monkeypatch.setattr(remote, "post_json", post)
        first = asyncio.create_task(client.run_episode(RolloutRequest(TASK, 0), "http://a/", "m"))
        await started.wait()
        second = asyncio.create_task(client.run_episode(RolloutRequest(TASK, 1), "http://a", "m"))
        await asyncio.sleep(0)
        await client.run_episode(RolloutRequest(TASK, 2), "http://b", "m")
        assert calls == [0, 2]
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert (await second).success and calls == [0, 2, 1]

    asyncio.run(asyncio.wait_for(main(), 3))


def test_overloaded_endpoint_cools_down(monkeypatch):
    calls = []

    async def post(url, *args):
        calls.append(url)
        if "busy" in url:
            return 429, {"admitted": False, "retry_after": 5, "detail": "sensitive"}
        return 200, dict(
            reward=1, success=True, turns=1, sim_steps=3, stop_reason="ok", breakdown={}
        )

    async def main():
        cfg = ChamberSkycapConfig(remote_rollout_urls=["http://busy", "http://ready"])
        client = remote.RemoteClient(cfg)
        for _ in range(2):
            assert (await client.run_episode(RolloutRequest(TASK, 0), "http://p", "m")).success
        assert client.inflight == [0, 0]
        assert calls == ["http://busy/v1/rollout"] + ["http://ready/v1/rollout"] * 2

    monkeypatch.setattr(remote, "post_json", post)
    asyncio.run(main())


def test_disconnect_reaps_harness_and_releases_worker(monkeypatch, tmp_path):
    from chamber.rollout.harnesses import open_rua

    async def main():
        started = asyncio.Event()
        children = []
        spawn = asyncio.create_subprocess_exec

        async def launch(*args, **kwargs):
            proc = await spawn(sys.executable, "-c", "import time; time.sleep(30)", **kwargs)
            children.append(proc)
            started.set()
            return proc

        async def run(worker, request, *, config, **kwargs):
            if children:
                return SkycapEpisode()
            bridge = SimpleNamespace(env=dict, token="scoped")
            await open_rua._launch(
                Path(sys.executable),
                "codex",
                tmp_path,
                bridge,
                config,
                SkycapEpisode(),
                "http://policy",
                "m",
                asyncio.Event(),
            )
            pytest.fail("episode should have been cancelled")

        monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
        async with serving(monkeypatch, run, max_queue=0) as (app, url), ClientSession() as http:
            _, writer = await open_episode(url)
            await started.wait()
            writer.close()
            await writer.wait_closed()
            await app.pool.released.wait()
            assert children[0].returncode is not None
            with pytest.raises(ProcessLookupError):
                os.killpg(children[0].pid, 0)
            assert app.pool.releases == [True] and app.active == app.queued == 0
            assert (await http.post(url + "/v1/rollout", json=PAYLOAD)).status == 200
            stats = await (await http.get(url + "/v1/stats")).json()
            assert stats["cancelled_disconnect"] == stats["completed"] == 1
            assert stats["failed"] == 0 and app.pool.releases == [True, False]

    asyncio.run(asyncio.wait_for(main(), 10))


@pytest.mark.parametrize(("lease", "episode"), [(0.05, 10), (10, 0.05)])
def test_episode_timeout_recycles_worker(monkeypatch, lease, episode):
    async def main():
        cancelled = asyncio.Event()

        async def run(*args, **kwargs):
            if cancelled.is_set():
                return SkycapEpisode()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        async with serving(monkeypatch, run, lease_timeout_s=lease) as (app, url):
            payload = dict(PAYLOAD, config={"episode_timeout_s": episode})
            status, body = await remote.post_json(url + "/v1/rollout", payload, {}, 2)
            assert status == 504 and body["error_kind"] == "timeout" and body["detail"]
            assert cancelled.is_set() and app.active == 0 and app.pool.releases == [True]
            assert (await remote.post_json(url + "/v1/rollout", PAYLOAD, {}, 2))[0] == 200
            assert app.failed == app.completed == 1 and app.cancelled_disconnect == 0

    asyncio.run(asyncio.wait_for(main(), 5))


@pytest.mark.parametrize("wedged", ["acquire", "vector_reset"])
def test_lease_timeout_while_waiting_for_worker(monkeypatch, wedged):
    async def main():
        cancelled = asyncio.Event()
        observed = []

        async def wait(*args):
            observed.append((app.active, app.queued))
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        async def reset(worker, request, **kwargs):
            await worker.reset(request.seed)

        async with serving(monkeypatch, reset, lease_timeout_s=0.1) as (app, url):
            if wedged == "acquire":
                app.pool.acquire = wait
            else:
                worker = SimpleNamespace(
                    capabilities=WorkerCapabilities(num_envs=2, vectorized=True),
                    worker_id="test",
                    reset_batch=wait,
                )
                app.pool.acquire = AsyncMock(return_value=WorkerSlot(worker, None))
            status, _ = await remote.post_json(url + "/v1/rollout", PAYLOAD, {}, 2)
            assert status == 504 and cancelled.is_set()
            assert observed == ([(0, 1)] if wedged == "acquire" else [(1, 0)])
            assert app.pool.releases == ([] if wedged == "acquire" else [True])
            assert app.active == app.queued == 0

    asyncio.run(asyncio.wait_for(main(), 5))


def test_safe_control_plane(monkeypatch):
    async def run(worker, request, **kwargs):
        if request.seed:
            raise RuntimeError("sensitive transcript and credentials")
        return SkycapEpisode(
            workspace="sensitive",
            harness_log="sensitive",
            messages=[{"content": "sensitive"}],
            texts=["sensitive"],
            reasoning=["sensitive"],
            breakdown={"trace": "sensitive"},
        )

    async def main():
        async with serving(monkeypatch, run) as (_, url):
            for seed, expected in ((0, 200), (1, 500)):
                payload = dict(PAYLOAD, seed=seed, api_key="sensitive")
                status, body = await remote.post_json(url + "/v1/rollout", payload, {}, 2)
                assert status == expected and "sensitive" not in json.dumps(body)
            client = remote.RemoteClient(ChamberSkycapConfig(remote_rollout_urls=[url]))
            with pytest.raises(remote.RemoteError) as err:
                await client.run_episode(RolloutRequest(TASK, 1), "http://policy", "m")
            assert err.value.detail == body["detail"] and "sensitive" not in str(err.value)

    asyncio.run(asyncio.wait_for(main(), 5))


def test_remote_verifier_error_masks_the_entire_captured_episode(monkeypatch):
    async def run(*args, **kwargs):
        return SkycapEpisode(
            reward_valid=False,
            trainable=False,
            error_kind="infra_error",
            error_type="VerifierTimeoutError",
        )

    async def main():
        async with serving(monkeypatch, run) as (_, url):
            loop = ChamberRemoteVerlAgentLoop(
                {"remote_rollout_urls": [url]},
                model_name="m",
                capture=lambda _: {"response_ids": [1, 2], "response_mask": [1, 1]},
            )
            out = await loop.run(**PAYLOAD)
            assert out.reward_score is None and out.response_mask == [0, 0]
            assert not out.extra_fields["reward_valid"] and not out.extra_fields["trainable"]
            assert out.extra_fields["error_kind"] == "infra_error"
            assert out.extra_fields["error_type"] == "VerifierTimeoutError"

    asyncio.run(asyncio.wait_for(main(), 5))


def test_verl_remote_capture_and_scoring(monkeypatch):
    async def run(worker, request, *, config, base_url, model, **kwargs):
        assert request.task_dir == TASK and request.seed == 42
        assert base_url == "http://policy/v1" and model == "m"
        assert config.max_tokens == 64 and config.temperature == 0.3
        return SkycapEpisode(
            reward=0.75,
            success=True,
            turns=2,
            sim_steps=4,
            policy_sec=1.5,
            breakdown={"raw_score": 0.8},
        )

    async def capture(url):
        assert url == "http://policy/v1"
        return dict(
            prompt_ids=[2, 3],
            response_ids=[4, 5],
            response_mask=[1, 0],
            response_logprobs=[-0.4, 0],
            multi_modal_data={"frames": [1]},
        )

    async def main():
        async with serving(monkeypatch, run) as (app, url):
            loop = ChamberRemoteVerlAgentLoop(
                {"remote_rollout_urls": [url]},
                model_name="m",
                capture=capture,
            )
            params = {"temperature": 0.3, "max_tokens": 64}
            out = await loop.run(params, **PAYLOAD, group_id="group")
            assert out.reward_score == 0.75 and out.num_turns == 2
            assert out.metrics["generate_sequences"] == 1.5 and out.metrics["sim_steps"] == 4
            assert out.extra_fields["group_id"] == "group" and out.extra_fields["success"]
            assert out.extra_fields["reward_breakdown"] == {"raw_score": 0.8}
            assert out.prompt_ids == [2, 3] and out.response_ids == [4, 5]
            assert out.response_mask == [1, 0] and out.response_logprobs == [-0.4, 0]
            assert out.multi_modal_data == {"frames": [1]}
            score = ChamberRemoteVerlAgentLoop(
                {"remote_rollout_urls": [url]}, model_name="m", policy_base_url="http://policy/v1"
            )
            out = await score.run(params, task_dir="/other/registered", seed=42)
            assert out.reward_score == 0.75 and out.response_ids == [] and app.completed == 2

    asyncio.run(asyncio.wait_for(main(), 5))


@pytest.mark.parametrize("data", [{}, {"admitted": True}, {"admitted": None}, {"admitted": 0}])
def test_ambiguous_overload_never_replays(monkeypatch, data):
    post = AsyncMock(return_value=(429, data))
    monkeypatch.setattr(remote, "post_json", post)
    client = remote.RemoteClient(
        ChamberSkycapConfig(remote_rollout_urls=["http://busy", "http://ready"])
    )
    with pytest.raises(remote.RemoteError):
        asyncio.run(client.run_episode(RolloutRequest(TASK, 0), "http://p", "m"))
    post.assert_awaited_once()


@pytest.mark.parametrize("failure", ["none", "reject", "timeout", "skipped"])
def test_generator_prefetch_routes_replicas_without_advancing_cursor(failure, monkeypatch):
    calls = {}

    async def submit(tasks, *, node, queue, ttl_s, batch_id, request_id):
        assert queue and ttl_s == 901 and batch_id == request_id
        calls[node] = (tasks, batch_id)
        if node == 1 and failure in ("reject", "timeout"):
            raise TimeoutError if failure == "timeout" else ValueError
        return SimpleNamespace(skipped=int(failure == "skipped"))

    async def run():
        gen = ChamberSkycapGenerator(
            sky.generator_cfg(),
            dict(remote_rollout_urls=["http://a", "http://b"], prefetch_ttl_s=901),
            ["http://policy"],
            None,
            hooks=sky.fake_hooks(None),
        )
        gen.remote.next = 1
        monkeypatch.setattr(gen.remote, "prefetch", submit)
        rows = [dict(dataset="d", task_id=k, seed=seed) for k, seed in [("x", 0), ("y", 7)]]
        batch = {
            "prompts": ["x"] * 4 + ["y"] * 4,
            "env_extras": [{"extra_info": row} for row in rows for _ in range(4)],
        }
        await gen.prefetch(batch)
        assert gen.remote.next == 1 and set(calls) == {0, 1}
        assert calls[0][1] == calls[1][1]
        assert [calls[i][0] for i in range(2)] == [[row] * 4 for row in rows]
        batch["env_extras"][-1] = {"extra_info": {"task_dir": "x"}}
        calls.clear()
        with pytest.raises(ValueError, match="task_dir"):
            await gen.prefetch(batch)
        assert not calls
        await gen.close()
        await gen.close()

    asyncio.run(run())
