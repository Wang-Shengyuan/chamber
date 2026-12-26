"""Phase 2 contracts on reference physics, the real wire and loopback HTTP."""

import asyncio
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from chamber.gpu.pool import GpuPool
from chamber.rollout.adapters.worker import AdapterHandler
from chamber.rollout.chamber_session import connect
from chamber.rollout.coalescing import CoalescingBatchCoordinator, EpisodePool
from chamber.rollout.equivalence import probe_vector_equivalence
from chamber.rollout.pacing import RenderPacer
from chamber.rollout.protocol import RolloutRequest, StepResult, WorkerCapabilities
from chamber.rollout.remote import RolloutServer
from chamber.rollout.session_bridge import WarmWorldBridge
from chamber.rollout.skyrl_adapter import ChamberSkycapGenerator, post_json
from chamber.rollout.warm_pool import WarmWorldPool, WorkerSpec, subprocess_worker_factory
from tests.unit import test_rollout_skyrl_skycap as sky
from tests.unit.test_wave3_multienv_and_prefetch import recipe


class Camera:
    def __init__(self, reason):
        self.reason = reason
        self.flags = []
        self.renders = 0

    def render(self):
        self.renders += 1
        return {"front": np.full((8, 8, 3), len(self.flags), dtype=np.uint8)}

    def step(self, action, render=True):
        self.flags.append(render)
        reason = self.reason if len(self.flags) == 2 else ""
        return (
            dict(images=self.render() if render else {}, proprio=[len(self.flags)]),
            1,
            reason == "terminated",
            reason == "truncated",
            dict(success=reason == "success"),
        )


@pytest.mark.parametrize("reason", ["terminated", "truncated", "success", "budget", "normal"])
def test_chunk_refresh(reason):
    camera = Camera(reason)
    handler = AdapterHandler(camera, max_steps=2 if reason == "budget" else 8, stop_on_success=True)
    reply = handler.step_chunk([[1]] * 5)
    n = 5 if reason == "normal" else 2
    assert reply["applied_steps"] == reply["reward"] == n
    assert camera.flags == [False] * (n - 1) + [reason in ("budget", "normal")]
    assert camera.renders == 1
    assert reply["observation"]["front"][0, 0, 0] == n
    assert reply["observation"]["proprio"].tolist() == [n]


def test_native_and_plain():
    def native(actions, *, stop_on_success):
        assert len(actions) == 3 and stop_on_success
        return dict(
            observation=dict(proprio=[2]), reward=1, applied_steps=2, info=dict(success=True)
        )

    result = AdapterHandler(
        SimpleNamespace(step_chunk=native), max_steps=3, stop_on_success=True
    ).step_chunk([[0]] * 5)
    assert result["done"] and result["applied_steps"] == 2
    worker = AdapterHandler(SimpleNamespace(step=lambda a: (a, 1, False, {})), max_steps=3)
    assert worker.step_chunk([[0]] * 5)["reward"] == 3


def test_process_pacer(tmp_path):
    code = (
        "from chamber.rollout.pacing import RenderPacer;import sys;"
        "RenderPacer(60,directory=sys.argv[1],gpu=3)()"
    )
    subprocess.run([sys.executable, "-c", code, str(tmp_path)], check=True)
    pacer = RenderPacer(60, directory=tmp_path, gpu=3)
    start = float(pacer.path.read_text())
    pacer()
    assert time.monotonic() - start >= 0.059
    assert not RenderPacer(60, directory=tmp_path, gpu=4).path.exists()


def test_session_chunk_cli_and_python(tmp_path):
    async def run():
        async with sky.libero_pool() as pool, pool.checkout() as slot:
            obs = await slot.worker.reset(0)
            async with WarmWorldBridge(
                slot.worker, seed=0, observation=obs, workspace=tmp_path
            ) as bridge:
                actions = [json.loads(sky.ACTION)] * 2
                session = connect(bridge.url, bridge.token)
                assert (await asyncio.to_thread(session.step_chunk, actions))["step"] == 2
                proc = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "chamber.rollout.chamber_session",
                    "step_chunk",
                    json.dumps(actions),
                    env={**os.environ, **bridge.env()},
                    stdout=asyncio.subprocess.PIPE,
                )
                stdout, _ = await proc.communicate()
                assert proc.returncode == 0 and json.loads(stdout)["step"] == 4
                assert bridge.executed == actions * 2

    asyncio.run(run())


def test_runtime_tuning(tmp_path, monkeypatch):
    task = recipe(tmp_path).task_dir
    path = tmp_path / "dataset.toml"
    path.write_text(path.read_text() + "cpu_threads=16\nrender_pace_ms=105.0\n")
    monkeypatch.delenv("CHAMBER_WORKER_CPU_THREADS", raising=False)
    spec = WorkerSpec.from_task(task)
    assert json.loads(spec.command[spec.command.index("--config") + 1])["render_pace_ms"] == 105
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "PXR_WORK_THREAD_LIMIT",
        "TORCH_NUM_THREADS",
    ):
        assert spec.env[key] == "16"
    monkeypatch.setenv("CHAMBER_WORKER_CPU_THREADS", "2")
    assert WorkerSpec.from_task(task).env["OMP_NUM_THREADS"] == "2"


def test_gate():
    def frame(v):
        return dict(proprio=[0.1], front=np.full((5, 6, 3), v, dtype=np.uint8))

    for diff in (1, 2):
        out = probe_vector_equivalence([frame(0)], {0: [frame(0)], 7: [frame(diff)]}, num_envs=8)
        assert out["num_envs"] == (8 if diff == 1 else 1)
        assert out["mean_abs_pixel_diff_255"] == diff
    with pytest.raises(ValueError):
        probe_vector_equivalence([frame(0)], {0: [frame(0)], 1: [dict(proprio=[0])]}, num_envs=2)


def test_coalesce_freezes_policy_budget(tmp_path):
    async def main():
        spec = recipe(tmp_path, "Batch")
        async with WarmWorldPool(spec, subprocess_worker_factory(), GpuPool([])) as pool:
            episodes = EpisodePool(pool, coalesce_window_ms=50)

            async def run(seed, steps):
                async def episode(worker):
                    await worker.reset(seed)
                    result = await worker.step_chunk([[0]] * steps)
                    assert result.applied_steps == steps
                    return (await worker.verify()).reward

                return await episodes.run(RolloutRequest(spec.task_dir, seed), episode)

            assert await asyncio.gather(run(0, 1), run(8, 3)) == [0.01, 0.11]
            assert pool.counters.acquires == 1
            assert await run(1, 2) == 0.03

    asyncio.run(asyncio.wait_for(main(), 10))


def test_cancel_releases_barrier():
    async def main():
        class Worker:
            worker_id = "w"
            capabilities = WorkerCapabilities(num_envs=2, vectorized=True)

            async def reset_batch(self, seeds, options):
                return [{}, {}]

            async def step_batch(self, actions):
                return [StepResult({}), StepResult({})]

        group = CoalescingBatchCoordinator(Worker())
        a, b = group.checkout(), group.checkout()
        await asyncio.gather(a.reset(0), b.reset(1))
        call = asyncio.create_task(a.step([0]))
        await asyncio.sleep(0)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        with pytest.raises(RuntimeError, match="cancelled"):
            await b.step([0])

    asyncio.run(main())


def test_remote_skycap_roundtrip(monkeypatch):
    monkeypatch.delenv("CHAMBER_ROLLOUT_TOKEN", raising=False)

    async def main(policy):
        pool = sky.libero_pool()
        app = RolloutServer(pool, {("demo", sky.TASK.name): sky.TASK}, token="test")
        async with await asyncio.start_server(app.handle, "127.0.0.1", 0) as server:
            url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            assert (await post_json(url + "/v1/rollout", {}, {}, 3))[0] == 401
            gen = ChamberSkycapGenerator(
                sky.generator_cfg(),
                dict(remote_rollout_urls=[url], remote_rollout_token="test", max_turns=2, chunk=2),
                [policy.url],
                None,
                include_images=True,
                hooks=sky.fake_hooks(policy),
            )
            try:
                assert gen.worlds is None
                output = await gen.generate(sky.batch(1, 1), disable_tqdm=True)
                assert output["rollout_metrics"]["chamber/sim_steps_mean"] == 4
                assert output["rewards"] == [0.0]
                assert len(output["pixel_values"][0]) == 2 * sky.CAMERAS
                assert app.completed == pool.counters.boots == 1
            finally:
                await gen.close()
                await app.close()

    with sky.MockSkycap(sky.always(f"[{sky.ACTION},{sky.ACTION}]")) as policy:
        asyncio.run(asyncio.wait_for(main(policy), 20))


def test_chunk_only_adapter(tmp_path):
    from chamber.rollout.adapters import load_adapter

    (tmp_path / "adapter.py").write_text(
        "class World:\n"
        "    def reset(self, seed, options=None): return {}\n"
        "    def step_chunk(self, actions, *, stop_on_success):\n"
        "        return dict(obs={}, reward=1, terminated=True, info={'applied_steps': 2})\n"
    )
    adapter = load_adapter("adapter.py:World", task_dir=tmp_path, root=tmp_path)
    handler = AdapterHandler(adapter, max_steps=10)
    handler.reset(0)
    result = handler.step_chunk([[0]] * 4)
    assert result["done"] and result["applied_steps"] == 2
