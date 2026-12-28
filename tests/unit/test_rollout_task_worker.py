"""`chamber.rollout.task_worker`: real chamber/0.4 tasks as rollout workers (reference physics).

Every test boots `python -m chamber.rollout.task_worker` subprocesses through
`WorkerSpec.from_task` + `subprocess_worker_factory` (the production path) and drives them
over the wire: single-env, natively batched (`batched_world`), bridged single-env worlds,
verifier grading of an oracle vs. a no-op episode, and crash recovery in a warm pool.
"""

import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from chamber.gpu.pool import GpuLease, GpuPool
from chamber.rollout.policies import CallablePolicy
from chamber.rollout.protocol import RolloutRequest
from chamber.rollout.scheduler import AsyncRolloutPool
from chamber.rollout.task_worker import physics_config
from chamber.rollout.warm_pool import WarmWorldPool, WorkerSpec, subprocess_worker_factory
from chamber.rollout.wire import SubprocessWorldWorker, WorkerCallError, WorkerCrashedError
from chamber.sdk.config import WorldConfig

REPO = Path(__file__).resolve().parents[2]
PUSH = REPO / "benchmarks" / "maniskill3" / "push-cube"  # single-env engine, scene-graded
G1 = REPO / "benchmarks" / "mjwarp" / "g1-balance"  # vectorized engine (batched_world)
NO_GPU = GpuLease("none", "test", "agent", (), 0.0)


def spec(task: Path, **kw: Any) -> WorkerSpec:
    kw.setdefault("physics", "reference")
    return WorkerSpec.from_task(task, sandbox="local", engine_python=sys.executable, **kw)


def worker(task: Path, tmp: Path, name: str = "w0", **kw: Any) -> SubprocessWorldWorker:
    make = subprocess_worker_factory(log_dir=tmp / "logs")
    w = make(spec(task, **kw), NO_GPU, name)
    w.env["CHAMBER_ARTIFACTS_DIR"] = str(tmp / "scratch" / name)
    return w


# push-cube's own oracle (solution/solve.sh): slide the tool point along +x to the target.
GOAL_X = 0.1 - 0.02 - 0.012
PUSH_GRIP = 0.18


def push_action(state: dict[str, Any]) -> list[float]:
    ee = state["robot0_eef_pos"]
    target = (GOAL_X, 0.0, 0.02)
    return [max(-1.0, min(1.0, (t - p) / 0.01)) for t, p in zip(target, ee, strict=True)] + [
        PUSH_GRIP
    ]


def test_task_worker_imports_no_host_layer() -> None:
    code = (
        "import sys, chamber.rollout.task_worker\n"
        "bad = [m for m in sys.modules if m.split('.')[0] == 'harbor' or m.startswith("
        "('chamber.cli', 'chamber.gpu', 'chamber.format', 'chamber.environments', "
        "'chamber.rollout.scheduler', 'chamber.rollout.warm_pool'))]\n"
        "assert not bad, bad\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO)
    assert out.returncode == 0, out.stderr


def test_physics_override_reaches_the_scene() -> None:
    config = WorldConfig.from_mapping({"scene_config": str(PUSH / "world" / "scene.yaml")})
    assert physics_config(config, "auto") is config
    forced = physics_config(config, "reference")
    assert forced.scene()["physics"] == "reference"
    assert forced.scene_dir == config.scene_dir and isinstance(forced, WorldConfig)


def test_single_env_worker_roundtrip_budget_and_grading(tmp_path: Path) -> None:
    async def main() -> None:
        w = worker(PUSH, tmp_path, max_steps=6)
        await w.start()
        try:
            caps = w.capabilities
            assert (caps.vectorized, caps.num_envs, caps.warm_reset, caps.step_chunk) == (
                False, 1, True, True,
            )  # fmt: skip
            assert caps.extra["action_dim"] == 4 and caps.extra["physics_backend"] == "reference"
            obs = await w.reset(3)
            assert obs["base_camera"].shape == (128, 128, 3) and obs["base_camera"].dtype == "uint8"
            assert obs["proprio"].dtype == "float32" and obs["proprio"].ndim == 1
            assert "robot0_eef_pos" in obs["state"] and obs["step"] == 0
            assert obs["instruction"] and obs["action_dim"] == 4
            r = await w.step([0.0, 0.0, 0.0, 0.0])
            assert (r.steps, r.observation["step"], r.done) == (1, 1, False)
            assert "instruction" not in r.observation and r.info == {"success": False}
            r = await w.step_chunk([[0.0] * 4] * 10)  # The budget (6) truncates the chunk.
            assert (r.steps, r.observation["step"], r.done) == (5, 6, True)
            assert (await w.step([0.0] * 4)).steps == 0
            verdict = await w.verify()
            assert verdict.breakdown == {"success": 0.0} and verdict.success is False
            with pytest.raises(WorkerCallError, match="action"):
                await w.step([0.0, 0.0])  # A bad action is an error reply, not a crash.
            assert w.alive and (await w.step([0.0] * 4)).steps == 0  # Still in sync.
        finally:
            await w.close()

    asyncio.run(main())


def test_oracle_succeeds_and_noop_fails_on_one_warm_worker(tmp_path: Path) -> None:
    """The verifier grades the signed record: the task's oracle scores 1, a no-op 0."""

    async def main() -> None:
        w = worker(PUSH, tmp_path)
        await w.start()
        try:
            obs = await w.reset(0)
            for _ in range(80):
                r = await w.step(push_action(obs["state"]))
                obs = r.observation
                if r.done:
                    break
            win = await w.verify()
            assert win.success and win.reward == 1.0 and win.breakdown == {"success": 1.0}
            await w.reset(0)  # Warm reset of the same process.
            await w.step_chunk([[0.0, 0.0, 0.0, PUSH_GRIP]] * 20)
            lose = await w.verify()
            assert not lose.success and lose.reward == 0.0
        finally:
            await w.close()
        records = list((tmp_path / "scratch" / "w0").rglob("episode_record.json"))
        assert records and (records[0].parent / "episode_record.sig").is_file()
        assert json.loads(records[0].read_text())["metrics"]["physics_backend"] == "reference"

    asyncio.run(main())


def test_verifier_exception_is_distinct_from_a_real_zero_on_the_same_worker(tmp_path):
    task = shutil.copytree(PUSH, tmp_path / "task")
    (task / "verify").mkdir()
    (task / "verify/checks.py").write_text(
        "def verify(ctx):\n"
        "    if ctx.record['seed'] == 0: raise RuntimeError('broken verifier')\n"
        "    return {'success': 0}\n"
    )

    async def run():
        w = worker(task, tmp_path, num_envs=2, bridge=True)
        await w.start()
        try:
            await w.reset_batch([0, 1])
            return await w.verify_batch()
        finally:
            await w.close()

    invalid, miss = asyncio.run(run())
    assert invalid.reward == miss.reward == 0
    assert not invalid.reward_valid and not invalid.trainable and invalid.error_kind
    assert invalid.error_type == "RuntimeError"
    assert miss.reward_valid and miss.trainable and miss.error_kind is None


def test_vectorized_worker_steps_envs_in_lockstep(tmp_path: Path) -> None:
    async def main() -> None:
        w = worker(G1, tmp_path, num_envs=4)
        await w.start()
        try:
            caps = w.capabilities
            assert caps.vectorized and caps.num_envs == 4 and caps.extra["action_dim"] == 29
            obs = await w.reset_batch([1, 2, 3])  # Partial batch: env 3 idles.
            assert len(obs) == 3 and obs[0]["front"].shape == (128, 128, 3)
            zero = [0.0] * 29
            res = await w.step_batch([zero, [zero] * 3, zero, None])
            assert [r.steps for r in res] == [1, 3, 1, 0]
            assert [r.observation["step"] for r in res] == [1, 3, 1, 0]
            verdicts = await w.verify_batch()
            assert len(verdicts) == 3
            assert all(
                set(v.breakdown) == {"success", "ankles_level", "hips_level"} for v in verdicts
            )
        finally:
            await w.close()

    asyncio.run(main())


def test_bridge_runs_a_single_env_world_batched_and_grades_each_env(tmp_path: Path) -> None:
    async def main() -> None:
        w = worker(PUSH, tmp_path, num_envs=3, bridge=True)
        await w.start()
        try:
            assert w.capabilities.vectorized and w.capabilities.num_envs == 3
            obs = await w.reset_batch([0, 1, 2])
            for _ in range(80):
                res = await w.step_batch([push_action(o["state"]) for o in obs])
                obs = [r.observation for r in res]
                if all(r.done or r.info["success"] for r in res):
                    break
            verdicts = await w.verify_batch()
            assert [v.success for v in verdicts] == [True, True, True]
        finally:
            await w.close()

    asyncio.run(main())


def test_single_env_engine_refuses_num_envs_without_bridge(tmp_path: Path) -> None:
    async def main() -> None:
        w = worker(PUSH, tmp_path, num_envs=2)
        with pytest.raises(WorkerCrashedError, match="no hello"):
            await w.start()

    asyncio.run(main())
    assert "--bridge" in (tmp_path / "logs" / "w0.log").read_text()


def test_warm_pool_replaces_a_killed_worker_and_keeps_serving(tmp_path: Path) -> None:
    async def main() -> None:
        s = spec(PUSH, vram_gb=0.0, gpus=0)
        pool = WarmWorldPool(
            s, subprocess_worker_factory(log_dir=tmp_path / "logs"), GpuPool([]), size=1
        )
        policy = CallablePolicy(lambda req: [0.0, 0.0, 0.0, 0.0])
        async with AsyncRolloutPool(pool, policy, max_turns=3) as rollout:
            [ok] = await rollout.run([RolloutRequest(PUSH, seed=0)])
            slot = await pool.acquire()
            os.kill(slot.worker.pid, signal.SIGKILL)
            await pool.release(slot)
            [crashed] = await rollout.run([RolloutRequest(PUSH, seed=1)])
            [again] = await rollout.run([RolloutRequest(PUSH, seed=2)])
        assert ok.error is None and ok.sim_steps == 3
        assert crashed.error is not None and "WorkerCrashedError" in crashed.error
        assert again.error is None and again.worker_id != ok.worker_id
        assert pool.counters.restarts == 1 and pool.counters.boots == 2

    asyncio.run(main())


# --------------------------------------------------------------------------- audit fixes


class _State:
    frames: dict[str, Any] = {}
    proprio: dict[str, Any] = {"x": 0.0}


class _OneStepWorld:
    """A batched world that succeeds on its first step."""

    num_envs = 1
    config = type("C", (), {"cameras": ()})()
    action_dim, action_low, action_high, task_text = 1, -1.0, 1.0, "reach"

    def reset_batch(self, seeds: Any) -> list[_State]:
        return [_State()]

    def step_batch(self, actions: Any) -> list[_State]:
        return [_State()]

    def metrics_batch(self) -> list[dict[str, Any]]:
        return [{"progress": 0.0}]

    def is_success_batch(self) -> list[bool]:
        return [True]


def test_stop_on_success_ends_the_episode_when_enabled(tmp_path: Path) -> None:
    """P1-6: opt-in early termination (off by default: the full step budget runs)."""
    from chamber.rollout.task_worker import EnvBatchHandler

    for stop, done in ((False, False), (True, True)):
        h = EnvBatchHandler(
            _OneStepWorld(), None, max_steps=10, scratch=tmp_path, stop_on_success=stop
        )
        h.reset(0)
        r = h.step([0.0])
        assert (r["done"], r["info"]["success"]) == (done, True)
    cmd = spec(PUSH, stop_on_success=True).command
    assert "--stop-on-success" in cmd and "--stop-on-success" not in spec(PUSH).command


def test_prewarm_runs_when_the_engine_declares_prewarm_jit() -> None:
    """P1-2: `capabilities.prewarm_jit` -> `world.prewarm()` during boot."""
    from chamber.rollout.task_worker import prewarm
    from chamber.spec.engines import EngineCapabilities

    class Jit:
        calls = 0

        def prewarm(self) -> None:
            Jit.calls += 1

    jit, nojit = EngineCapabilities(prewarm_jit=True), EngineCapabilities(prewarm_jit=False)
    assert prewarm(Jit(), nojit) is None and Jit.calls == 0
    assert prewarm(Jit(), jit) is not None and Jit.calls == 1
    assert prewarm(object(), jit) is None  # No prewarm(): it warms up on its first step.


def test_task_worker_reports_the_manifest_warm_reset_and_names_no_gl_backend() -> None:
    """P1-2 / P1-8: the hello's `warm_reset` is the manifest's; the EGL fallback is
    `world_main.maybe_egl_fallback`, not a GL env check in the rollout layer."""
    source = (REPO / "src" / "chamber" / "rollout" / "task_worker.py").read_text()
    assert '"warm_reset": bool(caps.warm_reset)' in source
    assert "MUJOCO_GL" not in source and "_reexec_with_osmesa" not in source
    assert "world_main.maybe_egl_fallback(" in source


def test_maybe_egl_fallback_only_reexecs_an_auto_egl_start(monkeypatch) -> None:
    from chamber.runtime import world_main
    from chamber.spec.wire import WorldPreset

    calls: list[str] = []
    monkeypatch.setattr(
        world_main, "_reexec_with_osmesa", lambda p, argv, log_prefix: calls.append(log_prefix)
    )
    preset = WorldPreset(name="x", module="m", gl_backends=("egl",), egl_fallback=True)
    monkeypatch.delenv(world_main.FALLBACK_MARK, raising=False)
    monkeypatch.setenv("CHAMBER_GL_AUTO", "1")
    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    world_main.maybe_egl_fallback(preset, [])
    assert calls == []
    monkeypatch.setenv("MUJOCO_GL", "egl")
    world_main.maybe_egl_fallback(preset, [], log_prefix="w", before_exec=lambda: calls.append("b"))
    assert calls == ["b", "w"]
    monkeypatch.setenv(world_main.FALLBACK_MARK, "1")  # Already the fallback: never loop.
    world_main.maybe_egl_fallback(preset, [])
    assert calls == ["b", "w"]
