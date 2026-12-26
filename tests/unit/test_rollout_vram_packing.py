"""`WorkerSpec.from_task` launch recipes, VRAM auto-packing, `MultiTaskWorldPool`, `VramMonitor`."""

import asyncio
import os
import sys
from pathlib import Path

import pytest

from chamber.gpu.pool import GpuDevice, GpuLease, GpuPool
from chamber.gpu.vram_monitor import VramMonitor, parse_vram_query
from chamber.rollout import launch
from chamber.rollout.packing import auto_pack_plan, split_gpus
from chamber.rollout.policies import RandomActionPolicy
from chamber.rollout.protocol import RolloutError, RolloutRequest, WorkerCapabilities
from chamber.rollout.scheduler import AsyncRolloutPool, RolloutBenchmarkStats
from chamber.rollout.warm_pool import (
    MultiTaskWorldPool,
    WarmWorldPool,
    WorkerSpec,
    subprocess_worker_factory,
)
from tests.unit.test_rollout_pool import FakePolicy, FakeVectorWorld, FakeWorld

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
PUSH = REPO / "benchmarks" / "maniskill3" / "push-cube"
PICK = REPO / "benchmarks" / "maniskill3" / "pick-cube"
G1 = REPO / "benchmarks" / "mjwarp" / "g1-balance"


def gpus(n: int = 2, total: float = 32.0, reserved: float = 0.0) -> GpuPool:
    return GpuPool([GpuDevice(i, None, total, reserved) for i in range(n)])


# --------------------------------------------------------------------------- from_task


def test_from_task_builds_the_task_worker_command(monkeypatch) -> None:
    monkeypatch.delenv("CHAMBER_ENGINE_VENV_MANISKILL3", raising=False)
    monkeypatch.delenv("CHAMBER_ENGINE_VENV_ROOT", raising=False)
    spec = WorkerSpec.from_task(PUSH, sandbox="local", num_envs=1, physics="reference")
    cmd = list(spec.command)
    assert cmd[:3] == [sys.executable, "-m", "chamber.rollout.task_worker"]
    assert cmd[cmd.index("--task-dir") + 1] == str(PUSH)
    assert cmd[cmd.index("--physics") + 1] == "reference" and "--num-envs" in cmd
    assert spec.env["PYTHONPATH"].split(os.pathsep)[0] == str(SRC)
    assert spec.env["CHAMBER_ENGINE"] == "maniskill3@3.0"
    assert spec.env["CHAMBER_TASK_WORLD_DIR"] == str(PUSH / "world")
    assert spec.env["CHAMBER_ARTIFACTS_DIR"].endswith("{worker_id}")
    assert (spec.cwd, spec.sandbox, spec.vram_gb, spec.gpus) == ("/", "local", 4.0, 1)
    assert (spec.max_envs, spec.num_envs, spec.task_dir) == (1, 1, str(PUSH))
    g1 = WorkerSpec.from_task(G1, sandbox="local", num_envs=8)
    assert g1.max_envs == 128 and g1.command[g1.command.index("--num-envs") + 1] == "8"


def test_build_tasks_get_no_worker_command() -> None:
    spec = WorkerSpec.from_task(REPO / "benchmarks" / "cadquery" / "flange-mount")
    assert spec.command == () and (spec.vram_gb, spec.gpus) == (0.0, 0)


def test_engine_python_comes_from_the_engine_venv_env(monkeypatch, tmp_path: Path) -> None:
    venv = tmp_path / "ms3"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").write_text("")
    monkeypatch.setenv("CHAMBER_ENGINE_VENV_MANISKILL3", str(venv))
    assert WorkerSpec.from_task(PUSH, sandbox="local").command[0] == str(venv / "bin" / "python")
    monkeypatch.setenv("CHAMBER_ENGINE_VENV_MANISKILL3", "/opt/py311/bin/python3.11")
    assert WorkerSpec.from_task(PUSH, sandbox="local").command[0] == "/opt/py311/bin/python3.11"
    monkeypatch.delenv("CHAMBER_ENGINE_VENV_MANISKILL3")
    monkeypatch.setenv("CHAMBER_ENGINE_VENV_ROOT", str(tmp_path / "envs"))
    root_venv = tmp_path / "envs" / "maniskill3" / "bin"
    root_venv.mkdir(parents=True)
    (root_venv / "python").write_text("")
    assert launch.engine_python("maniskill3") == str(root_venv / "python")
    assert launch.engine_python("nosuch") == sys.executable
    explicit = WorkerSpec.from_task(PUSH, sandbox="local", engine_python="/x/python")
    assert explicit.command[0] == "/x/python"


def test_bwrap_sandbox_exposes_only_the_leased_gpu(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(launch, "bwrap_usable", lambda bwrap=None: True)
    monkeypatch.setattr(launch, "bwrap_proc_mode", lambda bwrap=None: "mount")
    monkeypatch.setattr(launch.shutil, "which", lambda name: f"/usr/bin/{name}")
    spec = WorkerSpec.from_task(PUSH, sandbox="auto")
    cmd = list(spec.command)
    assert spec.sandbox == "bwrap" and cmd[0] == "/usr/bin/bwrap"
    for flag in ("--die-with-parent", "--unshare-pid", "--new-session"):
        assert flag in cmd
    assert cmd[cmd.index("--dev") + 1] == "/dev" and cmd[cmd.index("--proc") + 1] == "/proc"
    root_binds = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--ro-bind-try"]
    assert "/home" not in root_binds and "/root" not in root_binds
    pkg = cmd.index(str(SRC / "chamber"))
    assert cmd[pkg - 1] == "--ro-bind" and cmd[pkg + 1] == f"{launch.SANDBOX_PY}/chamber"
    assert cmd[cmd.index(str(PUSH)) + 1] == launch.SANDBOX_TASK
    assert cmd[cmd.index("--task-dir") + 1] == launch.SANDBOX_TASK
    assert spec.env["PYTHONPATH"] == launch.SANDBOX_PY and spec.env["CUDA_VISIBLE_DEVICES"] == "0"
    # The factory pins the worker to its lease: only /dev/nvidia3 is bound.
    lease = GpuLease("l", "t", "agent", (3,), 4.0)
    worker = subprocess_worker_factory(base_env={})(spec, lease, "push-w1")
    binds = [worker.command[i + 1] for i, a in enumerate(worker.command) if a == "--dev-bind-try"]
    gpu_nodes = [b for b in binds if b[len("/dev/nvidia") :].isdigit()]
    assert gpu_nodes == ["/dev/nvidia3"] and "/dev/nvidiactl" in binds
    assert worker.env["CUDA_VISIBLE_DEVICES"] == "0" and worker.env["CHAMBER_GPU_INDEX"] == "3"
    assert worker.env["CHAMBER_ARTIFACTS_DIR"] == "/tmp/chamber-rollout/push-w1"
    tmpfs = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--tmpfs"]
    assert "/tmp" in tmpfs


def test_auto_sandbox_falls_back_to_local_without_bwrap(monkeypatch) -> None:
    monkeypatch.setattr(launch, "bwrap_usable", lambda bwrap=None: False)
    assert WorkerSpec.from_task(PUSH).sandbox == "local"
    with pytest.raises(ValueError, match="sandbox"):
        WorkerSpec.from_task(PUSH, sandbox="docker")


def test_with_num_envs_rewrites_command_and_vram() -> None:
    spec = WorkerSpec.from_task(G1, sandbox="local", vram_per_env_gb=0.1)
    big = spec.with_num_envs(32)
    assert big.command[big.command.index("--num-envs") + 1] == "32"
    assert big.vram_gb == pytest.approx(4.0 + 3.1) and big.num_envs == 32
    with pytest.raises(ValueError):
        spec.with_num_envs(129)
    assert spec.with_num_envs(1) is spec


# --------------------------------------------------------------------------- auto pack


def test_collocated_packing_leaves_the_policy_its_share() -> None:
    d = auto_pack_plan(
        gpus(2), WorkerSpec("w", vram_gb=2.0), policy_reserved_gb=10.0, per_worker_headroom_gb=0.5
    )
    # Per GPU: 0.85 * 32 - 10 = 17.2 GB budget -> 6 workers of 2.5 GB.
    assert d.workers_per_gpu == {0: 6, 1: 6} and d.total_workers == 12 and d.total_lanes == 12
    assert d.budget_gb == {0: 17.2, 1: 17.2} and d.planned_vram_gb == {0: 15.0, 1: 15.0}
    assert d.estimated_vram_utilization_pct == pytest.approx(100 * 25 / 32, abs=0.01)
    assert max(d.per_gpu_utilization_pct.values()) <= 85.0
    assert d.sim_gpus == d.policy_gpus == (0, 1) and d.policy_reserved_gb == 10.0


def test_disaggregated_packing_keeps_policy_gpus_free() -> None:
    d = auto_pack_plan(gpus(4), WorkerSpec("w", vram_gb=2.0), topology="disaggregated",
                       policy_reserved_gb=10.0)  # fmt: skip
    assert d.policy_gpus == (3,) and d.sim_gpus == (0, 1, 2)
    assert d.workers_per_gpu == {0: 10, 1: 10, 2: 10} and d.policy_reserved_gb == 0.0
    explicit = auto_pack_plan(gpus(4), WorkerSpec("w", vram_gb=2.0), topology="disaggregated",
                              sim_gpus=[1], policy_gpus=[0, 2])  # fmt: skip
    assert explicit.sim_gpus == (1,) and explicit.policy_gpus == (0, 2)
    with pytest.raises(ValueError, match=">= 2 GPUs"):
        split_gpus([0], "disaggregated")
    with pytest.raises(ValueError, match="overlap"):
        split_gpus([0, 1], "disaggregated", sim_gpus=[0, 1], policy_gpus=[1])


def test_packing_counts_memory_already_in_use() -> None:
    pool = gpus(1, total=32.0, reserved=8.0)  # Another user holds 8 GB.
    d = auto_pack_plan(pool, WorkerSpec("w", vram_gb=2.0), per_worker_headroom_gb=0.5)
    assert d.budget_gb == {0: pytest.approx(27.2 - 8.0)} and d.workers_per_gpu == {0: 7}

    async def held() -> None:
        lease = await pool.acquire("other", "agent", 1, 10.0)
        assert auto_pack_plan(pool, WorkerSpec("w", vram_gb=2.0)).workers_per_gpu == {0: 3}
        await pool.release(lease)

    asyncio.run(held())


def test_vectorized_packing_scales_num_envs_to_fill_the_gpu() -> None:
    vec = WorkerSpec("v", vram_gb=4.0, max_envs=128, vram_per_env_gb=0.25)
    d = auto_pack_plan(gpus(1), vec, per_worker_headroom_gb=0.5)
    # 27.2 GB budget: 4.5 GB for the first env + 0.25 GB per extra -> 91 envs, one worker.
    assert (d.num_envs, d.workers_per_gpu, d.total_lanes) == (91, {0: 1}, 91)
    cheap = auto_pack_plan(gpus(1), WorkerSpec("v", vram_gb=4.0, max_envs=128,
                                               vram_per_env_gb=0.05))  # fmt: skip
    assert cheap.num_envs == 128 and cheap.workers_per_gpu == {0: 2}  # max_envs saturates
    # Unknown per-env cost: keep the spec's own num_envs (never jump to max_envs and OOM).
    unknown = auto_pack_plan(gpus(1), WorkerSpec("v", vram_gb=4.0, max_envs=64))
    assert unknown.num_envs == 1 and any("vram_per_env_gb unknown" in n for n in unknown.notes)
    asked = auto_pack_plan(gpus(1), WorkerSpec("v", vram_gb=4.0, max_envs=64, num_envs=8))
    assert asked.num_envs == 8 and asked.vram_per_worker_gb == pytest.approx(4.5)


def test_packing_caps_and_reports_when_nothing_fits() -> None:
    d = auto_pack_plan(gpus(2), WorkerSpec("w", vram_gb=2.0), max_workers=5)
    assert d.total_workers == 5 and sum(d.workers_per_gpu.values()) == 5
    none = auto_pack_plan(gpus(1, total=8.0), WorkerSpec("w", vram_gb=12.0))
    assert none.total_workers == 0 and "nothing fits" in none.notes[0]
    with pytest.raises(RolloutError, match="nothing fits"):
        WarmWorldPool.auto_size(WorkerSpec("w", vram_gb=12.0), _fake, gpus(1, total=8.0))
    cpu = auto_pack_plan(GpuPool([]), WorkerSpec("w", vram_gb=0.0), cpu_workers=3)
    assert cpu.total_workers == 3 and cpu.workers_per_gpu == {}


def _fake(spec: WorkerSpec, lease: GpuLease, wid: str) -> FakeWorld:
    world = FakeWorld(wid)
    world.lease = lease  # type: ignore[attr-defined]
    return world


def test_auto_size_reserves_the_policy_and_places_workers_on_sim_gpus() -> None:
    async def main() -> None:
        pool = gpus(4)
        worlds = WarmWorldPool.auto_size(WorkerSpec("w", vram_gb=6.0), _fake, pool,
                                         topology="disaggregated", policy_gpus=[0])  # fmt: skip
        assert worlds.size == 3 * 4 and worlds.decision.sim_gpus == (1, 2, 3)  # 27.2 // 6.5
        async with worlds:
            placed = {s.lease.gpu_indices for s in worlds._live.values()}
            assert placed <= {(1,), (2,), (3,)} and worlds.live_workers == 12
        shared = gpus(2)
        worlds = WarmWorldPool.auto_size(WorkerSpec("w", vram_gb=2.0), _fake, shared,
                                         policy_reserved_gb=10.0)  # fmt: skip
        async with worlds:
            [policy] = shared.job_leases()
            assert policy.gpu_indices == (0, 1) and policy.vram_gb == 10.0
            assert worlds.size == 12 and worlds.summary()["decision"]["total_workers"] == 12
            free = [shared.free_gb(i) for i in (0, 1)]
            assert all(f >= 32 - 10 - 6 * 2.5 - 1e-6 for f in free)
        assert shared.job_leases() == [] and shared.active_leases() == []

    asyncio.run(main())


# --------------------------------------------------------------------------- multi-task


def test_multitask_pool_routes_by_task_and_boots_lazily() -> None:
    async def main() -> None:
        specs = [WorkerSpec("a", task_dir="tasks/a"), WorkerSpec("b", task_dir="tasks/b"),
                 WorkerSpec("c", task_dir="tasks/c")]  # fmt: skip
        worlds = MultiTaskWorldPool(specs, _fake, GpuPool([]), sizes={"tasks/a": 2, "tasks/b": 1})
        assert worlds.size == 4
        reqs = [
            RolloutRequest(task_dir=t, seed=i) for i in range(6) for t in ("tasks/a", "tasks/b")
        ]
        async with AsyncRolloutPool(worlds, FakePolicy(), max_turns=2) as rollout:
            trajs = await rollout.run(reqs)
        assert len(trajs) == 12 and all(t.error is None for t in trajs)
        for t in trajs:
            assert t.worker_id.startswith(Path(str(t.request.task_dir)).name + "-w")
        s = worlds.summary()
        assert s["started_tasks"] == 2 and s["boots"] == 3 and s["reuses"] == 12 - 3
        assert worlds.pool_for("tasks/c").counters.boots == 0
        with pytest.raises(RolloutError, match="no warm pool"):
            await worlds.acquire(RolloutRequest(task_dir="tasks/zzz", seed=0))

    asyncio.run(main())


def test_multitask_vectorized_checkout_only_batches_one_task() -> None:
    def vec(spec: WorkerSpec, lease: GpuLease, wid: str) -> FakeVectorWorld:
        return FakeVectorWorld(wid, num_envs=4)

    async def main() -> None:
        specs = [WorkerSpec("a", task_dir="a"), WorkerSpec("b", task_dir="b")]
        worlds = MultiTaskWorldPool(specs, vec, GpuPool([]), sizes=1, eager=True)
        reqs = [RolloutRequest(task_dir=t, seed=i) for i in range(4) for t in ("a", "b")]
        async with AsyncRolloutPool(worlds, FakePolicy(), max_turns=2) as rollout:
            trajs = await rollout.run(reqs)
            with pytest.raises(RolloutError, match="serves"):
                await worlds.pool_for("a").acquire(RolloutRequest(task_dir="b", seed=0))
        assert len(trajs) == 8 and all(t.error is None for t in trajs)
        assert all(t.worker_id.split("-w")[0] == t.request.task_dir for t in trajs)

    asyncio.run(main())


def test_multitask_auto_size_shares_each_gpu_budget() -> None:
    specs = [WorkerSpec("a", vram_gb=2.0, task_dir="a"), WorkerSpec("b", vram_gb=4.0, task_dir="b")]
    worlds = MultiTaskWorldPool.auto_size(specs, _fake, gpus(2), per_worker_headroom_gb=0.0)
    # Solo ceilings share one global capacity, never two static slices.
    assert worlds.pool_for("a").size == 26 and worlds.pool_for("b").size == 12
    assert worlds.pool_for("a").decision.budget_gb == {0: 27.2, 1: 27.2}
    assert worlds.size == 26


def test_multitask_pool_serves_two_real_tasks(tmp_path: Path) -> None:
    async def main() -> None:
        specs = [
            WorkerSpec.from_task(
                t,
                sandbox="local",
                physics="reference",
                vram_gb=0.0,
                gpus=0,
                engine_python=sys.executable,
            )  # fmt: skip
            for t in (PUSH, PICK)
        ]
        factory = subprocess_worker_factory(log_dir=tmp_path)
        worlds = MultiTaskWorldPool(specs, factory, GpuPool([]), sizes=1)
        reqs = [RolloutRequest(task_dir=s.task_dir, seed=i) for i in range(3) for s in specs]
        async with AsyncRolloutPool(worlds, RandomActionPolicy(), max_turns=3) as rollout:
            trajs = await rollout.run(reqs)
        assert [t.error for t in trajs] == [None] * 6
        assert {t.sim_steps for t in trajs} == {3}
        assert worlds.summary()["boots"] == 2

    asyncio.run(main())


# --------------------------------------------------------------------------- VRAM monitor


SMI = [
    "0, 4096, 32768, 50\n1, 1024, 32768, 10\n2, 30000, 32768, 99\n",
    "0, 8192, 32768, 70\n1, 2048, 32768, 30\n2, 30000, 32768, 99\n",
]


def test_vram_monitor_tracks_peaks_means_and_per_gpu() -> None:
    feed = iter(SMI * 100)
    mon = VramMonitor([0, 1], interval_s=0.01, query=lambda: next(feed))
    mon.sample()
    mon.sample()
    stats = mon.stats()
    assert stats.available and stats.samples == 2 and stats.gpus == [0, 1]
    assert stats.peak_vram_gb == pytest.approx(10.0) and stats.mean_vram_gb == pytest.approx(7.5)
    assert stats.peak_vram_util_pct == 25.0 and stats.mean_gpu_util_pct == 40.0
    assert stats.per_gpu[0].peak_vram_gb == 8.0 and stats.per_gpu[1].mean_gpu_util_pct == 20.0
    with VramMonitor(interval_s=0.01, query=lambda: next(feed)) as live:
        import time

        time.sleep(0.08)
    assert live.stats().samples >= 3 and live.stats().gpus == [0, 1, 2]


def test_vram_monitor_without_nvidia_smi_reports_unavailable() -> None:
    def broken() -> str:
        raise FileNotFoundError("nvidia-smi not found")

    with VramMonitor(interval_s=0.01, query=broken) as mon:
        pass
    stats = mon.stats()
    assert not stats.available and stats.samples == 0 and "nvidia-smi" in stats.error
    assert parse_vram_query("garbage\n0, [N/A], 1024, [N/A]\n")[0].used_gb == 0.0


def test_benchmark_stats_carry_vram_telemetry() -> None:
    feed = iter(SMI)
    mon = VramMonitor([0], interval_s=1.0, query=lambda: next(feed))
    mon.sample()
    stats = RolloutBenchmarkStats.from_run("x", [], wall_sec=1.0, mode="rl", vram_stats=mon.stats())
    assert stats.vram["available"] and stats.peak_vram_gb == 4.0
    assert stats.to_dict()["vram"]["per_gpu"][0]["peak_vram_gb"] == 4.0


def test_worker_capabilities_round_trip_task_worker_extras() -> None:
    caps = WorkerCapabilities.from_dict({"num_envs": 4, "vectorized": True, "action_dim": 7})
    assert caps.num_envs == 4 and caps.extra == {"action_dim": 7}


# --------------------------------------------------------------------------- audit fixes


class _Entry:
    def __init__(self, name: str, link: str | None = None) -> None:
        self.name, self.path, self._link = name, f"/{name}", link

    def is_symlink(self) -> bool:
        return self._link is not None


HOST_ROOT = [_Entry(n) for n in ("etc", "home", "opt", "proc", "root", "tmp", "usr")]
HOST_ROOT.append(_Entry("lib", "usr/lib"))


def _binds(argv: list[str], flag: str = "--ro-bind-try") -> list[str]:
    return [argv[i + 1] for i, a in enumerate(argv) if a == flag]


def test_bwrap_argv_mounts_proc_and_hides_home_and_root(monkeypatch) -> None:
    """P0-1 / P1-5: `/proc` exists in the sandbox; `/home`, `/root` only by explicit bind."""
    monkeypatch.setattr(launch.os, "scandir", lambda path: iter(HOST_ROOT))
    monkeypatch.setattr(launch.os, "readlink", lambda path: "usr/lib")
    kw = {"package_dir": SRC / "chamber", "task_dir": PUSH}
    argv = launch.bwrap_argv(**kw)
    i = argv.index("--proc")
    assert argv[i + 1] == "/proc" and argv.index("--dev") < i < argv.index("--chdir")
    binds = _binds(argv)
    assert {"/etc", "/opt", "/usr"} <= set(binds)
    assert not {"/home", "/root", "/proc", "/tmp"} & set(binds)
    assert "--unshare-net" not in argv
    # K8s pods refuse a fresh procfs: the probe picks the host's, read-only.
    bound = launch.bwrap_argv(**kw, proc_mode="bind")
    assert "--proc" not in bound and "/proc" in _binds(bound, "--ro-bind")
    # The engine interpreter's prefix under /root is bound (only it), and eval cuts the net.
    py = "/root/miniconda3/envs/ms3/bin/python"
    argv = launch.bwrap_argv(**kw, python=py, unshare_net=True, ro_paths=["/home/u/assets"])
    assert "/root/miniconda3/envs/ms3" in _binds(argv) and "/root" not in _binds(argv)
    assert "/home/u/assets" in _binds(argv, "--ro-bind") and "--unshare-net" in argv
    assert launch.python_prefixes("/usr/bin/python3") == []


def test_bwrap_probe_tries_a_fresh_proc_then_the_host_one(monkeypatch) -> None:
    monkeypatch.setattr(launch.sys, "platform", "linux")
    monkeypatch.setattr(launch.os, "scandir", lambda path: iter(HOST_ROOT))
    monkeypatch.setattr(launch.os, "readlink", lambda path: "usr/lib")
    seen: list[list[str]] = []

    def run(argv: list[str], **kw: object) -> object:
        seen.append(argv)
        ok = "--proc" not in argv  # Mounting a new procfs is EPERM here (a K8s pod).
        return type("P", (), {"returncode": 0 if ok else 1})()

    monkeypatch.setattr(launch.subprocess, "run", run)
    probe = launch.bwrap_proc_mode.__wrapped__
    assert probe("/usr/bin/bwrap") == "bind"
    assert len(seen) == 2 and all(a[a.index("--tmpfs") + 1] == "/" for a in seen)
    assert all("--dev" in a and "/etc" in _binds(a) for a in seen)  # The real layout.
    # Timeout on `mount` still falls through to `bind`, and `unshare_net=True` is probed.
    net_seen: list[list[str]] = []

    def timeout_mount(argv: list[str], **kw: object) -> object:
        net_seen.append(argv)
        if "--proc" in argv:
            raise launch.subprocess.TimeoutExpired(argv, 10)
        return type("P", (), {"returncode": 0})()

    monkeypatch.setattr(launch.subprocess, "run", timeout_mount)
    assert probe("/usr/bin/bwrap", unshare_net=True) == "bind"
    assert len(net_seen) == 2 and all("--unshare-net" in a for a in net_seen)
    monkeypatch.setattr(launch.subprocess, "run", lambda argv, **kw: run(["--proc"], **kw))
    assert probe("/usr/bin/bwrap") is None


def test_from_task_bwrap_uses_the_probed_proc_mode_and_unshares_net(monkeypatch) -> None:
    from chamber.rollout.protocol import RolloutError

    monkeypatch.setattr(launch, "bwrap_usable", lambda bwrap=None, **kw: True)
    monkeypatch.setattr(launch, "bwrap_proc_mode", lambda bwrap=None, **kw: "bind")
    monkeypatch.setattr(launch.shutil, "which", lambda name: f"/usr/bin/{name}")
    # RL workers (unshare_net=False) may use host-shared `/proc` (`bind` mode) on K8s pods.
    rl_cmd = list(WorkerSpec.from_task(PUSH, sandbox="bwrap", unshare_net=False).command)
    assert "--proc" not in rl_cmd and "/proc" in _binds(rl_cmd, "--ro-bind")
    assert "--unshare-net" not in rl_cmd
    # Eval workers (unshare_net=True) refuse `bind` mode unless explicitly opted in.
    with pytest.raises(RolloutError, match="host-shared /proc"):
        WorkerSpec.from_task(PUSH, sandbox="bwrap", unshare_net=True)
    opt_in = list(
        WorkerSpec.from_task(
            PUSH, sandbox="bwrap", unshare_net=True, allow_shared_proc=True
        ).command
    )
    assert "--unshare-net" in opt_in and "/proc" in _binds(opt_in, "--ro-bind")
    # Fresh `/proc` (`mount` mode) is accepted for eval workers with no opt-in.
    monkeypatch.setattr(launch, "bwrap_proc_mode", lambda bwrap=None, **kw: "mount")
    eval_cmd = list(WorkerSpec.from_task(PUSH, sandbox="bwrap", unshare_net=True).command)
    assert "--proc" in eval_cmd and "--unshare-net" in eval_cmd


def test_local_runs_get_their_own_scratch_root() -> None:
    """P1-4: two concurrent local runs never share `env0/artifacts`."""
    a, b = (WorkerSpec.from_task(PUSH, sandbox="local") for _ in range(2))
    da, db = a.env["CHAMBER_ARTIFACTS_DIR"], b.env["CHAMBER_ARTIFACTS_DIR"]
    assert da != db and da.endswith("/{worker_id}") and "chamber-rollout" in da
    pinned = launch.worker_launch(PUSH, venv="x", engine_id="e", sandbox="local", scratch_root="/s")
    assert pinned.env["CHAMBER_ARTIFACTS_DIR"] == "/s/{worker_id}"


def test_cpu_only_host_auto_sizes_multitask_pools(monkeypatch) -> None:
    """P0-3: GPU specs on a host without GPUs run as CPU workers, sharing the CPU budget."""
    from chamber.rollout import warm_pool

    monkeypatch.setattr(warm_pool, "default_cpu_workers", lambda: 4)
    specs = [WorkerSpec("a", task_dir="a", vram_gb=4.0), WorkerSpec("b", task_dir="b", vram_gb=2.0)]
    worlds = MultiTaskWorldPool.auto_size(specs, _fake, GpuPool([]))
    assert [p.size for p in worlds.pools.values()] == [2, 2]  # 4 CPU workers split, not 4 each
    assert all(p.vram_per_worker_gb == 0.0 and p.spec.gpus == 0 for p in worlds.pools.values())
    single = WarmWorldPool.auto_size(specs[0], _fake, GpuPool([]), max_workers=2)
    assert single.size == 2 and single.vram_per_worker_gb == 0.0
    cpu = WarmWorldPool(WorkerSpec("c"), _fake, GpuPool([]), per_worker_headroom_gb=0.5)
    assert cpu.vram_per_worker_gb == 0.0

    async def main() -> None:
        reqs = [RolloutRequest(task_dir=t, seed=i) for i in range(4) for t in ("a", "b")]
        async with AsyncRolloutPool(worlds, FakePolicy(), max_turns=2) as rollout:
            trajs = await rollout.run(reqs)
        assert len(trajs) == 8 and all(t.error is None for t in trajs)

    asyncio.run(main())


def test_engines_without_warm_reset_get_fresh_workers() -> None:
    """P1-2: `capabilities.warm_reset = false` means `cold_sandbox`, even in rl mode."""
    assert WorkerSpec.from_task(PUSH, sandbox="local").warm_reset is True
    cold = WarmWorldPool(WorkerSpec("c", warm_reset=False), _fake, GpuPool([]), mode="rl")
    assert cold.lifecycle == "cold_sandbox" and cold.cold
    assert WarmWorldPool(WorkerSpec("w"), _fake, GpuPool([]), mode="rl").lifecycle == "warm_reset"
