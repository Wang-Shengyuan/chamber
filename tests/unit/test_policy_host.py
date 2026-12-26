"""Mode 2: `ManagedPolicyHost` (job-scoped policy server), the built-in runner, and CLI wiring.

Servers are real subprocesses on 127.0.0.1 (the built-in runner with the
`replay:` backend, or small `--policy-serve-cmd` scripts); GPU pools are mocked.
"""

import asyncio
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
import types
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from harbor.models.agent.context import AgentContext
from typer.testing import CliRunner

from chamber.agents import policy_server_runner as runner
from chamber.agents.policy_agent import TRAJECTORY_NAME, PolicyServerAgent
from chamber.agents.policy_client import PolicyClientError
from chamber.agents.policy_host import (
    LOG_FILE,
    RECORD_FILE,
    ManagedPolicyHost,
    PolicyHostConfig,
    PolicyHostError,
    managed_token,
    plan_policy_placement,
)
from chamber.cli import main as cli
from chamber.gpu import GpuDevice, GpuPool
from chamber.runtime.dummy import DummyWorld
from chamber.runtime.server import WorldHTTPServer
from chamber.runtime.signing import load_verified_record, reset_process_secret
from chamber.sdk.track import TrackPolicy, reset_session

REPO = Path(__file__).resolve().parents[2]
LIBERO0 = REPO / "benchmarks" / "libero-spatial" / "spatial-0"
PICK_CUBE = REPO / "benchmarks" / "maniskill3" / "pick-cube"
# A LIBERO-Spatial task 0 expert trajectory (demo_0 of the LIBERO dataset), replayed by the
# built-in `replay:` backend.
DEMO0 = REPO / "tests" / "fixtures" / "replay" / "demo_actions.json"
SECRET = "policy-host-secret"
PY = sys.executable


def _post(url: str, body: dict[str, Any], token: str | None) -> tuple[int, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST")
    req.add_header("Content-Type", "application/json")
    if token is not None:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"null")


def _gone(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return True
    return False


def _replay(**kw: Any) -> PolicyHostConfig:
    return PolicyHostConfig(model=f"replay:{DEMO0}", **kw)


def _pool(n: int = 1, gb: float = 32.0) -> GpuPool:
    return GpuPool([GpuDevice(i, f"GPU-uuid-{i}", gb) for i in range(n)])


# --------------------------------------------------------------------------- host lifecycle


def test_replay_host_starts_enforces_bearer_and_tears_down(tmp_path: Path) -> None:
    async def main() -> dict[str, Any]:
        host = ManagedPolicyHost(_replay())
        await host.start(tmp_path)
        token = managed_token(host.url)
        assert token and len(token) == 64  # 256-bit hex.
        assert host.url.startswith("http://127.0.0.1:") and host.url.endswith("/act")
        body = {"instruction": "x", "step": 0}
        missing = _post(host.url, body, None)
        wrong = _post(host.url, body, "not-the-token")
        ok = _post(host.url, body, token)
        reset = _post(host.reset_url, {}, token)
        bad_reset = _post(host.reset_url, {}, None)
        pgid = host.pgid
        assert pgid is not None
        await host.stop()
        await host.stop()  # Idempotent.
        assert _gone(pgid)
        assert managed_token(host.url) is None
        return {"missing": missing, "wrong": wrong, "ok": ok, "reset": reset, "bad": bad_reset,
                "token": token}  # fmt: skip

    out = asyncio.run(main())
    assert out["missing"][0] == 401 and out["wrong"][0] == 401 and out["bad"][0] == 401
    status, reply = out["ok"]
    demo = json.loads(DEMO0.read_text())["actions"]
    assert status == 200 and reply["actions"] == demo[:10]
    assert out["reset"] == (200, {"ok": True})

    record = json.loads((tmp_path / RECORD_FILE).read_text())
    assert record["status"] == "stopped" and record["n_starts"] == 1
    assert record["exit_code"] == 0 and record["lingering_pids"] == []
    assert record["signal"] == "SIGTERM" and record["placement"] == "cpu"
    assert record["startup_s"] > 0 and record["teardown_s"] >= 0
    assert record["final_health"]["n_act"] == 1 and record["final_health"]["n_unauthorized"] == 3
    assert record["final_health"]["n_reset"] == 1
    assert record["cuda_visible_devices"] == ""
    # The token is in neither the record nor the log.
    for name in (RECORD_FILE, LOG_FILE):
        assert out["token"] not in (tmp_path / name).read_text()


def test_early_crash_fails_fast_with_log_tail_and_releases_lease(tmp_path: Path) -> None:
    pool = _pool()
    cfg = PolicyHostConfig(serve_cmd="echo 'model weights missing' >&2; exit 7", gpus=1,
                           vram_gb=4.0, ready_timeout_s=60)  # fmt: skip
    host = ManagedPolicyHost(cfg)
    with pytest.raises(PolicyHostError, match=r"(?s)code 7.*model weights missing"):
        asyncio.run(host.start(tmp_path, pool))
    record = json.loads((tmp_path / RECORD_FILE).read_text())
    assert record["status"] == "failed" and record["exit_code"] == 7
    assert record["gpu_lease_released"] is True
    assert pool.active_leases() == [] and pool.free_gb(0) == pytest.approx(32.0)
    summary = pool.summary()
    assert summary["leases_granted"] == summary["leases_released"] == 1
    assert summary["leaked_leases"] == 0


def test_ready_timeout_kills_the_group(tmp_path: Path) -> None:
    host = ManagedPolicyHost(PolicyHostConfig(serve_cmd="sleep 60", ready_timeout_s=1.0))
    with pytest.raises(PolicyHostError, match="not ready"):
        asyncio.run(host.start(tmp_path))
    assert host.pgid is not None and _gone(host.pgid)


SPAWNING_SERVER = textwrap.dedent(
    """
    import os, signal, subprocess, sys
    from chamber.agents.policy_server_runner import PolicyHTTPServer, ReplayBackend
    ignore = sys.argv[2] == "ignore"
    # A worker child in the same process group (e.g. a dataloader / tokenizer process).
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
    open(sys.argv[3], "w").write(str(child.pid))
    if ignore:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    srv = PolicyHTTPServer(os.environ["CHAMBER_POLICY_HOST"],
                           int(os.environ["CHAMBER_POLICY_PORT"]),
                           os.environ["CHAMBER_POLICY_TOKEN"], ReplayBackend(sys.argv[1]))
    srv.serve_forever(poll_interval=0.05)
    """
)


@pytest.mark.parametrize("mode", ["term", "ignore"])
def test_exception_inside_job_still_kills_whole_process_group(tmp_path: Path, mode: str) -> None:
    script = tmp_path / "server.py"
    script.write_text(SPAWNING_SERVER)
    child_file = tmp_path / "child.pid"
    cmd = f"exec {PY} {script} {DEMO0} {mode} {child_file}"
    cfg = PolicyHostConfig(serve_cmd=cmd, stop_grace_s=1.0, ready_timeout_s=60)
    host = ManagedPolicyHost(cfg)

    async def main() -> None:
        async with host:
            assert host.record["status"] == "running"
            raise RuntimeError("trial crashed")

    host.job_dir = None
    with pytest.raises(RuntimeError, match="trial crashed"):
        asyncio.run(main())
    child = int(child_file.read_text())
    assert host.pgid is not None and _gone(host.pgid)
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)
    assert host.record["signal"] == ("SIGKILL" if mode == "ignore" else "SIGTERM")
    assert host.record["lingering_pids"] == []


def test_serve_cmd_placeholders_env_and_redaction(tmp_path: Path) -> None:
    script = tmp_path / "echo_server.py"
    script.write_text(
        textwrap.dedent(
            """
            import json, os, sys
            from chamber.agents.policy_server_runner import PolicyHTTPServer, ReplayBackend
            host, port, token = sys.argv[1], int(sys.argv[2]), sys.argv[3]
            env = {k: os.environ.get(k) for k in ("CHAMBER_POLICY_HOST", "CHAMBER_POLICY_PORT",
                   "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CHAMBER_POLICY_GPUS")}
            env["token_matches"] = token == os.environ["CHAMBER_POLICY_TOKEN"]
            open(sys.argv[5], "w").write(json.dumps(env))
            PolicyHTTPServer(host, port, token, ReplayBackend(sys.argv[4])).serve_forever()
            """
        )
    )
    env_file = tmp_path / "env.json"
    pool = _pool(2)
    cmd = f"{PY} {script} {{host}} {{port}} {{token}} {DEMO0} {env_file}"
    host = ManagedPolicyHost(PolicyHostConfig(serve_cmd=cmd, gpus=1, vram_gb=4.0))

    async def main() -> str:
        await host.start(tmp_path, pool, trial_vram_gb=4.0)
        token = managed_token(host.url)
        assert token is not None
        await host.stop()
        return token

    token = asyncio.run(main())
    env = json.loads(env_file.read_text())
    lease = host.record["gpu_lease"]
    assert host.record["placement"] == "shared" and lease["scope"] == "job"
    assert lease["role"] == "policy" and lease["vram_gb_per_gpu"] == 4.0
    idx = lease["gpu_indices"][0]
    assert env == {
        "CHAMBER_POLICY_HOST": "127.0.0.1",
        "CHAMBER_POLICY_PORT": str(host.port),
        "CUDA_VISIBLE_DEVICES": f"GPU-uuid-{idx}",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CHAMBER_POLICY_GPUS": str(idx),
        "token_matches": True,
    }
    text = (tmp_path / RECORD_FILE).read_text()
    assert token not in text and "<redacted>" in text and "{token}" in text
    assert pool.active_leases() == []


def test_config_validation() -> None:
    with pytest.raises(PolicyHostError):
        PolicyHostConfig()
    with pytest.raises(PolicyHostError):
        PolicyHostConfig(serve_cmd="x", model="replay:y")
    with pytest.raises(PolicyHostError, match="http"):
        PolicyHostConfig(model="replay:y", protocol="openpi")
    with pytest.raises(PolicyHostError, match="loopback"):
        PolicyHostConfig(serve_cmd="x", host="0.0.0.0")
    with pytest.raises(PolicyHostError, match="scheduler"):
        asyncio.run(ManagedPolicyHost(PolicyHostConfig(serve_cmd="x", gpus=1)).start())
    openpi = ManagedPolicyHost(PolicyHostConfig(serve_cmd="x", protocol="openpi"))
    assert openpi.url.startswith("ws://127.0.0.1:") and openpi.health_url.endswith("/healthz")


def test_atexit_fallback_kills_group(tmp_path: Path) -> None:
    host = ManagedPolicyHost(_replay())

    async def main() -> None:
        await host.start(tmp_path)

    asyncio.run(main())
    assert host.pgid is not None
    host._kill_now()  # What atexit runs when the job never reached stop().
    host.proc.wait(timeout=10)
    assert host.proc.returncode == -signal.SIGKILL
    asyncio.run(host.stop())
    assert _gone(host.pgid)


# --------------------------------------------------------------------------- placement


def test_plan_policy_placement() -> None:
    one, four = _pool(1), _pool(4)
    assert plan_policy_placement(four, 0, 8.0) == "cpu"
    assert plan_policy_placement(one, 1, 8.0, "auto", 30.0) == "shared"  # No spare GPU.
    assert plan_policy_placement(four, 1, 8.0, "auto", 4.0) == "shared"  # 12 GB fits 32.
    assert plan_policy_placement(four, 1, 20.0, "auto", 16.0) == "exclusive"  # 36 > 32.
    assert plan_policy_placement(four, 1, 8.0, "auto", None) == "exclusive"  # Whole-GPU trials.
    assert plan_policy_placement(four, 1, 8.0, "exclusive", 1.0) == "exclusive"
    assert plan_policy_placement(four, 1, 20.0, "shared", 16.0) == "shared"


# --------------------------------------------------------------------------- runner backends


def test_replay_manifest_matches_instruction(tmp_path: Path) -> None:
    manifest = tmp_path / "m.json"
    manifest.write_text(
        json.dumps({"episodes": {"Task A": str(DEMO0), "task b": [[1, 2], [3, 4]]}})
    )
    backend = runner.load_backend(f"replay:{manifest}", {"chunk": 1})
    assert backend.act({"instruction": "task A", "step": 1})["actions"] == [
        json.loads(DEMO0.read_text())["actions"][1]
    ]
    assert backend.act({"instruction": "task b", "step": 1})["actions"] == [[3.0, 4.0]]
    assert backend.act({"instruction": "task b", "step": 9})["actions"] == []
    with pytest.raises(runner.RequestError):
        backend.act({"instruction": "unknown"})
    for bad in ("nope:x", "replay:", "replay:/does/not/exist.json"):
        with pytest.raises(runner.BackendError):
            runner.load_backend(bad)


def _fake_torch(monkeypatch: pytest.MonkeyPatch, cuda: bool) -> types.ModuleType:
    import contextlib

    torch = types.ModuleType("torch")
    torch.__version__ = "0.0-fake"  # type: ignore[attr-defined]
    torch.inference_mode = contextlib.nullcontext  # type: ignore[attr-defined]
    torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: cuda,
        get_device_name=lambda i: "Fake GPU",
        memory_allocated=lambda i: 3 * 2**20,
        memory_reserved=lambda i: 4 * 2**20,
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch


def test_torch_backend_loads_file_factory_on_leased_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_torch(monkeypatch, cuda=True)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abc")
    factory = tmp_path / "my_policy.py"
    factory.write_text(
        textwrap.dedent(
            """
            class P:
                def __init__(self, device, scale):
                    self.device, self.scale, self.resets = device, scale, 0
                def act(self, body):
                    return [[self.scale * body["step"]] * 2]
                def reset(self, body):
                    self.resets += 1
                def info(self):
                    return {"resets": self.resets}
            def make(device, scale=1.0):
                return P(device, scale)
            """
        )
    )
    backend = runner.load_backend(f"torch:{factory}:make", {"scale": 2.0})
    assert backend.device == "cuda" and backend.policy.device == "cuda"
    assert backend.act({"step": 3}) == {"actions": [[6.0, 6.0]]}
    backend.reset({})
    info = backend.info()
    assert info["cuda_device"] == "Fake GPU" and info["policy"] == {"resets": 1}
    with pytest.raises(runner.BackendError, match="no attribute"):
        runner.load_backend(f"torch:{factory}:missing")


def test_torch_backend_errors_are_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)  # Not installed.
    with pytest.raises(runner.BackendError, match="--policy-python"):
        runner.load_backend("torch:pkg.mod:fn")
    _fake_torch(monkeypatch, cuda=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(runner.BackendError, match="sees no GPU"):
        runner.load_backend("torch:pkg.mod:fn")


def test_hf_backend_reports_missing_optional_deps(monkeypatch: pytest.MonkeyPatch) -> None:
    real = runner._importable
    monkeypatch.setattr(runner, "_importable", lambda m: m != "lerobot" and real(m))
    with pytest.raises(runner.BackendError, match=r"lerobot.*--policy-python"):
        runner.load_backend("hf:lerobot/pi0_libero")


def test_runner_exits_nonzero_on_bad_model(tmp_path: Path) -> None:
    host = ManagedPolicyHost(PolicyHostConfig(model="hf:", ready_timeout_s=30))
    with pytest.raises(PolicyHostError, match="--policy-model must be"):
        asyncio.run(host.start(tmp_path))


def test_foreign_python_runs_runner_by_file_path() -> None:
    host = ManagedPolicyHost(
        PolicyHostConfig(model="replay:/x.json", python="/opt/venv/bin/python")
    )
    argv = host.command()
    assert argv[0] == "/opt/venv/bin/python" and argv[1].endswith("policy_server_runner.py")
    assert "PYTHONPATH" not in host._child_env()
    same = ManagedPolicyHost(PolicyHostConfig(model="replay:/x.json")).command()
    assert same[1:3] == ["-m", "chamber.agents.policy_server_runner"]


# --------------------------------------------------------------------------- closed loop


class _Exec:
    def __init__(self, stdout: str, stderr: str, return_code: int) -> None:
        self.stdout, self.stderr, self.return_code = stdout, stderr, return_code


class BashEnvironment:
    """Duck-typed Harbor environment: `exec()` runs the bridge command with bash."""

    def __init__(self) -> None:
        self.commands: list[str] = []

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        self.commands.append(command)
        proc = await asyncio.to_thread(
            subprocess.run, ["bash", "-c", command], capture_output=True, text=True, timeout=60
        )
        return _Exec(proc.stdout, proc.stderr, proc.returncode)


def _serve_thread(server) -> Iterator[Any]:
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


GOAL_SERVER = textwrap.dedent(
    """
    import os, sys
    from chamber.agents.policy_server_runner import PolicyHTTPServer

    class Goal:
        name = "goal"
        def __init__(self, gx, gy):
            self.goal, self.resets = (gx, gy), 0
        def act(self, body):
            x, y = body["observation"]["proprio"]["position"]
            dx = (self.goal[0] > x) - (self.goal[0] < x)
            dy = (self.goal[1] > y) - (self.goal[1] < y) if dx == 0 else 0
            return {"actions": [[dx, dy]], "metadata": {"resets": self.resets}}
        def reset(self, body):
            self.resets += 1

    PolicyHTTPServer(os.environ["CHAMBER_POLICY_HOST"], int(os.environ["CHAMBER_POLICY_PORT"]),
                     os.environ["CHAMBER_POLICY_TOKEN"],
                     Goal(int(sys.argv[1]), int(sys.argv[2]))).serve_forever()
    """
)


def test_managed_host_serves_two_episodes_with_one_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHAMBER_RECORD_SECRET", SECRET)
    monkeypatch.delenv("CHAMBER_TRACK", raising=False)
    script = tmp_path / "goal_server.py"
    script.write_text(GOAL_SERVER)
    pids = []
    for episode in range(2):
        monkeypatch.setenv("CHAMBER_RECORD_SECRET", SECRET)  # The world claims (pops) it.
        reset_process_secret()
        reset_session()
        world = DummyWorld(seed=3, max_steps=30, artifacts_dir=tmp_path / f"a{episode}")
        if episode == 0:
            gx, gy = world.goal
            host = ManagedPolicyHost(PolicyHostConfig(serve_cmd=f"{PY} {script} {gx} {gy}"))
            asyncio.run(host.start(tmp_path))
        env = BashEnvironment()
        policy = TrackPolicy("policy", frozenset({"move"}))
        for wserver in _serve_thread(WorldHTTPServer(world, port=0, track=policy)):
            agent = PolicyServerAgent(
                logs_dir=tmp_path / f"agent{episode}",
                action_space="dummy.grid.delta/1",
                world_port=wserver.port,
                max_chunks=30,
                **host.agent_kwargs(),
            )
            asyncio.run(agent.setup(env))
            asyncio.run(agent.run("Reach the goal.", env, AgentContext()))
        token = managed_token(host.url)
        assert token and all(token not in c for c in env.commands)  # Never in the sandbox.
        record, reason = load_verified_record(world.artifacts_dir, secret=SECRET)
        assert reason == "ok" and record["metrics"]["reached_goal"] is True
        assert record["track"] == "policy"
        traj = json.loads((tmp_path / f"agent{episode}" / TRAJECTORY_NAME).read_text())
        assert traj["policy"]["managed"] is True
        pids.append(host.proc.pid)
    asyncio.run(host.stop())
    reset_process_secret()
    reset_session()
    assert len(pids) == 2 and len(set(pids)) == 1
    assert host.record["n_starts"] == 1 and host.record["final_health"]["n_reset"] == len(pids)


def test_managed_agent_without_running_host_fails_fast(tmp_path: Path) -> None:
    agent = PolicyServerAgent(
        logs_dir=tmp_path, policy_url="http://127.0.0.1:9/act", policy_managed=True
    )
    with pytest.raises(PolicyClientError, match="no managed policy server"):
        _ = agent.client


# --------------------------------------------------------------------------- CLI


def _invoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str, task: Path = LIBERO0):
    seen: dict[str, Any] = {}

    async def fake_run_job(config, plugin_configs=(), policy_host=None, trial_vram_gb=0.0):
        seen.update(config=config, plugins=list(plugin_configs), host=policy_host,
                    trial_vram_gb=trial_vram_gb)  # fmt: skip
        return type("J", (), {"job_dir": tmp_path / "jobs" / "j"})(), type(
            "R", (), {"trial_results": []}
        )()

    monkeypatch.setattr(cli, "_run_job", fake_run_job)
    args = ["run", str(task), "--skip-lint", "--jobs-dir", str(tmp_path / "jobs"),
            "--agent", "policy", *extra]  # fmt: skip
    return CliRunner().invoke(cli.app, args), seen


def test_cli_mode2_model_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO)
    result, seen = _invoke(
        tmp_path, monkeypatch, "--policy-model",
        "replay:tests/fixtures/replay/demo_actions.json",
        "--policy-model-arg", "chunk=20", "--gpu-ids", "0", "--policy-chunk-size", "8",
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    host: ManagedPolicyHost = seen["host"]
    assert host.config.model == f"replay:{DEMO0}"  # Absolute.
    assert host.config.model_kwargs == {"chunk": 20} and host.config.gpus == 0
    agent = seen["config"].agents[0]
    assert agent.kwargs == {
        "policy_url": host.url,
        "policy_protocol": "http",
        "policy_family": "raw",
        "policy_managed": True,
        "chunk_size": 8,
    }
    assert seen["config"].environment.kwargs == {"track": "policy"}
    # chamber/0.4 `libero-spatial/spatial-0` is staged first: mujoco@3.2's typical_vram_gb.
    assert seen["trial_vram_gb"] == 2.0
    assert host._token not in seen["config"].model_dump_json()
    assert "policy_host:" in result.output


def test_cli_mode2_serve_cmd_gpu_defaults_attach_scheduler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, example_task: Path
) -> None:
    monkeypatch.delenv("CHAMBER_GPU_IDS", raising=False)
    result, seen = _invoke(
        tmp_path, monkeypatch, "--policy-serve-cmd", "serve --port {port}",
        "--policy-protocol", "openpi", "--policy-family", "openpi_libero",
        "--policy-vram-gb", "6", "--policy-exclusive-gpu", task=example_task,
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    host: ManagedPolicyHost = seen["host"]
    assert host.config.gpus == 1 and host.config.vram_gb == 6.0
    assert host.config.placement == "exclusive" and host.url.startswith("ws://127.0.0.1:")
    # dummy-reach needs no GPU, but the policy does: the scheduler is attached.
    [plugin] = seen["plugins"]
    assert plugin.import_path == cli.GPU_PLUGIN
    assert seen["config"].agents[0].kwargs["policy_protocol"] == "openpi"


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--policy-url", "http://x/act", "--policy-model", "replay:a.json"], "conflicts"),
        (["--policy-url", "http://x/act", "--policy-serve-cmd", "serve"], "conflicts"),
        (["--policy-model", "replay:a", "--policy-serve-cmd", "serve"], "not both"),
        (["--policy-url", "http://x/act", "--policy-vram-gb", "4"], "need --policy-model"),
        (["--policy-url", "http://x/act", "--policy-python", "/py"], "need --policy-model"),
        (["--policy-model", "replay:a", "--policy-share-gpu", "--policy-exclusive-gpu"],
         "mutually exclusive"),
        (["--policy-model", "torch:m:f", "--policy-protocol", "openpi"], "http protocol"),
        (["--policy-model", "torch:m:f", "--no-gpu-scheduler"], "GPU scheduler"),
        ([], "Mode 2"),
    ],
)  # fmt: skip
def test_cli_rejects_conflicting_policy_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: list[str], message: str
) -> None:
    result, seen = _invoke(tmp_path, monkeypatch, *extra)
    assert result.exit_code != 0 and "host" not in seen
    assert message in " ".join(result.output.replace("│", " ").split())


def test_cli_mode2_flags_need_policy_agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_run_job", None)
    result = CliRunner().invoke(cli.app, [
        "run", str(LIBERO0), "--skip-lint", "--agent", "nop", "--policy-model", "replay:a",
    ])  # fmt: skip
    assert result.exit_code != 0


def test_cli_mode1_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result, seen = _invoke(tmp_path, monkeypatch, "--policy-url", "http://10.0.0.5:8000/act")
    assert result.exit_code == 0, result.output
    assert seen["host"] is None
    assert seen["config"].agents[0].kwargs == {"policy_url": "http://10.0.0.5:8000/act"}
    assert "policy_host:" not in result.output


def test_max_trial_vram(example_task: Path, tmp_path: Path) -> None:
    from chamber.format.stage import stage_task

    # `chamber run` passes staged dirs: chamber/0.4 resources come from the engine manifest.
    libero, pick = (stage_task(t, tmp_path / "cache") for t in (LIBERO0, PICK_CUBE))
    assert cli.max_trial_vram_gb([libero]) == 2.0  # mujoco@3.2
    assert cli.max_trial_vram_gb([libero, pick, example_task]) == 4.0  # maniskill3@3.0
    assert cli.max_trial_vram_gb([example_task]) == 0.0
