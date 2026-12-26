"""`BwrapEnvironment` pieces that run anywhere: layout/argv, Dockerfile-lite, uid
leases, teardown sweep, the in-sandbox exec server (run directly, no bwrap),
and the environment's Harbor wiring (constructed, not started)."""

import asyncio
import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.config import NetworkMode, NetworkPolicy, TaskConfig
from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from chamber.environments.bwrap import BwrapEnvironment
from chamber.environments.bwrap import server as server_mod
from chamber.environments.bwrap.layout import (
    Bind,
    SandboxLayout,
    parse_dockerfile,
    resolve_copy,
)
from chamber.environments.bwrap.procs import UidAllocator, sweep

IMPORT_PATH = "chamber.environments.bwrap:BwrapEnvironment"

# --------------------------------------------------------------------------- layout


def _layout(tmp_path: Path, **kw: Any) -> SandboxLayout:
    defaults: dict[str, Any] = {
        "sandbox_dir": tmp_path / "sbx",
        "extra_binds": [
            Bind("/trial/artifacts/logs/artifacts", "/logs/artifacts"),
            Bind("/trial/agent", "/logs/agent"),
        ],
        "ro_binds": ["/mnt/envs/chamber-dev"],
        "existing_paths": frozenset({"/etc", "/opt", "/sys", "/dev/nvidiactl", "/dev/nvidia-uvm"}),
        "env": {"CHAMBER_WORLD_PORT": "8765"},
    }
    return SandboxLayout(**(defaults | kw))


def _pairs(args: list[str], flag: str) -> list[tuple[str, str]]:
    return [(args[i + 1], args[i + 2]) for i, a in enumerate(args) if a == flag]


def test_bwrap_args_rootfs_and_isolation(tmp_path: Path) -> None:
    args = _layout(tmp_path).bwrap_args()
    for flag in ("--unshare-user", "--unshare-net", "--unshare-ipc", "--die-with-parent"):
        assert flag in args
    assert "--clearenv" in args  # Host secrets never leak into the sandbox.
    assert args[args.index("--tmpfs") + 1] == "/"
    ro = _pairs(args, "--ro-bind")
    assert ("/usr", "/usr") in ro and ("/etc", "/etc") in ro and ("/sys", "/sys") in ro
    assert ("/mnt/envs/chamber-dev", "/mnt/envs/chamber-dev") in ro
    assert ("usr/bin", "/bin") in _pairs(args, "--symlink")
    targets = [t for _, t in _pairs(args, "--bind")]
    for target in ("/app", "/tests", "/logs", "/tmp", "/installed-agent", "/ctl"):
        assert target in targets
    assert "/solution" not in targets  # Only Harbor's OracleAgent upload creates it.
    assert targets.index("/logs") < targets.index("/logs/artifacts")
    assert args[-4:] == ["/usr/bin/python3", "-u", "/ctl/server.py", "/ctl/exec.sock"]
    env = dict(_pairs(args, "--setenv"))
    assert env["CHAMBER_DEV_ONLY"] == "1" and env["CHAMBER_WORLD_PORT"] == "8765"
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert not [a for a in args if "nvidia" in a]


def test_public_network_keeps_host_netns(tmp_path: Path) -> None:
    assert "--unshare-net" not in _layout(tmp_path, unshare_net=False).bwrap_args()


def test_hard_gpu_pinning_binds_only_selected_nodes(tmp_path: Path) -> None:
    args = _layout(tmp_path, gpu_ids=[5, 2]).bwrap_args()
    dev = [s for s, _ in _pairs(args, "--dev-bind")]
    assert dev == ["/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia5", "/dev/nvidia2"]
    env = dict(_pairs(args, "--setenv"))
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert env["CHAMBER_HOST_GPUS"] == "5,2"


def test_setpriv_prefix(tmp_path: Path) -> None:
    argv = _layout(tmp_path, setpriv_uid=61003).argv()
    assert argv[:4] == ["setpriv", "--reuid=61003", "--regid=61003", "--clear-groups"]
    assert argv[4] == "bwrap"
    assert _layout(tmp_path).argv()[0] == "bwrap"


def test_host_path_uses_deepest_writable_bind(tmp_path: Path) -> None:
    layout = _layout(tmp_path)
    assert layout.host_path("/logs/artifacts/x.png") == Path(
        "/trial/artifacts/logs/artifacts/x.png"
    )
    assert layout.host_path("/logs/other.txt") == tmp_path / "sbx/logs/other.txt"
    assert layout.host_path("/app") == tmp_path / "sbx/app"
    assert layout.host_path("/usr/bin/python3") is None
    assert layout.host_path("/xfer/a") is None  # Read-only staging dir.
    assert layout.host_path("/applesauce") is None


# --------------------------------------------------------------------------- Dockerfile-lite


def test_parse_dockerfile() -> None:
    lite = parse_dockerfile(
        "# comment\nFROM python:3.12-slim\nRUN pip install x==1\n"
        'WORKDIR /tests\nCOPY . /tests/\nENV A="1" \\\n    B="two words"\nENV C 3\n'
        "COPY --chown=1:1 a.txt b.txt dest/\nUSER nobody\n"
    )
    assert lite.workdir == "/tests"
    assert lite.env == {"A": "1", "B": "two words", "C": "3"}
    assert lite.copies == (((".",), "/tests/"), (("a.txt", "b.txt"), "dest/"))
    assert "RUN pip install x==1" in lite.ignored and "USER nobody" in lite.ignored


def test_resolve_copy(tmp_path: Path) -> None:
    ctx = tmp_path / "ctx"
    (ctx / "sub").mkdir(parents=True)
    (ctx / "a.txt").write_text("a")
    (ctx / "sub" / "b.txt").write_text("b")
    assert resolve_copy(ctx, ["."], "/tests/", None) == [(ctx.resolve(), "/tests")]
    assert resolve_copy(ctx, ["a.txt"], "x.txt", "/app") == [
        (ctx.resolve() / "a.txt", "/app/x.txt")
    ]
    assert resolve_copy(ctx, ["a.txt", "sub"], "/d/", None) == [
        (ctx.resolve() / "a.txt", "/d/a.txt"),
        (ctx.resolve() / "sub", "/d"),
    ]
    with pytest.raises(ValueError, match="escapes"):
        resolve_copy(ctx, ["../"], "/x", None)
    with pytest.raises(FileNotFoundError):
        resolve_copy(ctx, ["missing"], "/x", None)


# --------------------------------------------------------------------------- uids / sweep


def test_uid_leases_are_exclusive_and_reusable(tmp_path: Path) -> None:
    alloc = UidAllocator(tmp_path / "locks", base=62000, slots=3, in_use=lambda uid: uid == 62000)
    a, b = alloc.acquire(), alloc.acquire()
    assert (a.uid, b.uid) == (62001, 62002)  # 62000 is skipped: still owns processes.
    with pytest.raises(RuntimeError, match="No free sandbox uid"):
        alloc.acquire()
    a.release()
    assert alloc.acquire().uid == 62001


def test_sweep_kills_until_empty() -> None:
    alive = {101, 102}
    killed: list[tuple[int, int]] = []

    def kill(pid: int, sig: int) -> None:
        killed.append((pid, sig))
        alive.discard(pid)

    assert sweep(lambda: sorted(alive), interval_s=0, kill=kill) == []
    assert {p for p, _ in killed} == {101, 102}
    assert {s for _, s in killed} == {signal.SIGKILL}
    stubborn = sweep(lambda: [7], attempts=2, interval_s=0, kill=lambda p, s: None)
    assert stubborn == [7]


# --------------------------------------------------------------------------- exec server


class ServerProc:
    def __init__(self, sock: Path, proc: subprocess.Popen[bytes]) -> None:
        self.sock = sock
        self.proc = proc

    def request(self, payload: dict[str, Any], timeout: float = 30) -> dict[str, Any]:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(str(self.sock))
            s.sendall(json.dumps(payload).encode() + b"\n")
            chunks = []
            while chunk := s.recv(1 << 16):
                chunks.append(chunk)
        return json.loads(b"".join(chunks))

    def exec(self, cmd: str, **kw: Any) -> dict[str, Any]:
        return self.request({"op": "exec", "cmd": cmd, **kw})


@pytest.fixture
def exec_server() -> Iterator[ServerProc]:
    ctl = Path(tempfile.mkdtemp(prefix="cbw", dir="/tmp"))  # Short path for AF_UNIX.
    sock = ctl / "exec.sock"
    proc = subprocess.Popen(
        [sys.executable, "-u", server_mod.__file__, str(sock)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env={**os.environ, "CHAMBER_WORKDIR": str(ctl)},
    )
    deadline = time.monotonic() + 15
    while not sock.exists():
        assert time.monotonic() < deadline and proc.poll() is None, proc.stdout.read()
        time.sleep(0.02)
    server = ServerProc(sock, proc)
    try:
        yield server
    finally:
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                server.request({"op": "shutdown"}, timeout=5)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        subprocess.run(["rm", "-rf", str(ctl)], check=False)


def test_server_exec_rc_streams_cwd_env(exec_server: ServerProc, tmp_path: Path) -> None:
    assert exec_server.request({"op": "ping"})["ok"] is True
    r = exec_server.exec("echo out; echo err >&2; exit 7")
    assert (r["rc"], r["stdout"], r["stderr"], r["timed_out"]) == (7, "out\n", "err\n", False)
    r = exec_server.exec('pwd; echo "$FOO"', cwd=str(tmp_path), env={"FOO": "bar"})
    assert r["stdout"].split()[1] == "bar"
    assert Path(r["stdout"].split()[0]).resolve() == tmp_path.resolve()
    assert exec_server.exec("true", cwd="/does/not/exist")["rc"] == 1
    assert exec_server.request({"op": "nope"})["error"].startswith("unknown op")


def test_server_state_persists_and_background_does_not_block(
    exec_server: ServerProc, tmp_path: Path
) -> None:
    marker = tmp_path / "state"
    exec_server.exec(f"echo hello > {marker}")
    assert exec_server.exec(f"cat {marker}")["stdout"] == "hello\n"
    t0 = time.monotonic()
    r = exec_server.exec("sleep 300 & echo $! > bg.pid; echo started", cwd=str(tmp_path))
    assert r["rc"] == 0 and r["stdout"] == "started\n"
    assert time.monotonic() - t0 < 5  # Files, not pipes: the bg child holds no pipe.
    bg = int((tmp_path / "bg.pid").read_text())
    os.kill(bg, 0)
    exec_server.request({"op": "shutdown"}, timeout=10)
    exec_server.proc.wait(timeout=10)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(bg, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        pytest.fail("shutdown left the background process alive")


def test_server_timeout_kills_process_group(exec_server: ServerProc, tmp_path: Path) -> None:
    t0 = time.monotonic()
    r = exec_server.exec(f"sleep 100 & echo $! > {tmp_path}/p; sleep 100", timeout=1)
    assert r["rc"] == 124 and r["timed_out"] is True
    assert time.monotonic() - t0 < 10
    child = int((tmp_path / "p").read_text())
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        os.kill(child, 0)


def test_server_concurrent_execs_get_their_own_status(exec_server: ServerProc) -> None:
    import concurrent.futures as cf

    with cf.ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda i: exec_server.exec(f"exit {i}")["rc"], range(16)))
    assert results == list(range(16))


# --------------------------------------------------------------------------- environment


def _trial_paths(tmp_path: Path) -> TrialPaths:
    paths = TrialPaths(tmp_path / "trial")
    paths.mkdir()
    return paths


def _make_env(example_task: Path, tmp_path: Path, env_dir: Path | None = None, **kw: Any):
    config = TaskConfig.model_validate_toml((example_task / "task.toml").read_text())
    return EnvironmentFactory.create_environment_from_config(
        config=TrialEnvironmentConfig(import_path=IMPORT_PATH, kwargs=kw),
        environment_dir=env_dir or example_task / "environment",
        environment_name="dummy-reach",
        session_id="dummy-reach__abc__env",
        trial_paths=_trial_paths(tmp_path),
        task_env_config=config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
    )


def test_factory_builds_agent_env_with_honest_capabilities(
    example_task: Path, tmp_path: Path
) -> None:
    env = _make_env(example_task, tmp_path)
    assert isinstance(env, BwrapEnvironment)
    assert env.type() == "bwrap" and env.dev_only
    caps = env.capabilities
    assert (caps.gpus, caps.disable_internet, caps.mounted) == (True, True, True)
    assert not caps.network_allowlist and not caps.docker_compose and not caps.ssh
    assert env.auto_mounting is True
    assert env.role == "agent"
    assert env.runtime_spec is not None and env.runtime_spec.world is not None
    trial = env.trial_paths
    assert env.is_path_mounted("/logs/agent", trial.agent_dir)
    assert env.is_path_mounted("/logs/verifier", trial.verifier_dir)


def test_agent_plan_carries_world_env_and_venv(example_task: Path, tmp_path: Path) -> None:
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n")
    env = _make_env(example_task, tmp_path, venv_path=str(venv))
    layout = env.plan(tmp_path / "sbx")
    assert layout.workdir == "/app"
    assert layout.env["CHAMBER_WORLD_PORT"] == "8765"
    assert layout.env["CHAMBER_ROLE"] == "agent"
    assert layout.env["CHAMBER_ENGINE_LOCK"].startswith("sha256:")
    assert layout.env["PATH"].startswith(f"{venv.resolve()}/bin:")
    assert layout.ro_binds == [str(venv.resolve())]  # Base prefix /usr is already bound.
    assert layout.unshare_net is True
    targets = {b.target for b in layout.extra_binds}
    assert {"/logs/agent", "/logs/verifier", "/logs/artifacts"} <= targets


def test_non_oracle_sandbox_has_no_solution_dir(example_task: Path, tmp_path: Path) -> None:
    """No `/solution` bind, host dir or argv mention exists before an oracle upload."""
    assert (example_task / "solution").is_dir()  # The task ships an oracle solution...
    for env_dir in ("environment", "tests"):
        env = _make_env(example_task, tmp_path / env_dir, env_dir=example_task / env_dir)
        layout = env.plan(tmp_path / env_dir / "sbx")
        env._prepare_dirs(layout)
        # ...but neither the agent nor the verifier sandbox gets any of it.
        assert all(b.target != "/solution" for b in layout.all_binds())
        assert layout.host_path("/solution") is None
        assert "/solution" not in layout.argv()
        assert not (layout.sandbox_dir / "solution").exists()
        files = [p.name for p in layout.sandbox_dir.rglob("*") if p.is_file()]
        assert "solve.sh" not in files and "oracle_actions.json" not in files


def test_verifier_env_accepts_tests_dir_with_only_dockerfile(
    example_task: Path, tmp_path: Path
) -> None:
    env = _make_env(example_task, tmp_path, env_dir=example_task / "tests")
    assert env.role == "verifier"
    layout = env.plan(tmp_path / "sbx")
    assert layout.workdir == "/tests"
    assert layout.env["CHAMBER_REWARD_PATH"] == "/logs/verifier/reward.json"
    assert "CHAMBER_WORLD_PORT" not in layout.env

    only = tmp_path / "task" / "tests"
    only.mkdir(parents=True)
    (only / "Dockerfile").write_text("FROM python:3.12-slim\nWORKDIR /tests\nCOPY . /tests/\n")
    (tmp_path / "task" / "task.toml").write_text((example_task / "task.toml").read_text())
    env2 = _make_env(example_task, tmp_path / "t2", env_dir=only)
    assert env2.role == "verifier"
    assert env2.plan(tmp_path / "sbx2").workdir == "/tests"


def test_gpu_task_requires_pinned_ids(example_task: Path, tmp_path: Path) -> None:
    env = _make_env(example_task, tmp_path)
    env.task_env_config.gpus = 2
    with pytest.raises(RuntimeError, match="pinned_gpu_ids"):
        env.plan(tmp_path / "sbx")
    env.pinned_gpu_ids = [4, 6, 7]  # The M4 hook.
    assert env.plan(tmp_path / "sbx").gpu_ids == [4, 6]


def test_unknown_option_is_rejected(example_task: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown option"):
        _make_env(example_task, tmp_path, not_an_option=1)


def test_dockerfile_copy_is_replayed_into_sandbox_dirs(example_task: Path, tmp_path: Path) -> None:
    env = _make_env(example_task, tmp_path, env_dir=example_task / "tests")
    layout = env.plan(Path(tempfile.mkdtemp(dir="/tmp")) / "s")
    env._prepare_dirs(layout)
    copied = env._apply_copies(layout)
    assert copied == ["/tests"]
    assert (layout.host_dir("tests") / "test.sh").is_file()
    assert (layout.host_dir("tests") / "verify" / "checks.py").is_file()
    assert (layout.ctl_host_dir / "server.py").read_text() == Path(server_mod.__file__).read_text()
    assert (layout.sandbox_dir / "logs" / "agent").is_dir()  # Nested mount point.


def test_exec_before_start_fails(example_task: Path, tmp_path: Path) -> None:
    env = _make_env(example_task, tmp_path)
    with pytest.raises(RuntimeError, match="not running"):
        asyncio.run(env.exec("true"))
    asyncio.run(env.stop(delete=True))  # Stopping a never-started env is a no-op.
