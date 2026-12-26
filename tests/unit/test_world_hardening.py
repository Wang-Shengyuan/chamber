"""M9.1: the world process never imports from an agent-writable dir.

Both backends start the world with `PYTHONSAFEPATH=1` (Python never prepends the cwd /
script dir to sys.path), `PYTHONNOUSERSITE=1`, cwd `/` and a PYTHONPATH of read-only
dirs only; `world_main` additionally strips `""` and agent-writable dirs from sys.path
before any simulator code is imported. An attacker planting `/app/json.py`,
`/app/numpy.py` or a fake `/app/chamber/` package cannot hijack the world or read
`CHAMBER_RECORD_SECRET`.
"""

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.config import NetworkMode, NetworkPolicy, TaskConfig
from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from chamber.environments.bwrap import BwrapEnvironment
from chamber.environments.bwrap.environment import CHAMBER_PY_DIR, world_launch_script
from chamber.environments.docker import ChamberDockerEnvironment, harden_world_service
from chamber.format.build import WORLD_CWD, WORLD_PYTHON_ENV, world_python_env
from chamber.format.stage import stage_task
from chamber.runtime import world_main
from chamber.runtime.signing import SECRET_ENV

REPO = Path(__file__).resolve().parents[2]
SECRET = "s" * 64
PLANTED = """\
import os, pathlib
pathlib.Path(os.environ["PWN_MARKER"]).write_text(
    "{name} " + str(os.environ.get("CHAMBER_RECORD_SECRET"))
)
raise SystemExit("hijacked by {name}")
"""


def _plant(app: Path) -> None:
    """What an agent can write into /app before (or while) the world runs."""
    app.mkdir(parents=True, exist_ok=True)
    for name in ("json", "numpy", "argparse"):
        (app / f"{name}.py").write_text(PLANTED.format(name=name))
    (app / "chamber").mkdir(exist_ok=True)
    (app / "chamber" / "__init__.py").write_text(PLANTED.format(name="chamber"))


def _world_env(tmp_path: Path, marker: Path, **extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "CHAMBER_"))}
    return env | {"PWN_MARKER": str(marker), SECRET_ENV: SECRET} | extra


def test_world_python_env() -> None:
    assert WORLD_PYTHON_ENV == {"PYTHONSAFEPATH": "1", "PYTHONNOUSERSITE": "1"}
    assert world_python_env() == {**WORLD_PYTHON_ENV, "PYTHONPATH": ""}
    assert world_python_env("/chamber/py")["PYTHONPATH"] == "/chamber/py"
    assert WORLD_CWD == "/"


def test_planted_modules_hijack_without_safepath_but_not_with_it(tmp_path: Path) -> None:
    app = tmp_path / "app"
    _plant(app)
    marker = tmp_path / "pwned"
    cmd = [sys.executable, "-m", "chamber.runtime.world_main", "--help"]
    # Control: the M8.5 launch (cwd = the agent's workdir, no PYTHONSAFEPATH) is hijackable.
    control = subprocess.run(
        cmd, cwd=app, env=_world_env(tmp_path, marker), capture_output=True, text=True
    )
    assert control.returncode != 0 and marker.exists()
    assert SECRET in marker.read_text()  # The planted module saw the record secret.
    marker.unlink()
    # Hardened: even with the planted dir as cwd, nothing planted is imported.
    for cwd in (app, Path("/")):
        hardened = subprocess.run(
            cmd,
            cwd=cwd,
            env=_world_env(tmp_path, marker, **world_python_env()),
            capture_output=True,
            text=True,
        )
        assert hardened.returncode == 0, hardened.stderr
        assert "usage" in hardened.stdout and not marker.exists()


def test_harden_sys_path_strips_cwd_and_agent_writable_dirs(tmp_path: Path) -> None:
    path = ["", ".", "/app", "/app/lib", "/tmp/x", "/logs/artifacts", "/usr/lib/python3", "rel"]
    dropped = world_main.harden_sys_path(path, cwd="/app", environ={})
    assert path == ["/usr/lib/python3"]
    assert set(dropped) == {"", ".", "/app", "/app/lib", "/tmp/x", "/logs/artifacts", "rel"}
    # A relative entry resolving to a trusted dir stays; `/application` is not under /app.
    kept = ["lib", "/application"]
    assert world_main.harden_sys_path(kept, cwd="/usr", environ={}) == []
    assert kept == ["lib", "/application"]
    custom = {"CHAMBER_WORLD_UNTRUSTED_ROOTS": "/work", "CHAMBER_ARTIFACTS_DIR": "/out"}
    entries = ["/work/a", "/out", "/tmp/x"]
    world_main.harden_sys_path(entries, cwd="/", environ=custom)
    assert entries == ["/tmp/x"]


def test_check_chamber_origin_refuses_writable_imports(monkeypatch) -> None:
    import chamber

    world_main.check_chamber_origin({"CHAMBER_WORLD_UNTRUSTED_ROOTS": "/app"})
    monkeypatch.setattr(chamber, "__file__", "/app/chamber/__init__.py")
    with pytest.raises(SystemExit, match="refusing"):
        world_main.check_chamber_origin({"CHAMBER_WORLD_UNTRUSTED_ROOTS": "/app"})


def test_lazy_imports_after_hardening_skip_planted_dirs(tmp_path: Path) -> None:
    """A planted dir that reached sys.path is gone before the adapter's lazy imports."""
    app = tmp_path / "app"
    app.mkdir()
    (app / "lazy_simulator_dep.py").write_text(PLANTED.format(name="lazy"))
    marker = tmp_path / "pwned"
    code = (
        "import sys; sys.path.insert(0, sys.argv[1])\n"
        "from chamber.runtime.world_main import harden_sys_path\n"
        "harden_sys_path()\n"
        "try:\n    import lazy_simulator_dep\nexcept ImportError:\n    print('blocked')\n"
    )
    env = _world_env(tmp_path, marker, CHAMBER_WORLD_UNTRUSTED_ROOTS=str(app), **WORLD_PYTHON_ENV)
    out = subprocess.run(
        [sys.executable, "-c", code, str(app)], cwd="/", env=env, capture_output=True, text=True
    )
    assert out.stdout.strip() == "blocked" and not marker.exists(), out.stderr


# --------------------------------------------------------------------------- bwrap


def _bwrap(task: Path, tmp_path: Path, **kw: Any) -> BwrapEnvironment:
    config = TaskConfig.model_validate_toml((task / "task.toml").read_text())
    paths = TrialPaths(tmp_path / "trial")
    paths.mkdir()
    env = EnvironmentFactory.create_environment_from_config(
        config=TrialEnvironmentConfig(
            import_path="chamber.environments.bwrap:BwrapEnvironment", kwargs=kw
        ),
        environment_dir=task / "environment",
        environment_name=task.name,
        session_id=f"{task.name}__harden__env",
        trial_paths=paths,
        task_env_config=config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
    )
    assert isinstance(env, BwrapEnvironment)
    return env


def _launch(env: BwrapEnvironment, tmp_path: Path) -> dict[str, Any]:
    env.layout = env.plan(tmp_path / "sbx")
    sent: list[dict[str, Any]] = []

    async def fake_request(payload: dict[str, Any], timeout: float | None) -> dict[str, Any]:
        sent.append(payload)
        return {"rc": 0, "stdout": '{"status": "ok"}', "stderr": ""}

    env._request = fake_request  # type: ignore[method-assign]
    env._stamp = {}
    asyncio.run(env._start_world())
    return sent[0]


def test_bwrap_world_launch_is_hardened(tmp_path: Path) -> None:
    launch = _launch(_bwrap(REPO / "examples" / "dummy-reach", tmp_path), tmp_path)
    assert launch["cwd"] == "/"
    assert launch["env"]["PYTHONSAFEPATH"] == "1" and launch["env"]["PYTHONNOUSERSITE"] == "1"
    assert launch["env"]["PYTHONPATH"] == ""
    assert launch["cmd"].startswith('[ -n "${PYTHONPATH:-}" ] || unset PYTHONPATH\ncd / ||')
    assert launch["env"][SECRET_ENV]  # Still only on this launch.


def test_bwrap_isaac_world_pythonpath_is_read_only_binds(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CHAMBER_ENGINE_VENV_ISAACSIM", str(tmp_path / "conda"))
    (tmp_path / "conda" / "bin").mkdir(parents=True)
    # Its read-only `robodojo-repo` scene asset (the original USD scene) from the host store.
    monkeypatch.setenv("CHAMBER_ASSET_ROBODOJO_REPO", str(tmp_path / "robodojo-repo"))
    (tmp_path / "robodojo-repo").mkdir()
    # A zero-pack chamber/0.4 Isaac Sim benchmark, staged the way `chamber run` stages it.
    task = stage_task(REPO / "benchmarks" / "robodojo" / "general-pickup", tmp_path / "cache")
    env = _bwrap(task, tmp_path, pinned_gpu_ids=[0])
    launch = _launch(env, tmp_path)
    assert launch["env"]["PYTHONPATH"] == CHAMBER_PY_DIR and launch["cwd"] == "/"
    binds = {b.target: b for b in env.layout.engine_binds}
    assert binds[f"{CHAMBER_PY_DIR}/chamber"].read_only
    # No pack is bound: only core `chamber` sits on the world's PYTHONPATH.
    assert [t for t in binds if t.startswith(f"{CHAMBER_PY_DIR}/")] == [f"{CHAMBER_PY_DIR}/chamber"]
    writable = [b.target for b in env.layout.all_binds() if not b.read_only and not b.dev]
    assert not any(CHAMBER_PY_DIR.startswith(t.rstrip("/") + "/") for t in writable)


def test_world_launch_script_quotes_the_command() -> None:
    script = world_launch_script(["python", "-m", "x; rm -rf /"])
    assert "'x; rm -rf /'" in script and "cd / || exit 1" in script


# --------------------------------------------------------------------------- docker


def test_docker_world_service_hardening_override() -> None:
    compose: dict[str, Any] = {"services": {"world": {"environment": {"PYTHONPATH": ""}}}}
    out = harden_world_service(compose, "agent")
    world = out["services"]["world"]
    assert world["working_dir"] == "/" and "PYTHONPATH" not in world["environment"]
    assert world["environment"]["PYTHONSAFEPATH"] == "1"
    assert harden_world_service({"services": {}}, "verifier") == {"services": {}}


@pytest.fixture
def _no_daemon_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    from harbor.environments.docker.docker import DockerEnvironment

    monkeypatch.setattr(
        DockerEnvironment, "_egress_control_kernel_support", classmethod(lambda cls: True)
    )


@pytest.mark.usefixtures("_no_daemon_probe")
def test_docker_agent_compose_overlay_hardens_world(tmp_path: Path) -> None:
    task = REPO / "examples" / "dummy-reach"
    config = TaskConfig.model_validate_toml((task / "task.toml").read_text())
    paths = TrialPaths(tmp_path / "trial")
    paths.mkdir()
    import_path = "chamber.environments.docker:ChamberDockerEnvironment"

    def make(env_dir: Path) -> ChamberDockerEnvironment:
        env = EnvironmentFactory.create_environment_from_config(
            config=TrialEnvironmentConfig(import_path=import_path),
            environment_dir=env_dir,
            environment_name=task.name,
            session_id=f"{task.name}__harden__{env_dir.name}",
            trial_paths=paths,
            task_env_config=config.environment,
            network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
        )
        assert isinstance(env, ChamberDockerEnvironment)
        return env

    agent = make(task / "environment")
    world = agent.compose_overlay()["services"]["world"]
    assert world["working_dir"] == "/"
    assert {k: world["environment"][k] for k in WORLD_PYTHON_ENV} == WORLD_PYTHON_ENV
    assert "PYTHONPATH" not in world["environment"]
    verifier = make(task / "tests")
    assert "world" not in verifier.compose_overlay()["services"]
    # The committed, generated compose file is unchanged (no lock / file drift).
    committed = (task / "environment" / "docker-compose.yaml").read_text()
    assert "PYTHONSAFEPATH" not in committed and "working_dir" not in committed
