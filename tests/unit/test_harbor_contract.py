"""Chamber's contract with the pinned, installed Harbor (`harbor>=0.30.0,<0.31`).

Each test pins one Harbor behaviour Chamber relies on, so a Harbor bump that changes it
fails here (loudly) instead of silently dropping the record secret, the world hardening
or a GPU pin at run time:

* `DockerEnvironment` merges `extra_docker_compose_paths` after the task's compose file
  and before its own startup-env / mounts overrides, which only ever touch
  `services.main`; an explicit `device_ids` reservation on `main` suppresses Harbor's
  `count` reservation. `ChamberDockerEnvironment` overrides no `_write_*_compose_file`.
* The separate verifier is built from `<task>/tests` and the agent environment from
  `<task>/environment` (`chamber.environments.roles`).
* Job plugins: `BaseJobPlugin`, the `Job.on_*` hooks, and the `harbor.plugins` entry
  points that resolve to `GpuSlotPlugin` and `JudgePlugin`.
"""

import asyncio
import inspect
import json
import shutil
import stat
import subprocess
import tomllib
from importlib import metadata
from pathlib import Path
from typing import Any

import pytest
import yaml
from harbor.cli.plugin_registry import list_plugin_entry_points, resolve_plugin_import_path
from harbor.environments import base as harbor_base
from harbor.environments.docker import docker as harbor_docker
from harbor.environments.docker.docker import DockerEnvironment
from harbor.environments.factory import EnvironmentFactory
from harbor.job import Job
from harbor.models.job.plugin import BaseJobPlugin
from harbor.models.task.config import NetworkMode, NetworkPolicy, TaskConfig
from harbor.models.task.paths import TaskPaths
from harbor.models.task.verifier_mode import resolve_verifier_environment_definition
from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
from harbor.models.trial.paths import TrialPaths
from harbor.utils.import_path import import_class
from packaging.specifiers import SpecifierSet

from chamber.environments.docker import (
    ARTIFACTS_VOLUME,
    OVERLAY_NAME,
    ChamberDockerEnvironment,
)
from chamber.environments.roles import environment_role, resolve_role
from chamber.plugins.gpu import GpuSlotPlugin
from chamber.plugins.judge import JudgePlugin
from chamber.spec.wire import SECRET_ENV, TRACK_ENV

REPO = Path(__file__).resolve().parents[2]
IMPORT_PATH = "chamber.environments.docker:ChamberDockerEnvironment"
HARBOR_OVERRIDES = (
    "_write_env_compose_file",
    "_write_mounts_compose_file",
    "_write_resources_compose_file",
)


@pytest.fixture(autouse=True)
def _no_daemon_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    # The egress-control probe would `docker run` a container; there is no daemon.
    monkeypatch.setattr(
        DockerEnvironment, "_egress_control_kernel_support", classmethod(lambda cls: True)
    )


def _env(
    task: Path,
    trial: TrialPaths,
    env_dir: Path,
    network: NetworkMode = NetworkMode.NO_NETWORK,
    **kw: Any,
) -> ChamberDockerEnvironment:
    config = TaskConfig.model_validate_toml((task / "task.toml").read_text())
    env = EnvironmentFactory.create_environment_from_config(
        config=TrialEnvironmentConfig(import_path=IMPORT_PATH, kwargs=kw),
        environment_dir=env_dir,
        environment_name=task.name,
        session_id=f"{task.name}__contract__{env_dir.name}",
        trial_paths=trial,
        task_env_config=config.environment,
        network_policy=NetworkPolicy(network_mode=network),
    )
    assert isinstance(env, ChamberDockerEnvironment)
    return env


@pytest.fixture
def trial(tmp_path: Path) -> TrialPaths:
    paths = TrialPaths(tmp_path / "trial")
    paths.mkdir()
    return paths


def _load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text()) or {}


# --------------------------------------------------------------------------- version


def test_installed_harbor_matches_the_pin() -> None:
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text())
    (pin,) = [d for d in pyproject["project"]["dependencies"] if d.startswith("harbor")]
    assert metadata.version("harbor") in SpecifierSet(pin.removeprefix("harbor"))


# --------------------------------------------------------------------------- compose


def test_chamber_overrides_no_private_compose_writer() -> None:
    for name in HARBOR_OVERRIDES:
        assert getattr(ChamberDockerEnvironment, name) is getattr(DockerEnvironment, name), name


def test_harbor_exposes_the_public_overlay_hooks() -> None:
    init = inspect.signature(harbor_base.BaseEnvironment.__init__)
    assert "extra_docker_compose" in init.parameters
    assert "extra_docker_compose_paths" in harbor_base.BaseEnvironment.__annotations__
    assert isinstance(DockerEnvironment._docker_compose_paths, property)


def test_overlay_is_merged_after_the_task_compose_and_before_harbor_overrides(
    example_task: Path, trial: TrialPaths
) -> None:
    env = _env(example_task, trial, example_task / "environment")
    overlay = env.write_compose_overlay()
    assert overlay is not None and overlay.name == OVERLAY_NAME
    assert stat.S_IMODE(overlay.stat().st_mode) == 0o600
    # What `DockerEnvironment.start()` writes, by Harbor's own (non-overridden) writers.
    env._mounts_compose_path = env._write_mounts_compose_file()
    env._env_compose_path = env._write_env_compose_file()
    env._resources_compose_path = None
    try:
        paths = env._docker_compose_paths
        task_compose = example_task / "environment" / "docker-compose.yaml"
        order = [paths.index(p) for p in (task_compose, overlay)]
        order += [paths.index(env._env_compose_path), paths.index(env._mounts_compose_path)]
        assert order == sorted(order), paths
        # Harbor's own overrides only touch `main`: nothing it writes later can drop a
        # `world` setting from the overlay.
        for harbor_file in (env._env_compose_path, env._mounts_compose_path):
            assert set(_load(harbor_file)["services"]) == {"main"}, harbor_file
        # The secret only ever lives in the overlay (and on `world`), never on `main`.
        assert SECRET_ENV not in json.dumps(_load(env._env_compose_path))
        world = _load(overlay)["services"]["world"]
        assert SECRET_ENV in world["environment"] and TRACK_ENV in world["environment"]
    finally:
        env._cleanup_env_compose_file()
        env._cleanup_mounts_compose_file()
        env.remove_compose_overlay()
    assert overlay not in env.extra_docker_compose_paths and not overlay.exists()


def test_start_writes_the_overlay_before_harbor_runs_compose(
    example_task: Path, trial: TrialPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _env(example_task, trial, example_task / "environment")
    seen: dict[str, Any] = {}

    async def fake_start(self: DockerEnvironment, force_build: bool) -> None:
        seen["paths"] = list(self.extra_docker_compose_paths)
        seen["overlay"] = _load(seen["paths"][-1])

    async def fake_stop(self: DockerEnvironment, delete: bool) -> None:
        return None

    monkeypatch.setattr(DockerEnvironment, "start", fake_start)
    monkeypatch.setattr(DockerEnvironment, "stop", fake_stop)
    asyncio.run(env.start(force_build=False))
    assert seen["paths"] == [env.compose_overlay_path]
    assert seen["overlay"]["services"]["world"]["working_dir"] == "/"
    asyncio.run(env.stop(delete=True))
    assert env.extra_docker_compose_paths == [] and env.compose_overlay_path is None


def _fake_compose_config(env: DockerEnvironment, merged: dict[str, Any]):
    """Stand-in for `docker compose config --format json --output <path>`."""

    async def run(command: list[str], **_: Any) -> Any:
        assert command[:3] == ["config", "--format", "json"], command
        files = env._docker_compose_paths
        assert env.compose_overlay_path in files  # Harbor probes with the overlay merged.
        Path(command[command.index("--output") + 1]).write_text(json.dumps(merged))

    return run


@pytest.mark.parametrize("pinned", [True, False])
def test_explicit_device_ids_replace_harbors_gpu_count(
    example_task: Path, trial: TrialPaths, monkeypatch: pytest.MonkeyPatch, pinned: bool
) -> None:
    env = _env(example_task, trial, example_task / "environment")
    env.task_env_config.gpus = 1
    env.pinned_gpu_ids = [3] if pinned else None
    overlay = env.write_compose_overlay()
    main = _load(overlay)["services"].get("main", {})
    monkeypatch.setattr(
        env, "_run_docker_compose_command", _fake_compose_config(env, {"services": {"main": main}})
    )
    try:
        resources = _load(asyncio.run(env._write_resources_compose_file()))
    finally:
        env._cleanup_resources_compose_file()
        env.remove_compose_overlay()
    reservations = resources["services"]["main"].get("deploy", {}).get("resources", {})
    devices = reservations.get("reservations", {}).get("devices")
    if pinned:
        assert devices is None  # Harbor yields to the overlay's `device_ids: ["3"]`.
        assert main["deploy"]["resources"]["reservations"]["devices"] == [
            {"driver": "nvidia", "device_ids": ["3"], "capabilities": ["gpu"]}
        ]
    else:
        assert devices == [{"driver": "nvidia", "count": 1, "capabilities": ["gpu"]}]


def test_auto_mounting_artifacts_bind_is_shared_with_the_world(
    example_task: Path, trial: TrialPaths
) -> None:
    env = _env(example_task, trial, example_task / "environment", auto_mounting=True)
    host_mounts = env._host_mounts  # Harbor's mounts override writes exactly these on main.
    (bind,) = [m for m in host_mounts if m["target"] == "/logs/artifacts"]
    services = env.compose_overlay()["services"]
    assert bind in services["world"]["volumes"]
    assert "volumes" not in services.get("main", {})  # Harbor's bind wins on main anyway.
    plain = _env(example_task, trial, example_task / "environment")
    assert plain._host_mounts == []
    volumes = plain.compose_overlay()["services"]
    assert f"{ARTIFACTS_VOLUME}:/logs/artifacts" in volumes["main"]["volumes"]
    assert f"{ARTIFACTS_VOLUME}:/logs/artifacts" in volumes["world"]["volumes"]


def test_task_env_may_not_carry_host_only_values(
    example_task: Path, trial: TrialPaths, tmp_path: Path
) -> None:
    task = tmp_path / "task"
    shutil.copytree(example_task, task)
    text = (task / "task.toml").read_text()
    (task / "task.toml").write_text(
        text.replace("[environment]", f'[environment]\nenv = {{ {SECRET_ENV} = "x" }}', 1)
    )
    with pytest.raises(ValueError, match="must not set"):
        _env(task, trial, task / "environment")


@pytest.mark.compose_cli
@pytest.mark.skipif(shutil.which("docker") is None, reason="needs the docker CLI")
@pytest.mark.parametrize("auto_mounting", [False, True])
def test_real_compose_merge_keeps_every_chamber_setting(
    example_task: Path, trial: TrialPaths, auto_mounting: bool
) -> None:
    # `public`: no egress-control sidecar (its image name is only set inside `start()`).
    env_dir = example_task / "environment"
    env = _env(
        example_task,
        trial,
        env_dir,
        NetworkMode.PUBLIC,
        pinned_gpu_ids=[0],
        auto_mounting=auto_mounting,
    )
    env.task_env_config.gpus = 1
    env.write_compose_overlay()
    env._mounts_compose_path = env._write_mounts_compose_file()
    env._env_compose_path = env._write_env_compose_file()
    cmd = ["docker", "compose", "--project-directory", str(example_task / "environment")]
    for path in env._docker_compose_paths:
        cmd += ["-f", str(path)]
    try:
        out = subprocess.run(
            [*cmd, "config", "--format", "json"],
            capture_output=True,
            text=True,
            env=env._compose_env_vars(include_os_env=True),  # What Harbor runs compose with.
        )
        if out.returncode != 0 and "is not a docker command" in out.stderr:
            pytest.skip("no docker compose plugin")
        assert out.returncode == 0, out.stderr
        merged = json.loads(out.stdout)["services"]
    finally:
        env._cleanup_env_compose_file()
        env._cleanup_mounts_compose_file()
        env.remove_compose_overlay()
    world, main = merged["world"], merged["main"]
    assert SECRET_ENV in world["environment"] and SECRET_ENV not in main.get("environment", {})
    assert world["working_dir"] == "/" and world["environment"]["PYTHONSAFEPATH"] == "1"
    # World and main see the same /logs/artifacts: one named volume, or Harbor's bind.
    (world_art,) = [v for v in world["volumes"] if v.get("target") == "/logs/artifacts"]
    (main_art,) = [v for v in main["volumes"] if v.get("target") == "/logs/artifacts"]
    assert (world_art["type"], world_art["source"]) == (main_art["type"], main_art["source"])
    assert main_art["type"] == ("bind" if auto_mounting else "volume")
    assert main["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"] == ["0"]


# --------------------------------------------------------------------------- roles


def test_harbor_builds_the_separate_verifier_from_tests_dir(example_task: Path) -> None:
    config = TaskConfig.model_validate_toml((example_task / "task.toml").read_text())
    paths = TaskPaths(example_task)
    definition = resolve_verifier_environment_definition(config, paths)
    assert definition is not None and definition.directory == paths.tests_dir
    assert environment_role(definition.directory) == "verifier"
    assert environment_role(paths.environment_dir) == "agent"
    assert environment_role(example_task / "solution") is None
    assert resolve_role(paths.environment_dir).task_dir == example_task.resolve()
    # Harbor's Trial passes exactly those dirs (`environment_dir=` of both environments).
    trial_src = inspect.getsource(import_class("harbor.trial.trial:Trial"))
    assert "environment_dir=definition.directory" in trial_src
    assert "environment_dir=self.task.paths.environment_dir" in trial_src


def test_both_backends_use_the_shared_role_resolver(example_task: Path, trial: TrialPaths) -> None:
    agent = _env(example_task, trial, example_task / "environment")
    verifier = _env(example_task, trial, example_task / "tests")
    assert (agent.chamber_role, verifier.chamber_role) == ("agent", "verifier")
    assert (agent.gpu_request().role, verifier.gpu_request().role) == ("agent", "verifier")
    from chamber.environments.bwrap import environment as bwrap

    assert "resolve_role(self.environment_dir)" in inspect.getsource(bwrap.BwrapEnvironment)


# --------------------------------------------------------------------------- job plugins


def test_job_hooks_chamber_plugins_register_on() -> None:
    for hook in ("on_environment_started", "on_trial_ended", "on_trial_cancelled"):
        assert callable(getattr(Job, hook)), hook
    abstract = BaseJobPlugin.__abstractmethods__
    assert abstract == {"on_job_start", "on_job_end"}
    for plugin in (GpuSlotPlugin, JudgePlugin):
        assert issubclass(plugin, BaseJobPlugin) and not plugin.__abstractmethods__


def test_entry_points_resolve_to_chamber_plugins() -> None:
    registered = list_plugin_entry_points()
    assert import_class(resolve_plugin_import_path("gpu")) is GpuSlotPlugin
    assert import_class(resolve_plugin_import_path("judge")) is JudgePlugin
    assert registered["judge"] == "chamber.plugins.judge:JudgePlugin"
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text())
    assert pyproject["project"]["entry-points"]["harbor.plugins"] == {
        name: registered[name] for name in ("gpu", "judge")
    }


def test_judge_plugin_hooks_trial_end() -> None:
    hooks: list[Any] = []

    class FakeJob:
        def on_trial_ended(self, callback: Any) -> "FakeJob":
            hooks.append(callback)
            return self

    plugin = JudgePlugin(mock=0.5)
    asyncio.run(plugin.on_job_start(FakeJob()))
    assert hooks == [plugin.on_trial_end] and plugin.mock == 0.5


def test_docker_module_still_ships_the_compose_helpers_chamber_mirrors() -> None:
    # Chamber's overlay mirrors Harbor's own override shapes (`services.main` only).
    for name in ("write_env_compose_file", "write_mounts_compose_file"):
        assert callable(getattr(harbor_docker, name, None)), name
