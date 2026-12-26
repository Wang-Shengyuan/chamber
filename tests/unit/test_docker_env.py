"""`ChamberDockerEnvironment`: constructed and exercised without a Docker daemon."""

import json
from pathlib import Path
from typing import Any

import pytest
from harbor.environments.docker.docker import DockerEnvironment
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.config import NetworkMode, NetworkPolicy, TaskConfig
from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from chamber.environments.docker import (
    ChamberDockerEnvironment,
    chamber_task_spec,
    pin_gpu_devices,
)

IMPORT_PATH = "chamber.environments.docker:ChamberDockerEnvironment"


@pytest.fixture(autouse=True)
def _no_daemon_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    # The egress-control probe would `docker run` a container; there is no daemon.
    # Answer as a Linux daemon with nftables would, so no-network tasks are accepted.
    monkeypatch.setattr(
        DockerEnvironment, "_egress_control_kernel_support", classmethod(lambda cls: True)
    )


def _make(example_task: Path, tmp_path: Path, env_dir: Path | None = None, **kw: Any):
    config = TaskConfig.model_validate_toml((example_task / "task.toml").read_text())
    paths = TrialPaths(tmp_path / "trial")
    paths.mkdir()
    return EnvironmentFactory.create_environment_from_config(
        config=TrialEnvironmentConfig(import_path=IMPORT_PATH, kwargs=kw, env={"USER_X": "1"}),
        environment_dir=env_dir or example_task / "environment",
        environment_name="dummy-reach",
        session_id="dummy-reach__abc__env",
        trial_paths=paths,
        task_env_config=config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
    )


def test_constructs_without_daemon_and_wires_chamber_env(example_task: Path, tmp_path: Path):
    env = _make(example_task, tmp_path)
    assert isinstance(env, ChamberDockerEnvironment)
    assert env.type() == "docker"  # DockerEnvironment keys GPU/SSH support off this.
    assert env.capabilities.gpus and env.capabilities.docker_compose and env.capabilities.mounted
    assert env._uses_compose  # The rendered world sidecar compose file.
    persistent = env._persistent_env
    assert persistent["CHAMBER_WORLD_PORT"] == "8765"
    assert persistent["CHAMBER_WORLD_URL"] == "http://127.0.0.1:8765"
    assert persistent["CHAMBER_SANDBOX"] == "docker"
    assert persistent["USER_X"] == "1"
    assert env.pinned_gpu_ids is None
    assert env.stamp["dev_only"] is False
    assert env._startup_env()["CHAMBER_ENGINE"] == "dummy@0.1"


def test_verifier_image_gets_no_world_env(example_task: Path, tmp_path: Path):
    env = _make(example_task, tmp_path, env_dir=example_task / "tests")
    assert env.runtime_spec is None
    assert "CHAMBER_WORLD_PORT" not in env._persistent_env
    assert chamber_task_spec(example_task / "tests") is None
    assert chamber_task_spec(example_task / "environment") is not None


def test_pinned_gpu_ids_option(example_task: Path, tmp_path: Path):
    env = _make(example_task, tmp_path, pinned_gpu_ids=[3, 5])
    assert env.pinned_gpu_ids == [3, 5]
    with pytest.raises(ValueError, match="Unknown option"):
        _make(example_task, tmp_path / "x", bogus=True)


def test_pin_gpu_devices_replaces_count_reservation():
    compose = {
        "services": {
            "main": {
                "deploy": {
                    "resources": {
                        "reservations": {
                            "cpus": "2",
                            "devices": [{"driver": "nvidia", "count": 2, "capabilities": ["gpu"]}],
                        }
                    }
                }
            }
        }
    }
    out = pin_gpu_devices(compose, [3, 5])
    reservations = out["services"]["main"]["deploy"]["resources"]["reservations"]
    assert reservations["cpus"] == "2"
    assert reservations["devices"] == [
        {"driver": "nvidia", "device_ids": ["3", "5"], "capabilities": ["gpu"]}
    ]


def _overlay_devices(env: ChamberDockerEnvironment) -> list | None:
    main = env.compose_overlay()["services"].get("main", {})
    return main.get("deploy", {}).get("resources", {}).get("reservations", {}).get("devices")


def test_overlay_pins_device_ids(example_task, tmp_path):
    env = _make(example_task, tmp_path, pinned_gpu_ids=[6, 1, 2])
    env.task_env_config.gpus = 2
    devices = _overlay_devices(env)
    assert devices == [{"driver": "nvidia", "device_ids": ["6", "1"], "capabilities": ["gpu"]}]


def test_overlay_without_pins_keeps_harbor_count(example_task, tmp_path):
    env = _make(example_task, tmp_path)
    env.task_env_config.gpus = 1
    assert _overlay_devices(env) is None  # Harbor's resources override reserves `count: 1`.


def test_too_few_pinned_gpus_is_an_error(example_task, tmp_path):
    env = _make(example_task, tmp_path)
    env.pinned_gpu_ids = [0]  # Set by M4's plugin before start().
    env.task_env_config.gpus = 2
    with pytest.raises(ValueError, match="fewer than"):
        env.compose_overlay()


def test_share_artifacts_volume_mounts_both_main_and_world(example_task, tmp_path):
    from chamber.environments.docker import ARTIFACTS_VOLUME, share_artifacts_volume

    out = share_artifacts_volume(
        {"services": {"main": {"volumes": ["/host:/logs/agent"]}}}, "agent"
    )
    assert f"{ARTIFACTS_VOLUME}:/logs/artifacts" in out["services"]["main"]["volumes"]
    assert f"{ARTIFACTS_VOLUME}:/logs/artifacts" in out["services"]["world"]["volumes"]
    assert ARTIFACTS_VOLUME in out["volumes"]
    # Non-agent roles (e.g. separate verifier) are left untouched.
    untouched = share_artifacts_volume({"services": {"main": {}}}, "verifier")
    assert "world" not in untouched["services"] and "volumes" not in untouched

    # With a host mount on /logs/artifacts (Harbor's auto_mounting), world shares that bind.
    bind = {"type": "bind", "source": "/host/artifacts", "target": "/logs/artifacts"}
    shared = share_artifacts_volume({"services": {}}, "agent", [bind])
    assert shared["services"] == {"world": {"volumes": [bind]}} and "volumes" not in shared

    # And ChamberDockerEnvironment's compose overlay carries it for agent envs.
    env = _make(example_task, tmp_path)
    path = env.write_compose_overlay()
    try:
        rendered = json.loads(path.read_text())
        assert f"{ARTIFACTS_VOLUME}:/logs/artifacts" in rendered["services"]["main"]["volumes"]
        assert f"{ARTIFACTS_VOLUME}:/logs/artifacts" in rendered["services"]["world"]["volumes"]
        assert ARTIFACTS_VOLUME in rendered["volumes"]
    finally:
        env.remove_compose_overlay()
