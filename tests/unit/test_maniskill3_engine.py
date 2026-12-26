"""`maniskill3@3.0`: engine profile, the two zero-pack `benchmarks/maniskill3/*` tasks
(lowering onto the native world, bwrap planning), Vulkan ICD selection and the entrypoint
(no `mani_skill` / `sapien` / torch needed)."""

import json
import os
from pathlib import Path
from typing import Any

import pytest

from chamber.engines.maniskill3 import entrypoint
from chamber.engines.maniskill3.native import ManiSkill3NativeWorld
from chamber.engines.mujoco.entrypoint import load_adapter_class
from chamber.engines.registry import ENGINES, MANISKILL3_ENGINE
from chamber.format.build import render_compose
from chamber.format.runtime_spec import TASK_WORLD_DIR, lower_task_dir
from chamber.format.stage import stage_task
from chamber.runtime import signing
from chamber.spec import packs as packs_mod

REPO = Path(__file__).resolve().parents[2]
TASKS = [REPO / "benchmarks" / "maniskill3" / t for t in ("pick-cube", "push-cube")]
CAMERAS = ("base_camera", "render_camera")
SECRET = "unit-test-secret"


@pytest.fixture(autouse=True)
def _fresh_process_secret():
    signing.reset_process_secret()
    yield
    signing.reset_process_secret()


# --------------------------------------------------------------------------- registry & tasks


def test_maniskill3_engine_is_registered() -> None:
    profile = ENGINES["maniskill3@3.0"]
    assert profile is MANISKILL3_ENGINE and profile.name == "maniskill3"
    assert profile.world_command == ("python", "-m", "chamber.engines.maniskill3.entrypoint")
    assert profile.venv == "maniskill3" and profile.task_world and profile.kinds == ("world",)


@pytest.mark.parametrize("task", TASKS, ids=lambda p: p.name)
def test_maniskill3_benchmarks_lower_onto_the_native_world(task: Path) -> None:
    spec = lower_task_dir(task, write_lock=False).runtime_spec
    assert spec.engine_id == "maniskill3@3.0" and spec.world.adapter is None
    assert spec.world.entry is None and spec.world.packs == ()
    # chamber/0.4: resources default from the engine manifest (typical_vram_gb).
    assert spec.resources.agent.gpus == 1 and spec.resources.agent.vram_gb == 4.0
    assert spec.verifier_environment_mode == "separate"
    assert spec.agent_network_mode == "no-network"
    world = spec.process("world")
    assert world is not None and world.command == MANISKILL3_ENGINE.world_command
    config = json.loads(world.env["CHAMBER_WORLD_CONFIG"])
    assert config["entry"] == entrypoint.DEFAULT_ADAPTER
    assert config["observe"]["cameras"] == list(CAMERAS)
    assert config["scene_config"] == f"{TASK_WORLD_DIR}/scene.yaml"
    assert 'image: "ghcr.io/chamber-framework/engine-maniskill3:3.0"' in render_compose(spec)
    assert not (task / "verify").exists()  # Graded declaratively from world/scene.yaml.


def _venv(path: Path) -> Path:
    (path / "bin").mkdir(parents=True)
    (path / "bin" / "python").touch()
    (path / "pyvenv.cfg").write_text("home = /usr/bin\n")
    return path


def _bwrap_env(task: Path, tmp_path: Path, **kw: Any):
    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.task.config import NetworkMode, NetworkPolicy, TaskConfig
    from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
    from harbor.models.trial.paths import TrialPaths

    config = TaskConfig.model_validate_toml((task / "task.toml").read_text())
    paths = TrialPaths(tmp_path / "trial")
    paths.mkdir()
    return EnvironmentFactory.create_environment_from_config(
        config=TrialEnvironmentConfig(
            import_path="chamber.environments.bwrap:BwrapEnvironment", kwargs=kw
        ),
        environment_dir=task / "environment",
        environment_name=task.name,
        session_id=f"{task.name}__abc__env",
        trial_paths=paths,
        task_env_config=config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
    )


def test_bwrap_plan_binds_the_maniskill3_venv(tmp_path: Path) -> None:
    chamber_venv = _venv(tmp_path / "envs" / "chamber-dev")
    _venv(tmp_path / "envs" / "mujoco")  # Present but not this engine's.
    engine_venv = _venv(tmp_path / "envs" / "maniskill3")
    staged = stage_task(TASKS[0], tmp_path / "cache")
    env = _bwrap_env(staged, tmp_path, venv_path=str(chamber_venv), pinned_gpu_ids=[5])
    layout = env.plan(tmp_path / "sbx")
    assert layout.ro_binds == [str(chamber_venv.resolve()), str(engine_venv.resolve())]
    assert layout.gpu_ids == [5]
    sandbox_env = layout.sandbox_env()
    assert sandbox_env["CUDA_VISIBLE_DEVICES"] == "0" and sandbox_env["CHAMBER_HOST_GPU"] == "5"


# --------------------------------------------------------------------------- entrypoint


def test_configure_vulkan_picks_nvidia_or_lavapipe(tmp_path: Path) -> None:
    nvidia, lvp = tmp_path / "nvidia_icd.json", tmp_path / "lvp_icd.json"
    nvidia.write_text("{}")
    lvp.write_text("{}")
    icds = {
        "nvidia_icds": [str(tmp_path / "missing.json"), str(nvidia)],
        "lavapipe_icds": [str(lvp)],
    }
    gpu = {"CUDA_VISIBLE_DEVICES": "0"}
    assert entrypoint.configure_vulkan(gpu, has_gpu=True, **icds) == "nvidia"
    assert gpu["VK_ICD_FILENAMES"] == str(nvidia) and gpu["CUDA_VISIBLE_DEVICES"] == "0"
    cpu: dict[str, str] = {}
    assert entrypoint.configure_vulkan(cpu, has_gpu=False, **icds) == "lavapipe"
    assert cpu["VK_ICD_FILENAMES"] == str(lvp) and cpu["CUDA_VISIBLE_DEVICES"] == ""
    explicit = {"VK_ICD_FILENAMES": "/x.json"}
    assert entrypoint.configure_vulkan(explicit, has_gpu=True, **icds) == "explicit:/x.json"
    none: dict[str, str] = {}
    assert entrypoint.configure_vulkan(none, has_gpu=True, nvidia_icds=[], lavapipe_icds=[]) == (
        "loader-default"
    )
    assert "VK_ICD_FILENAMES" not in none


def test_entrypoint_claims_the_secret_and_loads_the_adapter(monkeypatch) -> None:
    # Tasks that omit an adapter get the native world; the chamber/0.2 adapter string only
    # resolves through an installed `maniskill3` pack (none ships with Chamber any more).
    assert load_adapter_class(entrypoint.DEFAULT_ADAPTER) is ManiSkill3NativeWorld
    assert packs_mod.resolve_legacy_adapter(entrypoint.LEGACY_ADAPTER) is None
    monkeypatch.setenv(signing.SECRET_ENV, SECRET)
    made = []
    monkeypatch.setattr(signing, "_make_non_dumpable", lambda: made.append(1) or True)

    class Stop(Exception):
        pass

    def build_adapter(config, **kwargs):
        assert config.adapter == entrypoint.DEFAULT_ADAPTER
        assert signing.SECRET_ENV not in os.environ  # Scrubbed before the engine loads.
        raise Stop

    monkeypatch.setattr(entrypoint, "build_adapter", build_adapter)
    monkeypatch.setattr(entrypoint, "configure_vulkan", lambda: "nvidia")
    monkeypatch.delenv("CHAMBER_WORLD_CONFIG", raising=False)
    with pytest.raises(Stop):
        entrypoint.main([])
    assert made and signing.process_secret() == SECRET
