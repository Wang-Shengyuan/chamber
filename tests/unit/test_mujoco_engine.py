"""`mujoco@3.2`: engine profile, lowering, the zero-pack LIBERO benchmarks, bwrap planning,
the entrypoint helpers and `SingleThreadAdapter` (no MuJoCo / LIBERO needed)."""

import json
import threading
from pathlib import Path
from typing import Any

import pytest
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.config import NetworkMode, NetworkPolicy, TaskConfig
from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from chamber.engines.mujoco import entrypoint
from chamber.engines.mujoco.base import SingleThreadAdapter
from chamber.engines.mujoco.native import MujocoNativeWorld
from chamber.engines.registry import (
    ENGINES,
    MUJOCO_ENGINE,
    EngineProfile,
    register_engine,
)
from chamber.environments.bwrap.environment import find_engine_venv
from chamber.format.build import render_compose
from chamber.format.runtime_spec import (
    BUILTIN_ENGINES,
    TASK_WORLD_DIR,
    LoweringError,
    lower_task_dir,
)
from chamber.format.schema import ENGINE_PATTERN
from chamber.format.stage import stage_task
from chamber.runtime.dummy import DummyWorld
from chamber.runtime.server import WorldHTTPServer
from chamber.runtime.world import Action

REPO = Path(__file__).resolve().parents[2]
LIBERO_TASKS = [REPO / "benchmarks" / "libero-spatial" / t for t in ("spatial-0", "spatial-1")]
# A chamber/0.2 adapter string: lowering passes it through untouched (no import).
ADAPTER = "chamber.engines.mujoco.libero:LiberoWorldAdapter"
NATIVE = "chamber.engines.mujoco.native:MujocoNativeWorld"

# --------------------------------------------------------------------------- registry


def test_mujoco_engine_is_registered_next_to_dummy() -> None:
    assert BUILTIN_ENGINES is ENGINES
    assert {"dummy@0.1", "mujoco@3.2"} <= set(BUILTIN_ENGINES)
    profile = BUILTIN_ENGINES["mujoco@3.2"]
    assert profile.world_command == ("python", "-m", "chamber.engines.mujoco.entrypoint")
    assert profile.venv == "mujoco" and profile.task_world and profile.kinds == ("world",)
    assert profile.name == "mujoco"
    dummy = BUILTIN_ENGINES["dummy@0.1"]
    assert dummy.venv is None and not dummy.task_world
    assert ENGINE_PATTERN  # Re-exported by chamber.format.schema.


def test_register_engine_rejects_conflicting_profiles() -> None:
    assert register_engine(MUJOCO_ENGINE) is MUJOCO_ENGINE  # Equal: no-op.
    with pytest.raises(ValueError, match="already registered"):
        register_engine(MUJOCO_ENGINE.model_copy(update={"venv": "other"}))
    extra = EngineProfile(engine_id="mjx@0.1", world_command=("python", "-m", "x"))
    try:
        register_engine(extra)
        assert BUILTIN_ENGINES["mjx@0.1"] == extra
    finally:
        ENGINES.pop("mjx@0.1", None)


# --------------------------------------------------------------------------- lowering


def _mujoco_task(make_task, world_data: dict[str, Any], **world: Any) -> Path:
    chamber = world_data["metadata"]["chamber"]
    chamber["engine"] = "mujoco@3.2"
    chamber["world"]["adapter"] = ADAPTER
    chamber["world"]["scene"] = {"config": "world/scene.yaml"}
    chamber["world"].update(world)
    task = make_task(world_data)
    (task / "world").mkdir(exist_ok=True)
    (task / "world" / "scene.yaml").write_text("suite: libero_spatial\ntask_id: 0\n")
    return task


def test_lowering_passes_world_config_and_mount(make_task, world_data) -> None:
    spec = lower_task_dir(_mujoco_task(make_task, world_data)).runtime_spec
    world = spec.process("world")
    assert world is not None
    assert world.command == MUJOCO_ENGINE.world_command
    assert world.env["CHAMBER_TASK_WORLD_DIR"] == TASK_WORLD_DIR
    config = json.loads(world.env["CHAMBER_WORLD_CONFIG"])
    assert config["adapter"] == ADAPTER
    assert config["scene_config"] == f"{TASK_WORLD_DIR}/scene.yaml"
    assert config["observe"]["cameras"] == spec.world.observe.cameras
    assert config["capture"]["keyframes"] == spec.capture.keyframes
    assert spec.engine_image == MUJOCO_ENGINE.image
    compose = render_compose(spec)
    assert f'"../world:{TASK_WORLD_DIR}:ro"' in compose
    assert 'image: "ghcr.io/chamber-framework/engine-mujoco:3.2"' in compose


def test_lowering_rejects_scene_outside_world_dir(make_task, world_data) -> None:
    task = _mujoco_task(make_task, world_data, scene={"config": "scene.yaml"})
    (task / "scene.yaml").write_text("{}\n")
    with pytest.raises(LoweringError, match="world/"):
        lower_task_dir(task)


def test_dummy_world_config_names_the_kit_entry(example_task: Path, make_task) -> None:
    # chamber/0.3: every world gets a world config naming its entry (here the engine's kit).
    world = lower_task_dir(example_task, write_lock=False).runtime_spec.process("world")
    assert world is not None
    assert json.loads(world.env["CHAMBER_WORLD_CONFIG"])["entry"] == "kit:dummy/DummyWorld"
    # A chamber/0.2 dummy task keeps its unconfigured world (and its lock).
    legacy = REPO / "tests" / "fixtures" / "legacy" / "dummy-reach.task.toml"
    task = make_task({}, files={})
    (task / "task.toml").write_text(legacy.read_text())
    world = lower_task_dir(task, write_lock=False).runtime_spec.process("world")
    assert world is not None and "CHAMBER_WORLD_CONFIG" not in world.env


# --------------------------------------------------------------------------- examples


@pytest.mark.parametrize("task", LIBERO_TASKS, ids=lambda p: p.name)
def test_libero_benchmarks_lower_onto_the_native_world(task: Path) -> None:
    lowered = lower_task_dir(task, write_lock=False)
    spec = lowered.runtime_spec
    assert spec.engine_id == "mujoco@3.2" and lowered.previous_lock is None
    # chamber/0.4: resources default from the engine manifest (typical_vram_gb).
    assert spec.resources.agent.gpus == 1 and spec.resources.agent.vram_gb == 2.0
    assert spec.verifier_environment_mode == "separate"
    assert spec.agent_network_mode == "no-network"
    config = json.loads(spec.process("world").env["CHAMBER_WORLD_CONFIG"])
    assert config["entry"] == NATIVE == MUJOCO_ENGINE.default_adapter
    assert config["robot"] == "franka_panda" and config["controller"] == "osc_pose"
    assert config["scene_config"] == f"{TASK_WORLD_DIR}/scene.yaml"
    assert not any((task / d).exists() for d in ("environment", "tests", ".chamber"))


# --------------------------------------------------------------------------- bwrap


def test_find_engine_venv_precedence(tmp_path: Path) -> None:
    envs = tmp_path / "envs"
    (envs / "mujoco" / "bin").mkdir(parents=True)
    (envs / "mujoco" / "bin" / "python").touch()
    chamber_venv = envs / "chamber-dev"
    assert (
        find_engine_venv("mujoco", chamber_venv=chamber_venv, environ={})
        == (envs / "mujoco").resolve()
    )
    assert find_engine_venv("isaac", chamber_venv=chamber_venv, environ={}) is None
    other = tmp_path / "other"
    env = {"CHAMBER_ENGINE_VENV_MUJOCO": str(other)}
    assert find_engine_venv("mujoco", chamber_venv=chamber_venv, environ=env) == other.resolve()
    explicit = tmp_path / "explicit"
    assert find_engine_venv("mujoco", explicit=str(explicit), environ=env) == explicit.resolve()
    root = {"CHAMBER_ENGINE_VENV_ROOT": str(tmp_path / "nowhere")}
    assert find_engine_venv("mujoco", chamber_venv=chamber_venv, environ=root) is None


def _bwrap_env(task: Path, tmp_path: Path, **kw: Any):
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


def _venv(path: Path) -> Path:
    (path / "bin").mkdir(parents=True)
    (path / "bin" / "python").touch()
    (path / "pyvenv.cfg").write_text("home = /usr/bin\n")
    return path


def test_bwrap_plan_binds_engine_venv_and_task_world(tmp_path: Path) -> None:
    chamber_venv = _venv(tmp_path / "envs" / "chamber-dev")
    engine_venv = _venv(tmp_path / "envs" / "mujoco")
    staged = stage_task(LIBERO_TASKS[0], tmp_path / "cache")
    env = _bwrap_env(staged, tmp_path, venv_path=str(chamber_venv), pinned_gpu_ids=[3])
    layout = env.plan(tmp_path / "sbx")
    assert layout.ro_binds == [str(chamber_venv.resolve()), str(engine_venv.resolve())]
    assert [(b.source, b.target) for b in layout.ro_mounts] == [
        (str(tmp_path / "sbx" / "task-world"), TASK_WORLD_DIR)
    ]
    assert layout.gpu_ids == [3]
    assert layout.env["PATH"].startswith(f"{chamber_venv.resolve()}/bin:")  # Agent side.
    args = layout.bwrap_args()
    pairs = [(args[i + 1], args[i + 2]) for i, a in enumerate(args) if a == "--ro-bind"]
    assert (str(tmp_path / "sbx" / "task-world"), TASK_WORLD_DIR) in pairs
    env._stage_task_world(tmp_path / "staged")
    assert sorted(p.name for p in (tmp_path / "staged").iterdir()) == ["scene.yaml"]


def test_bwrap_plan_for_dummy_is_unchanged(example_task: Path, tmp_path: Path) -> None:
    chamber_venv = _venv(tmp_path / "envs" / "chamber-dev")
    _venv(tmp_path / "envs" / "mujoco")  # Present but not used by dummy@0.1.
    layout = _bwrap_env(example_task, tmp_path, venv_path=str(chamber_venv)).plan(tmp_path / "sbx")
    assert layout.ro_binds == [str(chamber_venv.resolve())]
    # chamber/0.3: the task's world/ dir (scene, entry) is mounted read-only for the world.
    assert [m.target for m in layout.ro_mounts] == ["/chamber/task/world"]
    assert all(m.read_only for m in layout.ro_mounts) and layout.engine_binds == []


# --------------------------------------------------------------------------- entrypoint


def test_configure_rendering_picks_egl_or_osmesa() -> None:
    gpu = {"CUDA_VISIBLE_DEVICES": "0"}
    assert entrypoint.configure_rendering(gpu, has_gpu=True) == "egl"
    assert gpu["PYOPENGL_PLATFORM"] == "egl" and gpu["MUJOCO_EGL_DEVICE_ID"] == "0"
    assert gpu["CHAMBER_GL_AUTO"] == "1" and gpu["NUMBA_CACHE_DIR"]
    soft = {"CUDA_VISIBLE_DEVICES": "3,5"}
    entrypoint.configure_rendering(soft, has_gpu=True)
    assert soft["MUJOCO_EGL_DEVICE_ID"] == "3"  # robosuite requires it in the visible set.
    cpu: dict[str, str] = {}
    assert entrypoint.configure_rendering(cpu, has_gpu=False) == "osmesa"
    assert cpu["PYOPENGL_PLATFORM"] == "osmesa" and "MUJOCO_EGL_DEVICE_ID" not in cpu
    explicit = {"MUJOCO_GL": "glfw"}
    assert entrypoint.configure_rendering(explicit, has_gpu=True) == "glfw"
    assert "CHAMBER_GL_AUTO" not in explicit
    assert not entrypoint.gpu_visible({"CUDA_VISIBLE_DEVICES": ""})


def test_load_adapter_class() -> None:
    assert entrypoint.load_adapter_class(NATIVE) is MujocoNativeWorld
    with pytest.raises(ValueError, match="module:Class"):
        entrypoint.load_adapter_class(None)
    with pytest.raises(TypeError):
        entrypoint.load_adapter_class("json:dumps")


# --------------------------------------------------------------------------- threading


def test_single_thread_adapter_keeps_gl_calls_on_one_thread(tmp_path: Path) -> None:
    threads: set[int] = set()

    class Recording(DummyWorld):
        closed = False

        def act(self, action: Action):
            threads.add(threading.get_ident())
            return super().act(action)

        def close(self) -> None:
            threads.add(threading.get_ident())
            self.closed = True

    wrapped = SingleThreadAdapter(lambda: Recording(seed=0, artifacts_dir=tmp_path / "a"))
    server = WorldHTTPServer(wrapped, port=0)
    try:
        results: list[int] = []

        def call() -> None:
            body = {"tool": "move", "args": {"dx": 1, "dy": 0}}
            results.append(server.dispatch("POST", "/act", body)[0])

        workers = [threading.Thread(target=call) for _ in range(3)]
        for t in workers:
            t.start()
        for t in workers:
            t.join()
        assert results == [200, 200, 200]
        assert server.dispatch("POST", "/finish", {})[0] == 200
    finally:
        server.server_close()
        wrapped.close()
    assert len(threads) == 1 and threading.get_ident() not in threads
    assert wrapped.adapter.closed
