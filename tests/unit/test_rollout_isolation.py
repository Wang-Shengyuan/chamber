"""Credential boundaries and cold/warm evaluation sandbox parity."""

import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from chamber.cli.main import app
from chamber.gpu.pool import GpuLease
from chamber.rollout import launch, wire
from chamber.rollout.adapters.task import native_worker_launch
from chamber.rollout.protocol import RolloutError
from chamber.rollout.worker_spec import WorkerSpec, subprocess_worker_factory
from chamber.scoring import _metric
from chamber.sdk.subprocess_env import subprocess_env
from chamber.spec.dataset import load_dataset
from tests.unit.test_native_adapter import make_slider_suite
from tests.unit.test_rollout_vram_packing import PUSH
from tests.unit.test_scoring import dataset

MARKER = "credential-must-stay-on-host"
BLOCKED = (
    "OPENAI_API_KEY", "OPENAI_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "GEMINI_API_KEY",
    "GOOGLE_API_KEY", "DEEPSEEK_BASE_URL", "KIMI_API_KEY", "MOONSHOT_API_KEY",
    "DASHSCOPE_API_KEY", "MINIMAX_API_KEY", "ZHIPU_API_KEY", "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN", "AWS_ACCESS_KEY_ID", "AWS_PROFILE", "AZURE_CONFIG_DIR",
    "GCP_PROJECT", "GITHUB_TOKEN", "GH_TOKEN", "GIT_ASKPASS", "GIT_CONFIG_VALUE_0",
    "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "https_proxy", "no_proxy", "SSH_AUTH_SOCK",
    "CHAMBER_POLICY_API_KEY", "CHAMBER_ROLLOUT_TOKEN", "CHAMBER_SESSION_TOKEN",
    "CHAMBER_ASSET_SECRET", "CHAMBER_ENGINE_VENV_API_KEY", "LIBERO_ACCESS_TOKEN_PATH",
    "ROBOTWIN_PASSWORD_DIR", "MANISKILL_CREDENTIALS_ROOT", "LD_PRELOAD", "arbitrary_host_variable",
)  # fmt: skip
SAFE = {
    "CUDA_VISIBLE_DEVICES": "3",
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "CUDA_DEVICE_SM_LIMIT": "10",
    "CUDA_DEVICE_MEMORY_LIMIT_0": "3260m",
    "MUJOCO_GL": "egl",
    "MUJOCO_EGL_DEVICE_ID": "3",
    "EGL_DEVICE_ID": "3",
    "PYOPENGL_PLATFORM": "egl",
    "__EGL_VENDOR_LIBRARY_FILENAMES": "/driver/egl.json",
    "VK_DRIVER_FILES": "/driver/vulkan.json",
    "VK_ICD_FILENAMES": "/driver/icd.json",
    "LD_LIBRARY_PATH": "/runtime/lib",
    "VIRTUAL_ENV": "/runtime",
    "CONDA_PREFIX": "/conda",
    "PYTHONPATH": "/sim",
    "NUMBA_CACHE_DIR": "/cache/numba",
    "XDG_CACHE_HOME": "/cache",
    "MALLOC_ARENA_MAX": "2",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "LIBERO_CONFIG_PATH": "/libero",
    "LIBERO_PRO_ROOT": "/pro",
    "ROBOTWIN_ROOT": "/robotwin",
    "ROBODOJO_REPO": "/dojo",
    "MANISKILL_ASSET_DIR": "/assets",
    "MS_ASSET_DIR": "/assets",
    "CHAMBER_ASSET_MIND2ACT_MINI": "/mini",
    "CHAMBER_ENGINE_VENV_MUJOCO": "/mj",
    "CHAMBER_ASSETS_DIR": "/store",
}
LEASE = GpuLease("id", "task", "agent", (3,), 1)


@pytest.fixture
def marked(monkeypatch):
    for name in BLOCKED:
        monkeypatch.setenv(name, MARKER)
    monkeypatch.setenv("CHAMBER_ASSET_TEST", "/asset")


def test_allowlist_blocks_unknown_and_credential_keys():
    source = SAFE | dict.fromkeys(BLOCKED, MARKER)
    assert subprocess_env(source) == SAFE
    assert source["OPENAI_API_KEY"] == MARKER
    assert subprocess_env({}) == {}
    assert launch.engine_python("api-key", environ=source) == sys.executable


@pytest.mark.parametrize("explicit", [False, True])
def test_real_worker_cannot_see_host_credentials(marked, explicit):
    child = """
import os, time
from chamber.rollout.wire import serve_worker
class World:
    def reset(self, seed, options):
        return dict(names=sorted(os.environ), asset=os.environ['CHAMBER_ASSET_TEST'])
    def close(self):
        pass
serve_worker(World(), capabilities={}, boot_started=time.monotonic())
"""

    async def run():
        worker = wire.SubprocessWorldWorker(
            "worker", [sys.executable, "-c", child], env=dict(os.environ) if explicit else None
        )
        if explicit:
            worker.env["OPENAI_API_KEY"] = MARKER  # Late mutation before spawn.
        await worker.start()
        try:
            return await worker.reset(0)
        finally:
            await worker.close()

    obs = asyncio.run(run())
    assert set(obs["names"]).isdisjoint(BLOCKED)
    assert obs["asset"] == "/asset" and os.environ["OPENAI_API_KEY"] == MARKER


def test_supervisor_is_clean_before_exec(marked, monkeypatch, tmp_path):
    async def capture(*argv, env, **kwargs):
        assert argv[1:3] == ("-I", "-S") and argv[3].endswith("_supervisor.py")
        assert MARKER not in repr((argv, env))
        assert env["CHAMBER_ASSET_TEST"] == "/asset"
        assert Path(env["CHAMBER_WORKER_SCRATCH"]).parent == tmp_path.resolve()
        raise OSError("before exec")

    monkeypatch.setenv("CHAMBER_SCRATCH_DIR", str(tmp_path))
    monkeypatch.setattr(wire, "sys", SimpleNamespace(platform="linux", executable=sys.executable))
    monkeypatch.setattr(asyncio, "create_subprocess_exec", capture)
    with pytest.raises(OSError, match="before exec"):
        asyncio.run(wire.SubprocessWorldWorker("worker", ["python"]).start())
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", ["engine", "native", "private_shm"])
def test_bwrap_rebuilds_only_allowed_environment(marked, tmp_path, monkeypatch, mode):
    monkeypatch.setattr(launch, "bwrap_proc_mode", lambda *a, **kw: "mount")
    monkeypatch.setattr(launch.shutil, "which", lambda name: f"/usr/bin/{name}")
    task = PUSH if mode == "engine" else make_slider_suite(tmp_path) / "slide-a"
    private = mode == "private_shm"
    spec = WorkerSpec.from_task(task, sandbox="local" if private else "bwrap", graphics="egl")
    make = subprocess_worker_factory(
        private_shm=private, base_env=SAFE | dict.fromkeys(BLOCKED, MARKER)
    )
    worker = make(spec, LEASE, "test-worker")
    cmd = worker.command
    assert MARKER not in repr((worker.env, cmd, spec.command))
    assert cmd.count("--clearenv") == 1 and cmd.index("--clearenv") < cmd.index("--setenv")
    inner = {cmd[i + 1]: cmd[i + 2] for i, item in enumerate(cmd) if item == "--setenv"}
    assert inner.keys().isdisjoint(BLOCKED)
    assert inner["CHAMBER_GPU_INDEX"] == "3" and inner["CHAMBER_WORKER_ID"] == "test-worker"
    assert inner["CUDA_VISIBLE_DEVICES"] == ("3" if private else "0")
    assert inner["CHAMBER_ASSET_MIND2ACT_MINI"] == "/mini" and inner["MUJOCO_GL"] == "egl"
    assert inner["VK_DRIVER_FILES"] == "/driver/vulkan.json"
    if not private:
        assert inner["PYTHONPATH"] == "/chamber/py" and inner["TMPDIR"] == "/tmp"


def test_metric_receives_only_runtime_env(marked, tmp_path):
    suite = dataset(tmp_path)
    (suite / "metric.py").write_text(
        "import json, os, sys\n"
        "with open(sys.argv[-1], 'w') as f:\n"
        "    json.dump(dict(names=sorted(os.environ), asset=os.getenv('CHAMBER_ASSET_TEST')), f)\n"
    )
    report = _metric(load_dataset(suite / "dataset.toml"), [], 5)
    assert set(report["names"]).isdisjoint(BLOCKED)
    assert report["asset"] == "/asset"


@pytest.mark.parametrize(
    ("settings", "key"),
    [
        ({"required_env": ("OPENAI_API_KEY",)}, "OPENAI_API_KEY"),
        ({"env": {"CHAMBER_ROLLOUT_TOKEN": MARKER}}, "CHAMBER_ROLLOUT_TOKEN"),
        ({"env": {"CHAMBER_ASSET_PASSWORD": MARKER}}, "CHAMBER_ASSET_PASSWORD"),
        ({"prepend_path": {"GIT_ASKPASS": ["/path"]}}, "GIT_ASKPASS"),
        ({"prepend_path": {"PYTHONPATH": ["${ANTHROPIC_API_KEY}/lib"]}}, "ANTHROPIC_API_KEY"),
    ],
)
def test_worker_overlays_cannot_request_credentials(settings, key):
    spec = WorkerSpec("worker", command=("python",), sandbox="local", **settings)
    with pytest.raises(ValueError, match=key) as error:
        subprocess_worker_factory()(spec, LEASE, "worker")
    assert MARKER not in str(error.value)


def test_hub_runtime_paths_survive_worker_launch(tmp_path):
    required = [
        "INSTRUCTMOVE_ROOT",
        "ORCHARD_ASSET",
        "MIND2ACT_ASSETS",
        "ROBODOJO_ROOT",
        "ROBOLAB_ROOT",
        "ASSETS_DIR",
        "ISAACLAB_PATH",
        "RUABENCH_ROOT",
        "RUABENCH_USD_ASSETS",
    ]
    paths = {
        "PYTHONPATH": ["$CUROBO_ROOT/src", "$PRO_ROOT", "$ROBOTWIN_RUNTIME/site"],
        "LD_LIBRARY_PATH": ["$MAGICK_LIB_DIR", "$ROBOTWIN_RUNTIME/site/sapien.libs"],
    }
    host = {key: f"/sim/{key}" for key in [*required, "CUROBO_ROOT", "PRO_ROOT", "MAGICK_LIB_DIR"]}
    host["ROBOTWIN_RUNTIME"] = "/sim/robotwin"
    assert subprocess_env(host) == host
    suite = make_slider_suite(tmp_path)
    with (suite / "dataset.toml").open("a") as stream:
        stream.write(f"\n[runtime]\nrequired_env = {json.dumps(required)}\n")
        stream.write('[runtime.env]\nPRO_ROOT = "/dataset/pro"\n[runtime.prepend_path]\n')
        for key, entries in paths.items():
            stream.write(f"{key} = {json.dumps(entries)}\n")
    spec = WorkerSpec.from_task(suite / "slide-a", sandbox="local")
    assert spec.required_env == tuple(required) and spec.prepend_path == paths
    assert spec.env["PRO_ROOT"] == "/dataset/pro"
    make = subprocess_worker_factory(base_env=host | dict.fromkeys(BLOCKED, MARKER))
    env = make(spec, LEASE, "test-worker").env
    assert all(env[key] == host[key] for key in required)
    assert env["PYTHONPATH"].split(os.pathsep)[:3] == [
        "/sim/CUROBO_ROOT/src",
        "/dataset/pro",
        "/sim/robotwin/site",
    ]
    assert env["LD_LIBRARY_PATH"] == "/sim/MAGICK_LIB_DIR:/sim/robotwin/site/sapien.libs"
    assert env.keys().isdisjoint(BLOCKED)


@pytest.mark.parametrize("secret", ["OPENAI_API_KEY", "HF_TOKEN", "AWS_SECRET_ACCESS_KEY"])
def test_worker_spec_rejects_secrets_in_all_runtime_overlays(tmp_path, secret):
    task = make_slider_suite(tmp_path) / "slide-a"
    for overlay in (
        {"required_env": [secret]},
        {"env": {secret: MARKER}},
        {"prepend_path": {"PYTHONPATH": [f"${secret}/lib"]}},
    ):
        with pytest.raises(ValueError, match=secret):
            WorkerSpec.from_task(task, sandbox="local", **overlay)


def test_optional_hub_adapter_runtime_vars_survive_while_secrets_stay_blocked():
    optional_safe = {
        "ROBOCASA_ASSET_ROOT": "/assets/robocasa",
        "ROBODOJO_EXTS": "/kit/exts/v2",
        "ROBODOJO_KIT_ARGS": "--/renderer/multiGpu/enabled=false",
        "ROBODOJO_SHADER_SEED": "/cache/shaders",
        "ROBODOJO_SHADER_KEY": "rtx5090-kit51",
        "RUABENCH_PLANNER_PYTHON": "/opt/ruabench/.venv-planner/bin/python",
        "RUABENCH_SEED_CACHE_ROOT": "/cache/rua",
        "RUABENCH_OVERLAY": "/opt/ruabench/overlay",
        "RUABENCH_KIT_CACHE": "/tmp/rua/kit",
        "RUABENCH_COMPILER_TMP_ROOT": "/tmp/rua/compiler",
        "RUABENCH_BUFFER_DIR": "/tmp/rua/buffers",
        "RUABENCH_TEXTURE_CACHE": "/tmp/rua/textures",
        "RUABENCH_COLLECTION_STARTUP_TIMEOUT_S": "600",
        "GENIESIM_KIT_RUNTIME_DIR": "/tmp/genie/kit",
        "GENIESIM_OMNI_DOCUMENTS_DIR": "/tmp/genie/docs",
        "AMENT_PREFIX_PATH": "/opt/ros/jazzy",
        "INSTRUCTMOVE_KIT_ARGS": "--headless",
        "LIBERO_PRO_DATA": "/assets/libero-pro",
        "MIND2ACT_KIT_ARGS": "--headless",
        "ROBOLAB_KIT_ARGS": "--headless",
        "ROBOWILD_ASSET_ROOT": "/assets/robowild",
        "ROBOWILD_KIT_ARGS": "--headless",
        "HF_ENDPOINT": "https://hf-mirror.com",
        "SETUPTOOLS_SCM_PRETEND_VERSION": "0.0.0",
        "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO": "0.0.0",
    }
    lookalike_secrets = {
        "ROBODOJO_API_KEY": MARKER,
        "RUABENCH_TOKEN": MARKER,
        "ROBOCASA_SECRET_ROOT": MARKER,
        "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SECRET": MARKER,
        "HF_TOKEN": MARKER,
    }
    filtered = subprocess_env(optional_safe | lookalike_secrets)
    assert filtered == optional_safe
    assert filtered.keys().isdisjoint(lookalike_secrets)


def test_dataset_cannot_expand_allowlist(tmp_path, marked):
    suite = make_slider_suite(tmp_path)
    with (suite / "dataset.toml").open("a") as stream:
        stream.write('\n[runtime]\nrequired_env = ["AWS_PROFILE"]\n')
    for build in (WorkerSpec.from_task, native_worker_launch):
        with pytest.raises(ValueError, match="required_env.*AWS_PROFILE"):
            build(suite / "slide-a", sandbox="local")
    with pytest.raises(ValueError, match="world env.*HTTP_PROXY"):
        launch.worker_launch(
            PUSH, venv="x", engine_id="engine", sandbox="local", world_env={"HTTP_PROXY": MARKER}
        )
    with pytest.raises(ValueError, match="world env.*CHAMBER_ASSET_SECRET"):
        launch.worker_launch(
            PUSH, venv="x", engine_id="engine", sandbox="local", assets={"secret": MARKER}
        )


def test_oci_rejects_sensitive_asset_names_before_resolving_any_host_path(tmp_path, marked):
    from chamber.environments.oci_worker import _assets

    suite = make_slider_suite(tmp_path)
    with (suite / "dataset.toml").open("a") as stream:
        stream.write('\n[[assets]]\nname = "secret"\nversion = "1"\n')
    with pytest.raises(ValueError, match="asset mount.*CHAMBER_ASSET_SECRET") as error:
        _assets(suite, {}, [], {})
    assert MARKER not in str(error.value)


def test_task_overlay_cannot_supply_a_credential_even_for_an_unused_backend(tmp_path):
    suite = make_slider_suite(tmp_path)
    with (suite / "dataset.toml").open("a") as stream:
        stream.write(f'\n[runtime.env]\nOPENAI_API_KEY = "{MARKER}"\n')
    for build in (WorkerSpec.from_task, native_worker_launch):
        with pytest.raises(ValueError, match="worker env.*OPENAI_API_KEY") as error:
            build(suite / "slide-a", sandbox="local")
        assert MARKER not in str(error.value)


@pytest.mark.parametrize("lifecycle", ["cold", "warm"])
@pytest.mark.parametrize("mode", ["bind", None, "mount"])
def test_eval_bwrap_isolation_parity(monkeypatch, tmp_path, lifecycle, mode):
    def probe(exe, *, unshare_net):
        assert unshare_net
        return mode

    monkeypatch.setattr(launch, "bwrap_proc_mode", probe)
    task = make_slider_suite(tmp_path) / "slide-a"
    args = ["run", "-p", str(task), "--eval-lifecycle", lifecycle, "--print-config"]
    assert launch.bwrap_usable("bwrap", unshare_net=True) is (mode == "mount")
    if mode != "mount":
        with pytest.raises(RolloutError, match="/proc"):
            launch.bwrap_argv(package_dir=task, task_dir=task, unshare_net=True, proc_mode=mode)
    conflict = CliRunner().invoke(app, [*args, "--env", "local", "--sandbox", "bwrap"])
    assert conflict.exit_code != 0 and "Conflicting" in conflict.output
    for flag in ("--env", "--sandbox"):
        result = CliRunner().invoke(app, [*args, flag, "bwrap"])
        if mode == "mount":
            assert result.exit_code == 0, result.output
            row = json.loads(result.output)["plan"]["tasks"][0]
            assert row["sandbox"] == "bwrap" and "--proc" in row["command"]
            assert "--unshare-net" in row["command"]
        else:
            assert result.exit_code != 0 and "/proc" in result.output
    trusted = CliRunner().invoke(app, [*args, "--env", "local"])
    assert trusted.exit_code == 0, trusted.output
    assert json.loads(trusted.output)["plan"]["tasks"][0]["sandbox"] == "local"
    for path in (task, PUSH):
        for sandbox in ("auto", "bwrap"):
            if mode == "mount":
                spec = WorkerSpec.from_task(path, sandbox=sandbox, unshare_net=True)
                assert "--proc" in spec.command and "--unshare-net" in spec.command
            else:
                with pytest.raises(RolloutError, match="/proc"):
                    WorkerSpec.from_task(path, sandbox=sandbox, unshare_net=True)
