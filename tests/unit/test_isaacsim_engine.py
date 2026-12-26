"""`isaacsim@5.1` pieces that run anywhere: Python 3.11 compatibility of world-side code,
bwrap nested engine binds + root-side staging, engine profile knobs (prewarmed cache,
overlays, PYTHONPATH, ready timeout), registry / lowering / lint of the zero-pack Isaac Sim
benchmarks and of a chamber/0.3 Isaac task with a store asset, and the Kit entrypoint
helpers."""

import ast
import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest
import tomli_w
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.config import NetworkMode, NetworkPolicy, TaskConfig
from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from chamber.engines.isaacsim import entrypoint as isaac_entry
from chamber.engines.mujoco.base import WorldConfig
from chamber.engines.registry import ENGINES, ISAACSIM_ENGINE, resolve_engine_profile
from chamber.environments.bwrap import BwrapEnvironment, staging
from chamber.environments.bwrap.environment import (
    CHAMBER_PY_DIR,
    chamber_package_dir,
    parse_path_spec,
    split_env_paths,
)
from chamber.environments.bwrap.layout import Bind, SandboxLayout
from chamber.format import lint
from chamber.format.build import build_task_dir
from chamber.format.runtime_spec import lower_task_dir

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "chamber"
BENCHMARKS = [
    REPO / "benchmarks" / "robodojo" / "general-pickup",
    REPO / "benchmarks" / "mind2act" / "pr1",
]
NATIVE = "chamber.engines.isaacsim.native:IsaacSimNativeWorld"
IMPORT_PATH = "chamber.environments.bwrap:BwrapEnvironment"
REPO_MOUNT = "/opt/chamber/assets/robodojo-repo/2424484"

# --------------------------------------------------------------------------- Python 3.11


def _py312_only_syntax(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(), str(path))
    found = []
    for node in ast.walk(tree):
        if type(node).__name__ == "TypeAlias":  # `type X = ...` statement (3.12)
            found.append(f"{path}:{node.lineno} type statement")
        params = getattr(node, "type_params", None)
        if params:  # `def f[T]()` / `class C[T]` (3.12)
            found.append(f"{path}:{node.lineno} type parameters")
    return found


def test_world_side_source_has_no_312_only_syntax() -> None:
    found = [hit for p in sorted(SRC.rglob("*.py")) for hit in _py312_only_syntax(p)]
    assert found == []


@pytest.mark.skipif(shutil.which("python3.11") is None, reason="needs a python3.11")
def test_every_chamber_module_compiles_under_python311() -> None:
    code = (
        "import pathlib, sys\n"
        "bad = []\n"
        f"for p in pathlib.Path({str(SRC)!r}).rglob('*.py'):\n"
        "    try:\n"
        "        compile(p.read_text(), str(p), 'exec')\n"
        "    except SyntaxError as e:\n"
        "        bad.append(f'{p}:{e.lineno}: {e.msg}')\n"
        "print('\\n'.join(bad)); sys.exit(1 if bad else 0)\n"
    )
    result = subprocess.run(["python3.11", "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


# --------------------------------------------------------------------------- layout


def _layout(tmp_path: Path, **kw: Any) -> SandboxLayout:
    defaults: dict[str, Any] = {
        "sandbox_dir": tmp_path / "sbx",
        "ro_binds": ["/mnt/envs/chamber-dev", "/root/miniconda3/envs/RoboDojo"],
        "existing_paths": frozenset({"/etc", "/opt", "/sys"}),
    }
    return SandboxLayout(**(defaults | kw))


def _bind_order(args: list[str]) -> list[tuple[str, str, str]]:
    flags = {"--bind", "--ro-bind", "--dev-bind"}
    return [(a, args[i + 1], args[i + 2]) for i, a in enumerate(args) if a in flags]


def test_engine_binds_under_writable_dirs_follow_the_home_bind(tmp_path: Path) -> None:
    layout = _layout(
        tmp_path,
        engine_binds=[
            Bind("/stage/1", "/root/robodojo/RoboDojo", read_only=True),
            Bind(str(tmp_path / "ov"), "/root/robodojo/RoboDojo/eval_result"),
            Bind("/host/chamber", f"{CHAMBER_PY_DIR}/chamber", read_only=True),
        ],
    )
    order = _bind_order(layout.bwrap_args())
    targets = [t for _, _, t in order]
    home = targets.index("/root")
    # System venv stays before the sandbox dirs; /root/... engine paths come after /root.
    assert targets.index("/mnt/envs/chamber-dev") < home
    assert targets.index("/root/miniconda3/envs/RoboDojo") > home
    assert targets.index("/root/robodojo/RoboDojo") > home
    # A writable overlay inside a read-only engine dir is mounted after (on top of) it.
    assert targets.index("/root/robodojo/RoboDojo/eval_result") > targets.index(
        "/root/robodojo/RoboDojo"
    )
    flags = {t: f for f, _, t in order}
    assert flags["/root/robodojo/RoboDojo"] == "--ro-bind"
    assert flags["/root/robodojo/RoboDojo/eval_result"] == "--bind"
    assert flags[f"{CHAMBER_PY_DIR}/chamber"] == "--ro-bind"
    system, nested = layout.split_ro_binds()
    assert system == ["/mnt/envs/chamber-dev"] and nested == ["/root/miniconda3/envs/RoboDojo"]


def test_nested_binds_are_sorted_parents_first(tmp_path: Path) -> None:
    layout = _layout(
        tmp_path,
        ro_binds=[],
        engine_binds=[
            Bind("/a", "/root/x/y/z"),
            Bind("/b", "/root/x", read_only=True),
            Bind("/c", "/tmp/k/v"),
        ],
    )
    assert [b.target for b in layout.nested_binds()] == ["/root/x", "/tmp/k/v", "/root/x/y/z"]


def test_staging_prefix_wraps_setpriv_and_bwrap(tmp_path: Path) -> None:
    layout = _layout(
        tmp_path,
        setpriv_uid=61001,
        staged=[("/root/miniconda3/envs/RoboDojo", str(tmp_path / "sbx/stage/0"))],
        staging_python="/usr/bin/python3",
    )
    argv = layout.argv()
    assert argv[:3] == ["/usr/bin/python3", "-I", str(Path(staging.__file__).resolve())]
    sep = argv.index("--")
    assert argv[3:sep] == [f"/root/miniconda3/envs/RoboDojo={tmp_path}/sbx/stage/0"]
    assert argv[sep + 1 : sep + 3] == ["setpriv", "--reuid=61001"]
    assert "bwrap" in argv[sep + 1 :]
    assert _layout(tmp_path, setpriv_uid=61001).argv()[0] == "setpriv"  # No staging: as before.


def test_staging_args_and_mount_commands() -> None:
    pairs, cmd = staging.parse_args(["/root/a=/s/0", "/root/b=/s/1", "--", "setpriv", "-x"])
    assert pairs == [("/root/a", "/s/0"), ("/root/b", "/s/1")] and cmd == ["setpriv", "-x"]
    assert staging.mount_commands(pairs) == [
        ["mount", "--make-rprivate", "/"],
        ["mount", "--bind", "/root/a", "/s/0"],
        ["mount", "-o", "remount,bind,ro", "/s/0"],
        ["mount", "--bind", "/root/b", "/s/1"],
        ["mount", "-o", "remount,bind,ro", "/s/1"],
    ]
    for bad in (["a=/s", "--", "x"], ["/a", "--", "x"], ["/a=/s"], ["/a=/s", "--"]):
        with pytest.raises(ValueError):
            staging.parse_args(bad)
    assert staging.staging_argv([], ["bwrap"]) == ["bwrap"]


def test_path_specs() -> None:
    assert parse_path_spec("/root/x") == ("/root/x", "/root/x")
    assert parse_path_spec("/root/x/=/chamber/x") == ("/root/x", "/chamber/x")
    with pytest.raises(ValueError):
        parse_path_spec("relative")
    assert split_env_paths("/a::/b:") == ["/a", "/b"] and split_env_paths(None) == []


@pytest.mark.skipif(
    not sys.platform.startswith("linux")
    or os.geteuid() != 0
    or shutil.which("setpriv") is None
    or shutil.which("mount") is None,
    reason="root-side staging needs Linux root, setpriv and mount",
)
def test_staging_live_reads_a_0700_dir_as_an_unprivileged_uid(tmp_path: Path) -> None:
    root = Path(os.environ.get("CHAMBER_TEST_ROOT", tmp_path)) / f"stage-{os.getpid()}"
    secret = root / "private"
    try:
        (secret / "env").mkdir(parents=True)
        (secret / "env" / "hello.txt").write_text("engine\n")
        secret.chmod(0o700)
        stage = root / "stage"
        stage.mkdir(mode=0o755)
        root.chmod(0o755)
        uid = "61999"
        plain = subprocess.run(
            [
                "setpriv",
                f"--reuid={uid}",
                f"--regid={uid}",
                "--clear-groups",
                "cat",
                str(secret / "env" / "hello.txt"),
            ],
            capture_output=True,
            text=True,
        )
        assert plain.returncode != 0  # 0700 parent: not reachable unstaged.
        cmd = [
            "setpriv",
            f"--reuid={uid}",
            f"--regid={uid}",
            "--clear-groups",
            "sh",
            "-c",
            f"cat {stage}/hello.txt && ! touch {stage}/x 2>/dev/null",
        ]
        result = subprocess.run(
            staging.staging_argv([(str(secret / "env"), str(stage))], cmd),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout == "engine\n"
        assert oct(secret.stat().st_mode & 0o777) == "0o700"  # Host modes untouched.
        assert not any(stage.iterdir())  # The mount vanished with the namespace.
    finally:
        if secret.exists():
            secret.chmod(0o755)
        shutil.rmtree(root, ignore_errors=True)


# --------------------------------------------------------------------------- environment


def _trial_paths(tmp_path: Path) -> TrialPaths:
    paths = TrialPaths(tmp_path / "trial")
    paths.mkdir()
    return paths


def isaac_task(root: Path) -> Path:
    """A built chamber/0.3 Isaac Sim world task (task-local world) that mounts the
    `robodojo-repo` store asset: what a third-party Isaac benchmark looks like."""
    task = root / "isaac-task"
    if (task / "task.toml").is_file():
        return task
    shutil.copytree(
        REPO / "examples" / "custom-box-push",
        task,
        ignore=shutil.ignore_patterns(".chamber", "environment", "tests", "__pycache__"),
    )
    data = tomllib.loads((task / "task.toml").read_text())
    meta = data["metadata"]["chamber"]
    meta["engine"] = "isaacsim@5.1"
    del meta["engine_lock"]
    meta["resources"] = {"gpus": 1, "vram_gb": 10.0, "cpus": 8, "memory_mb": 32768}
    meta["world"]["scene"]["assets"] = [
        {"name": "robodojo-repo", "version": "2424484", "format": "repo"}
    ]
    (task / "task.toml").write_text(tomli_w.dumps(data))
    build_task_dir(task)
    return task


def _make_env(tmp_path: Path, **kw: Any) -> BwrapEnvironment:
    task = isaac_task(tmp_path)
    config = TaskConfig.model_validate_toml((task / "task.toml").read_text())
    return EnvironmentFactory.create_environment_from_config(
        config=TrialEnvironmentConfig(import_path=IMPORT_PATH, kwargs=kw),
        environment_dir=task / "environment",
        environment_name="isaac-task",
        session_id="robodojo__abc__env",
        trial_paths=_trial_paths(tmp_path),
        task_env_config=config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
    )


@pytest.fixture
def open_tmp() -> Any:
    """A world-traversable scratch dir (pytest's tmp_path is 0700)."""
    import tempfile

    root = os.environ.get("CHAMBER_TEST_ROOT") or "/tmp"
    path = Path(tempfile.mkdtemp(prefix="chamber-isaac-", dir=root)).resolve()
    path.chmod(0o755)
    yield path
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def isaac_env(open_tmp: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    tmp_path = open_tmp
    conda = tmp_path / "root" / "miniconda3" / "envs" / "RoboDojo"
    (conda / "bin").mkdir(parents=True)
    (conda / "bin" / "python").write_text("")
    repo = tmp_path / "root" / "RoboDojo"
    (repo / "eval_result").mkdir(parents=True)
    cache = tmp_path / "kitcache"
    (cache / "cache" / "nv_shadercache").mkdir(parents=True)
    (cache / "cache" / "nv_shadercache" / "blob").write_bytes(b"x" * 100)
    monkeypatch.setenv("CHAMBER_ENGINE_VENV_ISAACSIM", str(conda))
    monkeypatch.setenv("CHAMBER_ENGINE_EXTRA_RO_ISAACSIM", f"{repo}:{tmp_path}/ov=/chamber/ov")
    # The task's `robodojo-repo` asset (chamber/0.3) is the same checkout, at its standard mount.
    monkeypatch.setenv("CHAMBER_ASSET_ROBODOJO_REPO", str(repo))
    monkeypatch.setenv("CHAMBER_ENGINE_OVERLAYS_ISAACSIM", f"{REPO_MOUNT}/eval_result")
    monkeypatch.setenv("CHAMBER_ENGINE_CACHE_ISAACSIM", str(cache))
    (tmp_path / "ov").mkdir()
    return {"conda": conda, "repo": repo, "cache": cache, "root": tmp_path / "root"}


def test_isaac_plan_has_engine_binds_overlays_and_chamber_source(
    tmp_path: Path, isaac_env: dict[str, Path]
) -> None:
    env = _make_env(tmp_path, pinned_gpu_ids=[4])
    layout = env.plan(tmp_path / "sbx")
    assert str(isaac_env["conda"].resolve()) in layout.ro_binds
    binds = {(b.source, b.target, b.read_only) for b in layout.engine_binds}
    repo = str(isaac_env["repo"])
    assert (repo, repo, True) in binds
    assert (str(isaac_env["root"].parent / "ov"), "/chamber/ov", True) in binds
    assert (repo, REPO_MOUNT, True) in binds  # The task asset, at its standard mount.
    assert (str(tmp_path / "sbx/overlays/0"), f"{REPO_MOUNT}/eval_result", False) in binds
    assert layout.shadows_opt()  # /opt becomes a tmpfs re-binding the host's /opt entries.
    args = layout.bwrap_args()
    assert args[args.index("--tmpfs", args.index("/usr")) + 1] == "/opt"
    assert args[-args[::-1].index("--remount-ro") :][0] == "/opt"
    assert (str(chamber_package_dir()), f"{CHAMBER_PY_DIR}/chamber", True) in binds
    assert env._world_ready_timeout() == ISAACSIM_ENGINE.ready_timeout_sec >= 240
    other = tmp_path / "o"
    other.mkdir()
    assert _make_env(other, world_ready_timeout_sec=5)._world_ready_timeout() == 5


def test_untraversable_engine_paths_are_staged_and_exempt(
    open_tmp: Path, isaac_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp_path = open_tmp
    venv = tmp_path / "chamber-venv"
    (venv / "bin").mkdir(parents=True)
    pkg = tmp_path / "pkg" / "chamber"
    pkg.mkdir(parents=True)
    monkeypatch.setattr("chamber.environments.bwrap.environment.chamber_package_dir", lambda: pkg)
    env = _make_env(tmp_path, pinned_gpu_ids=[4], venv_path=str(venv))
    layout = env.plan(tmp_path / "sbx")
    layout.sandbox_dir.mkdir()
    root = isaac_env["root"]
    root.chmod(0o700)  # Like /root on 5090b.
    try:
        pairs = env._stage_untraversable(layout)
        staged_sources = {src for src, _ in pairs}
        assert staged_sources == {str(isaac_env["conda"].resolve()), str(isaac_env["repo"])}
        assert not any(src.startswith(str(layout.sandbox_dir)) for src in staged_sources)
        assert len(pairs) == len(staged_sources)
        assert all(stage.startswith(str(layout.sandbox_dir / "stage")) for _, stage in pairs)
        assert str(isaac_env["conda"].resolve()) not in layout.ro_binds
        targets = {b.target: b.source for b in layout.engine_binds}
        stage_of = dict(pairs)
        assert targets[str(isaac_env["repo"])] == stage_of[str(isaac_env["repo"])]
        # The asset bind of the same checkout reuses its one stage dir.
        assert targets[REPO_MOUNT] == stage_of[str(isaac_env["repo"])]
        assert layout.staged == pairs
        env._check_traversable(layout)  # Staged paths no longer trip the strict check.
        layout.engine_binds.append(Bind(str(root / "other"), "/x", read_only=False))
        with pytest.raises(PermissionError):
            env._check_traversable(layout)  # Every other bind keeps the strict check.
    finally:
        root.chmod(0o755)


def test_prewarm_copies_the_host_cache_into_sandbox_tmp(
    tmp_path: Path, isaac_env: dict[str, Path]
) -> None:
    env = _make_env(tmp_path, pinned_gpu_ids=[4])
    layout = env.plan(tmp_path / "sbx")
    env._prepare_dirs(layout)
    blob = layout.host_dir("tmp") / "kit" / "cache" / "nv_shadercache" / "blob"
    assert blob.read_bytes() == b"x" * 100
    assert env._prewarm is not None and env._prewarm["copied"] is True
    assert (layout.sandbox_dir / "overlays" / "0").is_dir()
    assert (isaac_env["cache"] / "cache" / "nv_shadercache" / "blob").is_file()  # Source kept.


def test_other_engines_get_no_isaac_knobs(tmp_path: Path, example_task: Path) -> None:
    config = TaskConfig.model_validate_toml((example_task / "task.toml").read_text())
    env = EnvironmentFactory.create_environment_from_config(
        config=TrialEnvironmentConfig(import_path=IMPORT_PATH, kwargs={}),
        environment_dir=example_task / "environment",
        environment_name="dummy-reach",
        session_id="dummy__abc__env",
        trial_paths=_trial_paths(tmp_path),
        task_env_config=config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
    )
    layout = env.plan(tmp_path / "sbx")
    assert layout.engine_binds == [] and env._world_ready_timeout() == 60.0


# --------------------------------------------------------------------------- registry / lint


def test_isaacsim_profile_is_registered() -> None:
    profile = resolve_engine_profile("isaacsim@5.1")
    assert profile is ISAACSIM_ENGINE and ENGINES["isaacsim@5.1"] is profile
    assert profile.kinds == ("world",) and profile.task_world and profile.venv == "isaacsim"
    assert profile.world_command == ("python", "-m", "chamber.engines.isaacsim.entrypoint")
    assert profile.ready_timeout_sec >= 240 and profile.chamber_pythonpath
    assert profile.prewarm_cache == "/tmp/kit"
    assert profile.world_env["OMNI_KIT_ACCEPT_EULA"] == "YES"
    assert "robodojo" not in json.dumps(profile.model_dump()).lower()  # Benchmark-neutral.


@pytest.mark.parametrize("task", BENCHMARKS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_isaac_benchmarks_lower_onto_the_native_world(task: Path) -> None:
    lowered = lower_task_dir(task, write_lock=False)
    spec = lowered.runtime_spec
    assert spec.engine_id == "isaacsim@5.1" and spec.world.packs == ()
    config = json.loads(spec.process("world").env["CHAMBER_WORLD_CONFIG"])
    assert config["entry"] == NATIVE == ISAACSIM_ENGINE.default_adapter
    # The original USD scene (`scene_file: "@<asset>/..."`) is the one read-only store asset.
    assert [a.name for a in spec.readonly_assets] == [
        {"robodojo": "robodojo-repo"}.get(task.parent.name, "mind2act-mini")
    ]
    # chamber/0.4: resources default from the engine manifest (typical_vram_gb).
    assert spec.resources.agent.gpus == 1 and spec.resources.agent.vram_gb == 12.0


def test_isaac_task_with_a_store_asset_lowers_and_lints_clean(open_tmp: Path) -> None:
    task = isaac_task(open_tmp)
    result = lower_task_dir(task, write_lock=False)
    assert result.lock_fresh
    spec = result.runtime_spec
    assert spec.engine_id == "isaacsim@5.1" and spec.world is not None
    config = json.loads(spec.process("world").env["CHAMBER_WORLD_CONFIG"])
    assert config["entry"] == "world/world.py:BoxPushWorld" and "adapter" not in config
    assert config["assets"] == {"robodojo-repo": REPO_MOUNT}
    assert [a.mount_path for a in spec.readonly_assets] == [REPO_MOUNT]
    assert spec.readonly_assets[0].source == "store" and spec.readonly_assets[0].format == "repo"
    for rule in (
        lint.meta_valid,
        lint.engine_lock_fresh,
        lint.scene_paths_exist,
        lint.entry_valid,
        lint.packs_valid,
        lint.no_host_paths,
    ):
        assert rule(task) == []
    assert lint.action_space_valid(task) == []


def test_profile_launch_knobs_do_not_change_engine_locks(tmp_path: Path) -> None:
    # The knobs live on the profile, not the RuntimeSpec: every shipped lock stays fresh.
    for task in sorted((REPO / "examples").iterdir()):
        if (task / "task.toml").is_file():
            assert lower_task_dir(task, write_lock=False).lock_fresh, task.name


# --------------------------------------------------------------------------- entrypoint


def test_configure_kit_env_defaults_and_eula(tmp_path: Path) -> None:
    icd = tmp_path / "nvidia_icd.json"
    icd.write_text("{}")
    env: dict[str, str] = {isaac_entry.PORTABLE_ROOT_ENV: str(tmp_path / "kit")}
    seen = isaac_entry.configure_kit_env(env, nvidia_icd=str(icd))
    assert env["OMNI_KIT_ACCEPT_EULA"] == "YES" and env["VK_ICD_FILENAMES"] == str(icd)
    assert env["OPTIX_CACHE_PATH"] == f"{tmp_path}/kit/optix"
    assert env["CUDA_CACHE_PATH"] == f"{tmp_path}/kit/cuda"
    assert seen["OMNI_KIT_ACCEPT_EULA"] == "YES" and (tmp_path / "kit").is_dir()
    kept = {isaac_entry.PORTABLE_ROOT_ENV: str(tmp_path / "k2"), "VK_ICD_FILENAMES": "/x.json"}
    isaac_entry.configure_kit_env(kept, nvidia_icd=str(icd))
    assert kept["VK_ICD_FILENAMES"] == "/x.json"
    with pytest.raises(RuntimeError):
        isaac_entry.configure_kit_env(
            {"OMNI_KIT_ACCEPT_EULA": "NO", isaac_entry.PORTABLE_ROOT_ENV: str(tmp_path)}
        )
    assert isaac_entry.kit_args(["--x"], {}) == ["--portable-root", "/tmp/kit", "--x"]


class _EntryAdapter:
    instances: list["_EntryAdapter"] = []

    def __init__(self, secret_seen: str | None, dumpable: int | None) -> None:
        self.secret_seen = secret_seen
        self.dumpable = dumpable
        self.closed = False
        _EntryAdapter.instances.append(self)

    @classmethod
    def from_config(cls, config: WorldConfig, **kwargs: Any) -> "_EntryAdapter":
        dumpable = None
        if sys.platform.startswith("linux"):
            import ctypes

            dumpable = ctypes.CDLL(None).prctl(3, 0, 0, 0, 0)
        return cls(os.environ.get("CHAMBER_RECORD_SECRET"), dumpable)

    def close(self) -> None:
        self.closed = True


def test_entrypoint_claims_secret_before_the_adapter_and_closes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chamber.runtime import server as server_mod
    from chamber.runtime import signing

    monkeypatch.setattr(signing, "_process_secret", None)
    monkeypatch.setenv("CHAMBER_RECORD_SECRET", "s" * 64)
    monkeypatch.setenv(isaac_entry.PORTABLE_ROOT_ENV, str(tmp_path / "kit"))
    monkeypatch.setenv(
        "CHAMBER_WORLD_CONFIG",
        json.dumps({"adapter": f"{__name__}:_EntryAdapter", "observe": {"cameras": ["c"]}}),
    )
    served: list[Any] = []
    monkeypatch.setattr(server_mod, "serve_main_thread", lambda a, **kw: served.append((a, kw)))
    _EntryAdapter.instances.clear()
    assert isaac_entry.run(["--port", "0"]) == 0
    (adapter,) = _EntryAdapter.instances
    assert adapter.secret_seen is None  # Popped before the adapter (and Kit) started.
    if adapter.dumpable is not None:
        assert adapter.dumpable == 0
    assert served and served[0][0] is adapter and adapter.closed

    def boom(_a: Any, **_kw: Any) -> None:
        raise RuntimeError("server died")

    monkeypatch.setattr(server_mod, "serve_main_thread", boom)
    _EntryAdapter.instances.clear()
    assert isaac_entry.run(["--port", "0"]) == 1
    assert _EntryAdapter.instances[0].closed  # close() still runs before os._exit.
