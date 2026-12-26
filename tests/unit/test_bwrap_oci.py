"""`BwrapEnvironment` on standard engine images: `chamber.environments.oci_rootfs` pulls (mocked:
no network) and the sandbox layout over an image rootfs instead of the host OS."""

import tempfile
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from harbor.environments.factory import EnvironmentFactory
from harbor.models.task.config import NetworkMode, NetworkPolicy, TaskConfig
from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from chamber.environments import oci_rootfs
from chamber.environments.bwrap import environment as bwrap_env
from chamber.environments.bwrap.layout import SandboxLayout
from chamber.format.stage import compile_task

REPO = Path(__file__).resolve().parents[2]
GEAR = REPO / "benchmarks" / "sculta" / "mcp-gear"
IMPORT_PATH = "chamber.environments.bwrap:BwrapEnvironment"


@cache
def _staged() -> Path:
    out = Path(tempfile.mkdtemp(prefix="chamber-oci-")) / GEAR.name
    compile_task(GEAR, out)
    return out


def _rootfs(root: Path, *, python: str = "usr/local/bin/python3", merged: bool = True) -> Path:
    rootfs = root / "rootfs"
    for d in ("usr/bin", "usr/lib", "etc", "opt/engine"):
        (rootfs / d).mkdir(parents=True, exist_ok=True)
    (rootfs / python).parent.mkdir(parents=True, exist_ok=True)
    (rootfs / python).touch()
    if merged:
        (rootfs / "bin").symlink_to("usr/bin")
    else:
        (rootfs / "bin").mkdir()
    return rootfs


def _image(root: Path, **kw: Any) -> oci_rootfs.OciImage:
    rootfs = _rootfs(root, **kw)
    config = {"config": {"Env": ["PATH=/opt/engine/bin:/usr/local/bin:/usr/bin", "LANG=C"]}}
    return oci_rootfs.OciImage(
        reference="ghcr.io/chamber-framework/engine-sculta:0.1",
        digest="sha256:" + "a" * 64,
        path=rootfs.parent,
        config=config,
        meta={},
        cached=True,
        elapsed_s=0.0,
    )


def _env(tmp_path: Path, role: str = "agent", **kw: Any):
    task = _staged()
    config = TaskConfig.model_validate_toml((task / "task.toml").read_text())
    paths = TrialPaths(tmp_path / f"trial-{role}")
    paths.mkdir()
    return EnvironmentFactory.create_environment_from_config(
        config=TrialEnvironmentConfig(import_path=IMPORT_PATH, kwargs=kw),
        environment_dir=task / ("environment" if role == "agent" else "tests"),
        environment_name=task.name,
        session_id=f"{task.name}__abc__{role}",
        trial_paths=paths,
        task_env_config=config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
    )


@pytest.fixture
def pulls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Mock `oci_rootfs.pull_image`: record each call, return a fake unpacked image."""
    calls: list[dict[str, Any]] = []

    def fake_pull(ref: str, cache_root: Path, **kw: Any) -> oci_rootfs.OciImage:
        calls.append({"ref": ref, "cache_root": Path(cache_root), **kw})
        return _image(tmp_path / "oci" / str(len(calls)))

    monkeypatch.setattr(oci_rootfs, "pull_image", fake_pull)
    for var in ("CHAMBER_ENGINE_VENV_SCULTA", "CHAMBER_ENGINE_VENV_ROOT", "CHAMBER_OCI_CACHE"):
        monkeypatch.delenv(var, raising=False)
    return calls


# --------------------------------------------------------------------------- layout


def test_layout_binds_system_dirs_from_the_image_rootfs(tmp_path: Path) -> None:
    rootfs = _rootfs(tmp_path)
    layout = SandboxLayout(sandbox_dir=tmp_path / "sbx", system_root=str(rootfs))
    args = layout.bwrap_args()
    pairs = [(args[i + 1], args[i + 2]) for i, a in enumerate(args) if a == "--ro-bind"]
    assert (f"{rootfs}/usr", "/usr") in pairs and (f"{rootfs}/etc", "/etc") in pairs
    assert (f"{rootfs}/opt", "/opt") in pairs
    if Path("/sys").exists():
        assert ("/sys", "/sys") in pairs  # Always the host's.
    assert ("/usr", "/usr") not in pairs and ("/etc", "/etc") not in pairs
    links = [(args[i + 1], args[i + 2]) for i, a in enumerate(args) if a == "--symlink"]
    assert ("usr/bin", "/bin") in links
    # A root-staged rootfs: existence is checked on the real path, binds use the stage.
    staged = SandboxLayout(
        sandbox_dir=tmp_path / "sbx", system_root=str(rootfs), system_bind_root="/stage/0"
    ).bwrap_args()
    pairs = [(staged[i + 1], staged[i + 2]) for i, a in enumerate(staged) if a == "--ro-bind"]
    assert ("/stage/0/usr", "/usr") in pairs and ("/stage/0/etc", "/etc") in pairs


def test_layout_binds_real_dirs_of_a_non_merged_usr_image(tmp_path: Path) -> None:
    rootfs = _rootfs(tmp_path, merged=False)
    args = SandboxLayout(sandbox_dir=tmp_path / "sbx", system_root=str(rootfs)).bwrap_args()
    pairs = [(args[i + 1], args[i + 2]) for i, a in enumerate(args) if a == "--ro-bind"]
    assert (f"{rootfs}/bin", "/bin") in pairs
    assert args[args.index(f"{rootfs}/bin") - 1 :][:3] != ["--symlink", "usr/bin", "/bin"]


def test_host_layout_is_unchanged_without_a_rootfs(tmp_path: Path) -> None:
    args = SandboxLayout(sandbox_dir=tmp_path / "sbx").bwrap_args()
    assert args[args.index("/usr") - 1 : args.index("/usr") + 2] == ["--ro-bind", "/usr", "/usr"]


# --------------------------------------------------------------------------- environment


def test_engine_image_is_pulled_when_no_engine_venv_exists(tmp_path: Path, pulls) -> None:
    cache_dir = tmp_path / "cache"
    env = _env(tmp_path, venv_path=str(tmp_path / "no-venv"), oci_cache_dir=str(cache_dir))
    assert env.engine_image_ref() == "ghcr.io/chamber-framework/engine-sculta:0.1"
    image = env.resolve_engine_rootfs()
    assert pulls == [
        {
            "ref": "ghcr.io/chamber-framework/engine-sculta:0.1",
            "cache_root": cache_dir,
            "platform": "linux/amd64",
            "log": env.logger.debug,
        }
    ]
    layout = env.plan(tmp_path / "sbx")
    assert layout.system_root == str(image.rootfs)
    assert layout.server_python == "/usr/local/bin/python3"
    assert layout.ro_binds == []  # No host venvs on an engine image.
    sandbox = layout.sandbox_env()
    assert sandbox["PATH"] == "/opt/engine/bin:/usr/local/bin:/usr/bin"
    assert sandbox["LANG"] == "C" and "VIRTUAL_ENV" not in sandbox
    assert sandbox["CHAMBER_BUILD_OUTPUT_DIR"] == "/app/output"


def test_verifier_of_a_build_task_also_runs_on_the_image(tmp_path: Path, pulls) -> None:
    env = _env(tmp_path, "verifier", venv_path=str(tmp_path / "no-venv"))
    assert env.role == "verifier"
    env.resolve_engine_rootfs()
    layout = env.plan(tmp_path / "sbx")
    assert layout.system_root is not None
    assert layout.sandbox_env()["CHAMBER_REWARD_PATH"] == "/logs/verifier/reward.json"


def test_no_pull_with_an_engine_venv_or_never(tmp_path: Path, pulls, monkeypatch) -> None:
    venv = tmp_path / "envs" / "sculta"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").touch()
    explicit = _env(tmp_path / "a", engine_venv_path=str(venv))
    assert explicit.engine_image_ref() is None and explicit.resolve_engine_rootfs() is None
    monkeypatch.setenv("CHAMBER_ENGINE_VENV_SCULTA", str(venv))
    assert _env(tmp_path / "b").engine_image_ref() is None
    monkeypatch.delenv("CHAMBER_ENGINE_VENV_SCULTA")
    never = _env(tmp_path / "c", venv_path=str(tmp_path / "x"), engine_image="never")
    assert never.engine_image_ref() is None
    assert never.plan(tmp_path / "sbx").system_root is None
    assert pulls == []


def test_world_tasks_without_an_image_never_pull(tmp_path: Path, pulls, example_task: Path) -> None:
    config = TaskConfig.model_validate_toml((example_task / "task.toml").read_text())
    paths = TrialPaths(tmp_path / "trial")
    paths.mkdir()
    env = EnvironmentFactory.create_environment_from_config(
        config=TrialEnvironmentConfig(import_path=IMPORT_PATH, kwargs={}),
        environment_dir=example_task / "environment",
        environment_name="dummy-reach",
        session_id="dummy-reach__abc__env",
        trial_paths=paths,
        task_env_config=config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
    )
    assert env.engine_image_ref() is None  # dummy@0.1 runs from the Chamber package.
    assert env.resolve_engine_rootfs() is None and pulls == []


def test_cache_root_and_missing_python(tmp_path: Path, pulls, monkeypatch) -> None:
    monkeypatch.setenv("CHAMBER_OCI_CACHE", str(tmp_path / "oci-cache"))
    env = _env(tmp_path, venv_path=str(tmp_path / "no-venv"))
    env.resolve_engine_rootfs()
    assert pulls[0]["cache_root"] == tmp_path / "oci-cache"
    monkeypatch.delenv("CHAMBER_OCI_CACHE")
    monkeypatch.setenv("CHAMBER_CACHE_DIR", str(tmp_path / "chamber-cache"))
    assert env._oci_cache_root() == tmp_path / "chamber-cache"
    env.engine_rootfs = _image(tmp_path / "nopy", python="opt/python3")
    with pytest.raises(RuntimeError, match="has no python3"):
        env.plan(tmp_path / "sbx")


def test_start_pulls_before_planning_and_stamps_the_image(
    tmp_path: Path, pulls, monkeypatch
) -> None:
    import asyncio

    env = _env(tmp_path, venv_path=str(tmp_path / "no-venv"))
    seen: dict[str, Any] = {}

    def fake_plan(sandbox_dir: Path):
        seen["rootfs"] = env.engine_rootfs
        raise RuntimeError("stop after planning")

    monkeypatch.setattr(env, "plan", fake_plan)
    with pytest.raises(RuntimeError, match="stop after planning"):
        asyncio.run(env._start(force_build=False))
    assert seen["rootfs"] is not None and len(pulls) == 1
    assert seen["rootfs"].reference == "ghcr.io/chamber-framework/engine-sculta:0.1"
    assert bwrap_env.ROOTFS_PYTHONS == ("/usr/bin/python3", "/usr/local/bin/python3")
