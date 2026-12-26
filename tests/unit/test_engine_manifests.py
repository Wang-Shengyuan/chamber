"""M9.1: engines are declarative TOML manifests (built-in + `$CHAMBER_ENGINE_PATH`).

* The built-in manifests give the same profiles as the M8.5 hardcoded registry and
  byte-identical RuntimeSpecs / engine_locks for every committed example.
* A brand-new engine (including a `+flavor` id) dropped into a temp dir on
  `$CHAMBER_ENGINE_PATH` loads, lowers, builds and lints with no Chamber change.
"""

import json
import os
import shutil
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

import pytest

from chamber.engines import registry
from chamber.engines.isaacsim import entrypoint as isaac_entry
from chamber.engines.maniskill3 import entrypoint as ms3_entry
from chamber.engines.mujoco import entrypoint as mujoco_entry
from chamber.format.build import load_runtime_spec
from chamber.format.runtime_spec import canonical_json, compute_engine_lock, lower_task_dir
from chamber.format.schema import ENGINE_PATTERN

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = sorted(p for p in (REPO / "examples").iterdir() if (p / "task.toml").is_file())
# Every engine Chamber ships (chamber/0.4: engines are built in, never in packs).
BUILTIN = [
    "blender@3.6",
    "blender@4.2",
    "bob@0.1",
    "cadquery@2.4",
    "dummy@0.1",
    "genesis@0.2",
    "isaacsim@5.1",
    "maniskill3@3.0",
    "mjwarp@0.1",
    "motrixsim@1.0",
    "mujoco@3.2",
    "newton@1.0",
    "sculta@0.1",
]
# The M8.5 hardcoded profiles (fields that existed then), for parity.
M85 = {
    "dummy@0.1": {
        "image": None,
        "world_command": ("python", "-m", "chamber.runtime.dummy"),
        "kinds": ("world", "build"),
        "venv": None,
        "task_world": False,
    },
    "mujoco@3.2": {
        "image": "ghcr.io/chamber-framework/engine-mujoco:3.2",
        "world_command": ("python", "-m", "chamber.engines.mujoco.entrypoint"),
        "kinds": ("world",),
        "venv": "mujoco",
        "task_world": True,
    },
    "maniskill3@3.0": {
        "image": "ghcr.io/chamber-framework/engine-maniskill3:3.0",
        "world_command": ("python", "-m", "chamber.engines.maniskill3.entrypoint"),
        "kinds": ("world",),
        "venv": "maniskill3",
        "task_world": True,
    },
    "blender@4.2": {
        "image": "ghcr.io/chamber-framework/engine-blender:4.2",
        "world_command": (),
        "kinds": ("build",),
        "venv": "blender",
        "task_world": False,
    },
    "isaacsim@5.1": {
        "image": "ghcr.io/chamber-framework/engine-isaacsim:5.1",
        "world_command": ("python", "-m", "chamber.engines.isaacsim.entrypoint"),
        "kinds": ("world",),
        "venv": "isaacsim",
        "task_world": True,
        "ready_timeout_sec": 300.0,
        "prewarm_cache": "/tmp/kit",
        "chamber_pythonpath": True,
        "world_env": {
            "OMNI_KIT_ACCEPT_EULA": "YES",
            "VK_ICD_FILENAMES": "/etc/vulkan/icd.d/nvidia_icd.json",
            "OPTIX_CACHE_PATH": "/tmp/kit/optix",
            "CUDA_CACHE_PATH": "/tmp/kit/cuda",
            "CUDA_CACHE_MAXSIZE": "4294967296",
            "PYTHONDONTWRITEBYTECODE": "1",
            "CHAMBER_KIT_PORTABLE_ROOT": "/tmp/kit",
        },
    },
}

GENESIS = """\
id = "genesis@0.2+cuda12"
kinds = ["world"]
description = "A community engine nobody told Chamber about."

[locked]
image = "ghcr.io/example/engine-genesis:0.2-cuda12"
task_world = true
gl_backends = ["vulkan"]
default_adapter = "genesis_pack.adapter:GenesisWorld"
python = "3.12"

[host]
venv = "genesis"
ready_timeout_sec = 90.0
"""


def test_builtin_manifests_are_the_registry() -> None:
    files = sorted(p.stem for p in registry.MANIFEST_DIR.glob("*.toml"))
    assert files == BUILTIN
    builtin_loaded = sorted(
        eid
        for eid, src in registry.ENGINE_SOURCES.items()
        if Path(src).parent == registry.MANIFEST_DIR
    )
    assert builtin_loaded == BUILTIN
    assert set(BUILTIN) <= set(registry.ENGINES)
    for engine_id in BUILTIN:
        assert registry.ENGINE_SOURCES[engine_id] == str(
            registry.MANIFEST_DIR / f"{engine_id}.toml"
        )
        data = tomllib.loads((registry.MANIFEST_DIR / f"{engine_id}.toml").read_text())
        assert set(data) <= registry.TOP_KEYS and set(data["locked"]) <= registry.LOCKED_KEYS
        assert set(data.get("host", {})) <= registry.HOST_KEYS


@pytest.mark.parametrize("engine_id", sorted(M85))
def test_manifest_profiles_match_the_m85_registry(engine_id: str) -> None:
    profile = registry.ENGINES[engine_id]
    defaults = {"ready_timeout_sec": 60.0, "prewarm_cache": None, "chamber_pythonpath": False}
    expected = {"image_digest": None, "extra_ro_paths": (), "writable_overlays": ()}
    expected |= defaults | {"world_env": {}} | M85[engine_id]
    for field, value in expected.items():
        assert getattr(profile, field) == value, field
    # Host env-var names stay what M8.4 derived from the venv name.
    if profile.venv:
        suffix = profile.venv.upper()
        assert profile.env_var("EXTRA_RO") == f"CHAMBER_ENGINE_EXTRA_RO_{suffix}"
        assert profile.env_var("OVERLAYS") == f"CHAMBER_ENGINE_OVERLAYS_{suffix}"
        assert profile.env_var("CACHE") == f"CHAMBER_ENGINE_CACHE_{suffix}"


@pytest.mark.parametrize("task", EXAMPLES, ids=lambda p: p.name)
def test_examples_keep_byte_identical_runtime_spec_and_lock(task: Path) -> None:
    lowered = lower_task_dir(task)
    committed = json.loads((task / ".chamber" / "runtime_spec.json").read_text())
    assert lowered.engine_lock == lowered.previous_lock == committed["engine_lock"]
    assert compute_engine_lock(lowered.runtime_spec) == committed["engine_lock"]
    spec, lock = load_runtime_spec(task)
    assert (
        canonical_json(spec) == canonical_json(lowered.runtime_spec) and lock == lowered.engine_lock
    )


def test_wrapper_presets_are_the_manifest_world_knobs() -> None:
    for engine_id, preset in (
        ("mujoco@3.2", mujoco_entry.PRESET),
        ("maniskill3@3.0", ms3_entry.PRESET),
        ("isaacsim@5.1", isaac_entry.PRESET),
    ):
        profile = registry.ENGINES[engine_id]
        assert preset.argv() == profile.world_knobs(), engine_id
        assert profile.world_command == ("python", "-m", preset.module)


def test_flavored_ids_and_flavor_key() -> None:
    assert ENGINE_PATTERN == registry.ENGINE_PATTERN
    base = {"kinds": ["world"], "locked": {"world_command": ["python", "-m", "x"]}}
    p = registry.profile_from_manifest({"id": "isaacsim@5.1+isaaclab2.3.2", **base})
    assert (p.name, p.version, p.flavor) == ("isaacsim", "5.1", "isaaclab2.3.2")
    q = registry.profile_from_manifest({"id": "isaacsim@5.1", "flavor": "isaaclab2.3.2", **base})
    assert q.engine_id == "isaacsim@5.1+isaaclab2.3.2"
    same = {"id": "isaacsim@5.1+isaaclab2.3.2", "flavor": "isaaclab2.3.2", **base}
    assert registry.profile_from_manifest(same).engine_id == p.engine_id
    with pytest.raises(registry.EngineManifestError, match="disagrees"):
        registry.profile_from_manifest({"id": "isaacsim@5.1+a", "flavor": "b", **base})
    plain = registry.ENGINES["mujoco@3.2"]
    assert (plain.version, plain.flavor) == ("3.2", None)


def test_manifest_validation_errors(tmp_path: Path) -> None:
    err = registry.EngineManifestError
    with pytest.raises(err, match="unknown manifest keys"):
        registry.profile_from_manifest({"id": "x@1", "locked": {"imagee": "typo"}})
    with pytest.raises(err, match="unknown manifest keys"):
        registry.profile_from_manifest({"id": "x@1", "host": {"venv_name": "x"}})
    with pytest.raises(err, match="unknown manifest keys"):
        registry.profile_from_manifest({"id": "x@1", "image": "top-level is wrong"})
    with pytest.raises(err, match="id"):
        registry.profile_from_manifest({"kinds": ["world"]})
    with pytest.raises(err, match="engine_id"):
        registry.profile_from_manifest({"id": "Bad Id"})
    (tmp_path / "x@1.toml").write_text('id = "y@1"\n')
    with pytest.raises(err, match="file name must be the engine id"):
        registry.load_manifest(tmp_path / "x@1.toml")
    (tmp_path / "x@1.toml").write_text("id = \n")
    with pytest.raises(err):
        registry.load_manifest(tmp_path / "x@1.toml")


def test_world_command_is_derived_from_the_world_knobs() -> None:
    profile = registry.profile_from_manifest(tomllib.loads(GENESIS))
    assert profile.world_command == (
        "python",
        "-m",
        "chamber.runtime.world_main",
        "--gl",
        "vulkan",
        "--default-adapter",
        "genesis_pack.adapter:GenesisWorld",
    )
    build_only = registry.profile_from_manifest({"id": "cad@1", "kinds": ["build"]})
    assert build_only.world_command == ()


def test_engine_path_adds_engines_and_never_redefines(tmp_path: Path) -> None:
    baseline, _ = registry.load_engines(environ={})
    extra = tmp_path / "engines"
    extra.mkdir()
    (extra / "genesis@0.2+cuda12.toml").write_text(GENESIS)
    profiles, sources = registry.load_engines(environ={registry.ENGINE_PATH_ENV: str(extra)})
    assert sorted(profiles) == sorted([*baseline, "genesis@0.2+cuda12"])
    assert sources["genesis@0.2+cuda12"] == str(extra / "genesis@0.2+cuda12.toml")
    # An identical copy of a built-in is fine; a different one is refused.
    builtin = registry.MANIFEST_DIR / "mujoco@3.2.toml"
    shutil.copy(builtin, extra / "mujoco@3.2.toml")
    registry.load_engines(environ={registry.ENGINE_PATH_ENV: str(extra)})
    (extra / "mujoco@3.2.toml").write_text(builtin.read_text().replace('"mujoco"\n', '"mj"\n'))
    with pytest.raises(registry.EngineManifestError, match="already defined"):
        registry.load_engines(environ={registry.ENGINE_PATH_ENV: str(extra)})
    with pytest.warns(UserWarning, match="not a directory"):
        profiles, _ = registry.load_engines(
            environ={registry.ENGINE_PATH_ENV: f"{tmp_path / 'missing'}"}
        )
    assert sorted(profiles) == sorted(baseline)


def test_reload_engines_in_place(tmp_path: Path) -> None:
    (tmp_path / "genesis@0.2+cuda12.toml").write_text(GENESIS)
    before = dict(registry.ENGINES)
    try:
        registry.reload_engines({registry.ENGINE_PATH_ENV: str(tmp_path)})
        assert "genesis@0.2+cuda12" in registry.ENGINES
        assert registry.ENGINES["mujoco@3.2"] == before["mujoco@3.2"]
    finally:
        registry.reload_engines()
    assert before == registry.ENGINES


EXTERNAL_PROBE = textwrap.dedent(
    """
    import json, sys
    from pathlib import Path
    from chamber.engines.registry import ENGINES, resolve_engine_profile
    from chamber.format.build import build_task_dir
    from chamber.format.lint import lint_chamber_task
    from chamber.format.runtime_spec import lower_task_dir

    task = Path(sys.argv[1])
    build_task_dir(task)
    lowered = lower_task_dir(task)
    findings = lint_chamber_task(task)
    profile = resolve_engine_profile("genesis@0.2+cuda12")
    print(json.dumps({
        "engines": sorted(ENGINES),
        "lock": lowered.engine_lock,
        "fresh": lowered.lock_fresh,
        "command": list(lowered.runtime_spec.process("world").command),
        "image": lowered.runtime_spec.engine_image,
        "findings": [str(f) for f in findings],
        "venv": profile.venv,
    }))
    """
)


def _env_with_engine_path(path: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env[registry.ENGINE_PATH_ENV] = str(path)
    return env


def test_external_engine_loads_lowers_builds_and_lints_with_no_core_change(
    tmp_path: Path,
) -> None:
    engines = tmp_path / "engines"
    engines.mkdir()
    (engines / "genesis@0.2+cuda12.toml").write_text(GENESIS)
    # A chamber/0.3 world task with a task-local world (`world/world.py`), moved onto the
    # external engine.
    task = tmp_path / "genesis-box-push"
    shutil.copytree(
        REPO / "examples" / "custom-box-push",
        task,
        ignore=shutil.ignore_patterns(".chamber", "environment", "tests", "__pycache__"),
    )
    toml = (task / "task.toml").read_text()
    assert 'engine = "dummy@0.1"' in toml
    toml = toml.replace('engine = "dummy@0.1"', 'engine = "genesis@0.2+cuda12"')
    toml = "\n".join(line for line in toml.splitlines() if not line.startswith("engine_lock"))
    (task / "task.toml").write_text(toml + "\n")
    env = _env_with_engine_path(engines)

    listed = subprocess.run(
        [sys.executable, "-m", "chamber.cli.main", "engines", "list", "--sources"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert listed.returncode == 0, listed.stderr
    assert "genesis@0.2+cuda12\tkinds=world\timage=ghcr.io/example/engine-genesis:0.2-cuda12" in (
        listed.stdout
    )
    assert str(engines / "genesis@0.2+cuda12.toml") in listed.stdout

    out = subprocess.run(
        [sys.executable, "-c", EXTERNAL_PROBE, str(task)], capture_output=True, text=True, env=env
    )
    assert out.returncode == 0, out.stderr
    result = json.loads(out.stdout)
    assert "genesis@0.2+cuda12" in result["engines"] and result["venv"] == "genesis"
    assert result["fresh"] and result["lock"].startswith("sha256:")
    assert result["command"][:3] == ["python", "-m", "chamber.runtime.world_main"]
    assert result["image"] == "ghcr.io/example/engine-genesis:0.2-cuda12"
    # Only the docker-compose CLI check (needs the docker CLI) may be reported here.
    assert [f for f in result["findings"] if "docker" not in f.lower()] == []
    meta = tomllib.loads((task / "task.toml").read_text())["metadata"]["chamber"]
    assert meta["engine"] == "genesis@0.2+cuda12" and meta["engine_lock"] == result["lock"]
    compose = (task / "environment" / "docker-compose.yaml").read_text()
    assert '"chamber.runtime.world_main", "--gl", "vulkan"' in compose
    assert "ghcr.io/example/engine-genesis:0.2-cuda12" in compose

    # Without the path the same task names an unknown engine.
    bare = {k: v for k, v in env.items() if k != registry.ENGINE_PATH_ENV}
    unknown = subprocess.run(
        [sys.executable, "-c", EXTERNAL_PROBE, str(task)], capture_output=True, text=True, env=bare
    )
    assert unknown.returncode != 0 and "genesis@0.2+cuda12" in unknown.stderr


# --------------------------------------------------------------------------- open engines


class _FakeEntryPoint:
    def __init__(self, name: str, value: str) -> None:
        self.name, self.value = name, value


def _engine_package(root: Path, name: str, manifest: str, filename: str) -> Path:
    pkg = root / name
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("raise ImportError('manifest dirs are never imported')\n")
    (pkg / filename).write_text(manifest)
    return pkg


def test_packages_ship_engine_manifests_through_entry_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`[project.entry-points."chamber.engines"] genesis = "<pkg>"`: no env var, no core edit."""
    from chamber.spec import engines as spec_engines

    graphics = GENESIS + '\n[graphics]\ngenesis_gl = "os:getcwd"\n'
    pkg = _engine_package(tmp_path, "chamber_genesis_engine", graphics, "genesis@0.2+cuda12.toml")
    monkeypatch.syspath_prepend(str(tmp_path))
    eps = [_FakeEntryPoint("genesis", "chamber_genesis_engine")]
    monkeypatch.setattr(
        spec_engines.metadata,
        "entry_points",
        lambda group: eps if group == spec_engines.ENTRY_POINT_GROUP else [],
    )
    assert spec_engines.entry_point_dirs() == [pkg.resolve()]
    assert spec_engines.manifest_dirs({}) == [registry.MANIFEST_DIR, pkg.resolve()]
    profiles, sources = registry.load_engines(environ={})
    assert sorted(profiles) == sorted([*BUILTIN, "genesis@0.2+cuda12"])
    assert sources["genesis@0.2+cuda12"] == str(pkg.resolve() / "genesis@0.2+cuda12.toml")
    assert profiles["genesis@0.2+cuda12"].graphics == {"genesis_gl": "os:getcwd"}
    # The world process resolves the engine's named GL backend from the same manifest.
    from chamber.runtime import gl

    assert gl.resolve_backend("genesis_gl", "genesis@0.2+cuda12") is os.getcwd
    with pytest.raises(ValueError, match="Unknown world GL backend 'genesis_gl'"):
        gl.resolve_backend("genesis_gl", "mujoco@3.2")
    # A broken entry point is skipped with a warning, never fatal.
    eps.append(_FakeEntryPoint("broken", "no_such_engine_pkg"))
    with pytest.warns(UserWarning, match="not an importable package"):
        assert spec_engines.entry_point_dirs() == [pkg.resolve()]


def test_isaacsim_kit_backend_is_declared_by_its_manifest() -> None:
    from chamber.engines.isaacsim import kit
    from chamber.runtime import gl

    assert "kit" not in gl.BACKENDS  # The generic GL module knows no engine.
    assert registry.ENGINES["isaacsim@5.1"].graphics == {
        "kit": "chamber.engines.isaacsim.kit:configure_gl"
    }
    assert gl.resolve_backend("kit", "isaacsim@5.1") is kit.configure_gl
    with pytest.raises(ValueError, match="no \\$CHAMBER_ENGINE"):
        gl.resolve_backend("kit")
    # The locked world_command (and so every isaacsim engine_lock) never names the backend.
    assert registry.ENGINES["isaacsim@5.1"].world_command == (
        "python",
        "-m",
        "chamber.engines.isaacsim.entrypoint",
    )
    assert isaac_entry.PRESET.engine == "isaacsim@5.1" and "--gl" not in " ".join(
        registry.ENGINES["isaacsim@5.1"].world_command
    )
