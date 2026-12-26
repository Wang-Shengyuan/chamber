"""Wave-2A: five engines and benchmarks first onboarded with zero lines of Chamber core edits.

Since chamber/0.4 every engine manifest (Newton, MotrixSim, CadQuery) is built into Chamber
(`chamber/engines/manifests/`); the CadQuery tool lives in `chamber.engines.cadquery`, and
CadQuery is a zero-pack benchmark (`benchmarks/cadquery/`). Newton, MotrixSim and RoboTwin
2.0 (on the built-in `maniskill3@3.0`) are zero-pack world benchmarks served by their
engines' native worlds (`benchmarks/{newton,motrixsim,robotwin}/`; their oracles are
covered by the Wave C tests).
Every check here runs without a GPU or the engines: the build tasks run their pure-Python
reference kernels.
"""

import json
import math
import re
import sys
import tomllib
from pathlib import Path

import pytest

from chamber.format.build import BUILD_RULES
from chamber.format.lint import DEFAULT_RULES, lint_chamber_task
from chamber.format.runtime_spec import lower_task_dir
from chamber.sdk.build_tool import BuildEngineTool, BuildRequest
from chamber.spec import engines as spec_engines
from chamber.spec.engines import ENGINES

np = pytest.importorskip("numpy")

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from converters.cadquery import CadQueryConverter  # noqa: E402
from converters.motrixsim import MotrixSimConverter  # noqa: E402
from converters.newton import NewtonConverter  # noqa: E402
from converters.robotwin import RoboTwinConverter  # noqa: E402
from tests.unit import build_harness as harness  # noqa: E402

EXAMPLES = REPO / "examples"
BENCHMARKS = REPO / "benchmarks"
NO_PYC = {"PYTHONDONTWRITEBYTECODE": "1"}
# pack -> (engine id, a Wave-2 engine, example task, converter, expected capabilities)
WAVE2 = {
    "newton": (
        "newton@1.0",
        True,
        "newton/cable-route",
        NewtonConverter,
        {
            "paradigm": "interactive_world",
            "parallelism": "vectorized",
            "max_envs": 256,
            "warm_reset": True,
            "prewarm_jit": True,
            "headless_gl": "vulkan",
            "typical_vram_gb": 5.0,
        },
    ),
    "motrixsim": (
        "motrixsim@1.0",
        True,
        "motrixsim/quadruped-walk",
        MotrixSimConverter,
        {
            "paradigm": "interactive_world",
            "parallelism": "vectorized",
            "max_envs": 64,
            "warm_reset": True,
            "prewarm_jit": False,
            "headless_gl": "egl",
            "typical_vram_gb": 1.0,
        },
    ),
    "cadquery": (
        "cadquery@2.4",
        True,
        "cadquery/flange-mount",
        CadQueryConverter,
        {
            "paradigm": "artifact_build",
            "transport": "cli",
            "headless_gl": "none",
            "typical_vram_gb": 0.0,
            "warm_reset": True,
        },
    ),
    "robotwin": ("maniskill3@3.0", False, "robotwin/bimanual-handover", RoboTwinConverter, {}),
}
ALL_TASKS = sorted(task for _, _, task, _, _ in WAVE2.values())
BENCHMARK_TASKS = ["cadquery/flange-mount"]  # The build tasks.
CORE_PATTERN = re.compile(r"newton|motrix|cadquery|blendergym|robotwin", re.IGNORECASE)


# --------------------------------------------------------------------------- core layering


def test_core_names_wave2_engines_only_in_the_engine_layer() -> None:
    """Engines are built in (`chamber.engines`); no other core file names a Wave-2 one."""
    core = REPO / "src" / "chamber"
    hits = [
        f"{path.relative_to(REPO)}:{n}"
        for path in sorted(core.rglob("*"))
        if path.is_file()
        and path.suffix in {".py", ".toml", ".md", ".json", ".yaml"}
        and not path.is_relative_to(core / "engines")
        and path != core / "spec" / "engines.py"  # The registry's docs list the built-ins.
        for n, line in enumerate(path.read_text().splitlines(), 1)
        if CORE_PATTERN.search(line)
    ]
    assert hits == []


@pytest.mark.parametrize("pack", sorted(WAVE2))
def test_wave2_engines_are_built_in(pack: str) -> None:
    engine_id, _, _, _, expected = WAVE2[pack]
    assert Path(spec_engines.ENGINE_SOURCES[engine_id]) == (
        spec_engines.MANIFEST_DIR / f"{engine_id}.toml"
    )
    # Every pack is deleted: the engine (and its native world or tool) is core.
    assert not (REPO / "packs" / f"chamber-{pack}").exists()
    caps = ENGINES[engine_id].capabilities.model_dump()
    assert {k: caps[k] for k in expected} == expected


def test_capabilities_drive_wave2_scheduling() -> None:
    plan = {e: ENGINES[e].capabilities.envs_per_process(100) for e, *_ in WAVE2.values()}
    assert plan["newton@1.0"] == 100 and plan["motrixsim@1.0"] == 64
    assert plan["cadquery@2.4"] == 1
    warm = {e for e, *_ in WAVE2.values() if ENGINES[e].capabilities.prewarm_jit}
    assert "newton@1.0" in warm and "motrixsim@1.0" not in warm


def test_motrixsim_ships_its_own_gl_backend() -> None:
    """The world's `--gl motrixsim_egl` resolves through the engine's `[graphics]` table
    to the built-in engine layer (no pack)."""
    from chamber.engines.motrixsim.gl import configure_egl
    from chamber.runtime.gl import resolve_backend

    assert resolve_backend("motrixsim_egl", "motrixsim@1.0") is configure_egl
    env: dict[str, str] = {"WGPU_BACKEND": "vulkan"}
    assert configure_egl(env) == "motrixsim-egl:vulkan/surfaceless"
    assert env["PYOPENGL_PLATFORM"] == "egl"


# --------------------------------------------------------------------------- benchmarks


@pytest.mark.parametrize("task", ALL_TASKS)
def test_wave2_benchmark_has_no_generated_files(task: str) -> None:
    """0 lines of container plumbing in the source: Chamber stages it on demand."""
    root = BENCHMARKS / task
    assert not any((root / d).exists() for d in ("environment", "tests", ".chamber"))
    meta = tomllib.loads((root / "task.toml").read_text())["metadata"]["chamber"]
    assert meta["format"] == "chamber/0.4" and "packs" not in meta and "engine_lock" not in meta


def _lint(task: Path) -> list:
    from harbor.lint.compose import ComposeLoadError
    from harbor.lint.models import COMPOSE_RULES

    try:
        return lint_chamber_task(task, extra_rules=BUILD_RULES)
    except ComposeLoadError:  # No docker CLI: every rule but Harbor's compose checks.
        selected = (set(DEFAULT_RULES) | {r.name for r in BUILD_RULES}) - {
            str(r) for r in COMPOSE_RULES
        }
        return lint_chamber_task(task, selected_rules=selected, extra_rules=BUILD_RULES)


@pytest.mark.parametrize("task", ALL_TASKS)
def test_wave2_benchmark_lints_clean(task: str) -> None:
    assert _lint(BENCHMARKS / task) == []


@pytest.mark.parametrize("pack", sorted(WAVE2))
def test_converter_reproduces_the_committed_example(pack: str, tmp_path: Path) -> None:
    engine_id, _, task, converter, _ = WAVE2[pack]
    result = converter().write(task, tmp_path)
    committed = BENCHMARKS / task

    def files(root: Path) -> list[Path]:
        return sorted(
            p.relative_to(root)
            for p in root.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        )

    assert files(result.task_dir) == files(committed)
    for rel in files(committed):
        assert (result.task_dir / rel).read_bytes() == (committed / rel).read_bytes(), rel
    meta = tomllib.loads((committed / "task.toml").read_text())["metadata"]["chamber"]
    assert meta["engine"] == engine_id


def test_wave2_benchmarks_use_the_additive_fields() -> None:
    robots = {
        "newton/cable-route": "planar_pusher",
        "motrixsim/quadruped-walk": "unitree_go2",
        "robotwin/bimanual-handover": "aloha_dual",
    }
    for task, robot in robots.items():
        lowered = lower_task_dir(BENCHMARKS / task, write_lock=False)
        assert lowered.runtime_spec.embodiment.robot == robot
        config = json.loads(lowered.runtime_spec.process("world").env["CHAMBER_WORLD_CONFIG"])
        assert config["robot"] == robot
        assert config["entry"] == ENGINES[lowered.runtime_spec.engine_id].default_adapter
    twin = lower_task_dir(BENCHMARKS / "robotwin/bimanual-handover", write_lock=False)
    config = json.loads(twin.runtime_spec.process("world").env["CHAMBER_WORLD_CONFIG"])
    assert config["observe"]["camera_hw"] == {"left_wrist": [64, 64], "right_wrist": [64, 64]}
    cad = lower_task_dir(BENCHMARKS / "cadquery/flange-mount", write_lock=False)
    assert [i.name for i in cad.meta.build.inputs] == ["flange_spec.json"]


def test_no_stray_bytecode_in_wave2_benchmarks() -> None:
    for task in ALL_TASKS:
        assert not list((BENCHMARKS / task).rglob("__pycache__")), task


# --------------------------------------------------------------------------- build examples


def _build_and_verify(task: Path, tmp_path: Path, out: dict[str, bytes] | None = None) -> dict:
    """Stage the task, run the oracle (or write `out` as the deliverables), then the
    generic verifier runner."""
    trial = harness.stage(task, tmp_path)
    if out is None:
        harness.solve(trial)
    for name, data in out.items() if out is not None else ():
        (trial.out / name).write_bytes(data)
    return harness.verify(trial)


@pytest.mark.parametrize("task", BENCHMARK_TASKS)
def test_build_oracle_scores_one(task: str, tmp_path: Path) -> None:
    keys = lower_task_dir(BENCHMARKS / task, write_lock=False).runtime_spec.verify.reward_keys
    assert _build_and_verify(BENCHMARKS / task, tmp_path) == dict.fromkeys(keys, 1.0)


@pytest.mark.parametrize("task", BENCHMARK_TASKS)
def test_build_verifier_scores_nothing_without_deliverables(task: str, tmp_path: Path) -> None:
    reward = _build_and_verify(BENCHMARKS / task, tmp_path, {})
    assert set(reward.values()) == {0.0}


def test_cadquery_verifier_rejects_a_wrong_flange(tmp_path: Path) -> None:
    from converters.families.cadquery_flange import FlangeSpec, flange_stl

    task = BENCHMARKS / "cadquery/flange-mount"
    out = {
        "flange.py": (task / "solution" / "flange.py").read_bytes(),
        "flange.stl": flange_stl(FlangeSpec(80, 8, 20, 4, 60, 6.6)),  # 4 bolts, not 6.
    }
    reward = _build_and_verify(task, tmp_path, out)
    assert reward["watertight"] == 1.0 and reward["diameter_score"] == 1.0
    assert reward["bolt_count_score"] == 0.0 and reward["single_body"] == 0.0
    assert reward["success"] == 0.0


def test_cadquery_tool_cli_and_reference(tmp_path: Path) -> None:
    from chamber.engines.cadquery.tool import CadQueryBuildTool
    from converters.families.cadquery_flange import FlangeSpec, flange_stl

    spec = FlangeSpec(80, 8, 20, 6, 60, 6.6)
    tool = CadQueryBuildTool(python=str(tmp_path / "no-python"))
    assert isinstance(tool, BuildEngineTool) and tool.transport == "cli"
    assert tool.transport == ENGINES[tool.engine_id].capabilities.transport
    assert not tool.available()
    request = BuildRequest(
        source="import cadquery",
        outputs=("flange.stl",),
        workdir=tmp_path / "ref",
        reference=lambda wd: (wd / "flange.stl").write_bytes(flange_stl(spec)),
    )
    result = tool.build(request)
    assert result.backend == "reference" and result.watertight
    assert result.meshes["flange.stl"].genus == 7
    # The CLI path with a stub "engine Python" that has a `cadquery` module.
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "cadquery.py").write_text("")
    python = tmp_path / "py"
    python.write_text(f'#!/bin/sh\nPYTHONPATH="{stub}" exec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    cli = CadQueryBuildTool(python=str(python))
    assert cli.available()
    source = (
        "import cadquery, sys\n"
        f"sys.path.insert(0, {str(REPO)!r})\n"
        "from converters.families.cadquery_flange import FlangeSpec, flange_stl\n"
        "open('flange.stl', 'wb').write(flange_stl(FlangeSpec(80, 8, 20, 6, 60, 6.6)))\n"
    )
    result = cli.build(BuildRequest(source=source, outputs=("flange.stl",), workdir=tmp_path / "c"))
    assert result.backend == "cli" and result.watertight
    assert (tmp_path / "c" / "part.py").read_text() == source


def test_flange_mesh_matches_the_analytic_solid() -> None:
    from chamber.sdk.mesh import check_mesh
    from converters.families.cadquery_flange import FlangeSpec, flange_mesh

    spec = FlangeSpec(80, 8, 20, 6, 60, 6.6)
    report = check_mesh(*flange_mesh(spec))
    assert report.watertight and report.components == 1 and report.genus == 7
    exact = math.pi * 8 * (40**2 - 10**2 - 6 * 3.3**2)
    assert report.volume == pytest.approx(exact, rel=0.01)
    with pytest.raises(ValueError, match="overlap"):
        FlangeSpec(80, 8, 20, 30, 60, 6.6)
