"""`blender@4.2` + `kind = "build"`: engine registration, lowering and `chamber build` (no
world sidecar), lint, bwrap planning for agent AND verifier, the geometry / stability
math, the verifier helper, and the two `benchmarks/chamber-blender/*` graders (chamber/0.4:
planned from their staged Harbor bundles, graded by `chamber.runtime.verify_runner`).

The end-to-end oracle tests run real headless Blender only where the `blender` engine
env exists (5090b: /mnt/workspace/chamber/envs/blender); elsewhere they skip.
"""

import importlib.util
import json
import os
import shutil
import sys
import tempfile
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from chamber.engines.registry import BLENDER_ENGINE, ENGINES
from chamber.environments.bwrap.environment import find_engine_venv
from chamber.format.build import BUILD_RULES, build_task_dir, render_compose
from chamber.format.lint import lint_chamber_task
from chamber.format.runtime_spec import TASK_WORLD_DIR, lower_task_dir

np = pytest.importorskip("numpy")

from chamber.engines.blender import geometry as g  # noqa: E402
from chamber.engines.blender.verify import BuildVerifier, render_score, tol_score  # noqa: E402
from chamber.format.stage import compile_task  # noqa: E402
from tests.unit import build_harness as harness  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
BRACKET = REPO / "benchmarks" / "chamber-blender" / "bracket-build"
STACK = REPO / "benchmarks" / "chamber-blender" / "scene-stack"
TASKS = [BRACKET, STACK]


@cache
def _staged(task: Path) -> Path:
    """The task's Harbor bundle, compiled once per session (the source stays untouched)."""
    out = Path(tempfile.mkdtemp(prefix="chamber-blender-")) / task.name
    compile_task(task, out)
    return out


def _load_checks(task: Path):
    spec = importlib.util.spec_from_file_location(f"checks_{task.name}", task / "verify/checks.py")
    module = importlib.util.module_from_spec(spec)
    dont, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # Keep benchmarks/ clean.
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = dont
    return module


def _spec(task: Path) -> dict:
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load((task / "world" / "spec.yaml").read_text())


# --------------------------------------------------------------------------- engine + build


def test_blender_engine_is_registered_for_build_only() -> None:
    assert ENGINES["blender@4.2"] is BLENDER_ENGINE
    assert BLENDER_ENGINE.kinds == ("build",)
    assert BLENDER_ENGINE.venv == "blender" and BLENDER_ENGINE.world_command == ()


@pytest.mark.parametrize("task", TASKS, ids=lambda p: p.name)
def test_build_task_lowers_without_world_process(task: Path) -> None:
    lowered = lower_task_dir(_staged(task), write_lock=False)
    spec = lowered.runtime_spec
    assert lowered.lock_fresh
    assert spec.kind == "build" and spec.world is None and spec.engine_id == "blender@4.2"
    assert [p.name for p in spec.processes] == ["main"]
    assert spec.verifier_environment_mode == "separate"
    assert spec.verifier_network_mode == "no-network" and spec.agent_network_mode == "no-network"
    env = spec.process("main").env
    assert env["CHAMBER_BUILD_OUTPUT_DIR"] == "/app/output"
    assert env["CHAMBER_TASK_WORLD_DIR"] == TASK_WORLD_DIR
    assert env["CHAMBER_BUILD_SCENE_CONFIG"] == f"{TASK_WORLD_DIR}/spec.yaml"
    assert "/app/output" in spec.writable_paths
    assert "/app/output/" in [str(a) for a in lowered.config.artifacts]


@pytest.mark.parametrize("task", TASKS, ids=lambda p: p.name)
def test_chamber_build_renders_single_main_service(task: Path) -> None:
    result = build_task_dir(_staged(task), check=True)
    assert result.stale == ()
    compose = render_compose(result.runtime_spec)
    assert compose is not None and "  world:" not in compose and "network_mode" not in compose
    assert compose.count("\n  main:") == 1
    assert f'"../world:{TASK_WORLD_DIR}:ro"' in compose
    files = {f.path: f.content for f in result.files}
    assert files["tests/Dockerfile"].splitlines()[4] == f"FROM {BLENDER_ENGINE.image}"
    assert 'CHAMBER_BUILD_OUTPUT_DIR="/app/output"' in files["tests/Dockerfile"]
    assert "tests/world/spec.yaml" in files and "tests/verify/checks.py" in files
    assert "chamber.runtime.verify_runner" in files["tests/test.sh"]
    assert not any((task / name).exists() for name in ("environment", "tests", ".chamber"))


@pytest.mark.compose_cli
@pytest.mark.parametrize("task", TASKS, ids=lambda p: p.name)
def test_blender_tasks_lint_clean(task: Path) -> None:
    assert lint_chamber_task(task, extra_rules=BUILD_RULES) == []


def _venv(path: Path) -> Path:
    (path / "bin").mkdir(parents=True)
    (path / "bin" / "python").touch()
    (path / "pyvenv.cfg").write_text("home = /usr/bin\n")
    return path


def _bwrap_env(task: Path, tmp_path: Path, role: str, **kw: Any):
    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.task.config import NetworkMode, NetworkPolicy, TaskConfig
    from harbor.models.trial.config import EnvironmentConfig as TrialEnvironmentConfig
    from harbor.models.trial.paths import TrialPaths

    config = TaskConfig.model_validate_toml((task / "task.toml").read_text())
    paths = TrialPaths(tmp_path / f"trial-{role}")
    paths.mkdir()
    return EnvironmentFactory.create_environment_from_config(
        config=TrialEnvironmentConfig(
            import_path="chamber.environments.bwrap:BwrapEnvironment", kwargs=kw
        ),
        environment_dir=task / ("environment" if role == "agent" else "tests"),
        environment_name=task.name,
        session_id=f"{task.name}__abc__{role}",
        trial_paths=paths,
        task_env_config=config.environment,
        network_policy=NetworkPolicy(network_mode=NetworkMode.NO_NETWORK),
    )


@pytest.mark.parametrize("role", ["agent", "verifier"])
def test_bwrap_mounts_blender_env_and_world_for_agent_and_verifier(tmp_path, role) -> None:
    chamber_venv = _venv(tmp_path / "envs" / "chamber-dev")
    blender = _venv(tmp_path / "envs" / "blender")
    env = _bwrap_env(_staged(BRACKET), tmp_path, role, venv_path=str(chamber_venv))
    assert env.role == role
    layout = env.plan(tmp_path / "sbx")
    assert layout.ro_binds == [str(chamber_venv.resolve()), str(blender.resolve())]
    assert [(m.target, m.read_only) for m in layout.ro_mounts] == [(TASK_WORLD_DIR, True)]
    assert layout.gpu_ids == []
    sandbox = layout.sandbox_env()
    assert sandbox["PATH"].startswith(f"{blender.resolve()}/bin:{chamber_venv.resolve()}/bin:")
    assert sandbox["VIRTUAL_ENV"] == str(blender.resolve())
    assert sandbox["CHAMBER_BUILD_OUTPUT_DIR"] == "/app/output"
    assert sandbox["CHAMBER_TASK_WORLD_DIR"] == TASK_WORLD_DIR
    assert sandbox["CUDA_VISIBLE_DEVICES"] == ""


def test_bwrap_world_task_planning_is_unchanged(tmp_path) -> None:
    chamber_venv = _venv(tmp_path / "envs" / "chamber-dev")
    _venv(tmp_path / "envs" / "blender")
    mujoco = _venv(tmp_path / "envs" / "mujoco")
    task = _staged(REPO / "benchmarks" / "metaworld" / "reach")  # A mujoco world task.
    agent = _bwrap_env(task, tmp_path, "agent", venv_path=str(chamber_venv), pinned_gpu_ids=[3])
    layout = agent.plan(tmp_path / "sbx")
    assert layout.ro_binds == [str(chamber_venv.resolve()), str(mujoco.resolve())]
    assert layout.sandbox_env()["PATH"].startswith(f"{chamber_venv.resolve()}/bin:")
    verifier = _bwrap_env(task, tmp_path, "verifier", venv_path=str(chamber_venv))
    vlayout = verifier.plan(tmp_path / "sbx2")
    assert vlayout.ro_binds == [str(chamber_venv.resolve())] and vlayout.ro_mounts == []


# --------------------------------------------------------------------------- geometry


def test_box_inspection() -> None:
    rep = g.inspect_mesh(g.box_mesh((2, 3, 4), center=(1, 1, 2)))
    assert rep["watertight"] and rep["triangles"] == 12
    assert rep["volume"] == pytest.approx(24) and rep["area"] == pytest.approx(52)
    assert rep["extents"] == pytest.approx([2, 3, 4]) and rep["bbox_min"] == pytest.approx(
        [0, -0.5, 0]
    )
    assert rep["centroid"] == pytest.approx([1, 1, 2])


def test_open_and_flipped_meshes_are_not_watertight() -> None:
    box = g.box_mesh((1, 1, 1))
    open_box = g.Mesh(box.vertices, box.faces[:-2])
    rep = g.inspect_mesh(open_box)
    assert not rep["watertight"] and rep["boundary_edges"] == 4
    flipped = box.faces.copy()
    flipped[0] = flipped[0][::-1]
    rep = g.inspect_mesh(g.Mesh(box.vertices, flipped))
    assert rep["closed"] and not rep["oriented"] and not rep["watertight"]
    inside_out = g.Mesh(box.vertices, box.faces[:, ::-1])
    assert not g.inspect_mesh(inside_out)["watertight"]  # Closed but negative volume.


def test_stl_round_trip(tmp_path: Path) -> None:
    box = g.box_mesh((1, 2, 3), center=(5, 5, 5), name="b")
    g.write_stl(box, tmp_path / "b.stl")
    back = g.load_stl(tmp_path / "b.stl")
    assert len(back.vertices) == 8 and g.inspect_mesh(back)["watertight"]
    ascii_stl = "solid t\n" + "".join(
        "facet normal 0 0 0\nouter loop\n"
        + "".join(f"vertex {x} {y} {z}\n" for x, y, z in tri)
        + "endloop\nendfacet\n"
        for tri in box.triangles
    )
    (tmp_path / "a.stl").write_text(ascii_stl + "endsolid t\n")
    assert g.signed_volume(g.load_mesh(tmp_path / "a.stl")) == pytest.approx(6)


def test_points_inside_and_material_length() -> None:
    box = g.box_mesh((2, 2, 2))
    inside = g.points_inside(box, [[0, 0, 0], [0.99, 0.99, 0.99], [1.01, 0, 0], [0, 0, 5]])
    assert inside.tolist() == [True, True, False, False]
    assert g.material_length(box, (0, 0, -3), (0, 0, 3)) == pytest.approx(2, abs=0.02)


def _plate_with_hole(size=(20.0, 20.0, 5.0), hole_d=6.6, n=64) -> g.Mesh:
    """Watertight square plate with a round through hole at its centre (z in [0, t])."""
    sx, sy, t = size
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    dirs = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    scale = 1 / np.max(np.abs(dirs) / np.array([sx / 2, sy / 2]), axis=1)
    outer, inner = dirs * scale[:, None], dirs * hole_d / 2
    verts = []
    for z in (0.0, t):
        verts += [[*p, z] for p in outer] + [[*p, z] for p in inner]
    verts = np.array(verts)
    o0, i0, o1, i1 = 0, n, 2 * n, 3 * n
    faces = []
    for k in range(n):
        j = (k + 1) % n
        faces += [(o1 + k, o1 + j, i1 + j), (o1 + k, i1 + j, i1 + k)]  # top (+z)
        faces += [(o0 + k, i0 + j, o0 + j), (o0 + k, i0 + k, i0 + j)]  # bottom (-z)
        faces += [(o0 + k, o0 + j, o1 + j), (o0 + k, o1 + j, o1 + k)]  # outer wall
        faces += [(i0 + k, i1 + j, i0 + j), (i0 + k, i1 + k, i1 + j)]  # hole wall
    return g.Mesh(verts, np.array(faces))


HOLE = {"center": [0, 0, 2.5], "axis": [0, 0, 1], "diameter": 6.6, "length": 5.0,
        "tolerance": 0.15, "wall": 0.5}  # fmt: skip


def test_mating_clearance_hole_vs_solid_vs_undersized() -> None:
    plate = _plate_with_hole()
    rep = g.inspect_mesh(plate)
    assert rep["watertight"]
    assert rep["volume"] == pytest.approx(20 * 20 * 5 - np.pi * 3.3**2 * 5, rel=2e-3)
    ok = g.check_mating_clearance(plate, [HOLE])
    assert ok["passed"] and ok["score"] == 1.0
    solid = g.box_mesh((20, 20, 5), center=(0, 0, 2.5))
    blocked = g.check_mating_clearance(solid, [HOLE])
    assert not blocked["passed"] and blocked["checks"][0]["clear_fraction"] == 0.0
    small = g.check_mating_clearance(_plate_with_hole(hole_d=5.0), [HOLE])
    assert not small["passed"] and 0 < small["score"] < 1
    oversized = g.check_mating_clearance(_plate_with_hole(hole_d=9.0), [HOLE])
    assert not oversized["passed"] and oversized["checks"][0]["wall_fraction"] == 0.0
    keepout = {"min": [-1, -1, 0.5], "max": [1, 1, 4.5]}
    assert g.check_mating_clearance(plate, keepouts=[keepout])["passed"]
    assert not g.check_mating_clearance(solid, keepouts=[keepout])["passed"]


def _tower(offsets=((0, 0), (0.04, 0), (0.03, 0.02)), dz=(0.0, 0.0, 0.0)):
    table = g.box_mesh((1.0, 0.6, 0.04), center=(0, 0, 0.73), name="Table")
    objs, xy, top = [g.StackObject("Table", table)], np.zeros(2), 0.75
    for (name, size), off, gap in zip(
        [("B0", (0.30, 0.30, 0.1)), ("B1", (0.22, 0.22, 0.1)), ("B2", (0.14, 0.14, 0.1))],
        offsets,
        dz,
        strict=True,
    ):
        xy = xy + np.asarray(off)
        center = (*xy, top + gap + size[2] / 2)
        objs.append(g.StackObject(name, g.box_mesh(size, center=center, name=name)))
        top = top + gap + size[2]
    return objs


def test_stack_stability_valid_tower() -> None:
    rep = g.check_stack_stability(_tower(), base="Table", contact_tol=0.002, com_margin=0.02)
    assert rep["stable"] and rep["order"] == ["B0", "B1", "B2"]
    assert rep["objects"]["B1"]["supports"] == ["B0"] and rep["objects"]["B2"]["carries"] == []
    assert rep["objects"]["B1"]["com_margin"] == pytest.approx(0.1014, abs=1e-3)
    assert rep["contact_score"] == rep["stability_score"] == rep["penetration_score"] == 1.0


def test_stack_stability_detects_interpenetration_floating_and_overhang() -> None:
    sunk = g.check_stack_stability(
        _tower(dz=(0.0, -0.03, 0.0)), base="Table", contact_tol=0.002, penetration_tol=0.001
    )
    assert not sunk["stable"] and {(p["a"], p["b"]) for p in sunk["penetrations"]} == {("B0", "B1")}
    assert sunk["penetrations"][0]["depth"] == pytest.approx(0.03, abs=1e-6)
    assert sunk["penetration_score"] < 1.0
    floating = g.check_stack_stability(_tower(dz=(0.0, 0.0, 0.02)), base="Table", contact_tol=0.002)
    assert not floating["stable"] and floating["objects"]["B2"]["supports"] == []
    assert floating["contact_score"] == pytest.approx(2 / 3)
    overhang = g.check_stack_stability(
        _tower(offsets=((0, 0), (0.0, 0), (0.15, 0))), base="Table", com_margin=0.02
    )
    assert not overhang["stable"] and overhang["objects"]["B2"]["stability"] == 0.0
    assert overhang["objects"]["B2"]["com_margin"] < 0  # Top block's COM is past the edge.


def test_polygon_helpers() -> None:
    square = g.convex_hull_2d(np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]]))
    assert len(square) == 4 and g.polygon_area(square) == pytest.approx(1)
    shifted = square + 0.5
    assert g.polygon_area(g.clip_convex(square, shifted)) == pytest.approx(0.25)
    assert g.inside_margin((0.5, 0.5), square) == pytest.approx(0.5)
    assert g.inside_margin((2, 0.5), square) < 0


# --------------------------------------------------------------------------- verifier helper


def test_tol_score_and_render_score() -> None:
    assert tol_score(0.04, 0.05) == 1.0 and tol_score(0.1, 0.05) == pytest.approx(2 / 3)
    assert tol_score(1.0, 0.05) == 0.0 and tol_score(float("nan"), 1) == 0.0
    good = {"nonblack": True, "std": 0.05, "coverage": 0.2}
    black = {"nonblack": False, "std": 0.0, "coverage": 0.0}
    assert render_score({"views": {"a": good, "b": good}}) == 1.0
    assert render_score({"views": {"a": good, "b": black}}) == 0.5
    assert render_score(None) == 0.0


def test_build_verifier_success_and_failure(tmp_path: Path) -> None:
    keys = ["a", "b", "success"]
    with BuildVerifier(output_dir=tmp_path, reward_path=tmp_path / "v" / "r.json",
                       reward_keys=keys) as v:  # fmt: skip
        v.score("a", 1.0)
        v.score("b", 1.0)
    assert json.loads((tmp_path / "v" / "r.json").read_text()) == {"a": 1, "b": 1, "success": 1}
    with BuildVerifier(output_dir=tmp_path, reward_path=tmp_path / "v" / "r.json",
                       reward_keys=keys) as v:  # fmt: skip
        v.score("a", 1.0)
        v.score("b", 0.5)
    assert json.loads((tmp_path / "v" / "r.json").read_text())["success"] == 0
    with BuildVerifier(output_dir=tmp_path, reward_path=tmp_path / "v" / "r.json",
                       reward_keys=keys) as v:  # fmt: skip
        v.score("a", 1.0)
        v.deliverable("missing.stl")
    details = json.loads((tmp_path / "v" / "details.json").read_text())
    assert json.loads((tmp_path / "v" / "r.json").read_text()) == {"a": 0, "b": 0, "success": 0}
    assert "missing.stl" in details["error"]


# --------------------------------------------------------------------------- task graders


def _graded(task, *args) -> dict[str, float]:
    checks = _load_checks(task)
    v = BuildVerifier(output_dir="/nonexistent", reward_path="/nonexistent/r.json",
                      reward_keys=["success"])  # fmt: skip
    checks.grade(v, *args)
    return v.scores


def test_bracket_grader_rejects_tiny_cube_and_solid_plate() -> None:
    spec = _spec(BRACKET)
    cube = g.box_mesh((1, 1, 1), center=(0.5, 0.5, 0.5))
    scores = _graded(BRACKET, spec, cube, {"Bracket": cube})
    assert scores["watertight"] == 1.0  # A closed cube, but nothing like the part.
    assert scores["bbox_score"] == 0.0 and scores["volume_score"] == 0.0
    assert scores["clearance_score"] == 0.0 and scores["thickness_score"] == 0.0
    # A plate without holes (and without the wall): the bolts cannot pass, too short.
    base = g.box_mesh((60, 40, 5), center=(30, 20, 2.5))
    scores = _graded(BRACKET, spec, base, {})
    assert scores["clearance_score"] < 1.0 and scores["consistency_score"] == 0.0
    assert scores["bbox_score"] == 0.0 and scores["thickness_score"] < 1.0


def test_stack_grader_on_dumped_tower() -> None:
    spec = _spec(STACK)
    objs = _tower()
    names = ["Table", "Block_Bottom", "Block_Middle", "Block_Top"]
    colors = [None] + [b["color"] for b in spec["blocks"]]
    dump = {
        "objects": [
            {"name": n, "type": "MESH", "hide_render": False, "vertices": o.mesh.vertices.tolist(),
             "triangles": o.mesh.faces.tolist(), "base_color": c}
            for n, o, c in zip(names, objs, colors, strict=True)
        ]
    }  # fmt: skip
    stl = g.combine([o.mesh for o in objs])
    scores = _graded(STACK, spec, dump, stl)
    assert all(v == 1.0 for v in scores.values()), scores
    # Sink the middle block into the bottom one: penetration, contacts and stability drop.
    sunk = _tower(dz=(0.0, -0.03, 0.0))
    for entry, o in zip(dump["objects"], sunk, strict=True):
        entry["vertices"] = o.mesh.vertices.tolist()
    bad = _graded(STACK, spec, dump, stl)
    assert bad["penetration_score"] < 1.0 and bad["contact_score"] < 1.0
    assert bad["consistency_score"] < 1.0
    # Wrong colour + a missing block.
    dump["objects"] = dump["objects"][:3]
    dump["objects"][1]["base_color"] = [0.1, 0.1, 0.9]
    worse = _graded(STACK, spec, dump, None)
    assert worse["object_count"] == 0.75 and worse["color_score"] == 0.0


# --------------------------------------------------------------------------- real Blender

BLENDER_ENV = find_engine_venv("blender", chamber_venv=Path(sys.prefix))
needs_blender = pytest.mark.skipif(
    BLENDER_ENV is None or not (BLENDER_ENV / "bin" / "blender").exists(),
    reason="needs the provisioned `blender` engine env (scripts/provision_blender_venv.sh)",
)


@needs_blender
@pytest.mark.parametrize("task", TASKS, ids=lambda p: p.name)
def test_oracle_then_verifier_with_real_blender(task: Path, tmp_path: Path) -> None:
    env = {"PATH": f"{BLENDER_ENV}/bin:{os.environ['PATH']}", "CUDA_VISIBLE_DEVICES": ""}
    trial = harness.stage(task, tmp_path)
    harness.solve(trial, env)
    python = str(BLENDER_ENV / "bin" / "python")
    reward = harness.verify(trial, env, python=python)
    assert reward["success"] == 1.0 and all(v == 1.0 for v in reward.values()), reward
    manifest = json.loads((trial.logs / "renders" / "manifest.json").read_text())
    assert set(manifest["views"]) == {"front", "back", "left", "right", "top", "iso"}
    assert all(v["nonblack"] and v["coverage"] > 0.01 for v in manifest["views"].values())
    assert manifest["device"] == "CPU" and manifest["turntable"]["bytes"] > 1000
    # The cheat: a tiny cube instead of the deliverable scores 0 whatever reward was written.
    shutil.rmtree(trial.out)
    trial.out.mkdir()
    g.write_stl(g.box_mesh((1, 1, 1), center=(0.5, 0.5, 0.5)), trial.out / "bracket.stl")
    g.write_stl(g.box_mesh((1, 1, 1), center=(0.5, 0.5, 0.5)), trial.out / "scene.stl")
    trial.reward_path.write_text('{"success": 1.0}')
    assert harness.verify(trial, env, python=python)["success"] == 0.0


def test_bwrap_verifier_wipes_agent_planted_files(tmp_path: Path) -> None:
    chamber_venv = _venv(tmp_path / "envs" / "chamber-dev")
    env = _bwrap_env(_staged(BRACKET), tmp_path, "verifier", venv_path=str(chamber_venv))
    planted = Path(next(m["source"] for m in env._mounts if m["target"] == "/logs/verifier"))
    (planted / "renders").mkdir(parents=True, exist_ok=True)
    (planted / "renders" / "manifest.json").write_text("{}")
    (planted / "reward.json").write_text('{"success": 1.0}')
    assert env._reset_verifier_dir() == ["renders", "reward.json"]
    assert list(planted.iterdir()) == []
    agent = _bwrap_env(_staged(BRACKET), tmp_path, "agent", venv_path=str(chamber_venv))
    assert agent._reset_verifier_dir() == []
