"""Real 3D scene bundles: mesh collision pipeline, MuJoCo / Isaac Sim scaffolds, validate-scene
3D physics checks + repair, mutate, and LeRobot v3 pack of a recorded MuJoCo rollout.

Tests that step MuJoCo need `mujoco` importable (`pytest.importorskip`); everything else runs
with numpy only.
"""

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from chamber.generate import mesh_collision as mc
from chamber.generate import procedural_assets as pa
from chamber.generate.real2sim import compile_scene_bundle, load_scene_bundle


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return pa.write_mug_scene_bundle(tmp_path_factory.mktemp("bundle"))


@pytest.fixture(scope="module")
def mujoco_task(bundle: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("mj") / "task"
    result = compile_scene_bundle(bundle, out, engine="mujoco@3.2")
    assert result.lint_ok is True and result.real3d
    return out


@pytest.fixture(scope="module")
def isaac_task(bundle: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("isaac") / "task"
    result = compile_scene_bundle(bundle, out, engine="isaacsim@5.1")
    assert result.lint_ok is True and result.real3d
    return out


# --------------------------------------------------------------------------- meshes


def test_convex_hull_of_cube_points_is_exact() -> None:
    rng = np.random.default_rng(0)
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 2) for z in (0, 3)], float)
    pts = np.concatenate([corners, rng.random((200, 3)) * [1, 2, 3]])
    hull = mc.convex_hull(pts)
    m = mc.mesh_metrics(hull)
    assert m["watertight"] and m["winding_consistent"]
    assert m["volume_m3"] == pytest.approx(6.0, rel=1e-9)
    assert m["vertices"] == 8  # interior points dropped


def test_convex_hull_rejects_coplanar_points() -> None:
    with pytest.raises(mc.MeshError, match="coplanar"):
        mc.convex_hull([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0.5, 0.2, 0]])


@pytest.mark.parametrize(
    "mesh_fn", [pa.mug_mesh, pa.coaster_mesh, pa.l_block_mesh], ids=["mug", "coaster", "l"]
)
def test_procedural_meshes_are_watertight(mesh_fn) -> None:
    m = mc.mesh_metrics(mesh_fn())
    assert m["watertight"] and m["winding_consistent"] and m["volume_m3"] > 0
    assert m["degenerate_faces"] == 0


@pytest.mark.parametrize("suffix", ["obj", "stl", "glb"])
def test_mesh_io_round_trip(tmp_path: Path, suffix: str) -> None:
    mesh = pa.mug_mesh()
    path = tmp_path / f"mug.{suffix}"
    {"obj": mc.write_obj, "stl": mc.write_stl, "glb": mc.write_glb}[suffix](mesh, path)
    back = mc.load_mesh(path)
    assert mc.mesh_metrics(back)["watertight"]
    assert mc.signed_volume(back) == pytest.approx(mc.signed_volume(mesh), rel=1e-4)


def test_decomposition_keeps_the_mug_hollow(tmp_path: Path) -> None:
    pa.write_mug_scene_bundle(tmp_path)
    rec = mc.process_mesh_asset(
        tmp_path / "meshes" / "mug.obj", tmp_path / "out", strategy="decompose", max_hulls=20
    )
    assert rec["hull_count"] >= 8
    # One hull fills the cavity (~3.2x the mug's material); the parts stay close to the shell.
    assert rec["single_hull_to_mesh_volume_ratio"] > 2.5
    assert rec["hull_to_mesh_volume_ratio"] < 1.6
    lo = np.array(rec["mesh"]["bounds_min"])
    hi = np.array(rec["mesh"]["bounds_max"])
    assert np.allclose(lo, -hi)  # recentred on its bounding box
    for name in rec["hull_files"]:
        hm = mc.mesh_metrics(mc.load_mesh(tmp_path / "out" / name))
        assert hm["watertight"] and hm["volume_m3"] > 0
    assert json.loads((tmp_path / "out" / mc.COLLISION_RECORD).read_text())["hull_count"] == len(
        rec["hull_files"]
    )


# --------------------------------------------------------------------------- compile


def test_mujoco_compile_writes_grounded_mjcf(mujoco_task: Path) -> None:
    scene = yaml.safe_load((mujoco_task / "world" / "scene.yaml").read_text())
    by = {o["name"]: o for o in scene["objects"]}
    table_top = by["table"]["pose"][2] + by["table"]["bounds_xyz"][2] / 2
    assert by["mug"]["pose"][2] - by["mug"]["bounds_xyz"][2] / 2 == pytest.approx(table_top)
    assert scene["goal"]["support"] == "coaster"
    xml = (mujoco_task / "world" / "scene.xml").read_text()
    assert xml.count('mesh="mug_hull_') == len(by["mug"]["mesh"]["hulls"])
    for name in ("front", "top", "wrist"):
        assert f'<camera name="{name}"' in xml
    for joint in ("ee_x", "ee_y", "ee_z", "finger_l", "finger_r"):
        assert f'joint="{joint}"' in xml
    assert (
        "<freejoint" in xml
        and "MuJoCoSceneWorld" in (mujoco_task / "world" / "world.py").read_text()
    )
    toml = (mujoco_task / "task.toml").read_text()
    assert 'engine = "mujoco@3.2"' in toml and "chamber.joint_pos.delta/1" in toml
    solve = (mujoco_task / "solution" / "solve.sh").read_text()
    assert '"goal_object": "mug"' in solve


def test_isaac_compile_bakes_usd_physics(isaac_task: Path, mujoco_task: Path) -> None:
    usda = (isaac_task / "world" / "scene.usda").read_text()
    assert usda.startswith("#usda 1.0") and 'upAxis = "Z"' in usda
    scene = yaml.safe_load((isaac_task / "world" / "scene.yaml").read_text())
    hulls = sum(len(o["mesh"]["hulls"]) for o in scene["objects"] if o.get("mesh"))
    assert usda.count('physics:approximation = "convexHull"') == hulls
    assert usda.count("def PhysicsPrismaticJoint") == 5
    assert usda.count("def Camera") == 3 and "PhysicsArticulationRootAPI" in usda
    # Dynamic objects are rigid bodies (mug, L-block); static ones are plain colliders.
    assert (
        len(re.findall(r'def Xform "(mug|l_block)" \(prepend apiSchemas = \["PhysicsRigid', usda))
        == 2
    )
    assert 'def Xform "coaster"\n' in usda
    # Prim names are unique per parent (USD rejects duplicates).
    assert 'PhysicsPrismaticJoint "joint_finger_l"' in usda
    # The same bundle gives the same scene to both engines (only the generator files differ).
    mj = yaml.safe_load((mujoco_task / "world" / "scene.yaml").read_text())
    assert mj["objects"] == scene["objects"] and mj["robot"] == scene["robot"]
    toml = (isaac_task / "task.toml").read_text()
    assert 'engine = "isaacsim@5.1"' in toml and "gpus = 1" in toml
    assert "IsaacSceneWorld" in (isaac_task / "world" / "world.py").read_text()


def test_isaac_world_py_is_python311_safe(isaac_task: Path) -> None:
    src = (isaac_task / "world" / "world.py").read_text()
    compile(src, "world.py", "exec")
    assert "type " not in [ln[:5] for ln in src.splitlines()]


def test_manifest_rejects_bad_rest_on(bundle: Path, tmp_path: Path) -> None:
    from pydantic import ValidationError

    data = yaml.safe_load(bundle.read_text())
    data["objects"][1]["rest_on"] = "l_block"  # not static
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(data))
    with pytest.raises(ValidationError, match="not a static object"):
        load_scene_bundle(bad)


# --------------------------------------------------------------------------- validate


def test_geometry_check_catches_sunk_object_without_engine(mujoco_task: Path, tmp_path: Path):
    import shutil

    from chamber.generate.validate import validate_scene

    task = tmp_path / "sunk"
    shutil.copytree(mujoco_task, task)
    path = task / "world" / "scene.yaml"
    scene = yaml.safe_load(path.read_text())
    scene["objects"][1]["pose"][2] -= 0.02
    path.write_text(yaml.safe_dump(scene, sort_keys=False))
    report = validate_scene(task, run_world_probe=False)
    geo = report.check("scene_geometry_sanity")
    assert geo.status == "fail" and "table<->mug" in geo.message


def _inject(task: Path) -> None:
    path = task / "world" / "scene.yaml"
    scene = yaml.safe_load(path.read_text())
    by = {o["name"]: o for o in scene["objects"]}
    by["mug"]["pose"][2] -= 0.02
    by["l_block"]["pose"][2] += 0.05
    path.write_text(yaml.safe_dump(scene, sort_keys=False))


def test_validate_scene_catches_physics_bug_then_repairs(mujoco_task: Path, tmp_path: Path):
    pytest.importorskip("mujoco")
    import shutil

    from chamber.format.build import build_task_dir
    from chamber.generate.validate import repair_scene, validate_scene

    clean = validate_scene(mujoco_task, steps=5)
    assert clean.passed, clean.model_dump()
    phys = clean.check("world_physics_probe").details["physics_report"]
    assert phys["ok"] and phys["max_penetration_m"] < 0.001

    task = tmp_path / "bug"
    shutil.copytree(mujoco_task, task)
    _inject(task)
    build_task_dir(task)
    bad = validate_scene(task, steps=5)
    assert not bad.passed
    probe = bad.check("world_physics_probe")
    assert "penetration 20.0 mm" in probe.message and "l_block moved" in probe.message
    fix = repair_scene(task)
    assert {f["object"] for f in fix.fixes} == {"mug", "l_block"} and fix.lint_ok
    assert validate_scene(task, steps=5).passed


# --------------------------------------------------------------------------- mutate + rollout


def test_mutate_3d_variants(mujoco_task: Path, tmp_path: Path) -> None:
    from chamber.generate.mutate import MutationSpec, mutate_task

    spec = MutationSpec.model_validate(
        {
            "count": 2,
            "seed": 3,
            "scene_params": {
                "objects.1.pose": {
                    "type": "offset",
                    "low": [-0.02, -0.02, 0, 0, 0, 0, 0],
                    "high": [0.02, 0.02, 0, 0, 0, 0, 0],
                },
                "objects.1.yaw_deg": {"type": "offset", "low": -20.0, "high": 20.0},
                "objects.1.friction": {"type": "scale", "low": 0.8, "high": 1.2},
                "objects.1.mass_kg": {"type": "scale", "low": 0.5, "high": 1.5},
            },
        }
    )
    batch = mutate_task(mujoco_task, spec, tmp_path / "vars")
    assert batch.count == 2 and all(v.lint_ok for v in batch.variants)
    base = yaml.safe_load((mujoco_task / "world" / "scene.yaml").read_text())["objects"][1]
    for v in batch.variants:
        mug = yaml.safe_load((Path(v.path) / "world" / "scene.yaml").read_text())["objects"][1]
        assert mug["pose"][2] == base["pose"][2]  # xy only: stays grounded
        assert abs(mug["yaw_deg"]) <= 20 and mug["mass_kg"] != base["mass_kg"]


def test_mujoco_oracle_rollout_and_lerobot_pack(mujoco_task: Path, tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / "scripts"))
    try:
        import run_real3d_e2e as e2e
    finally:
        sys.path.pop(0)
    import os

    env = dict(os.environ)
    env.setdefault("MUJOCO_GL", "cgl" if sys.platform == "darwin" else "egl")
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    jobs = tmp_path / "jobs"
    r = e2e.rollout(mujoco_task, jobs / "t0", 0, env)
    assert r["rewards"] == {"success": 1.0}, r
    assert r["max_lift_m"] > 0.08 and r["final_distance_m"] < 0.03 and r["goal_released"]
    assert r["frames_recorded"] == 3 * (r["steps"] + 1)  # every camera, every control step

    from chamber.trajectories.collector import collect
    from chamber.trajectories.lerobot_v3 import export_lerobot_v3, read_parquet

    episodes = collect([jobs], task_dirs=[mujoco_task])
    assert [e.outcome for e in episodes] == ["success"]
    out = tmp_path / "pack"
    export_lerobot_v3(episodes, out, fps=25, video="image")
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["codebase_version"] == "v3.0" and info["total_frames"] == r["steps"]
    assert {"observation.images.front", "observation.images.wrist"} <= set(info["features"])
    cols, _ = read_parquet(next((out / "data").rglob("*.parquet")))
    assert len(cols["action"]) == r["steps"] and len(cols["action"][0]) == 4
    assert all(math.isfinite(v) for row in cols["observation.state"] for v in row)


def test_cli_from_assets_engine_override(bundle: Path, tmp_path: Path) -> None:
    out = tmp_path / "cli"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from chamber.cli.main import app; app()",
            "generate",
            "from-assets",
            str(bundle),
            "--out",
            str(out),
            "--engine",
            "isaacsim@5.1",
            "--json",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert result["engine"] == "isaacsim@5.1" and result["real3d"] and result["lint_ok"]
    assert result["world_entry"] == "world/world.py:IsaacSceneWorld"
