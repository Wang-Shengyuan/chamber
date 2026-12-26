"""`chamber generate from-assets`: scene bundle manifests compiled into Chamber v0.3 tasks."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from chamber.format.runtime_spec import load_task
from chamber.generate.cli import generate_app
from chamber.generate.mutate import GenerateError
from chamber.generate.real2sim import (
    BUNDLE_RECORD,
    CONVERTER,
    DEFAULT_ENTRY,
    SceneBundleManifest,
    compile_scene_bundle,
)
from chamber.generate.validate import lint_task, load_task_world, validate_scene
from chamber.runtime.signing import claim_process_secret, reset_process_secret
from chamber.runtime.world import Action
from chamber.sdk.track import reset_session
from chamber.spec.digest import content_sha256

SECRET = "r2s-test-secret"


@pytest.fixture(autouse=True)
def _clean():
    reset_session()
    reset_process_secret()
    yield
    reset_session()
    reset_process_secret()


def _manifest() -> dict:
    return {
        "format": "chamber.scene_bundle/0.1",
        "task_name": "real2sim/kitchen-cup-push",
        "description": "Push the cup onto the coaster on a Real2Sim kitchen counter.",
        "instruction": "Push the blue cup onto the green target on the counter, then finish.",
        "kind": "world",
        "engine": "dummy@0.1",
        "provenance": {
            "input_type": "real2sim",
            "pipeline": "3dgs-to-usd",
            "source_uri": "s3://captures/kitchen-0042.mp4",
            "notes": "phone capture, 42 s",
        },
        "embodiment": {"robot": "planar_pusher"},
        "resources": {"gpus": 0, "vram_gb": 0.0, "cpus": 2, "memory_mb": 4096},
        "assets": [
            {
                "name": "cup_mesh",
                "version": "1.0",
                "source_path": "meshes/cup.obj",
                "format": "obj",
            },
            {"name": "kitchen", "version": "2025.1", "source_path": "kitchen.usd", "format": "usd"},
            {"name": "textures", "version": "1", "source_path": "textures", "format": "data"},
            {
                "name": "hdri",
                "version": "3",
                "source_path": "hdri.exr",
                "format": "data",
                "copy_into_task": False,
            },
        ],
        "cameras": [
            {
                "name": "top",
                "width": 96,
                "height": 96,
                "position": [0.5, 0.5, 2.0],
                "look_at": [0.5, 0.5, 0.0],
            },
            {
                "name": "front",
                "width": 96,
                "height": 72,
                "position": [0.5, -1.5, 1.2],
                "look_at": [0.5, 0.5, 0.8],
                "fov_deg": 50.0,
            },
        ],
        "objects": [
            {
                "name": "counter",
                "asset": "kitchen",
                "pose": [0.5, 0.5, 0.375],
                "bounds_xyz": [1.0, 1.0, 0.75],
                "static": True,
            },
            {
                "name": "cup",
                "asset": "cup_mesh",
                "pose": [0.35, 0.5, 0.80, 0.0, 0.0, 0.0, 1.0],
                "bounds_xyz": [0.08, 0.08, 0.1],
                "mass_kg": 0.3,
                "friction": 0.6,
            },
            {
                "name": "kettle",
                "pose": [0.5, 0.85, 0.85],
                "bounds_xyz": [0.12, 0.12, 0.2],
                "mass_kg": 1.2,
                "friction": 0.5,
            },
        ],
        "verify": {"goal_object": "cup", "target_pos": [0.7, 0.5], "tolerance_m": 0.05},
        "capture": {"record_steps": True, "rollout_mp4": False, "keyframes": 3},
        "max_steps": 120,
        "seeds": [0, 1],
    }


def _bundle(root: Path, manifest: dict | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "meshes").mkdir(exist_ok=True)
    (root / "meshes" / "cup.obj").write_text("o cup\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    (root / "kitchen.usd").write_text('#usda 1.0\ndef Xform "Kitchen" {}\n')
    (root / "textures").mkdir(exist_ok=True)
    (root / "textures" / "wood.png").write_bytes(b"\x89PNG fake")
    (root / "textures" / "steel.png").write_bytes(b"\x89PNG fake 2")
    (root / "hdri.exr").write_bytes(b"EXR")
    path = root / "bundle.yaml"
    path.write_text(yaml.safe_dump(manifest or _manifest(), sort_keys=False))
    return path


def test_compile_bundle_into_a_valid_v03_task(tmp_path: Path) -> None:
    path = _bundle(tmp_path / "bundle")
    out = tmp_path / "task"
    result = compile_scene_bundle(path, out)
    assert result.lint_ok is True and result.built and result.scaffolded_world
    assert result.world_entry == DEFAULT_ENTRY
    assert lint_task(out).findings == []

    config, meta, _ = load_task(out)
    assert config.task.name == "real2sim/kitchen-cup-push"
    assert meta.format == "chamber/0.3" and meta.kind == "world" and meta.engine == "dummy@0.1"
    assert meta.engine_lock == result.engine_lock
    assert meta.source.converter == CONVERTER
    assert meta.source.upstream_ref == "s3://captures/kitchen-0042.mp4"
    assert meta.embodiment.robot == "planar_pusher"
    assert meta.capture.record_steps is True and meta.capture.keyframes == 3
    assert meta.world.entry == DEFAULT_ENTRY and meta.world.max_steps == 120
    assert meta.world.seeds.allowed == [0, 1]
    assert meta.world.observe.cameras == ["top", "front"]
    assert meta.world.controls["push"].convention == "chamber.planar.delta/1"
    assert meta.world.tracks["policy"].controls == ["push"]

    # Asset pinning: copied assets hash as their mounted dir; store assets are pinned too.
    assets = {a.name: a for a in meta.world.scene.assets}
    for name, version, fmt in [
        ("cup_mesh", "1.0", "obj"),
        ("kitchen", "2025.1", "usd"),
        ("textures", "1", "data"),
    ]:
        a = assets[name]
        assert a.path == f"world/assets/{name}/{version}" and a.format == fmt
        assert a.sha256 == content_sha256(out / a.path)
    assert sorted(p.name for p in (out / "world/assets/textures/1").iterdir()) == [
        "steel.png",
        "wood.png",
    ]
    hdri = assets["hdri"]
    assert hdri.path is None and not (out / "world/assets/hdri").exists()
    store = tmp_path / "store"
    store.mkdir()
    shutil.copy(tmp_path / "bundle" / "hdri.exr", store / "hdri.exr")
    assert hdri.sha256 == content_sha256(store)
    raw = hashlib.sha256((out / "world/assets/cup_mesh/1.0/cup.obj").read_bytes()).hexdigest()
    assert raw == hashlib.sha256((tmp_path / "bundle/meshes/cup.obj").read_bytes()).hexdigest()

    scene = yaml.safe_load((out / "world" / "scene.yaml").read_text())
    objs = {o["name"]: o for o in scene["objects"]}
    assert objs["cup"]["pose"] == [0.35, 0.5, 0.8, 0.0, 0.0, 0.0, 1.0]
    assert objs["cup"]["mass_kg"] == 0.3 and objs["cup"]["friction"] == 0.6
    assert objs["cup"]["asset_path"] == "/opt/chamber/assets/cup_mesh/1.0/cup.obj"
    assert objs["counter"]["static"] is True and objs["kettle"]["static"] is False
    assert [c["name"] for c in scene["cameras"]] == ["top", "front"]
    assert scene["goal"] == {"object": "cup", "target_pos": [0.7, 0.5], "tolerance_m": 0.05}
    assert scene["workspace"] == {"x": [0.0, 1.0], "y": [0.0, 1.0]}  # The counter top.

    record = json.loads((out / "world" / BUNDLE_RECORD).read_text())
    assert record["generator"] == CONVERTER
    assert record["manifest_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert record["provenance"]["pipeline"] == "3dgs-to-usd"
    assert {a["name"]: a["sha256"] for a in record["assets"]} == {
        n: a.sha256 for n, a in assets.items()
    }
    for rel in ("instruction.md", "verify/checks.py", "solution/solve.sh", "world/world.py"):
        assert (out / rel).is_file(), rel
    assert os.access(out / "solution" / "solve.sh", os.X_OK)
    assert "Push the blue cup" in (out / "instruction.md").read_text()
    for rel in ("environment/docker-compose.yaml", "tests/test.sh", ".chamber/runtime_spec.json"):
        assert (out / rel).is_file(), rel


def test_compiled_task_passes_validate_scene(tmp_path: Path) -> None:
    out = tmp_path / "task"
    compile_scene_bundle(_bundle(tmp_path / "bundle"), out)
    report = validate_scene(out, steps=5)
    assert report.passed, report.model_dump()
    assert report.summary == {"pass": 5, "warn": 0, "fail": 0}
    assert report.check("scene_geometry_sanity").details["objects_checked"] == 3
    cams = report.check("camera_render_sanity").details
    assert cams["reset"]["top"]["width"] == 96 and cams["reset"]["front"]["height"] == 72
    assert all(s["unique_colors"] > 2 for s in cams["reset"].values())


def test_compiled_world_is_playable_and_graded(tmp_path: Path) -> None:
    """Push the cup onto the target through the scaffolded world; the generated verifier
    grades the signed record 1.0 (and a no-op episode 0.0)."""
    out = tmp_path / "task"
    compile_scene_bundle(_bundle(tmp_path / "bundle"), out)

    def episode(actions: list[list[float]], artifacts: Path) -> dict:
        claim_process_secret({"CHAMBER_RECORD_SECRET": SECRET})
        try:
            world, _ = load_task_world(out, seed=0, artifacts_dir=artifacts)
            spec = world.spec()
            assert [c.name for c in spec.cameras] == ["top", "front"]
            assert not world.is_success()
            world.act(Action(tool="step_chunk", args={"actions": actions}))
            world.finish()
        finally:
            reset_process_secret()
            reset_session()
        env = {
            **os.environ,
            "CHAMBER_ARTIFACTS_DIR": str(artifacts),
            "CHAMBER_REWARD_PATH": str(artifacts.parent / "reward.json"),
            "CHAMBER_RECORD_SECRET": SECRET,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        proc = subprocess.run(
            [sys.executable, str(out / "verify" / "checks.py")],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, proc.stderr
        return json.loads((artifacts.parent / "reward.json").read_text())

    assert episode([[1.0, 0.0]] * 20, tmp_path / "ok" / "artifacts") == {"success": 1.0}
    assert episode([[0.0, 1.0]] * 3, tmp_path / "miss" / "artifacts") == {"success": 0.0}
    record = json.loads((tmp_path / "ok" / "artifacts" / "episode_record.json").read_text())
    assert abs(record["metrics"]["objects"]["cup"][0] - 0.7) < 0.05
    assert record["metrics"]["objects"]["counter"] == [0.5, 0.5, 0.375]  # Static stays put.
    assert record["frames_saved"] and (tmp_path / "ok" / "artifacts" / "keyframes").is_dir()


def test_custom_world_code_verify_and_solution_are_copied(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    data = _manifest()
    data |= {
        "world_entry": "world/custom_world.py:SceneWorld",
        "world_code_path": "code/world.py",
        "solution_path": "code/solve.sh",
        "controls": {
            "push": {"interface": "ee_delta_pose", "convention": "chamber.planar.delta/1"}
        },
    }
    data["verify"] |= {"script_path": "code/checks.py", "reward_keys": ["success"]}
    path = _bundle(bundle, data)
    first = tmp_path / "first"
    compile_scene_bundle(_bundle(tmp_path / "b0"), first)
    (bundle / "code").mkdir()
    shutil.copy(first / "world" / "world.py", bundle / "code" / "world.py")
    shutil.copy(first / "verify" / "checks.py", bundle / "code" / "checks.py")
    (bundle / "code" / "solve.sh").write_text("#!/usr/bin/env bash\necho custom\n")
    out = tmp_path / "task"
    result = compile_scene_bundle(path, out)
    assert not result.scaffolded_world and result.world_entry == "world/custom_world.py:SceneWorld"
    assert not (out / "world" / "world.py").exists()
    assert (out / "world" / "custom_world.py").read_bytes() == (
        bundle / "code" / "world.py"
    ).read_bytes()
    assert (out / "solution" / "solve.sh").read_text().endswith("echo custom\n")
    _, meta, _ = load_task(out)
    assert meta.world.proprio_layout is None
    assert validate_scene(out, steps=2).passed


def test_force_and_existing_out_dir(tmp_path: Path) -> None:
    path = _bundle(tmp_path / "bundle")
    out = tmp_path / "task"
    compile_scene_bundle(path, out, lint=False)
    with pytest.raises(GenerateError, match="not empty"):
        compile_scene_bundle(path, out)
    assert compile_scene_bundle(path, out, force=True).lint_ok is True
    other = tmp_path / "other"
    other.mkdir()
    (other / "keep.txt").write_text("mine")
    with pytest.raises(GenerateError, match="not empty"):
        compile_scene_bundle(path, other, force=True)  # Not a compiled task: never removed.
    assert (other / "keep.txt").read_text() == "mine"


# --------------------------------------------------------------------------- rejection


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda m: m.update(bogus=1), "Extra inputs"),
        (lambda m: m["assets"][0].update(sha="x"), "Extra inputs"),
        (lambda m: m.update(task_name="no-org"), "task_name"),
        (lambda m: m.update(engine="Bad Engine"), "engine"),
        (lambda m: m["objects"][1].update(asset="nope"), "undeclared asset"),
        (lambda m: m["objects"][1].update(pose=[0, 0]), "pose must be"),
        (lambda m: m["objects"][1].update(mass_kg=-1.0), "mass_kg"),
        (lambda m: m["objects"][1].update(pose=[0, 0, 0, 0, 0, 0, 2]), "quaternion"),
        (lambda m: m["verify"].update(goal_object="ghost"), "goal_object"),
        (lambda m: m["assets"][0].update(name="../up"), "asset name"),
        (lambda m: m["cameras"].append(dict(m["cameras"][0])), "unique"),
        (lambda m: m["provenance"].update(input_type="dream"), "input_type"),
        (lambda m: m.update(kind="build"), "deliverables"),
    ],
)
def test_invalid_manifests_are_rejected(mutate, match) -> None:
    data = _manifest()
    mutate(data)
    with pytest.raises(ValidationError, match=match):
        SceneBundleManifest.model_validate(data)


def test_missing_and_escaping_paths_are_rejected(tmp_path: Path) -> None:
    data = _manifest()
    data["assets"][0]["source_path"] = "meshes/missing.obj"
    with pytest.raises(GenerateError, match="does not exist"):
        compile_scene_bundle(_bundle(tmp_path / "a", data), tmp_path / "out-a")
    (tmp_path / "secret.obj").write_text("o secret\n")
    data["assets"][0]["source_path"] = "../secret.obj"
    with pytest.raises(GenerateError, match="path traversal"):
        compile_scene_bundle(_bundle(tmp_path / "b", data), tmp_path / "out-b")
    link_bundle = tmp_path / "c"
    _bundle(link_bundle)
    (link_bundle / "link.obj").symlink_to(tmp_path / "secret.obj")
    data["assets"][0]["source_path"] = "link.obj"
    with pytest.raises(GenerateError, match="outside the bundle dir"):
        compile_scene_bundle(_bundle(link_bundle, data), tmp_path / "out-c")
    data = _manifest()
    data["verify"]["script_path"] = "../../etc/passwd"
    with pytest.raises(GenerateError, match="path traversal"):
        compile_scene_bundle(_bundle(tmp_path / "d", data), tmp_path / "out-d")
    for out in ("out-a", "out-b", "out-c", "out-d"):
        assert not (tmp_path / out).exists()  # Nothing is written before inputs check out.


def test_engines_without_a_scaffold_need_an_entry(tmp_path: Path) -> None:
    data = _manifest() | {"engine": "maniskill3@3.0"}
    with pytest.raises(GenerateError, match="needs a `world_entry`"):
        compile_scene_bundle(_bundle(tmp_path / "a", data), tmp_path / "out")
    data = _manifest() | {"engine": "mujoco@9.9"}
    with pytest.raises(GenerateError, match="Unknown engine"):
        compile_scene_bundle(_bundle(tmp_path / "b", data), tmp_path / "out")


# --------------------------------------------------------------------------- CLI


def test_cli_from_assets(tmp_path: Path) -> None:
    path = _bundle(tmp_path / "bundle")
    runner = CliRunner()
    res = runner.invoke(generate_app, ["from-assets", str(path), "--out", str(tmp_path / "t")])
    assert res.exit_code == 0, res.output
    assert "real2sim/kitchen-cup-push" in res.output and "lint: ok" in res.output
    res = runner.invoke(
        generate_app, ["from-assets", str(path), "-o", str(tmp_path / "t"), "--force", "--json"]
    )
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["scaffolded_world"] is True
    res = runner.invoke(generate_app, ["validate", str(tmp_path / "t"), "--steps", "2"])
    assert res.exit_code == 0 and "PASSED" in res.output
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"task_name": "x/y"}))
    res = runner.invoke(generate_app, ["from-assets", str(bad), "-o", str(tmp_path / "u")])
    assert res.exit_code == 2 and "invalid scene bundle manifest" in res.output
