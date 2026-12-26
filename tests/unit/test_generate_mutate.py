"""`chamber generate mutate`: seeded perturbation variants of a task, end to end."""

import json
import random
import tomllib
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from chamber.format.runtime_spec import load_task
from chamber.generate.cli import generate_app
from chamber.generate.mutate import (
    CONVERTER,
    MANIFEST_NAME,
    PERTURBATION_NAME,
    GenerateError,
    MutationSpec,
    get_path,
    load_mutation_spec,
    mutate_task,
    sample,
    set_path,
    variant_rng_seed,
)
from chamber.generate.validate import lint_task, load_task_world, validate_scene
from chamber.runtime.signing import claim_process_secret, ensure_trial_secret, reset_process_secret
from chamber.sdk.track import reset_session

REPO = Path(__file__).resolve().parents[2]
BOX_PUSH = REPO / "examples" / "custom-box-push"
DUMMY = REPO / "examples" / "dummy-reach"

SPEC = {
    "format": "chamber.mutation/0.1",
    "seed": 7,
    "count": 3,
    "tags": ["shifted_goal", "size_jitter"],
    "scene_params": {
        "goal": {"type": "uniform", "low": [0.65, 0.3], "high": [0.85, 0.7]},
        "goal_tol": {"type": "scale", "low": 0.8, "high": 1.2},
        "box_half": {"type": "choice", "values": [0.05, 0.06, 0.07]},
        "image_px": {"type": "offset", "low": -4, "high": 4},
        "max_step": {"type": "normal", "mean": 0.03, "std": 0.01, "clip_min": 0.02},
    },
}


@pytest.fixture(autouse=True)
def _clean():
    reset_session()
    reset_process_secret()
    yield
    reset_session()
    reset_process_secret()


def _spec(**update) -> MutationSpec:
    return MutationSpec.model_validate({**SPEC, **update})


def _tree(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }


# --------------------------------------------------------------------------- spec + sampling


def test_spec_is_strict_and_loads_yaml_and_json(tmp_path: Path) -> None:
    (tmp_path / "spec.yaml").write_text(yaml.safe_dump(SPEC))
    (tmp_path / "spec.json").write_text(json.dumps(SPEC))
    assert load_mutation_spec(tmp_path / "spec.yaml") == load_mutation_spec(tmp_path / "spec.json")
    with pytest.raises(ValidationError, match="extra"):
        MutationSpec.model_validate({**SPEC, "bogus": 1})
    with pytest.raises(ValidationError):
        MutationSpec.model_validate({"scene_params": {"goal": {"type": "gaussian", "mean": 0}}})
    with pytest.raises(ValidationError, match="same non-zero length"):
        MutationSpec.model_validate(
            {"scene_params": {"goal": {"type": "uniform", "low": [0, 0], "high": [1]}}}
        )
    with pytest.raises(ValidationError, match="low must be <= high"):
        MutationSpec.model_validate(
            {"scene_params": {"x": {"type": "uniform", "low": 2, "high": 1}}}
        )
    with pytest.raises(ValidationError, match="name_prefix"):
        MutationSpec.model_validate({"name_prefix": "../escape"})
    with pytest.raises(ValidationError, match="count"):
        MutationSpec.model_validate({"count": 0})
    with pytest.raises(ValidationError, match="duplicates"):
        MutationSpec.model_validate({"world_seeds": [1, 1]})


def test_distributions_sample_within_bounds_and_keep_types() -> None:
    rng = random.Random(0)
    spec = MutationSpec.model_validate(
        {
            "scene_params": {
                "a": {"type": "uniform", "low": [0.0, 1.0], "high": [0.5, 2.0]},
                "b": {"type": "normal", "mean": 0.0, "std": 10.0, "clip_min": -1, "clip_max": 1},
                "c": {"type": "randint", "low": 3, "high": 4},
                "d": {"type": "scale", "low": 2.0, "high": 2.0},
                "e": {"type": "offset", "low": [1, -1], "high": [1, -1]},
                "f": {"type": "set", "value": {"k": [1, 2]}},
                "g": {"type": "choice", "values": ["x"]},
            }
        }
    )
    p = spec.scene_params
    for _ in range(50):
        a = sample(p["a"], None, rng, "a")
        assert 0.0 <= a[0] <= 0.5 and 1.0 <= a[1] <= 2.0
        assert -1 <= sample(p["b"], None, rng, "b") <= 1
        assert sample(p["c"], None, rng, "c") in (3, 4)
    assert sample(p["d"], 100, rng, "d") == 200 and isinstance(sample(p["d"], 100, rng, "d"), int)
    assert sample(p["d"], [0.5, 1], rng, "d") == [1.0, 2]
    assert sample(p["e"], [0.25, 3], rng, "e") == [1.25, 2]
    assert sample(p["f"], None, rng, "f") == {"k": [1, 2]}
    assert sample(p["g"], None, rng, "g") == "x"
    with pytest.raises(GenerateError, match="not a number"):
        sample(p["d"], "text", rng, "d")


def test_dotted_paths_create_and_index() -> None:
    scene: dict = {"objects": [{"pose": [0, 0, 0]}]}
    set_path(scene, "physics.friction", 0.4)
    set_path(scene, "objects.0.pose", [1, 2, 3])
    assert scene == {"objects": [{"pose": [1, 2, 3]}], "physics": {"friction": 0.4}}
    assert get_path(scene, "objects.0.pose") == [1, 2, 3]
    assert get_path(scene, "physics.friction") == 0.4
    with pytest.raises(GenerateError, match="not a mapping"):
        set_path(scene, "physics.friction.x", 1)


def test_variant_rng_seeds_are_stable() -> None:
    assert variant_rng_seed(7, 0) == variant_rng_seed(7, 0)
    assert len({variant_rng_seed(7, i) for i in range(20)}) == 20
    assert variant_rng_seed(7, 0) != variant_rng_seed(8, 0)


# --------------------------------------------------------------------------- generation


def test_mutate_box_push_three_variants(tmp_path: Path) -> None:
    before = _tree(BOX_PUSH)
    out = tmp_path / "variants"
    result = mutate_task(BOX_PUSH, _spec(), out)
    assert _tree(BOX_PUSH) == before  # The base task is never written.
    assert result.ok and result.count == 3 and len(result.variants) == 3
    base_lock = load_task(BOX_PUSH)[1].engine_lock
    locks = {v.engine_lock for v in result.variants}
    assert len(locks) == 3 and base_lock not in locks

    base_scene = yaml.safe_load((BOX_PUSH / "world" / "scene.yaml").read_text())
    for i, v in enumerate(result.variants):
        task = Path(v.path)
        assert task.name == f"custom-box-push-var-{i:03d}" and v.lint_ok is True
        assert v.task_name == f"chamber/custom-box-push-var-{i:03d}"
        config, meta, _ = load_task(task)
        assert config.task.name == v.task_name and meta.engine_lock == v.engine_lock
        assert meta.source.model_dump() == {
            "benchmark": "chamber-examples",
            "upstream_ref": f"chamber/custom-box-push@{base_lock}",
            "task": v.variant_id,
            "converter": CONVERTER,
        }
        # Regenerated files are fresh; author files are copied; no build caches leak in.
        assert (task / "environment" / "docker-compose.yaml").is_file()
        assert (task / ".chamber" / "runtime_spec.json").is_file()
        assert (task / "world" / "world.py").read_bytes() == (
            BOX_PUSH / "world" / "world.py"
        ).read_bytes()
        assert (task / "solution" / "solve.sh").is_file() and (task / "instruction.md").is_file()
        assert lint_task(task).findings == []

        scene = yaml.safe_load((task / "world" / "scene.yaml").read_text())
        assert scene["pusher_half"] == base_scene["pusher_half"]  # Untouched keys survive.
        for key, value in v.applied_overrides.items():
            assert scene[key] == value
        assert 0.65 <= scene["goal"][0] <= 0.85 and 0.3 <= scene["goal"][1] <= 0.7
        assert 0.8 * 0.05 - 1e-9 <= scene["goal_tol"] <= 1.2 * 0.05 + 1e-9
        assert scene["box_half"] in (0.05, 0.06, 0.07) and scene["max_step"] >= 0.02
        assert isinstance(scene["image_px"], int) and 96 <= scene["image_px"] <= 104

        prov = json.loads((task / "world" / PERTURBATION_NAME).read_text())
        assert prov["base_task_name"] == "chamber/custom-box-push"
        assert prov["base_engine_lock"] == base_lock
        assert prov["mutation_spec_sha256"] == result.mutation_spec_sha256
        assert prov["variant_index"] == i and prov["rng_seed"] == variant_rng_seed(7, i)
        assert prov["applied_overrides"] == v.applied_overrides
        assert prov["tags"] == ["shifted_goal", "size_jitter"]

    manifest = json.loads((out / MANIFEST_NAME).read_text())
    assert manifest["format"] == "chamber.mutation_manifest/0.1"
    assert [m["engine_lock"] for m in manifest["variants"]] == [
        v.engine_lock for v in result.variants
    ]
    assert all(m["lint_ok"] for m in manifest["variants"])


def test_mutation_is_deterministic(tmp_path: Path) -> None:
    a = mutate_task(BOX_PUSH, _spec(), tmp_path / "a", lint=False)
    b = mutate_task(BOX_PUSH, _spec(), tmp_path / "b", lint=False)
    assert [v.applied_overrides for v in a.variants] == [v.applied_overrides for v in b.variants]
    assert [v.engine_lock for v in a.variants] == [v.engine_lock for v in b.variants]
    for va, vb in zip(a.variants, b.variants, strict=True):
        assert _tree(Path(va.path)) == _tree(Path(vb.path))
    c = mutate_task(BOX_PUSH, _spec(), tmp_path / "c", seed=8, count=2, lint=False)
    assert c.count == 2 and c.seed == 8
    assert c.variants[0].applied_overrides != a.variants[0].applied_overrides
    assert c.mutation_spec_sha256 != a.mutation_spec_sha256


def test_task_overrides_and_fault_injection(tmp_path: Path) -> None:
    spec = MutationSpec.model_validate(
        {
            "count": 1,
            "name_prefix": "reach-hard",
            "world_seeds": [11, 12],
            "max_steps": 30,
            "record_steps": True,
            "fault_injection": {"actuator_noise_std": 0.1},
            "scene_params": {"grid_size": {"type": "randint", "low": 6, "high": 7}},
        }
    )
    result = mutate_task(DUMMY, spec, tmp_path / "out", build=True, lint=True)
    task = Path(result.variants[0].path)
    assert task.name == "reach-hard-000"
    _, meta, _ = load_task(task)
    assert meta.world.seeds.allowed == [11, 12] and meta.world.seeds.default == 11
    assert meta.world.max_steps == 30 and meta.capture.record_steps is True
    scene = yaml.safe_load((task / "world" / "scene.yaml").read_text())
    assert scene["grid_size"] in (6, 7) and scene["cell_px"] == 16
    assert scene["fault_injection"] == {"actuator_noise_std": 0.1}


def test_mutate_rejects_bad_inputs(tmp_path: Path) -> None:
    with pytest.raises(GenerateError, match="no task.toml"):
        mutate_task(tmp_path, _spec(), tmp_path / "out")
    with pytest.raises(GenerateError, match="inside the base task"):
        mutate_task(BOX_PUSH, _spec(), BOX_PUSH / "variants")
    missing = MutationSpec.model_validate(
        {"scene_params": {"physics.friction": {"type": "scale", "low": 0.5, "high": 1.0}}}
    )
    with pytest.raises(GenerateError, match="no value to perturb"):
        mutate_task(BOX_PUSH, missing, tmp_path / "m", build=False, lint=False)
    out = tmp_path / "again"
    mutate_task(BOX_PUSH, _spec(count=1), out, lint=False)
    with pytest.raises(GenerateError, match="already exists"):
        mutate_task(BOX_PUSH, _spec(count=1), out, lint=False)
    again = mutate_task(BOX_PUSH, _spec(count=1), out, lint=False, force=True)
    assert again.variants[0].built


def test_lint_failure_is_reported_after_the_manifest(tmp_path: Path) -> None:
    # A scene value naming a host path trips chamber/no-host-paths.
    spec = _spec(count=1, scene_params={"note": {"type": "set", "value": "/Users/me/mesh.obj"}})
    with pytest.raises(GenerateError, match="no-host-paths"):
        mutate_task(BOX_PUSH, spec, tmp_path / "out")
    manifest = json.loads((tmp_path / "out" / MANIFEST_NAME).read_text())
    assert manifest["variants"][0]["lint_ok"] is False


def test_validate_scene_gates_variants(tmp_path: Path) -> None:
    good = mutate_task(BOX_PUSH, _spec(count=1), tmp_path / "good")
    report = validate_scene(Path(good.variants[0].path), steps=3)
    assert report.passed, report.model_dump()
    # Box-push rejects unknown scene keys: the probe (not lint) catches the broken variant.
    bad_spec = _spec(count=1, fault_injection={"camera_blackout": ["top"]})
    bad = mutate_task(BOX_PUSH, bad_spec, tmp_path / "bad")
    report = validate_scene(Path(bad.variants[0].path), steps=3)
    assert not report.passed
    assert report.check("world_physics_probe").status == "fail"
    assert "unknown box-push scene key" in report.check("world_physics_probe").message


# --------------------------------------------------------------------------- closed loop


def _run_variant(task: Path, trial: Path, *, oracle: bool) -> None:
    """Run one variant's world in-process behind the real world server, as a Harbor trial."""
    from chamber.runtime.server import WorldHTTPServer

    trial.mkdir(parents=True)
    secret = ensure_trial_secret(trial)
    claim_process_secret({"CHAMBER_RECORD_SECRET": secret})
    _, meta, _ = load_task(task)
    seed = meta.world.seeds.default
    world, _ = load_task_world(task, seed=seed, artifacts_dir=trial / "artifacts")
    server = WorldHTTPServer(
        world, port=0, default_seed=seed, record_steps=meta.capture.record_steps
    )
    try:
        actions = [[1.0, 0.0]] * 8 if oracle else [[0.0, 0.0]] * 3
        server.dispatch("POST", "/act", {"tool": "step_chunk", "args": {"actions": actions}})
        server.dispatch("POST", "/act", {"tool": "hold", "hold_seconds": 0.2})
        server.dispatch("POST", "/finish", {})
    finally:
        server.server_close()
        reset_process_secret()
        reset_session()
    record = json.loads((trial / "artifacts" / "episode_record.json").read_text())
    reward = float(record["metrics"]["success"])
    (trial / "verifier").mkdir()
    (trial / "verifier" / "reward.json").write_text(json.dumps({"success": reward}))
    name = tomllib.loads((task / "task.toml").read_text())["task"]["name"]
    result = {
        "trial_name": trial.name,
        "task_name": name,
        "config": {"task": {"path": str(task)}},
        "agent_info": {"name": "probe", "version": "1.0", "model_info": None},
        "verifier_result": {"rewards": {"success": reward}},
        "exception_info": None,
    }
    (trial / "result.json").write_text(json.dumps(result))


def test_record_steps_variants_export_with_chamber_pack(tmp_path: Path) -> None:
    from chamber.trajectories.cli import inspect_pack
    from chamber.trajectories.collector import export_pack

    variants = tmp_path / "variants"
    result = mutate_task(BOX_PUSH, _spec(count=2, record_steps=True), variants)
    job = tmp_path / "jobs" / "mutated"
    job.mkdir(parents=True)
    (job / "result.json").write_text(json.dumps({"id": "job", "n_total_trials": 2}))
    for i, v in enumerate(result.variants):
        task = Path(v.path)
        assert load_task(task)[1].capture.record_steps is True
        _run_variant(task, job / f"{v.variant_id}__t{i}", oracle=i == 0)
        steps = job / f"{v.variant_id}__t{i}" / "artifacts" / "trajectory" / "steps.jsonl"
        assert len(steps.read_text().splitlines()) == 2  # step_chunk + hold, all recorded.

    report = export_pack([job], tmp_path / "pack", task_dirs=[variants], video="image")
    assert report["counts"]["collected"]["total"] == 2
    assert report["counts"]["exported"]["total"] == 2
    assert report["formats"]["lerobot-v3"]["episodes"] == 2
    assert report["formats"]["lerobot-v3"]["frames"] > 0
    summary = inspect_pack(tmp_path / "pack")
    assert summary["integrity_ok"], summary["integrity_problems"]
    assert set(summary["tasks"]) == {v.task_name for v in result.variants}
    episodes = [
        json.loads(line) for line in (tmp_path / "pack" / "dataset.jsonl").read_text().splitlines()
    ]
    assert sorted(e["task_id"] for e in episodes) == sorted(v.task_name for v in result.variants)


# --------------------------------------------------------------------------- CLI


def test_cli_mutate_json(tmp_path: Path) -> None:
    spec = tmp_path / "spec.yaml"
    spec.write_text(yaml.safe_dump({**SPEC, "count": 5}))
    runner = CliRunner()
    out = tmp_path / "out"
    res = runner.invoke(
        generate_app,
        ["mutate", str(BOX_PUSH), "--spec", str(spec), "--out", str(out), "--count", "1", "--json"],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["count"] == 1 and data["variants"][0]["lint_ok"] is True
    res = runner.invoke(
        generate_app, ["mutate", str(BOX_PUSH), "--spec", str(spec), "--out", str(out)]
    )
    assert res.exit_code == 1 and "already exists" in res.output
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"scene_params": {"x": {"type": "nope"}}}))
    res = runner.invoke(generate_app, ["mutate", str(BOX_PUSH), "-s", str(bad), "-o", str(out)])
    assert res.exit_code == 2 and "invalid mutation spec" in res.output
