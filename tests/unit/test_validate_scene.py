"""`chamber validate-scene`: the physical / visual sanity gate over Chamber tasks."""

import base64
import json
import math
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from chamber.generate.cli import generate_app, validate_scene_command
from chamber.generate.mutate import MutationSpec, mutate_task
from chamber.generate.real2sim import compile_scene_bundle
from chamber.generate.validate import (
    CHECK_NAMES,
    UNAVAILABLE,
    aabb_penetration,
    image_stats,
    object_aabb,
    validate_scene,
)
from chamber.runtime.png import encode_png
from chamber.runtime.signing import reset_process_secret
from chamber.sdk.track import reset_session

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "examples"


@pytest.fixture(autouse=True)
def _clean():
    reset_session()
    reset_process_secret()
    yield
    reset_session()
    reset_process_secret()


def _tree(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }


def _manifest(**update) -> dict:
    data = {
        "task_name": "real2sim/table-block",
        "description": "Push the block onto the target.",
        "instruction": "Push the orange block onto the green target, then finish.",
        "engine": "dummy@0.1",
        "provenance": {"input_type": "blender", "pipeline": "blender-mcp"},
        "cameras": [
            {
                "name": "top",
                "width": 64,
                "height": 64,
                "position": [0.5, 0.5, 2.0],
                "look_at": [0.5, 0.5, 0.0],
            }
        ],
        "objects": [
            {
                "name": "table",
                "pose": [0.5, 0.5, 0.2],
                "bounds_xyz": [1.0, 1.0, 0.4],
                "static": True,
            },
            {
                "name": "block",
                "pose": [0.3, 0.5, 0.45],
                "bounds_xyz": [0.1, 0.1, 0.1],
                "mass_kg": 0.5,
                "friction": 0.4,
            },
        ],
        "verify": {"goal_object": "block", "target_pos": [0.7, 0.5], "tolerance_m": 0.05},
    }
    return data | update


def _compile(tmp_path: Path, name: str, manifest: dict, files: dict[str, str] | None = None):
    bundle = tmp_path / f"{name}-bundle"
    bundle.mkdir(parents=True)
    for rel, text in (files or {}).items():
        (bundle / rel).parent.mkdir(parents=True, exist_ok=True)
        (bundle / rel).write_text(text)
    (bundle / "bundle.yaml").write_text(yaml.safe_dump(manifest))
    out = tmp_path / name
    compile_scene_bundle(bundle / "bundle.yaml", out)
    return out


def _statuses(report) -> dict[str, str]:
    return {c.name: c.status for c in report.checks}


# --------------------------------------------------------------------------- examples


@pytest.mark.parametrize("example", ["custom-box-push", "dummy-reach"])
def test_examples_pass_with_live_probe_and_cameras(example: str) -> None:
    task = EXAMPLES / example
    before = _tree(task)
    report = validate_scene(task)
    assert _tree(task) == before  # Validation never writes into the task.
    assert report.passed, report.model_dump()
    assert [c.name for c in report.checks] == list(CHECK_NAMES)
    assert report.summary == {"pass": 5, "warn": 0, "fail": 0}
    probe = report.check("world_physics_probe")
    assert probe.details["steps_taken"] == 10 and probe.details["state_dim"] > 0
    cams = report.check("camera_render_sanity").details
    for stats in (cams["reset"]["top"], cams["final"]["top"]):
        assert stats["unique_colors"] > 2 and stats["std"] > 0
    assert report.task_name == f"chamber/{example}"


def test_build_task_and_unavailable_engine_do_not_fail() -> None:
    report = validate_scene(REPO / "benchmarks" / "chamber-blender" / "scene-stack")
    assert report.passed and _statuses(report)["world_physics_probe"] == "pass"
    # A zero-pack chamber/0.4 world: the engine's default (native) adapter, graded by
    # `verify_runner`. Without the engine on this host: a warning, never a crash.
    report = validate_scene(REPO / "benchmarks" / "maniskill3" / "pick-cube")
    assert report.passed
    assert _statuses(report)["verify_module"] == "pass"
    probe = report.check("world_physics_probe")
    if probe.status == "warn":
        assert UNAVAILABLE in probe.message


def test_no_probe_skips_the_world() -> None:
    report = validate_scene(EXAMPLES / "custom-box-push", run_world_probe=False)
    assert report.passed and _statuses(report)["world_physics_probe"] == "warn"


# --------------------------------------------------------------------------- geometry


def test_aabb_helpers() -> None:
    a = object_aabb([0, 0, 0], [1, 1, 1])
    assert a == ([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5])
    assert aabb_penetration(a, object_aabb([0.9, 0, 0], [1, 1, 1])) == pytest.approx(0.1)
    assert aabb_penetration(a, object_aabb([1.0, 0, 0], [1, 1, 1])) == 0.0  # Touching.
    # A 45 degree yaw grows the xy half extent to sqrt(2)/2; 90 degrees keeps it at 0.5.
    q45 = [0, 0, math.sin(math.pi / 8), math.cos(math.pi / 8)]
    lo, hi = object_aabb([0, 0, 0, *q45], [1, 1, 1])
    assert hi[0] == pytest.approx(2**-0.5) and lo[1] == pytest.approx(-(2**-0.5))
    assert hi[2] == pytest.approx(0.5)
    q90 = [0, 0, 2**-0.5, 2**-0.5]
    assert object_aabb([0, 0, 0, *q90], [2, 1, 1])[1][:2] == pytest.approx([0.5, 1.0])


def test_initial_interpenetration_fails(tmp_path: Path) -> None:
    data = _manifest()
    data["objects"].append(
        {"name": "intruder", "pose": [0.33, 0.52, 0.45], "bounds_xyz": [0.1, 0.1, 0.1]}
    )
    task = _compile(tmp_path, "overlap", data)  # Builds and lints: only the gate sees it.
    report = validate_scene(task, steps=2)
    geo = report.check("scene_geometry_sanity")
    assert not report.passed and geo.status == "fail"
    assert geo.details["interpenetrations"] == [{"a": "block", "b": "intruder", "depth_m": 0.07}]
    assert _statuses(report)["format_and_lint"] == "pass"


def test_non_finite_and_bad_physics_parameters_fail(tmp_path: Path) -> None:
    task = _compile(tmp_path, "nan", _manifest())
    scene_path = task / "world" / "scene.yaml"
    scene = yaml.safe_load(scene_path.read_text())
    scene["objects"][1]["mass_kg"] = -2.0
    scene["objects"][1]["friction"] = -0.1
    scene["physics"]["friction"] = float("nan")
    scene_path.write_text(yaml.safe_dump(scene))
    geo = validate_scene(task, run_world_probe=False).check("scene_geometry_sanity")
    assert geo.status == "fail"
    for needle in ("non-finite", "mass -2.0", "friction -0.1"):
        assert needle in geo.message


# --------------------------------------------------------------------------- physics probe

BAD_WORLD = """
import base64

from chamber.runtime.png import encode_png
from chamber.runtime.world import CameraSpec, EpisodeRecord, Observation, ToolSpec, WorldSpec

MODE = "{mode}"


class BadWorld:
    def __init__(self, *, seed=0, max_steps=50, blind=True, artifacts_dir=None):
        self.max_steps = max_steps
        self.reset(seed)

    @classmethod
    def from_config(cls, config, **kwargs):
        return cls(**kwargs)

    def spec(self):
        return WorldSpec(
            world_id="bad", task_text="t", max_steps=self.max_steps,
            cameras=[CameraSpec(name="top", width=8, height=8)],
            action_schema={{"dim": 2}}, tools=[ToolSpec(name="step")],
        )

    def reset(self, seed):
        self.seed, self.step, self.x = seed, 0, 1.0
        return self.observe()

    def observe(self, req=None):
        png = encode_png(8, 8, bytes((i * 37) % 256 for i in range(192)), channels=3)
        return Observation(
            step=self.step, sim_time_s=0.1 * self.step,
            images_png_b64={{"top": base64.b64encode(png).decode()}}, proprio={{"x": [self.x]}},
        )

    def act(self, action):
        assert action.args == {{"action": [0.0, 0.0]}}  # The probe's neutral action.
        self.step += 1
        if MODE == "nan" and self.step == 3:
            self.x = float("nan")
        elif MODE == "explode":
            self.x *= 1000.0
        elif MODE == "raise" and self.step == 2:
            raise RuntimeError("solver diverged")
        return self.observe()

    def finish(self):
        return EpisodeRecord(
            world_id="bad", seed=self.seed, total_steps=self.step, sim_time_s=0.0,
            finished=True, metrics={{"success": 0.0}},
        )
"""


def _bad_world(tmp_path: Path, mode: str) -> Path:
    data = _manifest(world_entry="world/bad.py:BadWorld", world_code_path="bad.py")
    return _compile(tmp_path, mode, data, {"bad.py": BAD_WORLD.format(mode=mode)})


def test_well_behaved_custom_world_passes(tmp_path: Path) -> None:
    assert validate_scene(_bad_world(tmp_path, "fine"), steps=5).passed


@pytest.mark.parametrize(
    ("mode", "needle"),
    [
        ("nan", "step 3: NaN / Inf in ['proprio.x.0'"),
        ("explode", "physics explosion"),
        ("raise", "unhandled RuntimeError: solver diverged"),
    ],
)
def test_nan_exploding_and_crashing_worlds_fail(tmp_path: Path, mode: str, needle: str) -> None:
    report = validate_scene(_bad_world(tmp_path, mode), steps=6)
    probe = report.check("world_physics_probe")
    assert not report.passed and probe.status == "fail"
    assert needle in probe.message
    assert _statuses(report)["format_and_lint"] == "pass"


def test_solved_at_reset_warns(tmp_path: Path) -> None:
    data = _manifest()
    data["verify"]["target_pos"] = [0.3, 0.5]  # The block already sits on the target.
    report = validate_scene(_compile(tmp_path, "solved", data), steps=2)
    probe = report.check("world_physics_probe")
    assert report.passed and probe.status == "warn" and "solved at reset" in probe.message


# --------------------------------------------------------------------------- cameras


def test_image_stats_detects_constant_frames() -> None:
    black = base64.b64encode(encode_png(4, 3, bytes(36), channels=3)).decode()
    assert image_stats(black) == {
        "width": 4,
        "height": 3,
        "channels": 3,
        "unique_colors": 1,
        "std": 0.0,
        "mean": 0.0,
    }
    pixels = bytes([200, 10, 10] * 6 + [10, 10, 200] * 6)
    varied = base64.b64encode(encode_png(4, 3, pixels, channels=3)).decode()
    assert image_stats(varied)["unique_colors"] == 2


def test_black_camera_fails(tmp_path: Path) -> None:
    """A fault-injected (perturbed) variant whose `top` lens is blacked out is caught."""
    data = _manifest()
    data["cameras"].append(
        {
            "name": "side",
            "width": 48,
            "height": 32,
            "position": [0.5, -1.0, 0.6],
            "look_at": [0.5, 0.5, 0.45],
        }
    )
    base = _compile(tmp_path, "cams", data)
    assert validate_scene(base, steps=2).passed
    spec = MutationSpec.model_validate(
        {"count": 1, "fault_injection": {"camera_blackout": ["top"]}}
    )
    variant = Path(mutate_task(base, spec, tmp_path / "faulty").variants[0].path)
    report = validate_scene(variant, steps=2)
    cams = report.check("camera_render_sanity")
    assert not report.passed and cams.status == "fail"
    assert "camera 'top' renders a constant image" in cams.message
    assert "'side'" not in cams.message
    assert _statuses(report)["world_physics_probe"] == "pass"


# --------------------------------------------------------------------------- verifier

GOOD_GRADE = "def grade(artifacts):\n    return {'success': 0.0}, 'no record'\n"


@pytest.mark.parametrize(
    ("checks", "needle"),
    [
        (None, "does not exist"),
        ("def grade(artifacts:\n", "does not parse"),
        ("def score(artifacts):\n    return 0.0\n", "defines no top-level grade / evaluate"),
        ("import json\nraise SystemExit(3)\n" + GOOD_GRADE, "raised on import"),
        (
            "def grade(artifacts):\n    raise KeyError('metrics')\n",
            "raised on import or on an empty",
        ),
        ("def evaluate(artifacts):\n    return {'success': 1.0}\n", "awards reward [1.0]"),
    ],
)
def test_broken_verifiers_fail(tmp_path: Path, checks: str | None, needle: str) -> None:
    task = _compile(tmp_path, "verify", _manifest())
    path = task / "verify" / "checks.py"
    if checks is None:
        path.unlink()
    else:
        path.write_text(checks)
    report = validate_scene(task, run_world_probe=False)
    check = report.check("verify_module")
    assert not report.passed and check.status == "fail"
    assert needle in check.message


def test_minimal_verifier_passes(tmp_path: Path) -> None:
    task = _compile(tmp_path, "verify-ok", _manifest())
    (task / "verify" / "checks.py").write_text(GOOD_GRADE)
    assert validate_scene(task, run_world_probe=False).check("verify_module").status == "pass"


# --------------------------------------------------------------------------- CLI


def test_cli_exit_codes_and_json(tmp_path: Path) -> None:
    import typer

    app = typer.Typer()
    app.command("validate-scene")(validate_scene_command)
    app.command("noop")(lambda: None)  # Keep `validate-scene` a named subcommand.
    runner = CliRunner()
    res = runner.invoke(app, ["validate-scene", str(EXAMPLES / "dummy-reach"), "--json"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["passed"] is True

    data = _manifest()
    data["objects"].append({"name": "ghost", "pose": [0.3, 0.5, 0.45], "bounds_xyz": [0.1] * 3})
    bad = _compile(tmp_path, "bad", data)
    res = runner.invoke(generate_app, ["validate", str(bad), "--no-probe"])
    assert res.exit_code == 1 and "[FAIL] scene_geometry_sanity" in res.output
    res = runner.invoke(generate_app, ["validate", str(tmp_path / "missing")])
    assert res.exit_code == 2
