"""Wave C1: the MuJoCo benchmark family as zero-pack chamber/0.4 suites.

`benchmarks/libero-spatial`, `benchmarks/metaworld` and `benchmarks/robocasa` hold pure
native tasks (no pack, no `entry`, no `engine_lock`, no `verify/checks.py`, no generated
dirs). Each task is staged, served by `mujoco@3.2`'s default `MujocoNativeWorld` (here on
the deterministic reference backend) and graded by `chamber.runtime.verify_runner`:

* the task's own `solution/solve.sh`, run against `world_main`, scores 1.0 on every reward
  key; a no-op episode scores 0.0 on every key;
* RoboCasa's Tier-1 `triggers:` fire and its `stages:` are reached in their declared order;
* the converters regenerate every suite byte for byte.
"""

import importlib.util
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from chamber.cli.main import app
from chamber.engines.mujoco.native import MujocoNativeWorld
from chamber.format.build import load_runtime_spec, verify_env
from chamber.format.stage import stage_task
from chamber.runtime import verify_runner as vr
from chamber.runtime import world_main
from chamber.sdk.config import WorldConfig
from chamber.sdk.record import SECRET_ENV, claim_process_secret, reset_process_secret
from chamber.sdk.world import Action
from chamber.spec.engines import ENGINES
from chamber.spec.wire import TASK_WORLD_DIR
from converters import get

REPO = Path(__file__).resolve().parents[2]
BENCHMARKS = REPO / "benchmarks"
SECRET = "wave-c1-test-secret"
SUITES = {"libero-spatial": "libero", "metaworld": "metaworld", "robocasa": "robocasa"}
TASKS = {
    "libero-spatial/spatial-0": ("franka_panda", "osc_pose"),
    "libero-spatial/spatial-1": ("franka_panda", "osc_pose"),
    "metaworld/reach": ("sawyer", "osc_position"),
    "metaworld/button-press": ("sawyer", "osc_position"),
    "robocasa/microwave-thawing": ("panda_omron", "mobile_ee"),
    "robocasa/prepare-coffee": ("panda_omron", "mobile_ee"),
}
TIER1 = ("robocasa/microwave-thawing", "robocasa/prepare-coffee")
# The reference backend runs when MuJoCo is not installed (this Mac / CPU CI).
REFERENCE_ONLY = pytest.mark.skipif(
    importlib.util.find_spec("mujoco") is not None,
    reason="the oracle subprocess runs on the reference backend (mujoco is installed)",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in (SECRET_ENV, "CHAMBER_TRACKS", "CHAMBER_TASK_WORLD_DIR"):
        monkeypatch.delenv(key, raising=False)
    reset_process_secret()
    yield
    reset_process_secret()


def _meta(task: str) -> dict:
    return tomllib.loads((BENCHMARKS / task / "task.toml").read_text())["metadata"]["chamber"]


def _scene(task: str) -> dict:
    return yaml.safe_load((BENCHMARKS / task / "world" / "scene.yaml").read_text())


def _reward_keys(task: str) -> list[str]:
    return _meta(task)["verify"]["reward_keys"]


class Staged:
    """A staged benchmark task: its runtime spec, world config and verifier."""

    def __init__(self, task: str, tmp: Path) -> None:
        self.tmp = tmp
        self.path = stage_task(BENCHMARKS / task, tmp / "cache")
        self.spec, _ = load_runtime_spec(self.path)
        self.config = json.loads(self.spec.process("world").env["CHAMBER_WORLD_CONFIG"])
        self.config["scene_config"] = self.config["scene_config"].replace(
            TASK_WORLD_DIR, str(self.path / "world")
        )
        self.artifacts = tmp / "artifacts"

    def grade(self, monkeypatch) -> tuple[dict, dict]:
        verifier = self.tmp / "verifier"
        env = {
            k: v.replace("/tests", str(self.path / "tests")).replace(
                "/logs/verifier", str(verifier)
            )
            for k, v in verify_env(self.spec).items()
        }
        env |= {"CHAMBER_ARTIFACTS_DIR": str(self.artifacts), SECRET_ENV: SECRET}
        monkeypatch.setenv(SECRET_ENV, SECRET)
        rewards = vr.run(env)
        return rewards, json.loads((verifier / "details.json").read_text())

    def world(self, monkeypatch):
        monkeypatch.setenv(SECRET_ENV, SECRET)
        monkeypatch.setenv("CHAMBER_TASK_WORLD_DIR", str(self.path / "world"))
        monkeypatch.setattr(MujocoNativeWorld, "native_module", None)  # reference backend
        claim_process_secret()
        cls = world_main.load_adapter_class(
            self.config["entry"], {**os.environ, "CHAMBER_ENGINE": self.spec.engine_id}
        )
        return cls.from_config(
            WorldConfig.from_mapping(self.config),
            seed=0,
            max_steps=self.spec.world.max_steps,
            blind=True,
            artifacts_dir=str(self.artifacts),
        )

    def run_oracle(self) -> subprocess.CompletedProcess:
        """`world_main` serving the staged task, driven by the task's own solve.sh."""
        env = {
            **os.environ,
            "CHAMBER_WORLD_CONFIG": json.dumps(self.config),
            "CHAMBER_TASK_WORLD_DIR": str(self.path / "world"),
            "CHAMBER_ENGINE": self.spec.engine_id,
            "CHAMBER_MAX_STEPS": str(self.spec.world.max_steps),
            "CHAMBER_ARTIFACTS_DIR": str(self.artifacts),
            SECRET_ENV: SECRET,
            "PYTHONSAFEPATH": "1",
        }
        proc = subprocess.Popen(
            [sys.executable, "-m", "chamber.runtime.world_main", "--gl", "none", "--port", "0"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            cwd="/",
        )
        try:
            line = proc.stdout.readline()
            assert "port=" in line, proc.stderr.read() if proc.poll() is not None else line
            port = line.strip().split("port=")[1]
            path = f"{Path(sys.executable).parent}:{os.environ['PATH']}"
            run = subprocess.run(
                ["bash", str(self.path / "solution" / "solve.sh")],
                env={**os.environ, "CHAMBER_WORLD_PORT": port, "PATH": path},
                capture_output=True,
                text=True,
                timeout=300,
            )
        finally:
            proc.terminate()
            _, err = proc.communicate(timeout=10)
        assert run.returncode == 0, run.stderr
        assert "adapter=chamber.engines.mujoco.native:MujocoNativeWorld" in err
        return run


# --------------------------------------------------------------------------- layout


def test_suites_hold_exactly_the_six_tasks_and_no_generated_files() -> None:
    found = sorted(
        str(p.parent.relative_to(BENCHMARKS))
        for suite in SUITES
        for p in (BENCHMARKS / suite).glob("*/task.toml")
    )
    assert found == sorted(TASKS)
    for suite in SUITES:
        files = sorted(
            str(p.relative_to(BENCHMARKS / suite))
            for p in (BENCHMARKS / suite).rglob("*")
            if p.is_file()
        )
        tasks = [t.split("/")[1] for t in TASKS if t.startswith(f"{suite}/")]
        assert files == sorted(
            ["dataset.toml"]
            + [
                f"{t}/{rel}"
                for t in tasks
                for rel in ("instruction.md", "solution/solve.sh", "task.toml", "world/scene.yaml")
            ]
        ), suite
        for generated in ("environment", "tests", ".chamber", "verify"):
            assert not list((BENCHMARKS / suite).glob(f"*/{generated}")), (suite, generated)
    for gone in ("chamber-libero", "chamber-metaworld", "chamber-robocasa"):
        assert not (REPO / "packs" / gone).exists()
    for gone in (
        "libero-spatial-0",
        "libero-spatial-1",
        "metaworld-reach",
        "metaworld-button-press",
        "robocasa-microwave-thawing",
        "robocasa-prepare-coffee",
    ):
        assert not (REPO / "examples" / gone).exists()


@pytest.mark.parametrize("task", sorted(TASKS))
def test_task_toml_is_concise_native_04(task: str) -> None:
    text = (BENCHMARKS / task / "task.toml").read_text()
    assert 18 <= len(text.splitlines()) <= 30, len(text.splitlines())
    for forbidden in ("packs", "entry", "engine_lock", "network_mode", "pack:"):
        assert forbidden not in text, forbidden
    meta = _meta(task)
    robot, controller = TASKS[task]
    assert meta["format"] == "chamber/0.4" and meta["kind"] == "world"
    assert meta["engine"] == "mujoco@3.2"
    assert (meta["robot"], meta["controller"]) == (robot, controller)
    assert meta["observe"]["image_hw"] == [256, 256]
    if task.startswith("libero-spatial/"):
        assert meta["observe"]["cameras"] == ["agentview", "robot0_eye_in_hand"]
    assert (BENCHMARKS / task / "solution" / "solve.sh").stat().st_mode & 0o111


@pytest.mark.parametrize("task", sorted(TASKS))
def test_scene_is_declarative_and_reward_keys_match_it(task: str) -> None:
    scene = _scene(task)
    assert "success" in scene and "robot" not in scene and "controller" not in scene
    stages = [s["name"] for s in scene.get("stages") or []]
    assert _reward_keys(task) == ["success", *stages]
    if task in TIER1:
        assert scene["triggers"] and len(stages) >= 3 and scene["joints"]
    else:
        assert "triggers" not in scene


@pytest.mark.parametrize("suite", sorted(SUITES))
def test_dataset_toml(suite: str) -> None:
    data = tomllib.loads((BENCHMARKS / suite / "dataset.toml").read_text())["dataset"]
    assert data["name"] == suite and data["kind"] == "world"
    assert data["engines"] == ["mujoco@3.2"] and data["tasks"] == ["*"]


def test_tasks_check_reports_zero_findings() -> None:
    from typer.testing import CliRunner

    paths = [str(BENCHMARKS / t) for t in sorted(TASKS)]
    result = CliRunner().invoke(app, ["tasks", "check", *paths])
    assert result.exit_code == 0, result.output
    assert "0 finding(s) in 6 task(s)" in result.output


# --------------------------------------------------------------------------- staging


@pytest.mark.parametrize("task", sorted(TASKS))
def test_staging_uses_the_native_world_and_leaves_the_source_untouched(
    task: str, tmp_path: Path
) -> None:
    before = sorted(p.relative_to(BENCHMARKS / task) for p in (BENCHMARKS / task).rglob("*"))
    staged = Staged(task, tmp_path)
    assert staged.config["entry"] == ENGINES["mujoco@3.2"].default_adapter
    robot, controller = TASKS[task]
    assert (staged.config["robot"], staged.config["controller"]) == (robot, controller)
    for generated in ("environment", "tests"):
        assert (staged.path / generated).is_dir()
    after = sorted(p.relative_to(BENCHMARKS / task) for p in (BENCHMARKS / task).rglob("*"))
    assert after == before


# --------------------------------------------------------------------------- grading


@REFERENCE_ONLY
@pytest.mark.parametrize("task", sorted(TASKS))
def test_oracle_solve_sh_scores_one_on_every_key(task: str, tmp_path: Path, monkeypatch) -> None:
    staged = Staged(task, tmp_path)
    staged.run_oracle()
    record = json.loads((staged.artifacts / "episode_record.json").read_text())
    metrics = record["metrics"]
    assert metrics["physics_backend"] == "reference" and metrics["success"] == 1.0
    rewards, details = staged.grade(monkeypatch)
    assert rewards == dict.fromkeys(_reward_keys(task), 1.0), details
    assert details["graded_by"] == "scene"


@pytest.mark.parametrize("task", sorted(TASKS))
def test_nop_scores_zero_on_every_key(task: str, tmp_path: Path, monkeypatch) -> None:
    staged = Staged(task, tmp_path)
    world = staged.world(monkeypatch)
    assert type(world).__name__ == "MujocoNativeWorld" and world.backend.name == "reference"
    world.act(Action(tool="step", args={"action": [0.0] * world.action_dim, "repeat": 5}))
    world.finish()
    rewards, _ = staged.grade(monkeypatch)
    assert rewards == dict.fromkeys(_reward_keys(task), 0.0)


@pytest.mark.parametrize("task", ["libero-spatial/spatial-0", "libero-spatial/spatial-1"])
def test_libero_placing_the_other_bowl_scores_zero(task: str, tmp_path: Path, monkeypatch) -> None:
    """The spatial relation matters: the other (identical) black bowl on the plate fails."""
    staged = Staged(task, tmp_path)
    world = staged.world(monkeypatch)
    objects = _scene(task)["objects"]
    src, plate = objects["black_bowl_2"]["pos"], objects["plate"]["pos"]
    dst = [plate[0], plate[1], plate[2] + 0.008 + 0.03]

    def move(target, gripper):
        for _ in range(60):
            ee = world._proprio()["robot0_eef_pos"]
            delta = [t - p for t, p in zip(target, ee, strict=True)]
            if max(abs(d) for d in delta) < 1e-4:
                return
            arm = [max(-1.0, min(1.0, d / 0.05)) for d in delta]
            world.act(Action(tool="step", args={"action": [*arm, 0.0, 0.0, 0.0, gripper]}))

    for target, gripper in (
        ((src[0], src[1], 1.1), -1.0),
        (src, -1.0),
        (src, 1.0),
        ((src[0], src[1], 1.1), 1.0),
        ((dst[0], dst[1], 1.1), 1.0),
        (dst, 1.0),
        (dst, -1.0),
        ((dst[0], dst[1], 1.1), -1.0),
    ):
        move(target, gripper)
        world.act(Action(tool="step", args={"action": [0.0] * 6 + [gripper], "repeat": 2}))
    state = world.finish().metrics["world_state"]
    assert state["bodies"]["black_bowl_2"]["pos"][:2] == pytest.approx(plate[:2])
    rewards, _ = staged.grade(monkeypatch)
    assert rewards == dict.fromkeys(_reward_keys(task), 0.0)


@REFERENCE_ONLY
@pytest.mark.parametrize("task", TIER1)
def test_tier1_triggers_fire_and_stages_are_reached_in_order(
    task: str, tmp_path: Path, monkeypatch
) -> None:
    staged = Staged(task, tmp_path)
    staged.run_oracle()
    metrics = json.loads((staged.artifacts / "episode_record.json").read_text())["metrics"]
    scene = _scene(task)
    flags = {f for t in scene["triggers"] for f in t["set_flag"]}
    assert metrics["flags"] == dict.fromkeys(sorted(flags), True)
    history = metrics["stages"]
    order = [s["name"] for s in scene["stages"]]
    assert sorted(history, key=history.get) == order
    assert len(set(history.values())) == len(order)  # each stage on its own step
    assert metrics["progress"] == 1.0
    assert metrics["first_success_step"] >= max(history.values())


def test_tier1_partial_run_earns_partial_credit(tmp_path: Path, monkeypatch) -> None:
    """Opening the microwave door only reaches the first stage (and no success)."""
    staged = Staged("robocasa/microwave-thawing", tmp_path)
    world = staged.world(monkeypatch)

    def ee():
        return world._proprio()["robot0_eef_pos"]

    def move(target, base_x=None):
        for _ in range(80):
            if base_x is not None:
                dx = base_x - world._proprio()["robot0_base_pose"][0]
                if abs(dx) < 1e-4:
                    return
                action = [0.0] * 6 + [-1.0, max(-1.0, min(1.0, dx / 0.025)), 0, 0, 0, 1.0]
            else:
                delta = [t - p for t, p in zip(target, ee(), strict=True)]
                if max(abs(d) for d in delta) < 1e-4:
                    return
                arm = [max(-1.0, min(1.0, d / 0.05)) for d in delta]
                action = [*arm, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0]
            world.act(Action(tool="step", args={"action": action}))

    move(None, base_x=0.7)
    for point in ((1.12, 0.62, 1.2), (1.12, 0.62, 1.0), (1.12, 0.52, 1.0)):
        move(point)
    metrics = world.finish().metrics
    assert list(metrics["stages"]) == ["microwave_opened"]
    assert metrics["progress"] == pytest.approx(1 / 5) and metrics["success"] == 0.0
    rewards, _ = staged.grade(monkeypatch)
    keys = _reward_keys("robocasa/microwave-thawing")
    assert rewards == {k: float(k == "microwave_opened") for k in keys}


# --------------------------------------------------------------------------- converters


@pytest.mark.parametrize("suite", sorted(SUITES))
def test_converter_round_trip_is_byte_identical(suite: str, tmp_path: Path) -> None:
    conv = get(SUITES[suite])
    assert list(conv.suites()) == [suite]
    conv.write_suite(suite, tmp_path)
    for name in conv.tasks():
        assert name.startswith(f"{suite}/")
        result = conv.write(name, tmp_path)
        assert result.engine_lock and result.engine_lock.startswith("sha256:")
    expected = {
        p.relative_to(BENCHMARKS / suite): p for p in (BENCHMARKS / suite).rglob("*") if p.is_file()
    }
    written = {
        p.relative_to(tmp_path / suite): p for p in (tmp_path / suite).rglob("*") if p.is_file()
    }
    assert sorted(written) == sorted(expected)
    for rel, src in expected.items():
        assert written[rel].read_bytes() == src.read_bytes(), rel
        assert written[rel].stat().st_mode & 0o777 == src.stat().st_mode & 0o777, rel


def test_converters_cli_regenerates_the_suites(tmp_path: Path) -> None:
    for name in SUITES.values():
        subprocess.run(
            [sys.executable, "-m", "converters", name, "--out", str(tmp_path)],
            cwd=REPO,
            check=True,
            capture_output=True,
            timeout=120,
        )
    for suite in SUITES:
        diff = subprocess.run(
            ["diff", "-r", str(BENCHMARKS / suite), str(tmp_path / suite)],
            capture_output=True,
            text=True,
        )
        assert diff.returncode == 0, diff.stdout
