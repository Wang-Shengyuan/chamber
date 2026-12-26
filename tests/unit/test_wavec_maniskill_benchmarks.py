"""Wave C2: the zero-pack chamber/0.4 `maniskill3` and `robotwin` benchmark suites.

`benchmarks/maniskill3/{pick-cube,push-cube}` and `benchmarks/robotwin/bimanual-handover`
are Tier-0 declarative worlds on `maniskill3@3.0` (`ManiSkill3NativeWorld`, here on its
deterministic reference backend): no pack, no `entry`, no `engine_lock`, no
`verify/checks.py`, no generated dirs. Each task's own `solution/solve.sh`, run against
`chamber.runtime.world_main`, scores 1.0 on every reward key through
`chamber.runtime.verify_runner`; a no-op episode scores 0.0. The converters regenerate the
suites byte for byte.
"""

import base64
import json
import os
import struct
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from typer.testing import CliRunner

from chamber.cli.main import app
from chamber.datasets import DatasetConfig
from chamber.format.build import load_runtime_spec, verify_env
from chamber.format.stage import stage_task
from chamber.runtime import verify_runner as vr
from chamber.runtime import world_main
from chamber.sdk.config import WorldConfig
from chamber.sdk.record import SECRET_ENV, claim_process_secret, reset_process_secret
from chamber.sdk.world import Action
from chamber.spec.engines import ENGINES
from chamber.spec.wire import TASK_WORLD_DIR
from converters.maniskill3 import ManiSkill3Converter
from converters.robotwin import RoboTwinConverter

REPO = Path(__file__).resolve().parents[2]
BENCH = REPO / "benchmarks"
SECRET = "wavec-maniskill-secret"
ENGINE = "maniskill3@3.0"
# task dir -> (robot, controller, reward keys)
TASKS = {
    "maniskill3/pick-cube": (
        "franka_panda",
        "osc_position",
        ["success", "grasped_cube", "lifted_cube"],
    ),
    "maniskill3/push-cube": ("franka_panda", "osc_position", ["success"]),
    "robotwin/bimanual-handover": (
        "aloha_dual",
        "bimanual_ee",
        ["success", "left_grasp", "handover", "right_place"],
    ),
}
STAGES = ["left_grasp", "handover", "right_place"]
CONVERTERS = {"maniskill3": ManiSkill3Converter(), "robotwin": RoboTwinConverter()}
GENERATED = ("environment", "tests", ".chamber")
runner = CliRunner()


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in (SECRET_ENV, "CHAMBER_TRACKS", "CHAMBER_TASK_WORLD_DIR"):
        monkeypatch.delenv(key, raising=False)
    reset_process_secret()
    yield
    reset_process_secret()


class Staged:
    """A staged copy of a benchmark task, its world config and verifier env."""

    def __init__(self, task: Path, tmp: Path) -> None:
        self.tmp = tmp
        self.path = stage_task(task, tmp / "cache")
        self.spec, _ = load_runtime_spec(self.path)
        self.config = json.loads(self.spec.process("world").env["CHAMBER_WORLD_CONFIG"])
        self.config["scene_config"] = self.config["scene_config"].replace(
            TASK_WORLD_DIR, str(self.path / "world")
        )
        self.artifacts = tmp / "artifacts"
        self.verifier = tmp / "verifier"

    def world(self, monkeypatch, seed: int = 0):
        monkeypatch.setenv("CHAMBER_TASK_WORLD_DIR", str(self.path / "world"))
        monkeypatch.setenv(SECRET_ENV, SECRET)
        claim_process_secret()
        cls = world_main.load_adapter_class(
            self.config["entry"], {**os.environ, "CHAMBER_ENGINE": self.spec.engine_id}
        )
        return cls.from_config(
            WorldConfig.from_mapping(self.config),
            seed=seed,
            max_steps=self.spec.world.max_steps,
            blind=True,
            artifacts_dir=str(self.artifacts),
        )

    def verify_env(self) -> dict[str, str]:
        env = {
            k: v.replace("/tests", str(self.path / "tests")).replace(
                "/logs/verifier", str(self.verifier)
            )
            for k, v in verify_env(self.spec).items()
        }
        return env | {"CHAMBER_ARTIFACTS_DIR": str(self.artifacts), SECRET_ENV: SECRET}

    def grade(self, monkeypatch) -> tuple[dict, dict]:
        monkeypatch.setenv(SECRET_ENV, SECRET)
        rewards = vr.run(self.verify_env())
        return rewards, json.loads((self.verifier / "details.json").read_text())


def _run_oracle(staged: Staged) -> str:
    """Serve the default adapter with `world_main`, run the task's own solve.sh against it,
    grade the signed record with `verify_runner` in a subprocess; return world_main's log."""
    config = dict(staged.config)
    config.pop("entry")  # world_main falls back to $CHAMBER_ENGINE's default_adapter.
    env = {
        **os.environ,
        "CHAMBER_WORLD_CONFIG": json.dumps(config),
        "CHAMBER_TASK_WORLD_DIR": str(staged.path / "world"),
        "CHAMBER_ENGINE": staged.spec.engine_id,
        "CHAMBER_MAX_STEPS": str(staged.spec.world.max_steps),
        "CHAMBER_ARTIFACTS_DIR": str(staged.artifacts),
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
            ["bash", str(staged.path / "solution" / "solve.sh")],
            env={**os.environ, "CHAMBER_WORLD_PORT": port, "PATH": path},
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert run.returncode == 0, run.stderr
    finally:
        proc.terminate()
        _, err = proc.communicate(timeout=10)
    subprocess.run(
        [sys.executable, "-m", "chamber.runtime.verify_runner"],
        env={**os.environ, **staged.verify_env()},
        check=True,
        capture_output=True,
        timeout=60,
    )
    return err


def _png_hw(data_b64: str) -> tuple[int, int]:
    raw = base64.b64decode(data_b64)
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", raw[16:24])
    return height, width


# --------------------------------------------------------------------------- schema


@pytest.mark.parametrize("name", sorted(TASKS))
def test_task_is_concise_zero_pack_tier0(name: str) -> None:
    task = BENCH / name
    text = (task / "task.toml").read_text()
    assert 18 <= len(text.splitlines()) <= 30
    for forbidden in ("packs", "entry", "engine_lock", "pack:", "network_mode", "chamber/0.3"):
        assert forbidden not in text, forbidden
    meta = tomllib.loads(text)["metadata"]["chamber"]
    robot, controller, keys = TASKS[name]
    assert meta["format"] == "chamber/0.4" and meta["kind"] == "world"
    assert meta["engine"] == ENGINE
    assert (meta["robot"], meta["controller"]) == (robot, controller)
    assert meta["verify"]["reward_keys"] == keys
    files = sorted(str(p.relative_to(task)) for p in task.rglob("*") if p.is_file())
    assert files == ["instruction.md", "solution/solve.sh", "task.toml", "world/scene.yaml"]
    assert os.access(task / "solution/solve.sh", os.X_OK)
    assert not any((task / d).exists() for d in GENERATED)
    lint = runner.invoke(app, ["tasks", "check", str(task), "--json"])
    assert lint.exit_code == 0, lint.output
    assert json.loads(lint.output) == []


def test_suites_have_datasets_and_no_generated_dirs() -> None:
    for suite, names in (
        ("maniskill3", ["pick-cube", "push-cube"]),
        ("robotwin", ["bimanual-handover"]),
    ):
        root = BENCH / suite
        data = tomllib.loads((root / "dataset.toml").read_text())["dataset"]
        config = DatasetConfig(**data, path=root / "dataset.toml")
        assert config.name == suite and config.kind == "world" and config.engines == (ENGINE,)
        assert [p.name for p in config.task_dirs()] == names
        for path in root.rglob("*"):
            assert path.name not in GENERATED, path
            assert path.name != "checks.py", path


def test_zero_packs_and_legacy_examples_removed() -> None:
    for gone in (
        "packs/chamber-maniskill3",
        "packs/chamber-robotwin",
        "examples/maniskill3-pick-cube",
        "examples/maniskill3-push-cube",
        "examples/robotwin-bimanual-handover",
        "converters/templates/robotwin/checks.py.tmpl",
    ):
        assert not (REPO / gone).exists(), gone


# --------------------------------------------------------------------------- staging


@pytest.mark.parametrize("name", sorted(TASKS))
def test_staging_leaves_the_source_untouched(name: str, tmp_path: Path) -> None:
    task = BENCH / name
    before = {p: p.read_bytes() for p in task.rglob("*") if p.is_file()}
    staged = Staged(task, tmp_path)
    assert {p: p.read_bytes() for p in task.rglob("*") if p.is_file()} == before
    assert (staged.path / "tests").is_dir() and (staged.path / "environment").is_dir()
    robot, controller, _ = TASKS[name]
    assert staged.config["entry"] == ENGINES[ENGINE].default_adapter
    assert ENGINES[ENGINE].default_adapter.endswith(":ManiSkill3NativeWorld")
    assert (staged.config["robot"], staged.config["controller"]) == (robot, controller)
    assert staged.config["task_name"] == name


# --------------------------------------------------------------------------- oracle / nop


@pytest.mark.parametrize("name", sorted(TASKS))
def test_oracle_solve_sh_scores_one_on_every_key(name: str, tmp_path: Path) -> None:
    staged = Staged(BENCH / name, tmp_path)
    log = _run_oracle(staged)
    assert "adapter=chamber.engines.maniskill3.native:ManiSkill3NativeWorld" in log
    keys = TASKS[name][2]
    assert json.loads((staged.verifier / "reward.json").read_text()) == dict.fromkeys(keys, 1.0)
    details = json.loads((staged.verifier / "details.json").read_text())
    assert details["graded_by"] == "scene"
    record = json.loads((staged.artifacts / "episode_record.json").read_text())
    assert record["metrics"]["physics_backend"] == "reference"
    assert record["metrics"]["engine"] == "maniskill3"


@pytest.mark.parametrize("name", sorted(TASKS))
def test_nop_scores_zero_on_every_key(name: str, tmp_path: Path, monkeypatch) -> None:
    staged = Staged(BENCH / name, tmp_path)
    world = staged.world(monkeypatch)
    dim = world.spec().action_schema["dim"]
    world.act(Action(tool="step", args={"action": [0.0] * dim, "repeat": 10}))
    world.finish()
    rewards, details = staged.grade(monkeypatch)
    assert rewards == dict.fromkeys(TASKS[name][2], 0.0)
    assert details["graded_by"] == "scene"


# --------------------------------------------------------------------------- bimanual


def test_bimanual_stages_are_reached_in_order(tmp_path: Path) -> None:
    staged = Staged(BENCH / "robotwin/bimanual-handover", tmp_path)
    assert staged.spec.verify.stages == STAGES
    _run_oracle(staged)
    metrics = json.loads((staged.artifacts / "episode_record.json").read_text())["metrics"]
    history = metrics["stages"]
    assert list(history) == STAGES and metrics["stage_names"] == STAGES
    assert history["left_grasp"] < history["handover"] < history["right_place"]
    assert metrics["success"] == 1.0 and metrics["progress"] == 1.0
    assert metrics["first_success_step"] >= history["right_place"]


def test_bimanual_per_camera_hw_and_dual_arm_action(tmp_path: Path, monkeypatch) -> None:
    staged = Staged(BENCH / "robotwin/bimanual-handover", tmp_path)
    observe = staged.spec.world.observe
    assert observe.cameras == ["head_camera", "left_wrist", "right_wrist"]
    assert observe.image_hw == (120, 160)
    assert observe.camera_hw == {"left_wrist": (64, 64), "right_wrist": (64, 64)}
    world = staged.world(monkeypatch)
    assert world.spec().action_schema["dim"] == 14
    obs = world.observe()
    hw = {cam: _png_hw(png) for cam, png in obs.images_png_b64.items()}
    assert hw == {"head_camera": (120, 160), "left_wrist": (64, 64), "right_wrist": (64, 64)}
    assert {"robot0_eef_pos", "robot1_eef_pos"} <= set(obs.proprio)
    assert obs.info == {}  # blind: no success leak


def test_bimanual_left_arm_alone_cannot_score_the_handover(tmp_path: Path, monkeypatch) -> None:
    """Carrying the block to the target with the left arm skips `handover` / `success`."""
    staged = Staged(BENCH / "robotwin/bimanual-handover", tmp_path)
    world = staged.world(monkeypatch)

    def step(left, grip, repeat=1):
        action = [*(d / 0.05 for d in left), 0.0, 0.0, 0.0, grip, *[0.0] * 6, -1.0]
        world.act(Action(tool="step", args={"action": action, "repeat": repeat}))

    step((0.0, -0.05, -0.025), -1.0, 2)  # (0, 0.32, 0.15) -> over the block at z = 0.1
    step((0.0, 0.0, -0.025), -1.0, 3)  # straight down onto the block centre
    step((0.0, 0.0, 0.0), 1.0, 3)  # grasp
    step((0.0, 0.0, 0.05), 1.0)
    step((0.0, -0.044, 0.0), 1.0, 10)  # over the target
    step((0.0, 0.0, -0.05), 1.0)
    step((0.0, 0.0, 0.0), -1.0, 3)  # release on the target
    step((0.0, 0.0, 0.05), -1.0, 3)  # back off
    world.finish()
    rewards, _ = staged.grade(monkeypatch)
    assert rewards == {"success": 0.0, "left_grasp": 1.0, "handover": 0.0, "right_place": 0.0}


# --------------------------------------------------------------------------- converters


@pytest.mark.parametrize("suite", sorted(CONVERTERS))
def test_converters_regenerate_the_suites_byte_identically(suite: str, tmp_path: Path) -> None:
    conv = CONVERTERS[suite]
    root = BENCH / suite
    assert (root / "dataset.toml").read_text() == conv.suites()[suite].toml()
    names = sorted(conv.tasks())
    assert names == sorted(f"{suite}/{p.parent.name}" for p in root.glob("*/task.toml"))
    for name in names:
        rendered = conv.render(name)
        task = BENCH / name
        on_disk = sorted(str(p.relative_to(task)) for p in task.rglob("*") if p.is_file())
        assert sorted(rendered) == on_disk
        for rel, (text, mode) in rendered.items():
            path = task / rel
            assert path.read_bytes() == text.encode("utf-8"), rel
            assert path.stat().st_mode & 0o777 == mode, rel
    # A fresh write into an empty dir matches too (and only lowers, no generated files).
    out = tmp_path / "out"
    conv.write_suite(suite, out)
    for name in names:
        result = conv.write(name, out)
        assert result.engine_lock and result.engine_lock.startswith("sha256:")
        assert not any((result.task_dir / d).exists() for d in GENERATED)
        for path in (BENCH / name).rglob("*"):
            if path.is_file():
                rel = path.relative_to(BENCH / name)
                assert (result.task_dir / rel).read_bytes() == path.read_bytes(), rel
    assert (out / suite / "dataset.toml").read_bytes() == (root / "dataset.toml").read_bytes()
