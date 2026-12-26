"""chamber/0.4 native worlds (`chamber.engines.native_world` and the 7 engine drivers):
zero-pack tasks staged -> `NativeWorld` -> signed `episode_record.json` -> `verify_runner`.

* Tier 0: a declarative MuJoCo pick-and-place (no pack, no `entry`, no `verify/checks.py`)
  scores oracle 1.0, nop 0.0 and tampered 0.0, in-process and through `world_main` + the
  scaffold's own `solution/solve.sh`.
* Tier 1: a microwave task fires its trigger, records stage first steps and `progress`.
* Tier 2: a task-local `world/hooks.py` (virtual circuit) sets flags and metrics through
  `HookWorldView`; hooks from agent-writable dirs, symlinks or another dir are refused.
* All 7 world engines run from their manifest's `default_adapter` with no `entry`; the 4
  vectorized ones also pass the `BatchedWorldAdapter` API.
* `chamber tasks init --kind world --engine <physics engine>` is a clean 0.4 task.

Every simulator here runs on the deterministic reference backend (`physics: reference`).
"""

import json
import os
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from chamber.authoring.templates import NATIVE_SCENE_YAML, native_task_files_v04
from chamber.cli.main import app
from chamber.engines.controllers import ControlCommand
from chamber.engines.mujoco.native import compose_mjcf
from chamber.engines.native_world import (
    HookError,
    NativeBatchedWorld,
    NativeScene,
    NativeSceneError,
    NativeTask,
    choose_physics,
    load_hooks,
)
from chamber.engines.rigid import RigidBatchBackend
from chamber.format.build import load_runtime_spec, verify_env
from chamber.format.runtime_spec import lower_task_dir
from chamber.format.stage import stage_task
from chamber.runtime import verify_runner as vr
from chamber.runtime import world_main
from chamber.sdk.batched_world import BatchedToSingleView, BatchedWorldAdapter
from chamber.sdk.config import WorldConfig
from chamber.sdk.record import (
    SECRET_ENV,
    claim_process_secret,
    load_verified_record,
    reset_process_secret,
)
from chamber.sdk.world import Action
from chamber.spec.engines import ENGINES, MANIFEST_DIR
from chamber.spec.wire import TASK_WORLD_DIR

REPO = Path(__file__).resolve().parents[2]
SECRET = "native-world-test-secret"
WORLD_ENGINES = (
    "mujoco@3.2",
    "maniskill3@3.0",
    "isaacsim@5.1",
    "genesis@0.2",
    "mjwarp@0.1",
    "newton@1.0",
    "motrixsim@1.0",
)
VECTORIZED = ("genesis@0.2", "mjwarp@0.1", "newton@1.0", "motrixsim@1.0")
CUBE, PLATE = (0.0, -0.1, 0.42), (0.12, 0.12, 0.44)
runner = CliRunner()


@pytest.fixture(autouse=True)
def _clean_secret(monkeypatch):
    for key in (
        SECRET_ENV,
        "CHAMBER_TRACKS",
        "CHAMBER_TASK_WORLD_DIR",
        "CHAMBER_WORLD_UNTRUSTED_ROOTS",
    ):
        monkeypatch.delenv(key, raising=False)
    reset_process_secret()
    yield
    reset_process_secret()


# --------------------------------------------------------------------------- helpers


def _write(task: Path, files: dict[str, str]) -> Path:
    for rel, content in files.items():
        path = task / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        if rel.endswith(".sh"):
            path.chmod(0o755)
    return task


def _pick_task(root: Path, engine: str = "mujoco@3.2", name: str = "pick") -> Path:
    files = {rel: content for rel, (content, _) in native_task_files_v04(name, engine).items()}
    files["world/scene.yaml"] = "physics: reference\n" + files["world/scene.yaml"]
    return _write(root / name, files)


def _task_toml(name: str, engine: str, keys: list[str], extra: str = "") -> str:
    return (
        f'schema_version = "1.4"\n\n[task]\nname = "chamber/{name}"\n'
        f'description = "A {name} task."\n\n[metadata.chamber]\nformat = "chamber/0.4"\n'
        f'kind = "world"\nengine = "{engine}"\nmax_steps = 200\n{extra}'
        'observe = { cameras = ["agentview"], image_hw = [48, 64] }\n\n'
        f"[metadata.chamber.verify]\nreward_keys = {json.dumps(keys)}\n"
    )


class Staged:
    """A staged task, its world config (paths mapped into the staged dir) and its world."""

    def __init__(self, task: Path, tmp: Path, monkeypatch) -> None:
        self.tmp = tmp
        self.path = stage_task(task, tmp / "cache")
        self.spec, _ = load_runtime_spec(self.path)
        env = self.spec.process("world").env
        self.config = json.loads(env["CHAMBER_WORLD_CONFIG"])
        self.config["scene_config"] = self.config["scene_config"].replace(
            TASK_WORLD_DIR, str(self.path / "world")
        )
        self.world_dir = self.path / "world"
        self.artifacts = tmp / "artifacts"
        monkeypatch.setenv("CHAMBER_TASK_WORLD_DIR", str(self.world_dir))
        self.monkeypatch = monkeypatch

    def world(self, seed: int = 0):
        self.monkeypatch.setenv(SECRET_ENV, SECRET)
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

    def grade(self, secret: str = SECRET) -> tuple[dict, dict]:
        verifier = self.tmp / "verifier"
        env = {
            k: v.replace("/tests", str(self.path / "tests")).replace(
                "/logs/verifier", str(verifier)
            )
            for k, v in verify_env(self.spec).items()
        }
        env |= {"CHAMBER_ARTIFACTS_DIR": str(self.artifacts), SECRET_ENV: secret}
        self.monkeypatch.setenv(SECRET_ENV, secret)
        rewards = vr.run(env)
        return rewards, json.loads((verifier / "details.json").read_text())


def _act(world, action, repeat: int = 1) -> None:
    world.act(Action(tool="step", args={"action": [float(a) for a in action], "repeat": repeat}))


def _ee(world, prefix: str = "robot0") -> np.ndarray:
    return np.array(world._proprio()[f"{prefix}_eef_pos"])


def _move(world, target, gripper: float) -> None:
    for _ in range(40):
        delta = np.asarray(target, float) - _ee(world)
        if np.abs(delta).max() < 1e-6:
            return
        _act(world, [*np.clip(delta / 0.05, -1, 1), 0.0, 0.0, 0.0, gripper])


def _pick_place(world, src=CUBE, dst=PLATE) -> None:
    above = (src[0], src[1], 0.5)
    _move(world, above, -1.0)
    _move(world, src, -1.0)
    _act(world, [0.0] * 6 + [1.0], 3)
    _move(world, above, 1.0)
    _move(world, (dst[0], dst[1], 0.5), 1.0)
    _move(world, dst, 1.0)
    _act(world, [0.0] * 6 + [-1.0], 3)
    _move(world, (dst[0], dst[1], 0.55), -1.0)


# --------------------------------------------------------------------------- Tier 0


def test_tier0_pick_and_place_with_zero_pack_entry_or_checks(tmp_path: Path, monkeypatch) -> None:
    task = _pick_task(tmp_path / "src")
    text = (task / "task.toml").read_text()
    assert "entry" not in text and "packs" not in text and not (task / "verify").exists()
    staged = Staged(task, tmp_path, monkeypatch)
    assert staged.config["entry"] == ENGINES["mujoco@3.2"].default_adapter
    assert staged.config["robot"] == "franka_panda" and staged.config["controller"] == "osc_pose"
    assert staged.config["task_name"] == "chamber/pick"
    world = staged.world()
    assert type(world).__name__ == "MujocoNativeWorld" and world.backend.name == "reference"
    spec = world.spec()
    assert spec.action_schema["dim"] == 7 and spec.world_id == "chamber-pick"
    assert spec.task_text.startswith("Pick up the red cube")
    obs = world.observe()
    assert sorted(obs.images_png_b64) == ["agentview", "robot0_eye_in_hand"]
    assert set(obs.proprio) == {
        "robot0_eef_pos",
        "robot0_eef_quat",
        "robot0_gripper_qpos",
    }
    assert obs.info == {}  # blind: no success leak
    _pick_place(world)
    record = world.finish()
    metrics = record.metrics
    assert metrics["success"] == 1.0 and metrics["progress"] == 1.0
    assert metrics["physics_backend"] == "reference" and metrics["engine"] == "mujoco"
    assert (
        set(metrics["stages"]) == {"grasped_cube"}
        and metrics["first_success_step"] > metrics["stages"]["grasped_cube"]
    )
    state = metrics["world_state"]
    assert state["grasped"] == [] and state["bodies"]["cube"]["init_pos"] == list(CUBE)
    assert (staged.artifacts / "episode_record.sig").is_file()
    rewards, details = staged.grade()
    assert rewards == {"success": 1.0, "grasped_cube": 1.0} and details["graded_by"] == "scene"
    # A tampered record (or another key) scores 0.0 on every key.
    rewards, details = staged.grade(secret="someone-else")
    assert rewards == {"success": 0.0, "grasped_cube": 0.0} and "mismatch" in details["status"]
    path = staged.artifacts / "episode_record.json"
    path.write_text(
        path.read_text().replace('"physics_backend": "reference"', '"physics_backend": "x"')
    )
    assert staged.grade()[0] == {"success": 0.0, "grasped_cube": 0.0}


def test_tier0_nop_scores_zero(tmp_path: Path, monkeypatch) -> None:
    staged = Staged(_pick_task(tmp_path / "src"), tmp_path, monkeypatch)
    world = staged.world()
    _act(world, [0.0] * 7, 5)
    world.finish()
    assert staged.grade()[0] == {"success": 0.0, "grasped_cube": 0.0}


def test_tier0_through_world_main_and_the_scaffold_oracle(tmp_path: Path) -> None:
    """`world_main` with the manifest knobs serves the default adapter (here from the
    manifest, the config's entry removed); the scaffold's solve.sh drives it to 1.0."""
    task = _pick_task(tmp_path / "src")
    staged_dir = stage_task(task, tmp_path / "cache")
    spec, _ = load_runtime_spec(staged_dir)
    config = json.loads(spec.process("world").env["CHAMBER_WORLD_CONFIG"])
    config["scene_config"] = config["scene_config"].replace(
        TASK_WORLD_DIR, str(staged_dir / "world")
    )
    config.pop("entry")  # world_main falls back to $CHAMBER_ENGINE's default_adapter.
    artifacts = tmp_path / "artifacts"
    env = {
        **os.environ,
        "CHAMBER_WORLD_CONFIG": json.dumps(config),
        "CHAMBER_TASK_WORLD_DIR": str(staged_dir / "world"),
        "CHAMBER_ENGINE": spec.engine_id,
        "CHAMBER_MAX_STEPS": str(spec.world.max_steps),
        "CHAMBER_ARTIFACTS_DIR": str(artifacts),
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
            ["bash", str(staged_dir / "solution" / "solve.sh")],
            env={**os.environ, "CHAMBER_WORLD_PORT": port, "PATH": path},
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert run.returncode == 0, run.stderr
    finally:
        proc.terminate()
        _, err = proc.communicate(timeout=10)
    assert "adapter=chamber.engines.mujoco.native:MujocoNativeWorld" in err
    verifier = tmp_path / "verifier"
    venv = {
        k: v.replace("/tests", str(staged_dir / "tests")).replace("/logs/verifier", str(verifier))
        for k, v in verify_env(spec).items()
    }
    grade_env = {**os.environ, **venv, "CHAMBER_ARTIFACTS_DIR": str(artifacts), SECRET_ENV: SECRET}
    subprocess.run(
        [sys.executable, "-m", "chamber.runtime.verify_runner"],
        env=grade_env,
        check=True,
        capture_output=True,
        timeout=60,
    )
    assert json.loads((verifier / "reward.json").read_text()) == {
        "success": 1.0,
        "grasped_cube": 1.0,
    }


# --------------------------------------------------------------------------- Tier 1

MICROWAVE_SCENE = """
physics: reference
objects:
  counter: {aabb: [[-0.5, -0.5, 0.0], [0.5, 0.5, 0.4]], fixed: true}
  food: {size: [0.02, 0.02, 0.02], pos: [-0.2, 0.0, 0.42]}
regions:
  microwave_interior: {aabb: [[0.1, -0.1, 0.4], [0.3, 0.1, 0.55]]}
joints:
  microwave_door: {range: [0.0, 1.6], handle: [0.2, -0.3, 0.5], drive: [0, 1, 0], gain: 20,
                   reach: 0.12}
  start_button: {range: [0.0, 0.02], handle: [0.35, -0.2, 0.45], drive: [0, 0, -1], gain: 1,
                 reach: 0.03, spring: true}
init_state: {ee: [0.0, -0.3, 0.6]}
triggers:
  - name: microwave_on
    when:
      all:
        - joint_lt: [microwave_door, 0.05]
        - joint_gt: [start_button, 0.01]
    set_flag: {microwave_on: true}
stages:
  - name: microwave_opened
    when: {joint_gt: [microwave_door, 0.5]}
  - name: food_in_microwave
    when: {inside: [food, microwave_interior]}
  - name: microwave_on
    when: {flag_true: microwave_on}
success:
  all: [inside(food, microwave_interior), joint_lt(microwave_door, 0.05), flag_true(microwave_on)]
"""
MICROWAVE_KEYS = ["success", "microwave_opened", "food_in_microwave", "microwave_on"]


def _microwave(tmp_path: Path, monkeypatch) -> tuple[Staged, object]:
    task = _write(
        tmp_path / "src" / "microwave",
        {
            "task.toml": _task_toml("microwave", "mujoco@3.2", MICROWAVE_KEYS),
            "instruction.md": "Heat the food in the microwave.\n",
            "world/scene.yaml": MICROWAVE_SCENE,
        },
    )
    staged = Staged(task, tmp_path, monkeypatch)
    return staged, staged.world()


def _open_and_load(world) -> None:
    _move(world, (0.2, -0.3, 0.6), -1.0)
    _move(world, (0.2, -0.3, 0.5), -1.0)  # at the door handle (vertical: no swing)
    _move(world, (0.2, -0.22, 0.5), -1.0)  # +8 cm along the drive: fully open
    _move(world, (0.2, -0.22, 0.6), -1.0)
    _pick_place(world, src=(-0.2, 0.0, 0.42), dst=(0.2, 0.0, 0.46))


def test_tier1_triggers_stages_and_progress(tmp_path: Path, monkeypatch) -> None:
    staged, world = _microwave(tmp_path, monkeypatch)
    _open_and_load(world)
    _move(world, (0.2, -0.22, 0.6), -1.0)
    _move(world, (0.2, -0.22, 0.5), -1.0)
    _move(world, (0.2, -0.3, 0.5), -1.0)  # close the door
    assert world.episode.flags == {"microwave_on": False}
    _move(world, (0.35, -0.3, 0.7), -1.0)  # leave the handle without swinging the door
    _move(world, (0.35, -0.2, 0.7), -1.0)
    _move(world, (0.35, -0.2, 0.47), -1.0)
    _move(world, (0.35, -0.2, 0.45), -1.0)
    _move(world, (0.35, -0.2, 0.43), -1.0)  # press the button (door closed): trigger fires
    assert world.episode.flags == {"microwave_on": True}
    _move(world, (0.35, -0.2, 0.6), -1.0)  # the button springs back; the flag stays
    record = world.finish()
    metrics = record.metrics
    history = metrics["stages"]
    assert list(history) == ["microwave_opened", "food_in_microwave", "microwave_on"]
    assert history["microwave_opened"] < history["food_in_microwave"] < history["microwave_on"]
    assert metrics["success"] == 1.0 and metrics["progress"] == 1.0
    assert metrics["world_state"]["joints"]["start_button"]["q"] < 0.01
    assert metrics["world_state"]["flags"] == {"microwave_on": True}
    rewards, _ = staged.grade()
    assert rewards == dict.fromkeys(MICROWAVE_KEYS, 1.0)


def test_tier1_partial_progress_grades_per_stage(tmp_path: Path, monkeypatch) -> None:
    staged, world = _microwave(tmp_path, monkeypatch)
    _open_and_load(world)
    metrics = world.finish().metrics
    assert metrics["success"] == 0.0 and metrics["progress"] == pytest.approx(2 / 3)
    rewards, _ = staged.grade()
    assert rewards == {
        "success": 0.0,
        "microwave_opened": 1.0,
        "food_in_microwave": 1.0,
        "microwave_on": 0.0,
    }


# --------------------------------------------------------------------------- Tier 2

CIRCUIT_SCENE = """
physics: reference
objects:
  bench: {aabb: [[-0.4, -0.4, 0.0], [0.4, 0.4, 0.4]], fixed: true}
  plug: {size: [0.015, 0.015, 0.015], pos: [0.0, -0.1, 0.415]}
  socket: {size: [0.03, 0.03, 0.01], pos: [0.15, 0.1, 0.41], fixed: true}
init_state: {ee: [0.0, 0.0, 0.6]}
stages:
  - name: plug_grasped
    when: {grasped: plug}
success: flag_true(circuit_closed)
"""
CIRCUIT_HOOKS = '''"""Virtual circuit: the resistance falls as the plug nears the socket."""


def on_reset(sim):
    sim.set_flag("circuit_closed", False)
    sim.set_metric("resistance_ohm", 1e6)


def on_step(sim):
    distance = sim.state.distance("plug", "socket")
    resistance = 1e6 if distance is None else round(100.0 * distance, 6)
    sim.set_metric("resistance_ohm", resistance)
    if resistance < 3.0 and not sim.state.is_grasped("plug"):
        sim.set_flag("circuit_closed", True)
        sim.set_metric("closed_at_step", sim.step)
'''
CIRCUIT_CHECKS = """def verify(ctx):
    closed = ctx.world.flag("circuit_closed")
    ohm = float(ctx.metrics.get("resistance_ohm", 1e6))
    return {"success": float(closed), "low_resistance": float(ohm < 3.0)}
"""


def _circuit_task(root: Path, checks: bool = False) -> Path:
    files = {
        "task.toml": _task_toml(
            "circuit",
            "isaacsim@5.1",
            ["success", "low_resistance"] if checks else ["success", "plug_grasped"],
        ),
        "instruction.md": "Plug the plug into the socket.\n",
        "world/scene.yaml": CIRCUIT_SCENE,
        "world/hooks.py": CIRCUIT_HOOKS,
    }
    if checks:
        files["verify/checks.py"] = CIRCUIT_CHECKS
    return _write(root / "circuit", files)


@pytest.mark.parametrize("checks", [False, True], ids=["declarative", "verify-ctx"])
def test_tier2_hooks_set_flags_and_metrics(tmp_path: Path, monkeypatch, checks: bool) -> None:
    staged = Staged(_circuit_task(tmp_path / "src", checks), tmp_path, monkeypatch)
    world = staged.world()
    assert type(world).__name__ == "IsaacSimNativeWorld"
    assert world.task.hooks is not None and world.episode.flags == {"circuit_closed": False}
    _pick_place(world, src=(0.0, -0.1, 0.415), dst=(0.15, 0.1, 0.44))
    metrics = world.finish().metrics
    assert metrics["world_state"]["flags"] == {"circuit_closed": True}
    assert (
        metrics["resistance_ohm"] < 3.0
        and metrics["closed_at_step"] >= metrics["stages"]["plug_grasped"]
    )
    rewards, details = staged.grade()
    if checks:
        assert (
            rewards == {"success": 1.0, "low_resistance": 1.0}
            and details["graded_by"] == "checks.py"
        )
    else:
        assert rewards == {"success": 1.0, "plug_grasped": 1.0}


def test_tier2_hooks_from_untrusted_places_are_refused(tmp_path: Path, monkeypatch) -> None:
    staged = Staged(_circuit_task(tmp_path / "src"), tmp_path, monkeypatch)
    world_dir = staged.world_dir
    assert load_hooks(world_dir, {"CHAMBER_TASK_WORLD_DIR": str(world_dir)}) is not None
    # An agent-writable root (e.g. /app, /tmp, the artifacts dir) is refused...
    with pytest.raises(HookError, match="agent-writable"):
        load_hooks(world_dir, {"CHAMBER_WORLD_UNTRUSTED_ROOTS": str(tmp_path)})
    with pytest.raises(HookError, match="agent-writable"):
        load_hooks(world_dir, {"CHAMBER_ARTIFACTS_DIR": str(staged.path)})
    # ... so is any dir other than $CHAMBER_TASK_WORLD_DIR ...
    with pytest.raises(HookError, match="only from"):
        load_hooks(world_dir, {"CHAMBER_TASK_WORLD_DIR": str(tmp_path)})
    # ... and a hooks.py symlinked to somewhere else.
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "evil.py").write_text("raise SystemExit('pwned')\n")
    link_dir = tmp_path / "linked"
    link_dir.mkdir()
    (link_dir / "hooks.py").symlink_to(other / "evil.py")
    with pytest.raises(HookError, match="regular file"):
        load_hooks(link_dir, {})
    # The world refuses to start with refused hooks; sys.path is never extended.
    monkeypatch.setenv("CHAMBER_WORLD_UNTRUSTED_ROOTS", str(tmp_path))
    before = list(sys.path)
    with pytest.raises(HookError):
        staged.world()
    assert sys.path == before


def test_hook_world_view_rejects_reserved_metrics(tmp_path: Path, monkeypatch) -> None:
    staged = Staged(_circuit_task(tmp_path / "src"), tmp_path, monkeypatch)
    view = staged.world().episode.view
    for name in ("success", "world_state", "physics_backend", "not-an-id"):
        with pytest.raises(ValueError):
            view.set_metric(name, 1.0)
    with pytest.raises(ValueError):
        view.set_metric("ok", float("nan"))
    assert view.seed == 0 and view.step == 0 and view.holds("flag_false(circuit_closed)")


# --------------------------------------------------------------------------- engines


def test_every_world_manifest_declares_a_builtin_default_adapter() -> None:
    for engine_id in WORLD_ENGINES:
        profile = ENGINES[engine_id]
        assert profile.default_adapter and profile.default_adapter.startswith("chamber.engines."), (
            engine_id
        )
        module, _, cls = profile.default_adapter.partition(":")
        assert cls.endswith("NativeWorld")
        assert world_main.manifest_default_adapter(engine_id) == profile.default_adapter
    motrix = (MANIFEST_DIR / "motrixsim@1.0.toml").read_text()
    assert "chamber_motrixsim" not in motrix
    graphics = tomllib.loads(motrix)["graphics"]
    assert graphics == {"motrixsim_egl": "chamber.engines.motrixsim.gl:configure_egl"}


@pytest.mark.parametrize(
    ("example", "entry"),
    [("dummy-reach", "kit:dummy/DummyWorld"), ("custom-box-push", "world/world.py:BoxPushWorld")],
)
def test_v03_tasks_keep_their_explicit_entry(example: str, entry: str) -> None:
    lowered = lower_task_dir(REPO / "examples" / example, write_lock=False)
    config = json.loads(lowered.runtime_spec.process("world").env["CHAMBER_WORLD_CONFIG"])
    assert config["entry"] == entry
    assert lowered.engine_lock == lowered.previous_lock  # unchanged by the new manifests


@pytest.mark.parametrize("engine_id", WORLD_ENGINES)
def test_engine_default_adapter_runs_a_zero_pack_task(
    tmp_path: Path, monkeypatch, engine_id: str
) -> None:
    staged = Staged(_pick_task(tmp_path / "src", engine_id), tmp_path, monkeypatch)
    assert staged.config["entry"] == ENGINES[engine_id].default_adapter
    world = staged.world()
    engine = engine_id.split("@")[0]
    assert world.world_id == "chamber-pick" and world.diagnostics["physics_backend"] == "reference"
    obs = world.observe()
    assert obs.step == 0 and set(obs.images_png_b64) == {"agentview", "robot0_eye_in_hand"}
    world.act(Action(tool="step_chunk", args={"actions": [[0.0, 0.0, -0.5, 0, 0, 0, -1.0]] * 3}))
    assert world.observe().step == 3
    _pick_place(world)
    record = world.finish()
    assert record.metrics["success"] == 1.0 and record.metrics["engine"] == engine
    signed, reason = load_verified_record(staged.artifacts, secret=SECRET)
    assert signed is not None, reason
    assert signed["metrics"]["physics_backend"] == "reference"
    assert staged.grade()[0] == {"success": 1.0, "grasped_cube": 1.0}
    if engine_id in VECTORIZED:
        assert isinstance(world, BatchedToSingleView)


@pytest.mark.parametrize("engine_id", VECTORIZED)
def test_vectorized_engines_pass_the_batched_api(
    tmp_path: Path, monkeypatch, engine_id: str
) -> None:
    staged = Staged(_pick_task(tmp_path / "src", engine_id), tmp_path, monkeypatch)
    cls = world_main.load_adapter_class(staged.config["entry"])
    batched = cls.batched_world(WorldConfig.from_mapping(staged.config), num_envs=3)
    assert isinstance(batched, BatchedWorldAdapter) and isinstance(batched, NativeBatchedWorld)
    assert batched.engine == engine_id.split("@")[0] and batched.num_envs == 3
    batched.prewarm()
    states = batched.reset_batch([0, 1, 2])
    assert len(states) == 3 and states[0].frames["agentview"].shape == (128, 128, 3)
    assert batched.is_success_batch() == [False, False, False]

    # Drive env 1 alone through a pick-and-place; envs 0 and 2 are not stepped.
    def ee() -> np.ndarray:
        return np.array(batched.observe_batch()[1].proprio["robot0_eef_pos"])

    def move(target, gripper) -> None:
        for _ in range(40):
            delta = np.asarray(target) - ee()
            if np.abs(delta).max() < 1e-6:
                return
            batched.step_batch([None, [*np.clip(delta / 0.05, -1, 1), 0, 0, 0, gripper], None])

    def grip(value) -> None:
        for _ in range(3):
            batched.step_batch([None, [0.0] * 6 + [value], None])

    move((CUBE[0], CUBE[1], 0.5), -1.0)
    move(CUBE, -1.0)
    grip(1.0)
    move((PLATE[0], PLATE[1], 0.5), 1.0)
    move(PLATE, 1.0)
    grip(-1.0)
    assert batched.is_success_batch() == [False, True, False]
    metrics = batched.metrics_batch()
    assert metrics[1]["stages"] == {"grasped_cube": metrics[1]["stages"]["grasped_cube"]}
    assert metrics[0]["stages"] == {} and metrics[0]["physics_backend"] == "reference"
    # Partial reset: env 1 restarts, the others keep their state.
    batched.step_batch([[0.0, 0.0, -1.0, 0, 0, 0, -1.0], None, None])
    before = batched.observe_batch()[0].proprio
    batched.reset_batch([None, 5, None])
    assert batched.is_success_batch() == [False, False, False]
    assert batched.observe_batch()[0].proprio == before
    with pytest.raises(Exception, match="3 entries"):
        batched.step_batch([None])
    batched.close()


def test_rigid_backend_logic_on_a_fake_engine(tmp_path: Path, monkeypatch) -> None:
    """The shared real-engine driver (`RigidBatchBackend`): kinematic EE, attach grasp,
    engine-side gravity, read-back state, on a NumPy stand-in for a simulator."""

    class FakeEngine(RigidBatchBackend):
        name = "fake"

        def build(self) -> None:
            self.bodies = [
                {o.name: [np.array(o.pos, float), np.array(o.quat, float)] for o in self.free}
                for _ in range(self.num_envs)
            ]
            self.calls = {"drive": 0, "substep": 0}

        def write_poses(self, env_ids, poses) -> None:
            for env, pose in zip(env_ids, poses, strict=True):
                for name, (pos, quat) in pose.items():
                    self.bodies[env][name] = [pos.copy(), quat.copy()]

        def drive(self, ee, held) -> None:
            self.calls["drive"] += 1
            for env, bodies in enumerate(held):
                for name, (pos, quat) in bodies.items():
                    self.bodies[env][name] = [np.array(pos), np.array(quat)]
            self._held_now = [set(h) for h in held]

        def substep(self) -> None:
            self.calls["substep"] += 1
            for env in range(self.num_envs):  # gravity onto the table top (0.4)
                for name, body in self.bodies[env].items():
                    if name not in self._held_now[env]:
                        body[0][2] = max(0.42, body[0][2] - 0.01)

        def read_poses(self):
            return [{n: (b[0].copy(), b[1].copy()) for n, b in env.items()} for env in self.bodies]

    task_dir = _pick_task(tmp_path / "src")
    config = WorldConfig.from_mapping({"scene_config": str(task_dir / "world" / "scene.yaml")})
    task = NativeTask.from_config(config, "fake")
    backend = FakeEngine(task, 2)
    world = NativeBatchedWorld(config, num_envs=2, backend=backend)
    world.reset_batch([0, 0])
    assert backend.calls["drive"] == 1  # the hold drive at reset
    cmd = world.task.parse
    for target, g in (((0.0, -0.1, 0.5), -1), ((0.0, -0.1, 0.42), -1)):
        for _ in range(20):
            d = np.asarray(target) - np.array(backend.state(0)["bodies"]["robot0_eef"]["pos"])
            if np.abs(d).max() < 1e-6:
                break
            world.step_batch([[*np.clip(d / 0.05, -1, 1), 0, 0, 0, g], None])
    for _ in range(3):
        world.step_batch([[0] * 6 + [1], None])
    assert backend.state(0)["grasped"] == ["cube"] and backend.state(1)["grasped"] == []
    for _ in range(3):
        world.step_batch([[0, 0, 1, 0, 0, 0, 1], None])
    lifted = backend.state(0)["bodies"]["cube"]["pos"][2]
    assert lifted > 0.55 and set(world.episodes[0].history) == {"grasped_cube"}
    for _ in range(3):
        world.step_batch([[0] * 6 + [-1], None])
    assert backend.state(0)["grasped"] == []
    assert backend.calls["substep"] == backend.substeps * world._steps[0] and world._steps[1] == 0
    assert isinstance(cmd([0.0] * 7), ControlCommand)
    image = backend.render(0, "agentview", (32, 40))
    assert image.shape == (32, 40, 3) and image.dtype == np.uint8


# --------------------------------------------------------------------------- scenes


def test_scene_parsing_errors_and_seeded_init(tmp_path: Path) -> None:
    with pytest.raises(NativeSceneError, match="unknown key"):
        NativeScene.parse({"objectz": {}})
    with pytest.raises(NativeSceneError, match="physics"):
        NativeScene.parse({"physics": "magic"})
    with pytest.raises(NativeSceneError, match="share name"):
        NativeScene.parse(
            {"objects": {"a": {}}, "regions": {"a": {"aabb": [[0, 0, 0], [1, 1, 1]]}}}
        )
    with pytest.raises(NativeSceneError, match="scene_file"):
        NativeScene.parse({"scene_file": "../escape.xml"})
    with pytest.raises(NativeSceneError, match="unknown robot"):
        NativeScene.parse({"robot": "r2d2"})
    scene = NativeScene.parse(
        {
            "objects": {"cube": {"pos": [0, 0, 0.02]}},
            "joints": {"door": {"range": [0, 1], "q": 0.2}},
            "init_states": [
                {"objects": {"cube": {"pos": [0.1, 0, 0.02]}}},
                {"joints": {"door": 0.9}},
            ],
            "randomization": {"cube": {"xy": 0.05}},
        },
        robot="unitree_go2",
    )
    assert scene.robot.name == "unitree_go2" and scene.controller == "joint_pos"
    a, b, again = scene.episode_init(0), scene.episode_init(1), scene.episode_init(0)
    assert a == again and a.objects["cube"] != b.objects["cube"]
    assert abs(a.objects["cube"][0][0] - 0.1) <= 0.05 and b.joints["door"] == 0.9
    assert a.robot_joints == (0.0, 0.8, -1.5) * 4


def test_physics_selection() -> None:
    assert choose_physics("reference", "json") == "reference"
    assert choose_physics("auto", "json") == "native"
    assert choose_physics("auto", "no_such_simulator_module") == "reference"
    with pytest.raises(RuntimeError, match="needs"):
        choose_physics("native", "no_such_simulator_module")


def test_compose_mjcf_is_well_formed_mujoco_xml() -> None:
    import yaml

    scene = NativeScene.parse(
        yaml.safe_load(NATIVE_SCENE_YAML) | {"joints": {"door": {"handle": [0, 0, 0.5]}}}
    )
    root = ET.fromstring(compose_mjcf(scene))
    names = {b.get("name") for b in root.iter("body")}
    assert {"table", "cube", "plate", "robot0_mocap", "robot0_eef", "door_handle"} <= names
    assert [w.get("body2") for w in root.iter("weld")] == ["robot0_eef"]
    assert {a.get("name") for a in root.iter("position")} == {
        "robot0_left_finger_joint_act",
        "robot0_right_finger_joint_act",
    }
    assert [cam.get("name") for cam in root.iter("camera")] == ["agentview"]
    bare = ET.fromstring(compose_mjcf(scene, handles=False, mocap=False))
    assert "door_handle" not in {b.get("name") for b in bare.iter("body")} and not list(
        bare.iter("weld")
    )
    # The MotrixSim qpos layout matches the composed MJCF's joint order.
    from chamber.engines.motrixsim.native import composed_layout

    free, ee, nq, nv = composed_layout(scene)
    sizes = {"free": (7, 6), "slide": (1, 1)}
    joints = [
        ("free" if j.tag == "freejoint" else j.get("type"))
        for j in bare.iter()
        if j.tag in ("freejoint", "joint")
    ]
    assert nq == sum(sizes[j][0] for j in joints) and nv == sum(sizes[j][1] for j in joints)
    assert free == {"cube": (0, 0)} and ee == [(7, 6)]


# --------------------------------------------------------------------------- authoring


@pytest.mark.parametrize("engine_id", WORLD_ENGINES)
def test_tasks_init_scaffolds_a_clean_zero_pack_world(tmp_path: Path, engine_id: str) -> None:
    args = [
        "tasks",
        "init",
        "test-pick",
        "--kind",
        "world",
        "--engine",
        engine_id,
        "--out",
        str(tmp_path),
    ]
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    task = tmp_path / "test-pick"
    files = sorted(p.relative_to(task).as_posix() for p in task.rglob("*") if p.is_file())
    assert files == ["instruction.md", "solution/solve.sh", "task.toml", "world/scene.yaml"]
    text = (task / "task.toml").read_text()
    assert 'format = "chamber/0.4"' in text and "entry" not in text and "pack" not in text
    lint = runner.invoke(app, ["tasks", "check", str(task), "--json"])
    assert lint.exit_code == 0, lint.output
    assert json.loads(lint.output) == []
    assert not any((task / name).exists() for name in ("environment", "tests", ".chamber"))
    compile(
        (task / "solution/solve.sh").read_text().split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0],
        "solve.py",
        "exec",
    )
