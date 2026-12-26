"""Wave C3: the Isaac Sim and vectorized-physics benchmark suites as zero-pack chamber/0.4
datasets (`benchmarks/{robodojo,mind2act,genesis,mjwarp,newton,motrixsim}`).

* Every task is a clean chamber/0.4 source: no `packs` / `entry` / `engine_lock`, no
  generated dirs, no `verify/checks.py` (graded by its `world/scene.yaml`), and its
  converter regenerates it (and the suite's `dataset.toml`) byte for byte.
* Every task's oracle `solution/solve.sh`, run against the engine's built-in native world
  served by `world_main` (reference physics on CPU-only hosts), scores 1.0 on every reward
  key through `chamber.runtime.verify_runner`; a no-op episode scores 0.0 on every key.
* `mind2act/pr1` is the Tier-2 showcase: its `world/hooks.py` turns the carriage joint into
  a resistance through `HookWorldView` only.
* The four vectorized engines run the same oracles on one env of a 3-env
  `BatchedWorldAdapter` batch, leaving the other envs untouched.
"""

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from chamber.cli.main import app
from chamber.datasets import load_dataset
from chamber.format.build import load_runtime_spec, verify_env
from chamber.format.stage import stage_task
from chamber.runtime import verify_runner as vr
from chamber.runtime import world_main
from chamber.sdk.batched_world import BatchedToSingleView, BatchedWorldAdapter
from chamber.sdk.config import WorldConfig
from chamber.sdk.record import SECRET_ENV, claim_process_secret, reset_process_secret
from chamber.sdk.world import Action
from chamber.spec.engines import ENGINES
from chamber.spec.wire import TASK_WORLD_DIR

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:  # `converters/` is a top-level package next to `src/`.
    sys.path.insert(0, str(REPO))

import converters  # noqa: E402

BENCHMARKS = REPO / "benchmarks"
SECRET = "wave-c3-test-secret"
GENERATED = ("environment", "tests", ".chamber")
# task -> (engine, world class, reward keys)
TASKS = {
    "robodojo/general-pickup": (
        "isaacsim@5.1",
        "IsaacSimNativeWorld",
        ["success", "grasped_pepper"],
    ),
    "mind2act/pr1": ("isaacsim@5.1", "IsaacSimNativeWorld", ["success", "carriage_moved"]),
    "genesis/deformable-push": (
        "genesis@0.2",
        "GenesisNativeWorld",
        ["contact", "at_goal", "success"],
    ),
    "mjwarp/g1-balance": (
        "mjwarp@0.1",
        "MJWarpNativeWorld",
        ["success", "ankles_level", "hips_level"],
    ),
    "newton/cable-route": (
        "newton@1.0",
        "NewtonNativeWorld",
        ["cable_grasped", "routed_clip", "success"],
    ),
    "motrixsim/quadruped-walk": (
        "motrixsim@1.0",
        "MotrixSimNativeWorld",
        ["success", "first_stride", "second_stride"],
    ),
}
SUITES = sorted({name.split("/")[0] for name in TASKS})
VECTORIZED = [name for name, (engine, *_) in TASKS.items() if engine != "isaacsim@5.1"]
REMOVED_PACKS = ["robodojo", "mind2act", "genesis", "mjwarp", "newton", "motrixsim"]
REMOVED_EXAMPLES = [
    "robodojo-general-pickup",
    "mind2act-pr1",
    "genesis-deformable-push",
    "mjwarp-g1-balance",
    "newton-cable-route",
    "motrixsim-quadruped-walk",
]
runner = CliRunner()


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in (SECRET_ENV, "CHAMBER_TRACKS", "CHAMBER_TASK_WORLD_DIR"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CHAMBER_WORLD_UNTRUSTED_ROOTS", "/nonexistent-untrusted-root")
    reset_process_secret()
    yield
    reset_process_secret()


# --------------------------------------------------------------------------- helpers


class Staged:
    """A staged task: its world config (paths mapped into the staging dir) and grader."""

    def __init__(self, name: str, tmp: Path) -> None:
        self.tmp = tmp
        self.path = stage_task(BENCHMARKS / name, tmp / "cache")
        self.spec, _ = load_runtime_spec(self.path)
        env = self.spec.process("world").env
        self.config = json.loads(env["CHAMBER_WORLD_CONFIG"])
        self.config["scene_config"] = self.config["scene_config"].replace(
            TASK_WORLD_DIR, str(self.path / "world")
        )
        self.world_dir = self.path / "world"
        self.artifacts = tmp / "artifacts"

    def env(self) -> dict[str, str]:
        pythonpath = os.pathsep.join(
            filter(None, [str(REPO / "src"), os.environ.get("PYTHONPATH")])
        )
        return {
            **os.environ,
            "PYTHONPATH": pythonpath,
            "CHAMBER_TASK_WORLD_DIR": str(self.world_dir),
            "CHAMBER_ENGINE": self.spec.engine_id,
            "CHAMBER_ARTIFACTS_DIR": str(self.artifacts),
            SECRET_ENV: SECRET,
        }

    def world_class(self):
        return world_main.load_adapter_class(
            self.config["entry"], {**os.environ, "CHAMBER_ENGINE": self.spec.engine_id}
        )

    def world(self, monkeypatch):
        monkeypatch.setenv(SECRET_ENV, SECRET)
        monkeypatch.setenv("CHAMBER_TASK_WORLD_DIR", str(self.world_dir))
        claim_process_secret()
        return self.world_class().from_config(
            WorldConfig.from_mapping(self.config),
            seed=0,
            max_steps=self.spec.world.max_steps,
            blind=True,
            artifacts_dir=str(self.artifacts),
        )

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

    def record(self) -> dict:
        return json.loads((self.artifacts / "episode_record.json").read_text())


def _oracle_source(name: str) -> str:
    text = (BENCHMARKS / name / "solution" / "solve.sh").read_text()
    return text.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]


def _run_oracle(staged: Staged) -> str:
    """Serve the staged task with `world_main`, run its solve.sh; return world_main's stderr."""
    env = {
        **staged.env(),
        "CHAMBER_WORLD_CONFIG": json.dumps(staged.config),
        "CHAMBER_MAX_STEPS": str(staged.spec.world.max_steps),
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
            env={**env, "CHAMBER_WORLD_PORT": port, "PATH": path},
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert run.returncode == 0, run.stderr
    finally:
        proc.terminate()
        _, err = proc.communicate(timeout=20)
    return err


class BatchedClient:
    """`WorldClient` on env `env` of a `BatchedWorldAdapter` (the other envs are held)."""

    def __init__(self, batched, env: int, task_text: str) -> None:
        self.batched, self.env, self.task_text = batched, env, task_text

    def wait_ready(self, timeout_s: float = 0.0) -> dict:
        return {"ready": True}

    def spec(self):
        return SimpleNamespace(task_text=self.task_text)

    def observe(self, cameras=None):
        return SimpleNamespace(proprio=self.batched.observe_batch()[self.env].proprio)

    def act_action(self, action):
        assert action.tool == "step"
        for _ in range(int(action.args.get("repeat", 1))):
            actions = [None] * self.batched.num_envs
            actions[self.env] = action.args["action"]
            state = self.batched.step_batch(actions)[self.env]
        return SimpleNamespace(proprio=state.proprio)

    def finish(self):
        return SimpleNamespace(model_dump=lambda: {"finished": True})


# --------------------------------------------------------------------------- sources


def test_zero_packs_and_no_legacy_examples() -> None:
    for name in REMOVED_PACKS:
        assert not (REPO / "packs" / f"chamber-{name}").exists(), name
    for name in REMOVED_EXAMPLES:
        assert not (REPO / "examples" / name).exists(), name


@pytest.mark.parametrize("name", list(TASKS))
def test_task_sources_are_clean_chamber_04(name: str) -> None:
    task = BENCHMARKS / name
    engine, _, keys = TASKS[name]
    text = (task / "task.toml").read_text()
    assert 18 <= len(text.splitlines()) <= 30
    for forbidden in ("packs", "entry", "engine_lock", "network_mode", "cpus", "memory_mb"):
        assert forbidden not in text, forbidden
    meta = tomllib.loads(text)["metadata"]["chamber"]
    assert meta["format"] == "chamber/0.4" and meta["kind"] == "world"
    assert meta["engine"] == engine and meta["verify"]["reward_keys"] == keys
    files = sorted(p.relative_to(task).as_posix() for p in task.rglob("*") if p.is_file())
    expected = ["instruction.md", "solution/solve.sh", "task.toml", "world/scene.yaml"]
    if name == "mind2act/pr1":
        expected.append("world/hooks.py")
    assert files == sorted(expected)
    assert not any((task / g).exists() for g in GENERATED) and not (task / "verify").exists()
    assert os.access(task / "solution" / "solve.sh", os.X_OK)
    compile(_oracle_source(name), "solve.py", "exec")


def test_suite_datasets_list_their_tasks() -> None:
    for suite in SUITES:
        dataset = load_dataset(BENCHMARKS / suite / "dataset.toml")
        tasks = [n for n in TASKS if n.startswith(f"{suite}/")]
        assert dataset.kind == "world"
        assert [str(p.relative_to(BENCHMARKS)) for p in dataset.task_dirs()] == tasks
        engines = {TASKS[n][0] for n in tasks}
        assert set(dataset.engines) == engines


def test_tasks_check_reports_zero_findings() -> None:
    result = runner.invoke(app, ["tasks", "check", *(str(BENCHMARKS / n) for n in TASKS), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == []


@pytest.mark.parametrize("suite", SUITES)
def test_converters_regenerate_the_suites_byte_for_byte(suite: str, tmp_path: Path) -> None:
    conv = converters.get(suite)
    assert set(conv.suites()) == {suite}
    assert (BENCHMARKS / suite / "dataset.toml").read_text() == conv.suites()[suite].toml()
    for name in conv.tasks():
        task = BENCHMARKS / name
        on_disk = {
            p.relative_to(task).as_posix(): p for p in sorted(task.rglob("*")) if p.is_file()
        }
        rendered = conv.render(name)
        assert sorted(rendered) == sorted(on_disk)
        for rel, (body, mode) in rendered.items():
            assert on_disk[rel].read_text() == body, rel
            assert on_disk[rel].stat().st_mode & 0o777 == mode, rel
    conv.write_suite(suite, tmp_path)
    for name in conv.tasks():
        result = conv.write(name, tmp_path)
        assert result.engine_lock and result.engine_lock.startswith("sha256:")
        assert not any((result.task_dir / g).exists() for g in GENERATED)


# --------------------------------------------------------------------------- grading


@pytest.mark.parametrize("name", list(TASKS))
def test_oracle_scores_one_on_every_key(name: str, tmp_path: Path, monkeypatch) -> None:
    staged = Staged(name, tmp_path)
    engine, world_cls, keys = TASKS[name]
    assert staged.config["entry"] == ENGINES[engine].default_adapter
    assert staged.config["entry"].endswith(f":{world_cls}")
    err = _run_oracle(staged)
    assert f"adapter={staged.config['entry']}" in err
    metrics = staged.record()["metrics"]
    assert metrics["physics_backend"] == "reference" and metrics["success"] == 1.0
    assert metrics["engine"] == engine.split("@")[0]
    rewards, details = staged.grade(monkeypatch)
    assert rewards == dict.fromkeys(keys, 1.0)
    assert details["graded_by"] == "scene"
    if name == "mind2act/pr1":
        assert metrics["resistance_ohm"] == pytest.approx(28.5, abs=0.15)
        assert metrics["flags"] == {"resistance_in_range": True}


@pytest.mark.parametrize("name", list(TASKS))
def test_nop_scores_zero_on_every_key(name: str, tmp_path: Path, monkeypatch) -> None:
    staged = Staged(name, tmp_path)
    world = staged.world(monkeypatch)
    assert type(world).__name__ == TASKS[name][1] and world.diagnostics["physics_backend"] == (
        "reference"
    )
    dim = world.spec().action_schema["dim"]
    world.act(Action(tool="step", args={"action": [0.0] * dim, "repeat": 10}))
    world.finish()
    rewards, _ = staged.grade(monkeypatch)
    assert rewards == dict.fromkeys(TASKS[name][2], 0.0)


def test_mind2act_hooks_use_only_the_hook_world_view(tmp_path: Path, monkeypatch) -> None:
    hooks = BENCHMARKS / "mind2act" / "pr1" / "world" / "hooks.py"
    source = hooks.read_text()
    assert len(source.splitlines()) <= 30 and "import" not in source
    staged = Staged("mind2act/pr1", tmp_path)
    world = staged.world(monkeypatch)
    hook = world.task.hooks
    assert hook is not None and hook.on_reset is not None and hook.on_step is not None
    # on_reset measured the starting carriage (10 ohm mark): out of range.
    assert world.episode.flags == {"resistance_in_range": False}
    assert world.episode.hook_metrics == {"resistance_ohm": 10.0}
    world.finish()
    assert staged.grade(monkeypatch)[0] == {"success": 0.0, "carriage_moved": 0.0}


@pytest.mark.parametrize("name", VECTORIZED)
def test_vectorized_oracles_on_one_env_of_a_batch(name: str, tmp_path: Path, monkeypatch) -> None:
    staged = Staged(name, tmp_path)
    monkeypatch.setenv("CHAMBER_TASK_WORLD_DIR", str(staged.world_dir))
    cls = staged.world_class()
    assert issubclass(cls, BatchedToSingleView)
    batched = cls.batched_world(WorldConfig.from_mapping(staged.config), num_envs=3)
    assert isinstance(batched, BatchedWorldAdapter) and batched.num_envs == 3
    batched.prewarm()
    batched.reset_batch([0, 1, 2])
    before = [s.proprio for s in batched.observe_batch()]
    client = BatchedClient(batched, 1, batched.task_text)
    monkeypatch.setattr("chamber.runtime.client.WorldClient", lambda *a, **k: client)
    exec(compile(_oracle_source(name), "solve.py", "exec"), {"__name__": "__main__"})
    assert batched.is_success_batch() == [False, True, False]
    metrics = batched.metrics_batch()
    assert set(metrics[1]["stages"]) == set(metrics[1]["stage_names"])
    assert metrics[0]["stages"] == {} and metrics[2]["stages"] == {}
    after = [s.proprio for s in batched.observe_batch()]
    assert after[0] == before[0] and after[2] == before[2]
    batched.close()
