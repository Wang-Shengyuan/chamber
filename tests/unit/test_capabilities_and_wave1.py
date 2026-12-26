"""Wave-1A: `EngineCapabilities`, the additive schema refinements, the `chamber.sdk`
protocols (`BatchedWorldAdapter`, `BuildEngineTool`, `EngineLifecycle`, mesh checks) and
four engines first onboarded as packs (Genesis, MuJoCo Warp, Sculta, Bob). Since
chamber/0.4 their manifests are built into Chamber (`chamber/engines/manifests/`), the
Sculta / Bob build tools live in `chamber.engines.{sculta,bob}`, the Genesis / MuJoCo Warp
worlds are the engines' built-in native worlds, and every task is a zero-pack benchmark
(`benchmarks/{genesis,mjwarp,sculta,bob}/`; their oracles are covered by the Wave C tests).

Nothing here needs a GPU or the engines themselves: the native worlds run their
deterministic reference physics, and the build tools run against stub binaries (or their
pure-Python reference kernels).
"""

import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import tomli_w

from chamber.format.build import BUILD_RULES, load_runtime_spec, verify_env
from chamber.format.lint import DEFAULT_RULES, lint_chamber_task
from chamber.format.runtime_spec import lower_task_dir
from chamber.format.stage import stage_task
from chamber.sdk.batched_world import (
    BatchedWorldAdapter,
    SingleToBatchedBridge,
)
from chamber.sdk.build_tool import (
    BuildEngineTool,
    BuildEngineUnavailableError,
    BuildRequest,
    call_mcp_tool,
)
from chamber.sdk.config import WorldConfig
from chamber.sdk.lifecycle import EngineLifecycle, prewarm_engine
from chamber.sdk.mesh import check_mesh, check_stl, read_stl, stl_bytes
from chamber.sdk.world import Action, WorldAdapter
from chamber.spec import engines as spec_engines
from chamber.spec.engines import (
    ENGINES,
    EngineCapabilities,
    EngineManifestError,
    profile_from_manifest,
)
from chamber.spec.runtime_spec import canonical_json, task_world_env
from chamber.spec.schema import ChamberMeta, EmbodimentSpec, ObserveSpec, VerifySpec
from chamber.spec.wire import TASK_WORLD_DIR

np = pytest.importorskip("numpy")

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from converters.bob import BobConverter  # noqa: E402
from converters.genesis import GenesisConverter  # noqa: E402
from converters.mjwarp import MJWarpConverter  # noqa: E402
from converters.sculta import ScultaConverter  # noqa: E402
from tests.unit import build_harness as harness  # noqa: E402

EXAMPLES = REPO / "examples"
BENCHMARKS = REPO / "benchmarks"
NO_PYC = {"PYTHONDONTWRITEBYTECODE": "1"}
# The four Wave-1 engines: pack -> (engine id, benchmark task, converter, expected capabilities).
WAVE1 = {
    "genesis": (
        "genesis@0.2",
        "genesis/deformable-push",
        GenesisConverter,
        {
            "paradigm": "interactive_world",
            "parallelism": "vectorized",
            "max_envs": 64,
            "warm_reset": True,
            "prewarm_jit": True,
            "headless_gl": "vulkan",
            "transport": "http",
        },
    ),
    "mjwarp": (
        "mjwarp@0.1",
        "mjwarp/g1-balance",
        MJWarpConverter,
        {
            "paradigm": "interactive_world",
            "parallelism": "vectorized",
            "max_envs": 128,
            "warm_reset": True,
            "prewarm_jit": True,
            "headless_gl": "egl",
            "transport": "http",
        },
    ),
    "sculta": (
        "sculta@0.1",
        "sculta/mcp-gear",
        ScultaConverter,
        {
            "paradigm": "artifact_build",
            "transport": "mcp_native",
            "headless_gl": "none",
            "typical_vram_gb": 0.0,
            "warm_reset": True,
        },
    ),
    "bob": (
        "bob@0.1",
        "bob/rattle-scene",
        BobConverter,
        {
            "paradigm": "artifact_build",
            "transport": "cli",
            "headless_gl": "none",
            "typical_vram_gb": 0.0,
            "warm_reset": True,
        },
    ),
}
NEW_BENCHMARKS = sorted(task for _, task, _, _ in WAVE1.values())
BUILD_BENCHMARKS = sorted(
    task for _, task, _, caps in WAVE1.values() if caps["paradigm"] == "artifact_build"
)


# The chamber/0.3 examples committed before Wave-1A (pinned so later waves may use the new
# fields; every benchmark example became a chamber/0.4 benchmark).
OLD_EXAMPLES = ["custom-box-push", "dummy-reach"]


# --------------------------------------------------------------------------- capabilities


def test_capabilities_defaults_are_conservative() -> None:
    caps = EngineCapabilities()
    assert caps.model_dump() == {
        "paradigm": "interactive_world",
        "parallelism": "single_env",
        "max_envs": 1,
        "warm_reset": False,
        "prewarm_jit": False,
        "headless_gl": "none",
        "transport": "http",
        "typical_vram_gb": 0.0,
        "deterministic_seed": True,
        "scaffold": None,
    }
    assert not caps.vectorized and caps.envs_per_process(32) == 1
    wide = EngineCapabilities(parallelism="vectorized", max_envs=64)
    assert wide.vectorized and wide.envs_per_process(32) == 32 and wide.envs_per_process(99) == 64


def test_capabilities_validate() -> None:
    with pytest.raises(ValueError, match="needs parallelism = 'vectorized'"):
        EngineCapabilities(max_envs=4)
    with pytest.raises(ValueError):
        EngineCapabilities(transport="carrier_pigeon")
    with pytest.raises(ValueError):
        EngineCapabilities(headless_gl="directx")


@pytest.mark.parametrize(
    ("kinds", "paradigm"),
    [
        (["world"], "interactive_world"),
        (["build"], "artifact_build"),
        (["world", "build"], "hybrid"),
    ],
)
def test_paradigm_defaults_to_the_kinds(kinds: list[str], paradigm: str) -> None:
    profile = profile_from_manifest({"id": "x@1", "kinds": kinds, "locked": {"world_command": []}})
    assert profile.capabilities.paradigm == paradigm


def test_paradigm_must_serve_the_kinds() -> None:
    data = {"id": "x@1", "kinds": ["build"], "capabilities": {"paradigm": "interactive_world"}}
    with pytest.raises(EngineManifestError, match="serves kinds"):
        profile_from_manifest(data)
    with pytest.raises(EngineManifestError, match="capabilities.gpu_magic"):
        profile_from_manifest({"id": "x@1", "capabilities": {"gpu_magic": True}})


def test_capabilities_never_enter_the_lock() -> None:
    """Two profiles that differ only in capabilities lower to byte-identical JSON (a
    chamber/0.3 task; chamber/0.4 resources default from `typical_vram_gb` on purpose)."""
    task = EXAMPLES / "dummy-reach"
    base = lower_task_dir(task, write_lock=False)
    engine = ENGINES[base.meta.engine]
    other = engine.model_copy(
        update={
            "capabilities": EngineCapabilities(
                parallelism="vectorized", max_envs=256, warm_reset=True, typical_vram_gb=40.0
            )
        }
    )
    again = lower_task_dir(task, engine_profile=other, write_lock=False)
    assert canonical_json(again.runtime_spec) == canonical_json(base.runtime_spec)
    assert again.engine_lock == base.engine_lock == base.previous_lock


def test_builtin_manifests_declare_capabilities() -> None:
    caps = {k: ENGINES[k].capabilities for k in ("dummy@0.1", "mujoco@3.2", "blender@4.2")}
    assert caps["dummy@0.1"].paradigm == "hybrid"
    assert caps["mujoco@3.2"].headless_gl == "egl"
    assert caps["blender@4.2"].paradigm == "artifact_build"
    assert caps["blender@4.2"].transport == "cli"
    assert ENGINES["isaacsim@5.1"].capabilities.prewarm_jit


@pytest.mark.parametrize("pack", sorted(WAVE1))
def test_wave1_engines_are_built_in(pack: str) -> None:
    engine_id, _, _, expected = WAVE1[pack]
    source = Path(spec_engines.ENGINE_SOURCES[engine_id])
    assert source == spec_engines.MANIFEST_DIR / f"{engine_id}.toml"
    caps = ENGINES[engine_id].capabilities.model_dump()
    assert {k: caps[k] for k in expected} == expected
    # The packs are gone: the engine, its native world or build tool are core.
    assert not (REPO / "packs" / f"chamber-{pack}").exists()
    assert (REPO / "src" / "chamber" / "engines" / pack).is_dir()


def test_capabilities_drive_scheduling_without_engine_names() -> None:
    """What a pool would do: pick envs per process and prewarm purely from capabilities."""
    plan = {
        engine_id: ENGINES[engine_id].capabilities.envs_per_process(100)
        for engine_id, _, _, _ in WAVE1.values()
    }
    assert plan == {"genesis@0.2": 64, "mjwarp@0.1": 100, "sculta@0.1": 1, "bob@0.1": 1}
    by_paradigm = {
        e.engine_id for e in ENGINES.values() if e.capabilities.paradigm == "artifact_build"
    }
    assert {"blender@4.2", "sculta@0.1", "bob@0.1"} <= by_paradigm


# --------------------------------------------------------------------------- core stays generic


def test_core_names_engines_only_in_the_engine_layer() -> None:
    """Engines are built in (`chamber.engines`); nothing else in core names one."""
    pattern = re.compile(r"genesis|mjwarp|sculta|\bbob\b", re.IGNORECASE)
    allowed = (
        REPO / "src" / "chamber" / "engines",
        REPO / "src" / "chamber" / "spec" / "engines.py",
    )
    hits = [
        f"{path.relative_to(REPO)}:{n}"
        for path in sorted((REPO / "src" / "chamber").rglob("*"))
        if path.suffix in {".py", ".toml"}
        and not any(path == a or path.is_relative_to(a) for a in allowed)
        for n, line in enumerate(path.read_text().splitlines(), 1)
        if pattern.search(line)
    ]
    assert hits == []


@pytest.mark.parametrize(
    "module",
    [
        "chamber.sdk.batched_world",
        "chamber.sdk.build_tool",
        "chamber.sdk.lifecycle",
        "chamber.sdk.mesh",
    ],
)
def test_new_sdk_modules_load_no_harbor(module: str) -> None:
    code = (
        f"import sys, {module}\n"
        "assert not [m for m in sys.modules if m == 'harbor' or m.startswith('harbor.')]\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO)
    assert out.returncode == 0, out.stderr


# --------------------------------------------------------------------------- schema


def test_additive_fields_are_omitted_while_unset() -> None:
    assert EmbodimentSpec(robot="panda").model_dump() == {
        "robot": "panda",
        "gripper": None,
        "arms": None,
    }
    full = EmbodimentSpec(robot="unitree_g1", base="biped", dof=29, torso="lift")
    assert full.model_dump()["base"] == "biped" and full.model_dump()["dof"] == 29
    assert "camera_hw" not in ObserveSpec().model_dump()
    assert ObserveSpec(cameras=["a", "b"], camera_hw={"b": (32, 48)}).model_dump(mode="json")[
        "camera_hw"
    ] == {"b": [32, 48]}
    assert "stages" not in VerifySpec(entry="v.py").model_dump()


def test_camera_hw_overrides_image_hw() -> None:
    observe = ObserveSpec(
        cameras=["head", "wrist"], image_hw=(128, 128), camera_hw={"wrist": (64, 96)}
    )
    assert observe.hw("head") == (128, 128) and observe.hw("wrist") == (64, 96)
    with pytest.raises(ValueError, match="unknown camera"):
        ObserveSpec(cameras=["head"], camera_hw={"wrist": (64, 64)})
    with pytest.raises(ValueError, match="positive"):
        ObserveSpec(cameras=["head"], camera_hw={"head": (0, 64)})
    cfg = WorldConfig.from_mapping({"observe": observe.model_dump(mode="json")})
    assert cfg.hw("wrist") == (64, 96) and cfg.hw("head") == (128, 128)


def test_stages_must_be_reward_keys() -> None:
    ok = VerifySpec(entry="v.py", reward_keys=["a", "b", "success"], stages=["a", "b"])
    assert ok.stages == ["a", "b"]
    with pytest.raises(ValueError, match="not in verify.reward_keys"):
        VerifySpec(entry="v.py", reward_keys=["success"], stages=["opened"])
    with pytest.raises(ValueError, match="unique"):
        VerifySpec(entry="v.py", reward_keys=["a", "success"], stages=["a", "a"])


def _meta(**chamber: object) -> dict:
    base = {
        "format": "chamber/0.2",
        "kind": "world",
        "engine": "dummy@0.1",
        "verify": {"entry": "verify/checks.py"},
        "world": {"adapter": "chamber.runtime.dummy:DummyWorld", "scene": {}},
    }
    return {**base, **chamber}


def test_new_fields_need_chamber_03() -> None:
    staged = _meta(verify={"entry": "v.py", "reward_keys": ["a", "success"], "stages": ["a"]})
    with pytest.raises(ValueError, match="verify.stages require format"):
        ChamberMeta.model_validate(staged)
    wide = _meta()
    wide["world"] = {
        **wide["world"],
        "observe": {"cameras": ["a"], "camera_hw": {"a": [8, 8]}},
    }
    with pytest.raises(ValueError, match="observe.camera_hw require format"):
        ChamberMeta.model_validate(wide)


@pytest.mark.parametrize("task", OLD_EXAMPLES)
def test_existing_locks_are_byte_identical(task: str) -> None:
    """The lock hashes the canonical JSON, so an equal lock means byte-identical JSON."""
    result = lower_task_dir(EXAMPLES / task, write_lock=False)
    assert result.engine_lock == result.previous_lock
    payload = canonical_json(result.runtime_spec)
    for key in ("camera_hw", "stages", "base", "torso", "dof"):
        assert f'"{key}":' not in payload


def test_new_fields_enter_the_lock(tmp_path: Path) -> None:
    """A chamber/0.3 task that sets the additive fields locks them (and changes its lock)."""
    task = tmp_path / "wide"
    shutil.copytree(EXAMPLES / "dummy-reach", task)
    data = tomllib.loads((task / "task.toml").read_text())
    meta = data["metadata"]["chamber"]
    meta["embodiment"] |= {"base": "biped", "dof": 29}
    meta["world"]["observe"] = {"cameras": ["top", "side"], "camera_hw": {"side": [96, 160]}}
    meta["verify"]["stages"] = ["progress"]
    (task / "task.toml").write_text(tomli_w.dumps(data))
    lowered = lower_task_dir(task, write_lock=False)
    assert lowered.engine_lock != lowered.previous_lock
    spec = lowered.runtime_spec
    assert spec.embodiment.base == "biped" and spec.embodiment.dof == 29
    config = json.loads(task_world_env(lowered.meta)["CHAMBER_WORLD_CONFIG"])
    assert config["observe"]["camera_hw"] == {"side": [96, 160]}
    assert spec.verify.stages == ["progress"]
    assert verify_env(spec)["CHAMBER_VERIFY_STAGES"] == "progress"
    assert '"stages":["progress"]' in canonical_json(spec)


# --------------------------------------------------------------------------- lifecycle


class _Warm:
    def __init__(self) -> None:
        self.calls = 0

    def prewarm(self) -> None:
        self.calls += 1


def test_prewarm_is_gated_by_capabilities() -> None:
    engine = _Warm()
    assert isinstance(engine, EngineLifecycle)
    assert prewarm_engine(engine, EngineCapabilities()) is None and engine.calls == 0
    assert prewarm_engine(engine, EngineCapabilities(prewarm_jit=True)) >= 0 and engine.calls == 1
    with pytest.raises(TypeError, match="declares prewarm_jit"):
        prewarm_engine(object(), EngineCapabilities(prewarm_jit=True))


# --------------------------------------------------------------------------- batched worlds


def _native_config(task: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> WorldConfig:
    """The world config of a staged zero-pack benchmark (scene paths mapped to the stage)."""
    staged = stage_task(BENCHMARKS / task, tmp_path / "cache")
    spec, _ = load_runtime_spec(staged)
    config = json.loads(spec.process("world").env["CHAMBER_WORLD_CONFIG"])
    config["scene_config"] = config["scene_config"].replace(TASK_WORLD_DIR, str(staged / "world"))
    monkeypatch.setenv("CHAMBER_TASK_WORLD_DIR", str(staged / "world"))
    return WorldConfig.from_mapping(config)


def test_single_to_batched_bridge_over_any_vector_world(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chamber.engines.mjwarp.native import MJWarpNativeWorld

    cfg = _native_config("mjwarp/g1-balance", tmp_path, monkeypatch)
    bridge = SingleToBatchedBridge.of(
        lambda: MJWarpNativeWorld.from_config(cfg, max_steps=50, artifacts_dir=str(tmp_path / "a")),
        2,
    )
    assert isinstance(bridge, BatchedWorldAdapter) and bridge.num_envs == 2
    assert bridge.action_dim == 29
    states = bridge.reset_batch([0, 1])
    for _ in range(50):
        states = bridge.step_batch([[0.0] * bridge.action_dim, None])
    assert bridge.worlds[0].step == 50 and bridge.worlds[1].step == 0
    assert len(states) == 2 and len(bridge.is_success_batch()) == 2
    assert bridge.metrics_batch()[0]["physics_backend"] == "reference"
    with pytest.raises(ValueError, match="at least one world"):
        SingleToBatchedBridge([])


def test_batched_to_single_view_shares_one_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chamber.engines.genesis.native import GenesisNativeWorld

    cfg = _native_config("genesis/deformable-push", tmp_path, monkeypatch)
    batch = GenesisNativeWorld.batched_world(cfg, num_envs=2)
    assert isinstance(batch, BatchedWorldAdapter) and isinstance(batch, EngineLifecycle)
    batch.reset_batch([0, 1])
    views = [
        GenesisNativeWorld(cfg, world=batch, index=i, seed=i, artifacts_dir=str(tmp_path / str(i)))
        for i in range(2)
    ]
    assert all(isinstance(v, WorldAdapter) for v in views)
    before = [s.proprio for s in batch.observe_batch()]
    views[1].act(Action(tool="step", args={"action": [1.0, 0.0], "repeat": 5}))
    after = [s.proprio for s in batch.observe_batch()]
    assert views[1].step == 5 and views[0].step == 0
    assert after[0] == before[0] and after[1] != before[1]
    with pytest.raises(ValueError, match="outside the batch"):
        GenesisNativeWorld(cfg, world=batch, index=2)


# --------------------------------------------------------------------------- build tools


def _stub(bin_dir: Path, name: str, body: str) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    path = bin_dir / name
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


SCULTA_MCP_STUB = """
import json, sys
from pathlib import Path
from converters.families.sculta_gear import GearSpec, gear_stl
root = Path(sys.argv[sys.argv.index("--root") + 1]).resolve()
for line in sys.stdin:
    msg = json.loads(line)
    if msg.get("method") == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": {"capabilities": {}}}))
    elif msg.get("method") == "tools/call":
        args = msg["params"]["arguments"]
        outs = [Path(o).resolve() for o in args["out"]]
        if any(root not in o.parents for o in outs) or "box(" not in args["code"]:
            result = {"isError": True, "content": [{"type": "text", "text": "ERR"}]}
        else:
            for o in outs:
                o.write_bytes(gear_stl(GearSpec(18, 2.0, 6.0, 8.0)))
            result = {"content": [{"type": "text", "text": "OK parts=1 WT=ok"}]}
        print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}))
    sys.stdout.flush()
"""

BOB_STUB = """
import sys
from pathlib import Path
from converters.families.bob_rattle import RattleSpec, rattle_mesh, rattle_stl, render_preview
args = sys.argv[1:]
assert args[:2] == ["eval", "--json"] and Path(args[-1]).is_file(), args
spec = RattleSpec(120.0, 50.0, 14.0)
for flag, name in zip(args[2:-1:2], args[3:-1:2]):
    if flag == "--out":
        Path(name).write_bytes(rattle_stl(spec))
    elif flag == "--render":
        Path(name).write_bytes(render_preview(*rattle_mesh(spec), 64, 48))
print('{"parts": 1}')
"""


def test_sculta_tool_speaks_mcp_native(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chamber.engines.sculta.tool import ScultaBuildTool

    tool = ScultaBuildTool()
    assert isinstance(tool, BuildEngineTool)
    assert tool.transport == ENGINES[tool.engine_id].capabilities.transport == "mcp_native"
    monkeypatch.setenv("PATH", str(tmp_path / "none"))
    assert not tool.available()
    request = BuildRequest(
        source='units("mm")\ng = box(1, 1, 1)', outputs=("gear.stl",), workdir=tmp_path / "w"
    )
    with pytest.raises(BuildEngineUnavailableError):
        tool.build(request)
    _stub(tmp_path / "bin", "sculta-mcp", SCULTA_MCP_STUB)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(sys.path))
    result = tool.build(request)
    assert result.backend == "mcp_native" and "WT=ok" in result.log
    assert result.watertight and result.meshes["gear.stl"].genus == 1
    with pytest.raises(Exception, match="failed"):
        call_mcp_tool(
            ["sculta-mcp", "--root", str(tmp_path / "w")],
            "eval",
            {"code": "g = box(1, 1, 1)", "out": ["/etc/escape.stl"]},
            cwd=tmp_path,
            timeout_s=30,
        )


def test_bob_tool_cli_and_reference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from chamber.engines.bob.tool import BobBuildTool
    from converters.families.bob_rattle import RattleSpec, rattle_stl

    tool = BobBuildTool()
    assert isinstance(tool, BuildEngineTool) and tool.transport == "cli"
    monkeypatch.setenv("PATH", str(tmp_path / "none"))

    def reference(workdir: Path) -> None:
        (workdir / "rattle.stl").write_bytes(rattle_stl(RattleSpec(120.0, 50.0, 14.0)))

    fallback = tool.build(
        BuildRequest(
            source="", outputs=("rattle.stl",), workdir=tmp_path / "r", reference=reference
        )
    )
    assert fallback.backend == "reference" and fallback.watertight
    _stub(tmp_path / "bin", "bob", BOB_STUB)
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(sys.path))
    result = tool.build(
        BuildRequest(
            source="r = sphere(1)", outputs=("rattle.stl", "render.png"), workdir=tmp_path / "c"
        )
    )
    assert result.backend == "cli" and result.watertight
    assert set(result.meshes) == {"rattle.stl"}
    assert (tmp_path / "c" / "scene.pipe").read_text() == "r = sphere(1)"


def test_mesh_checks_find_holes_flips_and_genus(tmp_path: Path) -> None:
    from converters.families.bob_rattle import RattleSpec, rattle_mesh
    from converters.families.sculta_gear import GearSpec, gear_mesh

    vertices, faces = gear_mesh(GearSpec(12, 1.5, 4.0, 3.0))
    gear = check_mesh(vertices, faces)
    assert gear.watertight and gear.components == 1 and gear.genus == 1 and gear.volume > 0
    assert not check_mesh(vertices, faces[1:]).watertight  # A hole.
    flipped = [faces[0][::-1], *faces[1:]]
    assert check_mesh(vertices, flipped).inconsistent_edges > 0
    rv, rf = rattle_mesh(RattleSpec(100.0, 40.0, 10.0))
    path = tmp_path / "r.stl"
    path.write_bytes(stl_bytes(rv, rf))
    report = check_stl(path)
    assert report.watertight and report.genus == 0 and report.size[2] == pytest.approx(100.0)
    ascii_stl = (
        "solid t\n"
        + "".join(
            "facet normal 0 0 0\nouter loop\n"
            + "".join(f"vertex {x} {y} {z}\n" for x, y, z in (rv[a], rv[b], rv[c]))
            + "endloop\nendfacet\n"
            for a, b, c in rf
        )
        + "endsolid t\n"
    )
    assert check_mesh(*read_stl(ascii_stl.encode())).watertight


# --------------------------------------------------------------------------- build examples


@pytest.mark.parametrize("task", BUILD_BENCHMARKS)
def test_build_oracle_scores_one(task: str, tmp_path: Path) -> None:
    keys = lower_task_dir(BENCHMARKS / task, write_lock=False).runtime_spec.verify.reward_keys
    _trial, reward = harness.oracle_reward(BENCHMARKS / task, tmp_path)
    assert reward == dict.fromkeys(keys, 1.0)


@pytest.mark.parametrize("task", BUILD_BENCHMARKS)
def test_build_verifier_scores_nothing_without_deliverables(task: str, tmp_path: Path) -> None:
    reward = harness.verify(harness.stage(BENCHMARKS / task, tmp_path))
    assert reward["success"] == 0.0 and reward["watertight"] == 0.0


def test_sculta_verifier_rejects_a_wrong_gear(tmp_path: Path) -> None:
    from converters.families.sculta_gear import GearSpec, gear_stl

    trial = harness.stage(BENCHMARKS / "sculta/mcp-gear", tmp_path)
    (trial.out / "gear.stl").write_bytes(gear_stl(GearSpec(16, 2.0, 6.0, 8.0)))  # 16, not 18.
    reward = harness.verify(trial)
    assert reward["watertight"] == 1.0 and reward["teeth_score"] == 0.0
    assert reward["diameter_score"] < 1.0 and reward["success"] == 0.0


# --------------------------------------------------------------------------- examples


@pytest.mark.parametrize("task", NEW_BENCHMARKS)
def test_new_benchmark_has_no_generated_files(task: str) -> None:
    assert not any((BENCHMARKS / task / d).exists() for d in ("environment", "tests", ".chamber"))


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


@pytest.mark.parametrize("task", NEW_BENCHMARKS)
def test_new_benchmark_lints_clean(task: str) -> None:
    assert _lint(BENCHMARKS / task) == []


@pytest.mark.parametrize("pack", sorted(WAVE1))
def test_converter_reproduces_the_committed_example(pack: str, tmp_path: Path) -> None:
    _, task, converter, _ = WAVE1[pack]
    result = converter().write(task, tmp_path)
    committed = BENCHMARKS / task
    produced = sorted(
        p.relative_to(result.task_dir) for p in result.task_dir.rglob("*") if p.is_file()
    )
    expected = sorted(
        p.relative_to(committed)
        for p in committed.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )
    assert produced == expected
    for rel in produced:
        assert (result.task_dir / rel).read_bytes() == (committed / rel).read_bytes(), rel
    meta = tomllib.loads((committed / "task.toml").read_text())["metadata"]["chamber"]
    assert meta["engine"] == WAVE1[pack][0]


def test_no_stray_bytecode_in_new_benchmarks() -> None:
    for task in NEW_BENCHMARKS:
        assert not list((BENCHMARKS / task).rglob("__pycache__")), task
