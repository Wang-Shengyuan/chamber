"""chamber/0.4: implicit defaults, concise keys, forbidden packs, digests and engine resources
(`chamber.spec.schema.normalize_v04`, lowering), and the declarative scene mechanics
(`chamber.spec.scene`: predicates, Tier-1 triggers, stages, success)."""

import json
from pathlib import Path

import pytest
import yaml
from harbor.models.task.config import TaskConfig
from pydantic import ValidationError

from chamber.format.runtime_spec import (
    RUNTIME_SPEC_V04,
    lower_task_dir,
    resolve_engine_profile,
    task_settings,
)
from chamber.spec.runtime_spec import effective_resources, fill_task_digests, task_world_env
from chamber.spec.scene import (
    SceneDecl,
    SceneDeclError,
    WorldState,
    evaluate,
    parse_predicate,
    parse_scene_decl,
)
from chamber.spec.schema import (
    FORMAT_V04,
    FORMAT_VERSION,
    SUPPORTED_FORMATS,
    V04_SCENE_CONFIG,
    V04_VERIFY_ENTRY,
    parse_chamber_meta,
)

WORLD = {
    "format": "chamber/0.4",
    "kind": "world",
    "engine": "mujoco@3.2",
    "robot": "franka_panda",
    "controller": "osc_pose",
    "max_steps": 220,
    "observe": {"cameras": ["agentview", "robot0_eye_in_hand"], "image_hw": [256, 256]},
}
BUILD = {
    "format": "chamber/0.4",
    "kind": "build",
    "engine": "blender@4.2",
    "build": {"inputs": ["input/front.png", "input/iso.png"], "deliverables": ["model.stl"]},
}


def _meta(table: dict):
    return parse_chamber_meta({"chamber": table})


def _error(table: dict) -> str:
    with pytest.raises(ValidationError) as exc:
        _meta(table)
    return str(exc.value)


# --------------------------------------------------------------------------- schema


def test_v04_is_supported_and_the_newest() -> None:
    assert FORMAT_V04 in SUPPORTED_FORMATS and FORMAT_VERSION == FORMAT_V04


def test_concise_world_keys_and_implicit_defaults() -> None:
    meta = _meta(WORLD)
    assert meta.is_v04 and meta.is_v03  # 0.3 features stay available.
    world = meta.world
    assert world.scene.config == V04_SCENE_CONFIG == "world/scene.yaml"
    assert (world.controller, world.max_steps) == ("osc_pose", 220)
    assert world.observe.cameras == ["agentview", "robot0_eye_in_hand"]
    assert world.observe.image_hw == (256, 256)
    assert (world.clock, world.blind) == ("step", True)
    assert world.entry is None and world.packs == []
    assert meta.embodiment.robot == "franka_panda"
    assert meta.verify.entry == V04_VERIFY_ENTRY and meta.verify.reward_keys == ["success"]
    assert meta.engine_lock is None


def test_world_key_as_scene_path_and_explicit_scene_win() -> None:
    meta = _meta({**WORLD, "world": "world/kitchen.yaml"})
    assert meta.world.scene.config == "world/kitchen.yaml"
    meta = _meta({**WORLD, "world": {"scene": {"entry": "world/scene.xml"}}})
    assert meta.world.scene.config is None and meta.world.scene.entry == "world/scene.xml"
    meta = _meta({**WORLD, "entry": "kit:mujoco/MjcfWorld"})
    assert meta.world.entry == "kit:mujoco/MjcfWorld"


def test_concise_keys_conflicts_are_errors() -> None:
    assert "both at the top level and in world" in _error({**WORLD, "world": {"max_steps": 5}})
    assert "disagrees with embodiment.robot" in _error({**WORLD, "embodiment": {"robot": "ur5e"}})
    assert 'only apply to kind = "world"' in _error({**BUILD, "robot": "franka_panda"})
    v03 = {
        "format": "chamber/0.3",
        "kind": "world",
        "engine": "mujoco@3.2",
        "verify": {"entry": "verify/checks.py"},
        "world": {"entry": "kit:mujoco/X", "scene": {}, "controller": "osc_pose"},
    }
    assert "world.controller requires format" in _error(v03)


@pytest.mark.parametrize(
    ("extra", "needle"),
    [
        ({"packs": [{"name": "libero", "version": "0.1.0"}]}, "forbids packs"),
        ({"world": {"packs": [{"name": "libero", "version": "0.1.0"}]}}, "world.packs"),
        ({"entry": "pack:libero/LiberoWorldAdapter"}, "entry = 'pack:libero"),
        ({"world": {"entry": "pack:libero/LiberoWorldAdapter"}}, "world.entry = 'pack:"),
    ],
)
def test_packs_and_pack_entries_are_forbidden(extra: dict, needle: str) -> None:
    message = _error({**WORLD, **extra})
    assert 'format = "chamber/0.4" forbids' in message and needle in message


def test_build_defaults_and_input_shorthand() -> None:
    meta = _meta(BUILD)
    assert (meta.capture.rollout_mp4, meta.capture.keyframes) == (False, 0)
    assert meta.build.output_dir == "/app/output"
    front, iso = meta.build.inputs
    assert (front.name, front.path, front.media_type, front.format) == (
        "front.png",
        "input/front.png",
        "image/png",
        "image",
    )
    assert iso.sha256 is None  # Computed when the task is lowered from its dir.


def test_v03_inputs_still_need_a_sha256() -> None:
    table = {
        **BUILD,
        "format": "chamber/0.3",
        "verify": {"entry": "verify/checks.py"},
        "build": {
            "deliverables": ["m.stl"],
            "inputs": [{"name": "a.png", "path": "input/a.png"}],
        },
    }
    assert "need a `sha256`" in _error(table)


def test_digests_come_from_the_task_files(tmp_path: Path) -> None:
    (tmp_path / "input").mkdir()
    (tmp_path / "input" / "front.png").write_bytes(b"front")
    (tmp_path / "input" / "iso.png").write_bytes(b"iso")
    filled = fill_task_digests(_meta(BUILD), tmp_path)
    import hashlib

    assert filled.build.inputs[0].sha256 == hashlib.sha256(b"front").hexdigest()
    missing = tmp_path / "none"
    from chamber.format.runtime_spec import LoweringError

    with pytest.raises(LoweringError, match="does not exist"):
        fill_task_digests(_meta(BUILD), missing)
    lenient = fill_task_digests(_meta(BUILD), missing, strict=False)
    assert lenient.build.inputs[0].sha256 is None


def test_resources_default_to_the_engine_manifest() -> None:
    blender = resolve_engine_profile("blender@4.2")
    res = effective_resources(_meta(BUILD), blender)
    assert (res.cpus, res.memory_mb, res.gpus) == (4, 8192, 0)
    override = effective_resources(_meta({**BUILD, "resources": {"cpus": 8}}), blender)
    assert (override.cpus, override.memory_mb) == (8, 8192)
    mujoco = resolve_engine_profile("mujoco@3.2")
    world = effective_resources(_meta(WORLD), mujoco)
    assert world.gpus == 1 and world.vram_gb == mujoco.capabilities.typical_vram_gb
    # chamber/0.3 keeps its table as written.
    v03 = _meta({**BUILD, "format": "chamber/0.3", "verify": {"entry": "v.py"}, "build": {
        "deliverables": ["m.stl"]}})  # fmt: skip
    assert effective_resources(v03, blender).cpus == 2


def test_isolation_defaults_are_sealed_and_overridable() -> None:
    meta = _meta(BUILD)
    plain = TaskConfig.model_validate_toml('[task]\nname = "org/t"\n')
    settings = task_settings(plain, meta)
    assert settings.verifier_environment_mode == "separate"
    assert settings.agent_network_mode == settings.verifier_network_mode == "no-network"
    shared = TaskConfig.model_validate_toml(
        '[task]\nname = "org/t"\n[verifier]\nenvironment_mode = "shared"\n'
    )
    assert task_settings(shared, meta).verifier_environment_mode == "shared"


def test_world_config_carries_controller_and_robot() -> None:
    config = json.loads(task_world_env(_meta(WORLD))["CHAMBER_WORLD_CONFIG"])
    assert config["controller"] == "osc_pose" and config["robot"] == "franka_panda"
    assert config["scene_config"] == "/chamber/task/world/scene.yaml"


def test_lowering_a_v04_task_dir_writes_nothing(tmp_path: Path) -> None:
    task = tmp_path / "t"
    (task / "input").mkdir(parents=True)
    (task / "input" / "front.png").write_bytes(b"f")
    (task / "input" / "iso.png").write_bytes(b"i")
    toml = '[task]\nname = "org/t"\n\n[metadata.chamber]\n' + "".join(
        f"{k} = {json.dumps(v)}\n" for k, v in BUILD.items() if k != "build"
    )
    toml += '\n[metadata.chamber.build]\ninputs = ["input/front.png", "input/iso.png"]\n'
    toml += 'deliverables = ["model.stl"]\n'
    (task / "task.toml").write_text(toml)
    before = sorted(p.name for p in task.rglob("*"))
    lowered = lower_task_dir(task)  # write_lock=True is ignored for chamber/0.4.
    assert not lowered.written and (task / "task.toml").read_text() == toml
    assert sorted(p.name for p in task.rglob("*")) == before
    spec = lowered.runtime_spec
    assert spec.spec_version == RUNTIME_SPEC_V04
    assert [len(i.sha256) for i in spec.readonly_inputs] == [64, 64]
    assert spec.resources.agent.cpus == 4


# --------------------------------------------------------------------------- scene


SCENE = """
triggers:
  - name: microwave_on
    when:
      all:
        - joint_lt: [microwave_door, 0.05]
        - joint_gt: [start_button, 0.01]
    set_flag: { microwave_on: true }
stages:
  - name: microwave_opened
    when: { joint_gt: [microwave_door, 0.5] }
  - name: food_in_microwave
    when: { inside: [food, microwave_interior] }
  - name: microwave_on
    when: { flag_true: microwave_on }
success:
  all: [inside(food, microwave_interior), joint_lt(microwave_door, 0.05), flag_true(microwave_on)]
robot: franka_panda   # engine keys are ignored by the declarative parser
"""


def _state(**kw) -> WorldState:
    base = {
        "bodies": {
            "food": {"pos": [0.0, 0.0, 0.1], "aabb": [[-0.02, -0.02, 0.08], [0.02, 0.02, 0.12]]},
            "microwave_interior": {"aabb": [[-0.2, -0.2, 0.0], [0.2, 0.2, 0.3]]},
            "plate": {"aabb": [[-0.1, -0.1, 0.0], [0.1, 0.1, 0.08]]},
        },
        "joints": {"microwave_door": {"q": 0.01, "range": [0.0, 1.6]}, "start_button": 0.02},
    }
    base.update(kw)
    return WorldState.from_dict(base)


def test_spec_example_parses_and_evaluates() -> None:
    decl = parse_scene_decl(yaml.safe_load(SCENE))
    assert [t.name for t in decl.triggers] == ["microwave_on"]
    assert [s.name for s in decl.stages] == [
        "microwave_opened",
        "food_in_microwave",
        "microwave_on",
    ]
    # YAML split `inside(food, microwave_interior)` at its comma; the parser re-joins it.
    assert str(decl.success) == (
        "all(inside(food, microwave_interior), joint_lt(microwave_door, 0.05), "
        "flag_true(microwave_on))"
    )
    state = _state()
    assert not evaluate(decl.success, state)  # The flag is not set yet.
    flags = decl.apply_triggers(state, {})
    assert flags == {"microwave_on": True}
    on = WorldState(state.bodies, state.joints, flags)
    assert evaluate(decl.success, on)
    assert decl.stages_reached(on) == ["food_in_microwave", "microwave_on"]
    assert decl.flags_set() == {"microwave_on"}


def test_spatial_predicates() -> None:
    state = _state(grasped=["food"])
    assert state.holds({"on": ["food", "plate"]}) is True
    assert state.holds("inside(food, plate)") is False
    assert state.holds({"grasped": "food"}) and not state.holds({"grasped": "plate"})
    assert state.holds({"joint_closed": "microwave_door"})
    assert not state.holds({"joint_open": ["microwave_door", 0.5]})
    assert state.holds({"distance_lt": ["food", "plate", 0.2]})
    assert state.holds({"not": {"flag_true": "nope"}}) and state.holds({"flag_false": "nope"})
    assert state.holds({"any": [{"grasped": "plate"}, {"grasped": "food"}]})
    lifted = WorldState.from_dict(
        {"bodies": {"cube": {"pos": [0, 0, 0.2], "init_pos": [0, 0, 0.1], "quat": [1, 0, 0, 0]}}}
    )
    assert lifted.holds({"lifted": "cube"}) and not lifted.holds({"lifted": ["cube", 0.5]})
    assert lifted.holds({"upright": "cube"})
    tipped = WorldState.from_dict({"bodies": {"cube": {"quat": [0.707, 0.707, 0, 0]}}})
    assert not tipped.holds({"upright": "cube"})
    # Unknown names are False, never an error.
    assert not WorldState.from_dict({}).holds({"on": ["a", "b"]})


@pytest.mark.parametrize(
    ("raw", "needle"),
    [
        ({"hovering": ["food"]}, "unknown predicate"),
        ({"on": ["food"]}, "takes 2 argument"),
        ({"joint_lt": ["door", "x"]}, "expects a number"),
        ({"inside": ["food", 3]}, "expects a name"),
        ("not a call", "is not a predicate call"),
        ({"all": []}, "non-empty list"),
        ({"on": ["a", "b"], "inside": ["a", "b"]}, "one `op: args` mapping"),
    ],
)
def test_bad_predicates_are_rejected(raw, needle: str) -> None:
    with pytest.raises(SceneDeclError, match=needle):
        parse_predicate(raw)


def test_scene_decl_validation() -> None:
    with pytest.raises(ValidationError, match="unique"):
        SceneDecl.model_validate(
            {"stages": [{"name": "a", "when": "grasped(x)"}, {"name": "a", "when": "grasped(y)"}]}
        )
    with pytest.raises(ValidationError, match="identifier"):
        SceneDecl.model_validate({"stages": [{"name": "bad-name", "when": "grasped(x)"}]})
    with pytest.raises(ValidationError):
        SceneDecl.model_validate(
            {"triggers": [{"name": "t", "when": "grasped(x)", "set_flag": {}}]}
        )
    assert not parse_scene_decl({"robot": "panda"}).declarative
    assert parse_scene_decl(None) == SceneDecl()
