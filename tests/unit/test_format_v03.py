"""Chamber Format v0.3: `world.entry` (kit / pack / world.py), content-hashed packs, assets,
embodiment, controls -> tracks expansion and 403 enforcement, source, pack conventions, and
byte-stable v0.1 / v0.2 locks."""

import copy
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
import yaml
from harbor.models.task.config import TaskConfig
from pydantic import ValidationError

from chamber.agents.policy_io import get_policy_io, registered_policy_io
from chamber.engines.mujoco.base import WorldConfig
from chamber.environments.assets import AssetResolutionError, asset_host_path, asset_mounts
from chamber.environments.bwrap.layout import Bind, SandboxLayout
from chamber.format.build import compose_asset_volume, render_compose
from chamber.format.lint import (
    ACTION_SPACE_VALID,
    ASSETS_VALID,
    ENTRY_VALID,
    NO_HOST_PATHS,
    PACKS_VALID,
    lint_chamber_task,
)
from chamber.format.runtime_spec import (
    RUNTIME_SPEC_V02,
    RUNTIME_SPEC_V03,
    LoweringError,
    ResolvedAsset,
    compute_engine_lock,
    lower,
    lower_task_dir,
    resolve_engine_profile,
)
from chamber.format.schema import ChamberMeta, parse_chamber_meta
from chamber.runtime.client import WorldClient, WorldClientError
from chamber.runtime.server import WorldHTTPServer
from chamber.runtime.signing import reset_process_secret
from chamber.runtime.world_main import load_adapter_class
from chamber.sdk.track import TrackPolicy, parse_tracks, reset_session
from chamber.spec import conventions
from chamber.spec.conventions import ACTION_SPACES, PROPRIO_LAYOUTS
from chamber.spec.digest import content_sha256
from chamber.spec.entry import EntryError, load_entry_class, parse_entry
from chamber.spec.packs import discover_packs, find_pack

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "examples"
LEGACY = REPO / "tests" / "fixtures" / "legacy"
CUSTOM = EXAMPLES / "custom-box-push"
SECRET = "v03-test-secret"

V03_WORLD: dict[str, Any] = {
    "schema_version": "1.4",
    "task": {"name": "chamber/v03", "description": "A v0.3 world task."},
    "environment": {"network_mode": "no-network"},
    "verifier": {"environment_mode": "separate"},
    "metadata": {
        "chamber": {
            "format": "chamber/0.3",
            "kind": "world",
            "engine": "dummy@0.1",
            "source": {"benchmark": "acme", "upstream_ref": "v1", "task": "t", "converter": "c"},
            "embodiment": {"robot": "arx_x5_dual", "gripper": "parallel_jaw", "arms": 2},
            "verify": {"entry": "verify/grade.py"},
            "world": {
                "entry": "kit:dummy/DummyWorld",
                "max_steps": 50,
                "proprio_layout": "dummy.grid.position/1",
                "scene": {"config": "world/scene.yaml"},
                "controls": {
                    "grid": {
                        "interface": "ee_delta_pose",
                        "convention": "dummy.grid.delta/1",
                        "tools": ["move"],
                    },
                    "prim": {"interface": "primitive", "tools": ["wave", "hold"]},
                },
                "tracks": {
                    "policy": {"controls": ["grid"]},
                    "vlm": {"controls": ["prim"], "max_steps": 9},
                    "coding": {"controls": ["grid", "prim"], "tools": ["extra"]},
                },
            },
        }
    },
}
FILES = {
    "instruction.md": "Do it.\n",
    "verify/grade.py": "print(1)\n",
    "world/scene.yaml": "grid_size: 5\n",
}


@pytest.fixture
def v03() -> dict[str, Any]:
    return copy.deepcopy(V03_WORLD)


def _meta(data: dict[str, Any]) -> dict[str, Any]:
    return data["metadata"]["chamber"]


def _world(data: dict[str, Any]) -> dict[str, Any]:
    return _meta(data)["world"]


def _lower(data: dict[str, Any]):
    config = TaskConfig.model_validate(data)
    meta = parse_chamber_meta(config.metadata)
    return lower(config, meta, resolve_engine_profile(meta.engine))


def _rules(task: Path, rule: str) -> list[str]:
    return [f.message for f in lint_chamber_task(task) if str(f.rule) == rule]


# --------------------------------------------------------------------------- compatibility


@pytest.mark.parametrize("fixture", sorted(LEGACY.glob("*.task.toml")), ids=lambda p: p.stem)
def test_v01_v02_locks_are_byte_stable(fixture: Path) -> None:
    """Every committed chamber/0.1-0.2 example task.toml (pre-v0.3) keeps its exact lock."""
    config = TaskConfig.model_validate_toml(fixture.read_text())
    meta = parse_chamber_meta(config.metadata)
    assert meta.format in ("chamber/0.1", "chamber/0.2")
    spec = lower(config, meta, resolve_engine_profile(meta.engine))
    assert spec.spec_version == RUNTIME_SPEC_V02
    assert compute_engine_lock(spec) == meta.engine_lock


def test_v02_adapter_still_lowers_into_the_world_config(acme_pack) -> None:
    config = TaskConfig.model_validate_toml((LEGACY / "libero-spatial-0.task.toml").read_text())
    meta = parse_chamber_meta(config.metadata)
    spec = lower(config, meta, resolve_engine_profile(meta.engine))
    world_config = json.loads(spec.process("world").env["CHAMBER_WORLD_CONFIG"])
    assert world_config["adapter"] == "chamber.engines.mujoco.libero:LiberoWorldAdapter"
    assert "entry" not in world_config and "assets" not in world_config
    assert WorldConfig.from_mapping(world_config).adapter == world_config["adapter"]
    # A legacy module:Class that an installed pack declares in `[legacy_adapters]` resolves to
    # the pack's class in the world (no module of that name exists).
    legacy = "chamber.engines.mujoco.acme:AcmeWorld"
    assert WorldConfig.from_mapping({**world_config, "adapter": legacy}).adapter == legacy
    assert load_adapter_class(legacy).__module__ == "chamber_acme.adapter"


# --------------------------------------------------------------------------- schema


def test_v03_meta_parses_every_new_table(v03) -> None:
    meta = ChamberMeta.model_validate(_meta(v03))
    assert meta.is_v03 and meta.world.entry == "kit:dummy/DummyWorld"
    assert meta.embodiment.robot == "arx_x5_dual" and meta.embodiment.arms == 2
    assert meta.source.benchmark == "acme" and meta.source.converter == "c"
    assert meta.world.controls["grid"].convention == "dummy.grid.delta/1"
    assert meta.world.controls["prim"].parity == "upstream"
    assert meta.world.effective_action_space() == "dummy.grid.delta/1"
    assert meta.world.control_tools("policy") == ["move"]
    assert meta.world.control_tools("vlm") == ["wave", "hold"]
    assert meta.world.control_tools("coding") == ["move", "wave", "hold", "extra"]
    assert meta.world.control_tools("oracle") is None


def test_continuous_control_defaults_to_step_tools(v03) -> None:
    del _world(v03)["controls"]["grid"]["tools"]
    _world(v03)["controls"]["grid"]["convention"] = "chamber.planar.delta/1"
    meta = ChamberMeta.model_validate(_meta(v03))
    assert meta.world.control_tools("policy") == ["step", "step_chunk"]


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        (lambda w: w.pop("entry"), "need world.entry"),
        (lambda w: w.__setitem__("adapter", "pkg.mod:Cls"), "ambiguous"),
        (lambda w: w.__setitem__("entry", "pack:libero/LiberoWorldAdapter"), "world.packs"),
        (lambda w: w.__setitem__("entry", "kit:mujoco/Thing"), "not a kit of engine"),
        (lambda w: w.__setitem__("entry", "world/../evil.py:X"), "String should match"),
        (lambda w: w.__setitem__("entry", "/abs/world.py:X"), "String should match"),
        (lambda w: w.__setitem__("entry", "pkg.mod:Cls"), "String should match"),
        (lambda w: w["controls"]["grid"].pop("convention"), "needs a `convention`"),
        (lambda w: w["controls"]["prim"].pop("tools"), "must list its `tools`"),
        (lambda w: w["controls"]["prim"].__setitem__("interface", "teleport"), "Input should be"),
        (lambda w: w["controls"]["prim"].__setitem__("parity", "maybe"), "Input should be"),
        (lambda w: w["tracks"]["policy"].__setitem__("controls", ["nope"]), "undeclared"),
        (lambda w: w["tracks"]["policy"].__setitem__("controls", []), "at least one"),
        (lambda w: w.__setitem__("action_space", "chamber.planar.delta/1"), "disagrees"),
        (lambda w: w.__setitem__("packs", [{"name": "a", "version": "1"}] * 2), "unique"),
        (lambda w: w.__setitem__("packs", [{"name": "A!", "version": "1"}]), "String should"),
    ],
)
def test_invalid_v03_world(v03, mutate, needle) -> None:
    mutate(_world(v03))
    with pytest.raises(ValidationError, match=needle):
        ChamberMeta.model_validate(_meta(v03))


@pytest.mark.parametrize(
    "add",
    [
        lambda m: m["world"].__setitem__("entry", "kit:dummy/DummyWorld"),
        lambda m: m.__setitem__("embodiment", {"robot": "r"}),
        lambda m: m.__setitem__("source", {"benchmark": "b"}),
        lambda m: m["world"].__setitem__(
            "controls", {"c": {"interface": "primitive", "tools": ["x"]}}
        ),
        lambda m: m["world"].__setitem__("packs", [{"name": "libero", "version": "0.1.0"}]),
    ],
)
def test_v03_fields_need_v03_format(world_data, add) -> None:
    meta = _meta(world_data)
    meta["format"] = "chamber/0.2"
    meta["world"].pop("adapter")
    add(meta)
    with pytest.raises(ValidationError, match="require format = 'chamber/0.3'"):
        ChamberMeta.model_validate(meta)


def test_v03_task_tolerates_action_space_alias_matching_controls(v03) -> None:
    _world(v03)["action_space"] = "dummy.grid.delta/1"
    assert ChamberMeta.model_validate(_meta(v03)).world.effective_action_space() == (
        "dummy.grid.delta/1"
    )


# --------------------------------------------------------------------------- lowering / lock


def test_v03_lowering_expands_tracks_and_locks_new_fields(v03) -> None:
    spec = _lower(v03)
    assert spec.spec_version == RUNTIME_SPEC_V03 and spec.format == "chamber/0.3"
    assert spec.world.entry == "kit:dummy/DummyWorld" and spec.world.adapter is None
    assert spec.world.action_space == "dummy.grid.delta/1"  # Derived from the policy control.
    assert spec.embodiment.robot == "arx_x5_dual" and spec.source.task == "t"
    world_env = spec.process("world").env
    tracks = parse_tracks(world_env["CHAMBER_TRACKS"])
    assert tracks["policy"] == {"controls": ["grid"], "max_steps": None, "tools": ["move"]}
    assert tracks["vlm"]["tools"] == ["wave", "hold"] and tracks["vlm"]["max_steps"] == 9
    assert TrackPolicy.from_tracks("policy", tracks).tools == frozenset({"move"})
    config = json.loads(world_env["CHAMBER_WORLD_CONFIG"])
    assert config["entry"] == "kit:dummy/DummyWorld" and config["assets"] == {}
    assert world_env["CHAMBER_TASK_WORLD_DIR"] == "/chamber/task/world"
    payload = json.loads(json.dumps(spec.model_dump(mode="json")))
    assert payload["embodiment"]["arms"] == 2 and "controls" in payload["world"]

    base = compute_engine_lock(spec)
    for mutate in (
        lambda m: m["embodiment"].__setitem__("arms", 1),
        lambda m: m["source"].__setitem__("upstream_ref", "v2"),
        lambda m: m["world"]["controls"]["prim"].__setitem__("parity", "extension"),
        lambda m: m["world"]["tracks"]["policy"].__setitem__("controls", ["grid", "prim"]),
        lambda m: m["world"].__setitem__("entry", "world/world.py:Other"),
    ):
        changed = copy.deepcopy(v03)
        mutate(_meta(changed))
        assert compute_engine_lock(_lower(changed)) != base


def test_pack_pins_and_asset_formats_enter_the_lock(v03) -> None:
    w = _world(v03)
    w["entry"] = "world/world.py:Thing"
    w["packs"] = [{"name": "libero", "version": "0.1.0", "sha256": "a" * 64}]
    w["scene"]["assets"] = [{"name": "robodojo-repo", "version": "2424484", "format": "repo"}]
    spec = _lower(v03)
    assert [(p.name, p.sha256) for p in spec.world.packs] == [("libero", "a" * 64)]
    (asset,) = spec.readonly_assets
    assert asset.source == "store" and asset.format == "repo" and asset.host_path is None
    assert asset.mount_path == "/opt/chamber/assets/robodojo-repo/2424484"
    config = json.loads(spec.process("world").env["CHAMBER_WORLD_CONFIG"])
    assert config["assets"] == {"robodojo-repo": asset.mount_path}
    base = compute_engine_lock(spec)
    for mutate in (
        lambda w: w["packs"][0].__setitem__("sha256", "b" * 64),
        lambda w: w["packs"][0].__setitem__("version", "0.2.0"),
        lambda w: w["scene"]["assets"][0].__setitem__("format", "data"),
        lambda w: w["scene"]["assets"][0].__setitem__("sha256", "c" * 64),
    ):
        changed = copy.deepcopy(v03)
        mutate(_world(changed))
        assert compute_engine_lock(_lower(changed)) != base


def test_v03_absolute_asset_paths_are_rejected(v03) -> None:
    _world(v03)["scene"]["assets"] = [{"name": "x", "version": "1", "path": "/root/x"}]
    with pytest.raises(LoweringError, match="drop the absolute path"):
        _lower(v03)


def test_compose_mounts_store_assets_as_external_volumes(v03) -> None:
    _world(v03)["scene"]["assets"] = [
        {"name": "robodojo-repo", "version": "2424484"},
        {"name": "mesh", "version": "1", "path": "world/mesh.obj"},
    ]
    spec = _lower(v03)
    store, local = spec.readonly_assets
    mount = "/opt/chamber/assets/robodojo-repo/2424484"
    assert compose_asset_volume(store) == f"chamber-asset-robodojo-repo-2424484:{mount}:ro"
    assert compose_asset_volume(local) == "../world/mesh.obj:/opt/chamber/assets/mesh/1:ro"
    compose = yaml.safe_load(render_compose(spec))
    assert compose["volumes"] == {"chamber-asset-robodojo-repo-2424484": {"external": True}}
    assert (
        f"chamber-asset-robodojo-repo-2424484:{mount}:ro" in compose["services"]["world"]["volumes"]
    )
    assert "/root" not in render_compose(spec)


# --------------------------------------------------------------------------- host assets


def _asset(**kw: Any) -> ResolvedAsset:
    base = {"name": "robodojo-repo", "version": "2424484", "source": "store"}
    base["mount_path"] = "/opt/chamber/assets/robodojo-repo/2424484"
    return ResolvedAsset(**(base | kw))


def test_asset_host_path_resolution(tmp_path: Path) -> None:
    one = tmp_path / "checkout"
    one.mkdir()
    store = tmp_path / "store" / "robodojo-repo" / "2424484"
    store.mkdir(parents=True)
    asset = _asset()
    assert asset_host_path(asset, tmp_path, {"CHAMBER_ASSET_ROBODOJO_REPO": str(one)}) == one
    env = {"CHAMBER_ASSETS_DIR": str(tmp_path / "store")}
    assert asset_host_path(asset, tmp_path, env) == store
    with pytest.raises(AssetResolutionError, match="CHAMBER_ASSET_ROBODOJO_REPO"):
        asset_host_path(asset, tmp_path, {"CHAMBER_ASSETS_DIR": str(tmp_path / "empty")})
    with pytest.raises(AssetResolutionError, match="does not exist"):
        asset_host_path(asset, tmp_path, {"CHAMBER_ASSET_ROBODOJO_REPO": str(tmp_path / "no")})
    (tmp_path / "world").mkdir()
    (tmp_path / "world" / "m.obj").write_text("o\n")
    local = _asset(source="task", host_path="world/m.obj")
    assert asset_host_path(local, tmp_path, {}) == (tmp_path / "world" / "m.obj").resolve()
    with pytest.raises(AssetResolutionError, match="escapes"):
        asset_host_path(_asset(source="task", host_path="../x"), tmp_path, {})


def test_asset_mounts_cover_every_declared_asset(v03, tmp_path: Path) -> None:
    _world(v03)["scene"]["assets"] = [{"name": "robodojo-repo", "version": "2424484"}]
    (tmp_path / "repo").mkdir()
    (mount,) = asset_mounts(
        _lower(v03), tmp_path, {"CHAMBER_ASSET_ROBODOJO_REPO": str(tmp_path / "repo")}
    )
    assert mount.source == tmp_path / "repo"
    assert mount.target == "/opt/chamber/assets/robodojo-repo/2424484"


def test_bwrap_shadows_opt_only_for_opt_binds(tmp_path: Path) -> None:
    asset = Bind("/host/repo", "/opt/chamber/assets/robodojo-repo/2424484", read_only=True)
    layout = SandboxLayout(
        sandbox_dir=tmp_path,
        engine_binds=[asset],
        opt_entries=("nvidia", "tool"),
        existing_paths=frozenset({"/opt", "/etc", "/sys"}),
    )
    args = layout.bwrap_args()
    assert args[args.index("/opt") - 1 : args.index("/opt") + 2] != ["--ro-bind", "/opt", "/opt"]
    i = args.index("--tmpfs", args.index("/usr"))
    assert args[i : i + 8] == [
        "--tmpfs", "/opt",
        "--ro-bind-try", "/opt/nvidia", "/opt/nvidia",
        "--ro-bind-try", "/opt/tool", "/opt/tool",
    ]  # fmt: skip
    bind_at = args.index(asset.target)
    remount_at = args.index("--remount-ro")
    assert args[remount_at + 1] == "/opt" and remount_at > bind_at
    plain = SandboxLayout(sandbox_dir=tmp_path, existing_paths=frozenset({"/opt"}))
    plain_args = plain.bwrap_args()
    assert "--remount-ro" not in plain_args
    assert plain_args[plain_args.index("/opt") - 1] == "--ro-bind"


# --------------------------------------------------------------------------- lint


def _locked(make_task, data: dict[str, Any], files: dict[str, str] | None = None) -> Path:
    task = make_task(data, {**FILES, **(files or {})})
    lower_task_dir(task)
    return task


def test_clean_v03_task_lints_clean(make_task, v03) -> None:
    task = _locked(make_task, v03)
    for rule in (ENTRY_VALID, PACKS_VALID, ACTION_SPACE_VALID, NO_HOST_PATHS, ASSETS_VALID):
        assert _rules(task, rule) == [], rule


def test_lint_entry_valid(make_task, v03) -> None:
    _world(v03)["entry"] = "kit:dummy/NoSuchWorld"
    assert "kit has ['DummyWorld']" in _rules(_locked(make_task, v03), ENTRY_VALID)[0]
    _world(v03)["entry"] = "world/world.py:Pusher"
    assert "does not exist" in _rules(_locked(make_task, v03), ENTRY_VALID)[0]
    files = {"world/world.py": "class Other:\n    pass\n"}
    assert "defines no 'Pusher'" in _rules(_locked(make_task, v03, files), ENTRY_VALID)[0]
    files = {"world/world.py": "from x import Pusher\n"}
    assert _rules(_locked(make_task, v03, files), ENTRY_VALID) == []


def test_lint_packs_valid(make_task, v03, acme_pack) -> None:
    acme = find_pack("acme")
    w = _world(v03)
    w["entry"] = "pack:acme/AcmeWorld"
    w["packs"] = [{"name": "acme", "version": acme.version, "sha256": acme.sha256}]
    assert _rules(_locked(make_task, v03), PACKS_VALID) == []
    w["packs"] = [{"name": "acme", "version": "9.9.9", "sha256": "0" * 64}]
    messages = _rules(_locked(make_task, v03), PACKS_VALID)
    assert any("the task pins 9.9.9" in m for m in messages)
    assert any("content sha256" in m for m in messages)
    w["entry"] = "pack:ghost/World"
    w["packs"] = [{"name": "ghost", "version": "1"}]
    assert "is not installed" in _rules(_locked(make_task, v03), PACKS_VALID)[0]
    w["entry"] = "pack:acme/Nope"
    w["packs"] = [{"name": "acme", "version": acme.version}]
    assert "adapters are ['AcmeWorld']" in _rules(_locked(make_task, v03), ENTRY_VALID)[0]


def test_lint_controls_conventions(make_task, v03) -> None:
    _world(v03)["controls"]["grid"]["convention"] = "acme.arm.delta/9"
    assert "not a registered convention" in _rules(_locked(make_task, v03), ACTION_SPACE_VALID)[0]
    _world(v03)["controls"]["grid"]["convention"] = "chamber.joint_pos.abs/1"  # joint_pos
    message = _rules(_locked(make_task, v03), ACTION_SPACE_VALID)[0]
    assert "is a 'joint_pos' convention" in message
    _world(v03)["controls"]["grid"] |= {"interface": "joint_pos", "tools": ["step"]}
    message = _rules(_locked(make_task, v03), ACTION_SPACE_VALID)[0]
    assert "lacks 'step_chunk'" in message  # The policy track could not send chunks.


def test_lint_no_host_paths(make_task, v03) -> None:
    files = {"world/scene.yaml": "root: /root/robodojo_xjb/RoboDojo\nok: /tmp/x\nrel: a/b\n"}
    messages = _rules(_locked(make_task, v03, files), NO_HOST_PATHS)
    assert len(messages) == 1 and "'/root/robodojo_xjb/RoboDojo' is a host path" in messages[0]
    _world(v03)["scene"]["assets"] = [{"name": "robodojo-repo", "version": "2424484"}]
    files = {"world/scene.yaml": "root: /opt/chamber/assets/robodojo-repo/2424484/src\n"}
    assert _rules(_locked(make_task, v03, files), NO_HOST_PATHS) == []
    files = {"world/scene.yaml": "root: /opt/chamber/assets/other/1\n"}
    assert "undeclared asset" in _rules(_locked(make_task, v03, files), NO_HOST_PATHS)[0]


def test_lint_assets_valid(make_task, v03, tmp_path: Path) -> None:
    files = {"world/mesh/a.obj": "o a\n"}
    task = make_task(v03, {**FILES, **files})
    digest = content_sha256(task / "world" / "mesh")
    _world(v03)["scene"]["assets"] = [
        {"name": "mesh", "version": "1", "path": "world/mesh", "sha256": digest}
    ]
    assert _rules(_locked(make_task, v03, files), ASSETS_VALID) == []
    _world(v03)["scene"]["assets"][0]["sha256"] = "f" * 64
    assert "declared " + "f" * 64 in _rules(_locked(make_task, v03, files), ASSETS_VALID)[0]


@pytest.mark.parametrize(
    "task", sorted(p for p in EXAMPLES.iterdir() if (p / "task.toml").is_file())
)
def test_no_example_names_a_host_path(task: Path) -> None:
    assert _rules(task, NO_HOST_PATHS) == []
    for scene in (task / "world").glob("*.yaml"):
        text = scene.read_text()
        assert "/root/" not in text and "/mnt/" not in text and "/home/" not in text


# --------------------------------------------------------------------------- conventions


def test_benchmark_conventions_come_from_packs_not_core(acme_pack) -> None:
    core_ids = {c.id for c in conventions.BUILTIN_ACTION_SPACES}
    core_ids |= {c.id for c in conventions.BUILTIN_PROPRIO_LAYOUTS}
    assert all(cid.startswith(("dummy.", "chamber.")) for cid in core_ids)
    source = Path(conventions.__file__).read_text()
    for bench in ("robosuite", "metaworld", "maniskill3", "robodojo", "mind2act"):
        assert bench not in source.lower(), bench
    packs = discover_packs()
    for pack in packs.values():
        for space in pack.convention_ids("action_spaces"):
            assert ACTION_SPACES[space].source == f"pack:{pack.name}"
        for layout in pack.convention_ids("proprio_layouts"):
            assert PROPRIO_LAYOUTS[layout].source == f"pack:{pack.name}"
    assert list(packs) == ["acme"] and ACTION_SPACES["acme.arm.joint7/1"].source == "pack:acme"
    assert ACTION_SPACES["chamber.planar.delta/1"].source == "core"


def test_policy_io_resolves_every_step_chunk_convention(acme_pack) -> None:
    keys = set(registered_policy_io())
    assert ("acme.arm.joint7/1", "raw") in keys  # A pack's step_chunk convention, too.
    for cid, conv in ACTION_SPACES.items():
        if conv.tool == "step_chunk":
            assert (cid, "raw") in keys
            io = get_policy_io(cid)
            assert io.action_space == cid and io.tool == "step_chunk"
    assert get_policy_io("dummy.grid.delta/1").tool == "move"


def test_duplicate_convention_across_sources_is_an_error(monkeypatch) -> None:
    from chamber.spec.packs import ConventionDef, Pack

    fake = Pack(
        name="fake",
        version="0",
        package="chamber_fake",
        engine="dummy@0.1",
        path=REPO,
        conventions={
            "action_spaces": (
                ConventionDef("dummy.grid.delta/1", "clash", "move", "ee_delta_pose"),
            )
        },
    )
    monkeypatch.setattr("chamber.spec.packs.discover_packs", lambda: {"fake": fake})
    registry = conventions.ConventionRegistry("action_spaces", conventions.BUILTIN_ACTION_SPACES)
    with pytest.raises(conventions.ConventionError, match="defined by both core and pack:fake"):
        len(registry)


# --------------------------------------------------------------------------- entries


def test_parse_entry_kinds() -> None:
    assert parse_entry("pack:robodojo/RoboDojoWorldAdapter").kind == "pack"
    kit = parse_entry("kit:dummy/DummyWorld")
    assert (kit.kind, kit.target, kit.cls) == ("kit", "dummy", "DummyWorld")
    task = parse_entry("world/sub/mod.py:World")
    assert (task.kind, task.target, task.task_module) == (
        "task", "world/sub/mod.py", "chamber_task_world.sub.mod"
    )  # fmt: skip
    assert parse_entry("pkg.mod:Cls").kind == "module"
    for bad in ("", "pack:x", "world/a.txt:X", "world/../a.py:X", "nope"):
        with pytest.raises(EntryError):
            parse_entry(bad)


def test_kit_and_pack_entries_resolve() -> None:
    from chamber.runtime.dummy import DummyWorld

    assert load_entry_class("kit:dummy/DummyWorld", engine_id="dummy@0.1") is DummyWorld
    with pytest.raises(EntryError, match="names engine"):
        load_entry_class("kit:dummy/DummyWorld", engine_id="mujoco@3.2")
    with pytest.raises(EntryError, match="not installed"):
        load_entry_class("pack:acme/AcmeWorld")


def test_pack_entries_resolve(acme_pack) -> None:
    cls = load_entry_class("pack:acme/AcmeWorld")
    assert cls.__module__ == "chamber_acme.adapter" and cls.__name__ == "AcmeWorld"


def test_task_local_entry_imports_without_touching_sys_path(tmp_path: Path) -> None:
    world = tmp_path / "taskworld"
    (world / "lib").mkdir(parents=True)
    (world / "lib" / "__init__.py").write_text("")
    (world / "lib" / "helpers.py").write_text("SCALE = 3\n")
    (world / "world.py").write_text(
        "from .lib.helpers import SCALE\n\n\nclass W:\n    scale = SCALE\n\n"
        "    @classmethod\n    def from_config(cls, config, **kw):\n        return cls()\n"
    )
    before = list(sys.path)
    cls = load_entry_class("world/world.py:W", world_dir=str(world))
    assert cls.scale == 3 and sys.path == before
    assert all(str(world) not in p for p in sys.path)
    assert Path(sys.modules["chamber_task_world.world"].__file__) == world / "world.py"
    with pytest.raises(EntryError, match="agent-writable"):
        load_entry_class("world/world.py:W", world_dir=str(world), untrusted=(str(tmp_path),))
    (world / "escape.py").symlink_to(tmp_path / "outside.py")
    (tmp_path / "outside.py").write_text("class X:\n    pass\n")
    with pytest.raises(EntryError, match="not a file inside"):
        load_entry_class("world/escape.py:X", world_dir=str(world))
    with pytest.raises(EntryError, match="absolute"):
        load_entry_class("world/world.py:W", world_dir="")


def test_world_main_loads_the_custom_example_entry(monkeypatch) -> None:
    monkeypatch.setenv("CHAMBER_TASK_WORLD_DIR", str(CUSTOM / "world"))
    monkeypatch.setenv("CHAMBER_WORLD_UNTRUSTED_ROOTS", "/app:/logs")
    cls = load_adapter_class("world/world.py:BoxPushWorld")
    assert cls.__name__ == "BoxPushWorld" and cls.__module__ == "chamber_task_world.world"


# --------------------------------------------------------------------------- 403 enforcement


@pytest.fixture
def _clean_world_state(monkeypatch):
    for var in ("CHAMBER_TRACK", "CHAMBER_TRACKS", "CHAMBER_RECORD_SECRET"):
        monkeypatch.delenv(var, raising=False)
    reset_process_secret()
    reset_session()
    yield
    reset_process_secret()
    reset_session()


def test_controls_expanded_track_is_enforced_with_403(_clean_world_state, tmp_path, v03) -> None:
    """A Mind2Act-style dual surface: the lowered policy track (controls = ["joint"]) blocks
    `move_eef` (403); the vlm track (controls = ["prim"]) keeps it."""
    w = _world(v03)
    w["controls"] = {
        "prim": {"interface": "primitive", "tools": ["move_eef", "wait_steps", "hold", "give_up"]},
        "joint": {
            "interface": "joint_pos",
            "convention": "chamber.joint_pos.abs/1",
            "tools": ["step", "step_chunk", "hold"],
        },
    }
    w["tracks"] = {
        "vlm": {"controls": ["prim"]},
        "coding": {"controls": ["prim", "joint"]},
        "policy": {"controls": ["joint"], "max_steps": 20},
    }
    spec = _lower(v03)
    tracks = parse_tracks(spec.process("world").env["CHAMBER_TRACKS"])
    policy = TrackPolicy.from_tracks("policy", tracks)
    assert not policy.allows("move_eef") and policy.allows("step_chunk")
    assert TrackPolicy.from_tracks("vlm", tracks).allows("move_eef")

    from chamber.runtime.dummy import DummyWorld

    world = DummyWorld(seed=0, artifacts_dir=tmp_path)
    server = WorldHTTPServer(world, port=0, track=TrackPolicy("policy", frozenset({"move"})))
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
    thread.start()
    try:
        client = WorldClient(server.port, timeout_s=10)
        with pytest.raises(WorldClientError) as exc:
            client.act("move_eef", {"pose": [0, 0, 0]})
        assert exc.value.status == 403 and world.step == 0
        client.act("move", {"direction": "right"})
        assert world.step == 1
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


# --------------------------------------------------------------------------- custom example


def _run_world(task: Path, tmp_path: Path, *, seed: int, solve: bool) -> dict[str, float]:
    spec = lower_task_dir(task, write_lock=False).runtime_spec
    world_env = spec.process("world").env
    config = json.loads(world_env["CHAMBER_WORLD_CONFIG"])
    if config.get("scene_config"):
        config["scene_config"] = config["scene_config"].replace(
            "/chamber/task/world", str(task / "world")
        )
    artifacts = tmp_path / "artifacts"
    env = {
        **os.environ,
        "CHAMBER_WORLD_CONFIG": json.dumps(config),
        "CHAMBER_TASK_WORLD_DIR": str(task / "world"),
        "CHAMBER_WORLD_UNTRUSTED_ROOTS": "/app:/logs",
        "CHAMBER_ENGINE": spec.engine_id,
        "CHAMBER_TRACKS": world_env.get("CHAMBER_TRACKS", ""),
        "CHAMBER_SEED": str(seed),
        "CHAMBER_MAX_STEPS": str(spec.world.max_steps),
        "CHAMBER_ARTIFACTS_DIR": str(artifacts),
        "CHAMBER_RECORD_SECRET": SECRET,
        "PYTHONSAFEPATH": "1",
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "chamber.runtime.dummy", "--port", "0"],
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
        if solve:
            run = subprocess.run(
                ["bash", str(task / "solution" / "solve.sh")],
                env={**os.environ, "CHAMBER_WORLD_PORT": port, "PATH": _path()},
                capture_output=True,
                text=True,
                timeout=120,
            )
            assert run.returncode == 0, run.stderr
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    reward = tmp_path / "reward.json"
    grade_env = {
        **os.environ,
        "CHAMBER_ARTIFACTS_DIR": str(artifacts),
        "CHAMBER_REWARD_PATH": str(reward),
        "CHAMBER_RECORD_SECRET": SECRET,
    }
    subprocess.run([sys.executable, str(task / "verify" / "checks.py")], env=grade_env, check=True)
    return json.loads(reward.read_text())


def _path() -> str:
    return f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_custom_example_oracle_scores_one(seed: int, tmp_path: Path) -> None:
    assert _run_world(CUSTOM, tmp_path, seed=seed, solve=True) == {"success": 1.0}


def test_custom_example_nop_scores_zero(tmp_path: Path) -> None:
    assert _run_world(CUSTOM, tmp_path, seed=1, solve=False) == {"success": 0.0}


def test_dummy_kit_entry_runs_through_world_main(tmp_path: Path) -> None:
    assert _run_world(EXAMPLES / "dummy-reach", tmp_path, seed=3, solve=True) == {
        "success": 1.0,
        "progress": 1.0,
    }


def test_custom_example_is_self_contained() -> None:
    meta = parse_chamber_meta(
        TaskConfig.model_validate_toml((CUSTOM / "task.toml").read_text()).metadata
    )
    assert meta.is_v03 and meta.world.entry == "world/world.py:BoxPushWorld"
    assert meta.world.packs == [] and meta.engine == "dummy@0.1"
    assert ACTION_SPACES[meta.world.effective_action_space()].source == "core"
    assert PROPRIO_LAYOUTS[meta.world.proprio_layout].source == "core"
    lowered = lower_task_dir(CUSTOM, write_lock=False)
    assert lowered.lock_fresh
    findings = [f for f in lint_chamber_task(CUSTOM) if "docker" not in f.message.lower()]
    assert findings == []
