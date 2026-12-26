"""`chamber.format.schema`: strict `[metadata.chamber]` validation."""

import copy
import tomllib
from typing import Any

import pytest
import tomli_w
from harbor.models.task.config import TaskConfig
from pydantic import ValidationError

from chamber.format.schema import (
    ChamberMeta,
    ChamberMetaMissingError,
    ResourcesSpec,
    parse_chamber_meta,
)


def _meta(data: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(data["metadata"]["chamber"])


def test_valid_world_meta_parses_through_harbor_task_config(world_data):
    # Round-trip through TOML and Harbor's TaskConfig, as `task.toml` would be read.
    config = TaskConfig.model_validate_toml(tomli_w.dumps(world_data))
    meta = parse_chamber_meta(config.metadata)

    assert meta.format == "chamber/0.1"
    assert meta.kind == "world"
    assert meta.engine == "dummy@0.1"
    assert meta.engine_lock is None
    assert meta.build is None
    assert meta.world is not None
    assert meta.world.observe.image_hw == (128, 160)
    assert meta.world.seeds.default == 1
    assert meta.world.agent_tracks.coding == "mcp"
    assert meta.world.agent_tracks.vlm == "mcp_proxy"
    assert meta.world.blind is True
    assert [a.name for a in meta.world.scene.assets] == ["cube", "ycb"]
    assert meta.scene is meta.world.scene
    assert meta.resources.gpus == 1 and meta.resources.vram_gb == 8.0
    assert meta.verify.reward_keys == ["success", "progress"]


def test_valid_build_meta_parses(build_data):
    config = TaskConfig.model_validate_toml(tomli_w.dumps(build_data))
    meta = parse_chamber_meta(config.metadata)

    assert meta.kind == "build"
    assert meta.world is None
    assert meta.build is not None
    assert meta.build.output_dir == "/app/output"
    assert meta.build.deliverables == ["chair.blend", "render.png"]
    assert meta.scene is not None and meta.scene.config == "world/scene.yaml"
    assert meta.verify.reward_keys == ["success"]


def test_defaults():
    meta = ChamberMeta.model_validate(
        {
            "kind": "world",
            "engine": "mujoco@3.2",
            "verify": {"entry": "verify/grade.py"},
            "world": {"scene": {}},
        }
    )
    assert meta.resources == ResourcesSpec(
        gpus=0, vram_gb=0.0, cpus=2, memory_mb=4096, verifier_gpus=0, verifier_vram_gb=0.0
    )
    assert meta.capture.rollout_mp4 is True and meta.capture.keyframes == 8
    assert meta.capture.depth is False
    w = meta.world
    assert w is not None
    assert (w.clock, w.max_steps, w.world_port) == ("step", 300, 8765)
    assert w.scene.assets == []


def test_missing_table_raises():
    with pytest.raises(ChamberMetaMissingError):
        parse_chamber_meta({"other": {}})
    with pytest.raises(ChamberMetaMissingError):
        parse_chamber_meta({"chamber": "not-a-table"})


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        (lambda m: m.pop("world"), "requires a [metadata.chamber.world]"),
        (
            lambda m: m.__setitem__("build", {"deliverables": ["x"]}),
            "must not define [metadata.chamber.build]",
        ),
        (lambda m: m.__setitem__("format", "chamber/0.3"), "format"),
        (lambda m: m.__setitem__("kind", "sim"), "kind"),
        (lambda m: m.__setitem__("engine", "mujoco"), "engine"),
        (lambda m: m.__setitem__("engine_lock", "md5:abc"), "engine_lock"),
        (lambda m: m.__setitem__("surprise", 1), "surprise"),
        (lambda m: m["world"].__setitem__("surprise", 1), "surprise"),
        (lambda m: m["world"]["scene"].__setitem__("surprise", 1), "surprise"),
        (lambda m: m["world"].__setitem__("clock", "wall"), "clock"),
        (lambda m: m["world"].__setitem__("world_port", 80), "world_port"),
        (lambda m: m["world"]["seeds"].__setitem__("default", 9), "seeds.default=9"),
        (lambda m: m["world"]["observe"].__setitem__("image_hw", [0, 10]), "image_hw"),
        (lambda m: m["world"]["observe"].__setitem__("image_hw", [1, 2, 3]), "image_hw"),
        (lambda m: m["world"].__setitem__("agent_tracks", {"coding": "ssh"}), "coding"),
        (lambda m: m["world"].pop("scene"), "scene"),
        (lambda m: m.pop("verify"), "verify"),
        (lambda m: m["verify"].__setitem__("reward_keys", []), "reward_keys"),
        (lambda m: m["resources"].__setitem__("gpus", 0), "vram_gb > 0 requires"),
        (lambda m: m["resources"].__setitem__("cpus", 0), "cpus"),
        (
            lambda m: m["world"]["scene"]["assets"].append({"name": "cube", "version": "2"}),
            "unique",
        ),
        (lambda m: m["world"]["scene"]["assets"][1].__setitem__("sha256", "xyz"), "sha256"),
    ],
)
def test_invalid_world_meta(world_data, mutate, needle):
    meta = _meta(world_data)
    mutate(meta)
    with pytest.raises(ValidationError) as excinfo:
        ChamberMeta.model_validate(meta)
    assert needle in str(excinfo.value)


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        (lambda m: m.pop("build"), "requires a [metadata.chamber.build]"),
        (
            lambda m: m.__setitem__("world", {"scene": {}}),
            "must not define [metadata.chamber.world]",
        ),
        (lambda m: m["build"].__setitem__("deliverables", []), "deliverables"),
        (lambda m: m["build"].__setitem__("max_steps", 3), "max_steps"),
    ],
)
def test_invalid_build_meta(build_data, mutate, needle):
    meta = _meta(build_data)
    mutate(meta)
    with pytest.raises(ValidationError) as excinfo:
        ChamberMeta.model_validate(meta)
    assert needle in str(excinfo.value)


def test_meta_toml_roundtrip_is_stable(world_data):
    meta = ChamberMeta.model_validate(_meta(world_data))
    dumped = meta.model_dump(mode="json", exclude_none=True)
    again = ChamberMeta.model_validate(tomllib.loads(tomli_w.dumps(dumped)))
    assert again == meta
