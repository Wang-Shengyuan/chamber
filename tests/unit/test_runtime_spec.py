"""`chamber.format.runtime_spec`: lowering, canonical hashing, and lock writing."""

import json
import re
import tomllib

import pytest
import tomli_w
from harbor.models.task.config import TaskConfig

from chamber.format.runtime_spec import (
    BUILTIN_ENGINES,
    MCP_PROXY_CMD,
    WRITABLE_PATHS,
    EngineProfile,
    LoweringError,
    UnknownEngineError,
    canonical_json,
    compute_engine_lock,
    lower,
    lower_task_dir,
    resolve_engine_profile,
    runtime_payload,
    set_engine_lock,
)
from chamber.format.schema import parse_chamber_meta

LOCK_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
DIGEST = "sha256:" + "b" * 64


def _lower(data, engine=None):
    config = TaskConfig.model_validate_toml(tomli_w.dumps(data))
    meta = parse_chamber_meta(config.metadata)
    return lower(config, meta, engine or resolve_engine_profile(meta.engine))


def test_world_lowering(world_data):
    spec = _lower(world_data)

    assert spec.kind == "world" and spec.engine_id == "dummy@0.1"
    assert [p.name for p in spec.processes] == ["main", "world"]
    world = spec.process("world")
    assert world is not None
    assert world.address == "127.0.0.1:8765" == spec.world_address
    assert world.network_namespace == "main"
    assert world.command == BUILTIN_ENGINES["dummy@0.1"].world_command
    assert world.env["CHAMBER_WORLD_PORT"] == "8765"
    main = spec.process("main")
    assert main is not None and main.command is None
    assert main.env["CHAMBER_WORLD_URL"] == "http://127.0.0.1:8765"

    assert spec.resources.agent.gpus == 1 and spec.resources.agent.vram_gb == 8.0
    assert spec.resources.agent.cpus == 4 and spec.resources.agent.memory_mb == 8192
    assert spec.resources.verifier.gpus == 0
    assert spec.writable_paths == WRITABLE_PATHS
    assert set(WRITABLE_PATHS) == {"/app", "/app/output", "/tmp", "/logs", "/logs/artifacts"}

    cube, ycb = spec.readonly_assets
    assert (cube.source, cube.host_path) == ("task", "world/assets/cube.obj")
    assert cube.mount_path == "/opt/chamber/assets/cube/1.0"
    assert (ycb.source, ycb.sha256, ycb.host_path) == ("pack", "a" * 64, None)

    assert spec.agent_network_mode == "no-network"
    assert spec.verifier_network_mode == "no-network"
    assert spec.verifier_environment_mode == "separate"
    assert spec.mcp_proxy_cmd == MCP_PROXY_CMD == "chamber-mcp-stdio"
    assert spec.world is not None and spec.world.seeds_allowed == (0, 1, 2)
    assert spec.build is None


def test_custom_world_port(world_data):
    world_data["metadata"]["chamber"]["world"]["world_port"] = 9100
    spec = _lower(world_data)
    assert spec.world_address == "127.0.0.1:9100"


def test_build_lowering(build_data):
    spec = _lower(build_data)
    assert [p.name for p in spec.processes] == ["main"]
    assert spec.world_address is None
    assert spec.build is not None and spec.build.deliverables == ("chair.blend", "render.png")
    assert "/app/output" in spec.writable_paths


def test_build_custom_output_dir_is_writable(build_data):
    build_data["metadata"]["chamber"]["build"]["output_dir"] = "/workspace/out"
    assert "/workspace/out" in _lower(build_data).writable_paths


def test_network_defaults_and_explicit_modes(world_data):
    # Harbor defaults environment.network_mode to "public"; Chamber defaults to sealed
    # unless the task sets network policy explicitly.
    del world_data["environment"]["network_mode"]
    assert _lower(world_data).agent_network_mode == "no-network"

    world_data["environment"]["network_mode"] = "public"
    assert _lower(world_data).agent_network_mode == "public"

    world_data["agent"]["network_mode"] = "no-network"
    assert _lower(world_data).agent_network_mode == "no-network"

    world_data["verifier"]["network_mode"] = "public"
    assert _lower(world_data).verifier_network_mode == "public"


def test_verifier_resources_follow_verifier_environment(world_data):
    world_data["verifier"]["environment"] = {"cpus": 1, "memory_mb": 1024}
    world_data["metadata"]["chamber"]["resources"] |= {"verifier_gpus": 1, "verifier_vram_gb": 4}
    v = _lower(world_data).resources.verifier
    assert (v.gpus, v.vram_gb, v.cpus, v.memory_mb) == (1, 4.0, 1, 1024)


def test_shared_verifier_is_reflected(world_data):
    world_data["verifier"]["environment_mode"] = "shared"
    assert _lower(world_data).verifier_environment_mode == "shared"


def test_lock_is_deterministic_and_canonical(world_data):
    a, b = _lower(world_data), _lower(world_data)
    assert canonical_json(a) == canonical_json(b)
    lock = compute_engine_lock(a)
    assert LOCK_RE.match(lock)
    assert lock == compute_engine_lock(b)
    # Canonical JSON is sorted and compact.
    text = canonical_json(a)
    assert " " not in text.replace("chamber.runtime", "")[:50]
    assert json.loads(text) == runtime_payload(a)
    # v0.1 lowers to the chamber.runtime/0.2 IR: no v0.3-only keys in the locked JSON.
    assert "embodiment" not in json.loads(text) and "entry" not in json.loads(text)["world"]


def test_lock_ignores_existing_lock_and_toml_key_order(world_data):
    base = compute_engine_lock(_lower(world_data))
    world_data["metadata"]["chamber"]["engine_lock"] = "sha256:" + "0" * 64
    assert compute_engine_lock(_lower(world_data)) == base
    meta = world_data["metadata"]["chamber"]
    world_data["metadata"]["chamber"] = dict(reversed(list(meta.items())))
    assert compute_engine_lock(_lower(world_data)) == base


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d["metadata"]["chamber"]["world"].__setitem__("world_port", 9000),
        lambda d: d["metadata"]["chamber"]["world"].__setitem__("max_steps", 10),
        lambda d: d["metadata"]["chamber"]["resources"].__setitem__("gpus", 2),
        lambda d: d["metadata"]["chamber"]["verify"].__setitem__("entry", "verify/other.py"),
        lambda d: d["metadata"]["chamber"]["world"]["scene"]["assets"][0].__setitem__(
            "version", "1.1"
        ),
        lambda d: d["environment"].__setitem__("network_mode", "public"),
    ],
)
def test_lock_changes_with_runtime_inputs(world_data, mutate):
    base = compute_engine_lock(_lower(world_data))
    mutate(world_data)
    assert compute_engine_lock(_lower(world_data)) != base


def test_lock_changes_with_engine_digest(world_data):
    plain = EngineProfile(engine_id="dummy@0.1", kinds=("world",))
    pinned = plain.model_copy(update={"image": "chamber/dummy:0.1", "image_digest": DIGEST})
    assert compute_engine_lock(_lower(world_data, plain)) != compute_engine_lock(
        _lower(world_data, pinned)
    )
    assert _lower(world_data, pinned).engine_image_digest == DIGEST


def test_engine_mismatch_and_unsupported_kind(world_data, build_data):
    with pytest.raises(LoweringError, match="does not match"):
        _lower(world_data, EngineProfile(engine_id="mujoco@3.2"))
    with pytest.raises(LoweringError, match="does not support kind"):
        _lower(build_data, EngineProfile(engine_id="dummy@0.1", kinds=("world",)))


def test_unknown_engine():
    with pytest.raises(UnknownEngineError, match="mujoco@9.9"):
        resolve_engine_profile("mujoco@9.9")


def test_lower_task_dir_writes_lock_and_is_idempotent(make_task, world_data):
    task = make_task(world_data)
    first = lower_task_dir(task)
    assert first.written and first.previous_lock is None and not first.lock_fresh
    stored = tomllib.loads((task / "task.toml").read_text())["metadata"]["chamber"]
    assert stored["engine_lock"] == first.engine_lock

    second = lower_task_dir(task)
    assert not second.written and second.lock_fresh
    assert second.engine_lock == first.engine_lock
    assert second.runtime_spec == first.runtime_spec


def test_lower_task_dir_dry_run(make_task, world_data):
    task = make_task(world_data)
    before = (task / "task.toml").read_text()
    result = lower_task_dir(task, write_lock=False)
    assert not result.written
    assert (task / "task.toml").read_text() == before


def test_lower_task_dir_custom_registry(make_task, world_data):
    world_data["metadata"]["chamber"]["engine"] = "sapien@9.9"
    task = make_task(world_data)
    with pytest.raises(UnknownEngineError):
        lower_task_dir(task)
    registry = {"sapien@9.9": EngineProfile(engine_id="sapien@9.9", image_digest=DIGEST)}
    result = lower_task_dir(task, registry=registry)
    assert result.runtime_spec.engine_image_digest == DIGEST


HAND_WRITTEN = """\
schema_version = "1.4"

[verifier]
environment_mode = "separate"  # keep this comment

[metadata.chamber]
# Engine selection
kind = "build"
engine = "dummy@0.1"
{lock}
[metadata.chamber.verify]
entry = "verify/grade.py"

[metadata.chamber.build]
deliverables = ["out.png"]
"""


@pytest.mark.parametrize("lock_line", ["", 'engine_lock = "sha256:' + "0" * 64 + '"\n'])
def test_set_engine_lock_preserves_formatting(lock_line):
    text = HAND_WRITTEN.format(lock=lock_line)
    lock = "sha256:" + "c" * 64
    out = set_engine_lock(text, lock)
    assert tomllib.loads(out)["metadata"]["chamber"]["engine_lock"] == lock
    assert "# keep this comment" in out and "# Engine selection" in out
    assert out.count("engine_lock") == 1
    assert out.splitlines()[out.splitlines().index('engine = "dummy@0.1"') + 1] == (
        f'engine_lock = "{lock}"'
    )


def test_set_engine_lock_falls_back_for_dotted_keys():
    text = (
        'schema_version = "1.4"\n[metadata]\nchamber.kind = "build"\nchamber.engine = "dummy@0.1"\n'
    )
    lock = "sha256:" + "d" * 64
    out = set_engine_lock(text, lock)
    data = tomllib.loads(out)
    assert data["metadata"]["chamber"] == {
        "kind": "build",
        "engine": "dummy@0.1",
        "engine_lock": lock,
    }
