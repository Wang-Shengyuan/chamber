"""Task-level build deps (`[metadata.chamber.{agent,world,verify}.deps]`) and `record_steps`."""

import json
import tomllib
from pathlib import Path

import pytest
from pydantic import ValidationError

from chamber.authoring.templates import task_files
from chamber.format.build import (
    AGENT_DOCKERFILE,
    COMPOSE_FILE,
    VERIFIER_DOCKERFILE,
    WORLD_DOCKERFILE,
    build_task_dir,
    load_runtime_spec,
    render_dep_layers,
)
from chamber.format.runtime_spec import (
    RECORD_STEPS_ENV,
    canonical_json,
    compute_engine_lock,
    lower_task_dir,
)
from chamber.format.schema import DepsSpec

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
EXAMPLE_DIRS = sorted(p for p in EXAMPLES.iterdir() if (p / "task.toml").is_file())


def _scaffold(root: Path, extra_toml: str = "") -> Path:
    task = root / "reach"
    for rel, (content, mode) in task_files("reach", "dummy@0.1").items():
        path = task / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content + (extra_toml if rel == "task.toml" else ""))
        path.chmod(mode)
    return task


DEPS_TOML = """
[metadata.chamber.agent.deps]
pip = ["requests==2.32.3"]

[metadata.chamber.verify.deps]
docker_image = "ghcr.io/acme/verifier:1.2"
apt = ["libgl1", "ffmpeg"]
pip = ["numpy>=1.26,<3", "scipy==1.13.1"]

[metadata.chamber.world.deps]
apt = ["libosmesa6"]
pip = ["trimesh==4.4.0"]
"""


# --------------------------------------------------------------------------- compatibility


@pytest.mark.parametrize("task", EXAMPLE_DIRS, ids=lambda p: p.name)
def test_examples_keep_their_locks_and_rendered_files(task: Path) -> None:
    """Examples keep stable locks and only emit deps/record_steps when declared."""
    result = build_task_dir(task, check=True)
    meta = tomllib.loads((task / "task.toml").read_text())["metadata"]["chamber"]
    assert result.engine_lock == meta["engine_lock"]
    assert result.stale == ()
    payload = json.loads(canonical_json(result.runtime_spec))
    has_deps = any(
        isinstance(meta.get(role), dict) and meta[role].get("deps")
        for role in ("agent", "world", "verify")
    )
    if has_deps:
        assert "deps" in payload
    else:
        assert "deps" not in payload and "deps" not in payload["verify"]
    assert "record_steps" not in payload["capture"]
    assert not (task / WORLD_DOCKERFILE).exists()


def test_empty_deps_tables_do_not_change_the_lock(tmp_path: Path) -> None:
    plain = lower_task_dir(_scaffold(tmp_path / "a"), write_lock=False).engine_lock
    empty = _scaffold(tmp_path / "b", "\n[metadata.chamber.agent.deps]\n")
    assert lower_task_dir(empty, write_lock=False).engine_lock == plain


# --------------------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "field,value",
    [
        ("pip", ["numpy; rm -rf /"]),
        ("pip", ["numpy && curl x"]),
        ("pip", ["numpy||true"]),
        ("pip", ["numpy|sh"]),
        ("pip", ["`id`"]),
        ("pip", ["$(id)"]),
        ("pip", ["numpy\nRUN id"]),
        ("pip", [" numpy"]),
        ("pip", [""]),
        ("pip", ["--index-url=http://evil"]),
        ("pip", ["numpy", "numpy"]),
        ("apt", ["libgl1;id"]),
        ("apt", ["Bad_Name"]),
        ("docker_image", "ubuntu:22.04; id"),
        ("docker_image", "Ubuntu:22.04"),
        ("docker_image", ""),
    ],
)
def test_deps_reject_injection_and_bad_specs(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        DepsSpec.model_validate({field: value})


def test_deps_accept_normal_specs() -> None:
    deps = DepsSpec(
        pip=["numpy>=1.26,<3", "torch==2.3.1", "pkg[extra]~=1.0", "git+https://github.com/a/b.git"],
        apt=["libgl1", "libstdc++6", "python3-dev=3.11.2-1"],
        docker_image="registry.example.com:5000/team/img:v1@sha256:" + "a" * 64,
    )
    assert not deps.is_empty and DepsSpec().is_empty


def test_unknown_deps_keys_are_rejected(tmp_path: Path) -> None:
    task = _scaffold(tmp_path, '\n[metadata.chamber.agent.deps]\nconda = ["x"]\n')
    with pytest.raises(ValidationError):
        lower_task_dir(task, write_lock=False)


# --------------------------------------------------------------------------- lowering + render


def test_deps_enter_the_lock_per_role(tmp_path: Path) -> None:
    plain = lower_task_dir(_scaffold(tmp_path / "plain"), write_lock=False)
    full = lower_task_dir(_scaffold(tmp_path / "full", DEPS_TOML), write_lock=False)
    assert full.engine_lock != plain.engine_lock
    payload = json.loads(canonical_json(full.runtime_spec))
    assert payload["deps"] == {
        "agent": {"pip": ["requests==2.32.3"]},
        "verify": {
            "apt": ["libgl1", "ffmpeg"],
            "docker_image": "ghcr.io/acme/verifier:1.2",
            "pip": ["numpy>=1.26,<3", "scipy==1.13.1"],
        },
        "world": {"apt": ["libosmesa6"], "pip": ["trimesh==4.4.0"]},
    }
    assert "deps" not in payload["verify"]
    # Each role's deps move the lock on their own.
    locks = {plain.engine_lock, full.engine_lock}
    for i, extra in enumerate(
        (
            '\n[metadata.chamber.agent.deps]\npip = ["a==1"]\n',
            '\n[metadata.chamber.world.deps]\npip = ["a==1"]\n',
            '\n[metadata.chamber.verify.deps]\npip = ["a==1"]\n',
            '\n[metadata.chamber.verify.deps]\ndocker_image = "python:3.11-slim"\n',
        )
    ):
        locks.add(
            lower_task_dir(_scaffold(tmp_path / f"r{i}", extra), write_lock=False).engine_lock
        )
    assert len(locks) == 6


def test_build_renders_deps_layers_and_round_trips_snapshot(tmp_path: Path) -> None:
    task = _scaffold(tmp_path, DEPS_TOML)
    result = build_task_dir(task)
    rendered = {f.path for f in result.files}
    assert WORLD_DOCKERFILE in rendered

    agent = (task / AGENT_DOCKERFILE).read_text()
    assert "FROM python:3.12-slim\n" in agent
    assert "RUN pip install --no-cache-dir requests==2.32.3\n" in agent
    assert agent.index("requests==2.32.3") < agent.index("chamber-framework==")

    verifier = (task / VERIFIER_DOCKERFILE).read_text()
    assert "FROM ghcr.io/acme/verifier:1.2\n" in verifier
    assert (
        "RUN apt-get update \\\n"
        "    && apt-get install -y --no-install-recommends libgl1 ffmpeg \\\n"
        "    && rm -rf /var/lib/apt/lists/*\n"
    ) in verifier
    assert "RUN pip install --no-cache-dir 'numpy>=1.26,<3' scipy==1.13.1\n" in verifier

    world = (task / WORLD_DOCKERFILE).read_text()
    assert world.startswith("# Generated by `chamber build`")
    # dummy@0.1 has no engine image: the world image installs Chamber itself.
    assert "FROM python:3.12-slim\nRUN pip install --no-cache-dir chamber-framework==" in world
    assert "libosmesa6" in world and "trimesh==4.4.0" in world

    compose = (task / COMPOSE_FILE).read_text()
    assert "    build:\n      context: .\n      dockerfile: Dockerfile.world\n" in compose
    # Runtime stays sealed: deps never change the network policy.
    assert result.runtime_spec.agent_network_mode == "no-network"
    assert result.runtime_spec.verifier_network_mode == "no-network"

    # Fresh, deterministic, and the committed snapshot reproduces the lock.
    again = build_task_dir(task)
    assert again.written == () and build_task_dir(task, check=True).stale == ()
    spec, lock = load_runtime_spec(task)
    assert lock == result.engine_lock == compute_engine_lock(spec)
    assert spec.deps == result.runtime_spec.deps


def test_world_docker_image_only_is_used_directly(tmp_path: Path) -> None:
    extra = '\n[metadata.chamber.world.deps]\ndocker_image = "ghcr.io/acme/world:2"\n'
    task = _scaffold(tmp_path, extra)
    result = build_task_dir(task)
    compose = (task / COMPOSE_FILE).read_text()
    assert '  world:\n    image: "ghcr.io/acme/world:2"\n' in compose
    assert WORLD_DOCKERFILE not in {f.path for f in result.files}


def test_world_docker_image_with_packages_is_the_base(tmp_path: Path) -> None:
    extra = (
        '\n[metadata.chamber.world.deps]\ndocker_image = "ghcr.io/acme/world:2"\npip = ["x==1"]\n'
    )
    task = _scaffold(tmp_path, extra)
    build_task_dir(task)
    world = (task / WORLD_DOCKERFILE).read_text()
    assert "FROM ghcr.io/acme/world:2\nRUN pip install --no-cache-dir x==1\n" in world
    assert "chamber-framework" not in world


def test_removing_world_deps_removes_the_world_dockerfile(tmp_path: Path) -> None:
    task = _scaffold(tmp_path, DEPS_TOML)
    build_task_dir(task)
    assert (task / WORLD_DOCKERFILE).is_file()
    toml = (task / "task.toml").read_text().replace(DEPS_TOML, "\n")
    (task / "task.toml").write_text(toml)
    assert WORLD_DOCKERFILE in build_task_dir(task, check=True).stale
    result = build_task_dir(task)
    assert WORLD_DOCKERFILE in result.removed and not (task / WORLD_DOCKERFILE).exists()


def test_render_dep_layers_quotes_every_package() -> None:
    layers = render_dep_layers(DepsSpec(pip=["a>=1", "b<2"]))
    assert layers == "RUN pip install --no-cache-dir 'a>=1' 'b<2'\n"
    assert render_dep_layers(None) == "" == render_dep_layers(DepsSpec())


# --------------------------------------------------------------------------- record_steps


def test_record_steps_is_opt_in_and_locked(tmp_path: Path) -> None:
    plain = lower_task_dir(_scaffold(tmp_path / "a"), write_lock=False)
    off = _scaffold(tmp_path / "b")
    toml = (off / "task.toml").read_text()
    (off / "task.toml").write_text(
        toml.replace("keyframes = 4\n", "keyframes = 4\nrecord_steps = false\n")
    )
    assert lower_task_dir(off, write_lock=False).engine_lock == plain.engine_lock
    task = _scaffold(tmp_path / "c")
    (task / "task.toml").write_text(
        toml.replace("keyframes = 4\n", "keyframes = 4\nrecord_steps = true\n")
    )
    on = lower_task_dir(task, write_lock=False)
    assert on.engine_lock != plain.engine_lock
    world = on.runtime_spec.process("world")
    assert world is not None and world.env[RECORD_STEPS_ENV] == "1"
    assert json.loads(world.env["CHAMBER_WORLD_CONFIG"])["capture"]["record_steps"] is True
    assert RECORD_STEPS_ENV not in plain.runtime_spec.process("world").env
    assert (
        "record_steps"
        not in json.loads(plain.runtime_spec.process("world").env["CHAMBER_WORLD_CONFIG"])[
            "capture"
        ]
    )
