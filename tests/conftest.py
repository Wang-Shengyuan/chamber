"""Shared fixtures: on-disk Chamber task directories that are valid Harbor tasks."""

import copy
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import tomli_w

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_TASK = REPO_ROOT / "examples" / "dummy-reach"

# Harbor lints docker-compose.yaml via `docker compose config` (CLI only, no
# daemon). A repo-local CLI under .tools/ (see README) is picked up if present.
_TOOLS = REPO_ROOT / ".tools"
if (_TOOLS / "bin" / "docker").exists():
    os.environ["PATH"] = f"{_TOOLS / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"
    os.environ.setdefault("DOCKER_CONFIG", str(_TOOLS / "docker-config"))


def _has_compose_cli() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        return (
            subprocess.run(
                ["docker", "compose", "version"], capture_output=True, timeout=20
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


HAS_COMPOSE_CLI = _has_compose_cli()


@pytest.fixture(autouse=True)
def offline_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests opt in to a specific registry or explicitly exercise the public default."""
    monkeypatch.setenv("CHAMBER_REGISTRY", "")


def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.get_closest_marker("compose_cli") and not HAS_COMPOSE_CLI:
        pytest.skip("Harbor's compose lint needs the docker CLI + compose plugin")


@pytest.fixture
def example_task() -> Path:
    return EXAMPLE_TASK


WORLD_TASK: dict[str, Any] = {
    "schema_version": "1.4",
    "task": {"name": "chamber/pick-cube", "description": "Pick up the red cube."},
    "environment": {"network_mode": "no-network", "cpus": 2, "memory_mb": 4096},
    "agent": {"timeout_sec": 600.0},
    "verifier": {"environment_mode": "separate", "timeout_sec": 120.0},
    "artifacts": ["/app/output"],
    "metadata": {
        "chamber": {
            "format": "chamber/0.1",
            "kind": "world",
            "engine": "dummy@0.1",
            "resources": {"gpus": 1, "vram_gb": 8.0, "cpus": 4, "memory_mb": 8192},
            "capture": {"rollout_mp4": True, "keyframes": 4},
            "verify": {"entry": "verify/grade.py", "reward_keys": ["success", "progress"]},
            "world": {
                "adapter": "world/adapter.yaml",
                "clock": "step",
                "max_steps": 200,
                "seeds": {"allowed": [0, 1, 2], "default": 1},
                "observe": {"cameras": ["front", "wrist"], "image_hw": [128, 160]},
                "world_port": 8765,
                "scene": {
                    "entry": "world/scene.xml",
                    "config": "world/scene.yaml",
                    "assets": [
                        {"name": "cube", "version": "1.0", "path": "world/assets/cube.obj"},
                        {
                            "name": "ycb",
                            "version": "2024.1",
                            "sha256": "a" * 64,
                        },
                    ],
                },
            },
        }
    },
}

BUILD_TASK: dict[str, Any] = {
    "schema_version": "1.4",
    "task": {"name": "chamber/build-chair"},
    "environment": {"network_mode": "no-network"},
    "verifier": {"environment_mode": "separate"},
    "metadata": {
        "chamber": {
            "kind": "build",
            "engine": "dummy@0.1",
            "verify": {"entry": "verify/grade.py"},
            "build": {
                "deliverables": ["chair.blend", "render.png"],
                "scene": {"config": "world/scene.yaml"},
            },
        }
    },
}

TASK_FILES: dict[str, str] = {
    "instruction.md": "Pick up the red cube and place it in the bin.\n",
    "environment/Dockerfile": "FROM python:3.12-slim\nWORKDIR /app\n",
    "tests/test.sh": "#!/bin/bash\npython3 /tests/grade.py\n",
    "verify/grade.py": "print('{\"success\": 1}')\n",
    "world/scene.xml": "<mujoco/>\n",
    "world/scene.yaml": "objects: [cube]\n",
    "world/adapter.yaml": "adapter: dummy\n",
    "world/assets/cube.obj": "o cube\n",
}

type TaskFactory = Callable[..., Path]


def write_task(root: Path, data: dict[str, Any], files: dict[str, str] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for rel, text in (TASK_FILES if files is None else files).items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    (root / "task.toml").write_text(tomli_w.dumps(data))
    return root


@pytest.fixture
def world_data() -> dict[str, Any]:
    return copy.deepcopy(WORLD_TASK)


@pytest.fixture
def build_data() -> dict[str, Any]:
    return copy.deepcopy(BUILD_TASK)


@pytest.fixture
def make_task(tmp_path: Path) -> TaskFactory:
    counter = iter(range(1_000_000))

    def factory(data: dict[str, Any], files: dict[str, str] | None = None) -> Path:
        return write_task(tmp_path / f"task{next(counter)}", data, files)

    return factory


# --------------------------------------------------------------------------- packs

# A synthetic chamber/0.3 runtime pack. No benchmark ships as a pack any more (chamber/0.4
# benchmarks are zero-pack), but the pack loader still serves third-party chamber/0.3 tasks.
ACME_PACK_TOML = """\
name = "acme"
version = "0.1.0"
package = "chamber_acme"
engine = "mujoco@3.2"
description = "A synthetic test pack."

[adapters]
AcmeWorld = "chamber_acme.adapter:AcmeWorld"

[legacy_adapters]
"chamber.engines.mujoco.acme:AcmeWorld" = "AcmeWorld"

[[conventions.action_spaces]]
id = "acme.arm.joint7/1"
interface = "joint_pos"
tool = "step_chunk"
description = "Acme arm: 7-D absolute joint targets."

[[conventions.proprio_layouts]]
id = "acme.arm.state/1"
description = "Acme arm: joint positions."
"""
ACME_ADAPTER = '''"""A synthetic pack adapter (never instantiated by the tests)."""

from chamber.sdk.vector_world import VectorControlWorld


class AcmeWorld(VectorControlWorld):
    pass
'''


@pytest.fixture
def acme_pack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Install the `acme` pack for one test: on `sys.path` plus a `chamber.packs` entry
    point. Yields its `site` dir (also usable as a subprocess PYTHONPATH entry)."""
    import sys
    from importlib import metadata

    from chamber.spec import packs as packs_mod
    from chamber.spec.conventions import reload_conventions

    site = tmp_path / "acme-site"
    pkg = site / "chamber_acme"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text('"""The synthetic `acme` pack."""\n')
    (pkg / "adapter.py").write_text(ACME_ADAPTER)
    (pkg / "pack.toml").write_text(ACME_PACK_TOML)
    monkeypatch.syspath_prepend(str(site))
    entry = metadata.EntryPoint(
        name="acme", value="chamber_acme", group=packs_mod.ENTRY_POINT_GROUP
    )
    real = metadata.entry_points

    def entry_points(**kw: Any):
        if kw.get("group") == packs_mod.ENTRY_POINT_GROUP:
            return metadata.EntryPoints([*real(**kw), entry])
        return real(**kw)

    monkeypatch.setattr(packs_mod.metadata, "entry_points", entry_points)
    reload_conventions()
    yield site
    monkeypatch.undo()
    for name in [m for m in sys.modules if m == "chamber_acme" or m.startswith("chamber_acme.")]:
        del sys.modules[name]
    reload_conventions()
