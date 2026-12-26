"""The runtime-pack loader (`chamber.spec.packs`) and the zero-pack repo.

Every benchmark ships as a zero-pack chamber/0.4 suite under `benchmarks/` (no `packs/`
dir, no pack pinned by any task). The loader stays for third-party chamber/0.3 tasks: a pack
is an installable distribution (a `chamber.packs` entry point) whose `chamber_<name>`
package holds a declarative `pack.toml`; `pack:<name>/<Class>` entries and the
`[legacy_adapters]` chamber/0.1-0.2 `module:Class` strings resolve through it, with or without
package metadata. Exercised with the synthetic `acme` pack (`tests/conftest.py`).
"""

import ast
import importlib
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from chamber.format.runtime_spec import lower_task_dir
from chamber.sdk.vector_world import VectorControlWorld
from chamber.spec import packs as packs_mod
from chamber.spec.conventions import ACTION_SPACES, PROPRIO_LAYOUTS
from chamber.spec.digest import content_sha256
from chamber.spec.engines import ENGINES
from chamber.spec.entry import load_entry_class

REPO = Path(__file__).resolve().parents[2]
BENCHMARKS = sorted(p.parent for p in (REPO / "benchmarks").glob("*/*/task.toml"))
EXAMPLES = sorted(p.parent for p in (REPO / "examples").glob("*/task.toml"))
LEGACY = "chamber.engines.mujoco.acme:AcmeWorld"
TARGET = "chamber_acme.adapter:AcmeWorld"
# World adapters that once lived in core or in the deleted `packs/`; none may come back.
REMOVED_ADAPTERS = {
    "LiberoWorldAdapter",
    "MetaWorldAdapter",
    "ManiSkill3WorldAdapter",
    "RoboCasaWorldAdapter",
    "RoboDojoWorldAdapter",
    "Mind2ActWorldAdapter",
    "GenesisPushWorld",
    "MJWarpBalanceWorld",
    "NewtonCableWorld",
    "MotrixSimWalkWorld",
    "RoboTwinHandoverWorld",
}


# --------------------------------------------------------------------------- zero-pack repo


def test_no_pack_ships_with_the_repo() -> None:
    assert not (REPO / "packs").exists()
    assert packs_mod.discover_packs() == {}
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text())
    deps = [*pyproject["project"].get("dependencies", [])]
    for group in pyproject.get("dependency-groups", {}).values():
        deps += [d for d in group if isinstance(d, str)]
    project = pyproject["project"]["name"]
    assert not [d for d in deps if d.startswith("chamber-") and d != project], deps
    locked = re.findall(r'^name = "(chamber[^"]*)"$', (REPO / "uv.lock").read_text(), re.M)
    assert locked == [project]


@pytest.mark.parametrize("task", BENCHMARKS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_benchmarks_lower_to_their_engine_default_adapter_without_packs(task: Path) -> None:
    meta = tomllib.loads((task / "task.toml").read_text())["metadata"]["chamber"]
    assert "packs" not in meta and "packs" not in meta.get("world", {})
    spec = lower_task_dir(task, write_lock=False).runtime_spec
    if spec.world is None:
        return
    assert spec.world.packs == ()
    adapter = spec.world.adapter
    assert adapter is None or adapter == ENGINES[spec.engine_id].default_adapter
    assert packs_mod.pack_for_adapter(adapter) is None


@pytest.mark.parametrize("task", EXAMPLES, ids=lambda p: p.name)
def test_examples_need_no_pack(task: Path) -> None:
    spec = lower_task_dir(task, write_lock=False).runtime_spec
    adapter = spec.world.adapter if spec.world else None
    assert packs_mod.pack_for_adapter(adapter) is None


def test_no_benchmark_code_left_in_core_engines() -> None:
    for path in (REPO / "src" / "chamber").rglob("*.py"):
        tree = ast.parse(path.read_text())
        defined = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
        assert not (defined & REMOVED_ADAPTERS), path
        # Core never imports a pack (no shims, no deferred imports).
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            assert not [n for n in names if n.startswith("chamber_")], (path, names)


# --------------------------------------------------------------------------- the loader


def test_unknown_module_strings_are_not_rewritten() -> None:
    assert packs_mod.resolve_legacy_adapter("chamber.runtime.dummy:DummyWorld") is None
    assert packs_mod.resolve_legacy_adapter("chamber.engines.mujoco.libero:Nope") is None
    assert load_entry_class("chamber.runtime.dummy:DummyWorld").__name__ == "DummyWorld"
    with pytest.raises(packs_mod.PackError, match="not installed"):
        packs_mod.resolve_adapter("pack:libero/LiberoWorldAdapter")


def test_pack_toml_defines_adapters_and_conventions(acme_pack: Path) -> None:
    pack = packs_mod.find_pack("acme")
    assert (pack.name, pack.version, pack.package, pack.engine) == (
        "acme", "0.1.0", "chamber_acme", "mujoco@3.2"
    )  # fmt: skip
    assert pack.path == (acme_pack / "chamber_acme").resolve()
    assert pack.adapters == {"AcmeWorld": TARGET} and pack.legacy_adapters == {LEGACY: "AcmeWorld"}
    assert len(pack.sha256) == 64 and pack.sha256 == content_sha256(pack.path)
    # The pack, not Chamber core, defines its benchmark's conventions.
    space = ACTION_SPACES["acme.arm.joint7/1"]
    assert space.source == "pack:acme" and space.interface == "joint_pos"
    assert PROPRIO_LAYOUTS["acme.arm.state/1"].source == "pack:acme"


def test_discover_and_resolve_pack_adapters(acme_pack: Path) -> None:
    found = packs_mod.discover_packs()
    assert list(found) == ["acme"]
    pack = found["acme"]
    assert packs_mod.resolve_adapter("pack:acme/AcmeWorld") == TARGET
    assert packs_mod.pack_for_adapter(LEGACY) == pack
    assert packs_mod.pack_for_adapter(TARGET) == pack
    assert packs_mod.pack_for_adapter("pack:acme/AcmeWorld") == pack
    assert packs_mod.resolve_adapter("chamber.engines.mujoco.acme:X") == (
        "chamber.engines.mujoco.acme:X"
    )
    assert packs_mod.pack_for_adapter("chamber.runtime.dummy:DummyWorld") is None
    assert packs_mod.pack_for_adapter(None) is None
    with pytest.raises(packs_mod.PackError, match="not installed"):
        packs_mod.resolve_adapter("pack:nope/X")
    with pytest.raises(packs_mod.PackError, match="no adapter"):
        packs_mod.resolve_adapter("pack:acme/Nope")
    with pytest.raises(packs_mod.PackError, match="pack:<name>/<Class>"):
        packs_mod.resolve_adapter("pack:acme")


def test_legacy_adapter_strings_resolve_to_the_pack_class(acme_pack: Path) -> None:
    assert importlib.util.find_spec("chamber.engines.mujoco.acme") is None
    assert packs_mod.resolve_legacy_adapter(LEGACY) == TARGET
    # Without package metadata (an engine Python with packs on PYTHONPATH) as well.
    assert packs_mod.resolve_legacy_adapter(LEGACY, packs_mod.path_packs()) == TARGET
    loaded = load_entry_class(LEGACY)
    assert loaded is importlib.import_module("chamber_acme.adapter").AcmeWorld
    assert load_entry_class("pack:acme/AcmeWorld") is loaded
    assert issubclass(loaded, VectorControlWorld)


@pytest.mark.parametrize(
    ("edit", "needle"),
    [
        (lambda t: t.replace('package = "chamber_acme"', 'package = "chamber_x"'), "!= "),
        (lambda t: t.replace('name = "acme"', 'name = "Acme!"'), "must match"),
        (lambda t: t.replace('engine = "mujoco@3.2"\n', ""), "missing keys"),
        (lambda t: t.replace('tool = "step_chunk"\n', ""), "needs a `tool`"),
    ],
)
def test_malformed_pack_toml_is_rejected(acme_pack: Path, edit, needle: str) -> None:
    path = acme_pack / "chamber_acme" / packs_mod.PACK_FILE
    path.write_text(edit(path.read_text()))
    with pytest.raises(packs_mod.PackError, match=needle):
        packs_mod.load_pack("chamber_acme")


def test_packs_import_from_pythonpath_dirs(acme_pack: Path) -> None:
    """Like isaacsim@5.1's world: Chamber's and the pack's source dirs on PYTHONPATH."""
    src = REPO / "src"
    code = (
        "import chamber, chamber_acme.adapter as a\n"
        "from chamber.spec.entry import load_entry_class\n"
        f"assert load_entry_class({LEGACY!r}) is a.AcmeWorld  # No package metadata.\n"
        "assert load_entry_class('pack:acme/AcmeWorld') is a.AcmeWorld\n"
        "print(chamber.__file__); print(a.__file__)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd="/",
        env={"PYTHONPATH": f"{src}:{acme_pack}", "PYTHONSAFEPATH": "1"},
    )
    assert out.returncode == 0, out.stderr
    chamber_file, adapter_file = out.stdout.split()
    assert Path(chamber_file).is_relative_to(src)
    assert Path(adapter_file).is_relative_to(acme_pack)
