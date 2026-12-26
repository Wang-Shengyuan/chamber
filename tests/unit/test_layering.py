"""Chamber's layering invariants (docs/harbor-architecture-audit.md, section 5.2).

* `chamber.spec` (layer 0) and `chamber.sdk` (layer 1), the world runtime and the GPU pool
  import without loading a single `harbor` module, in a fresh interpreter. Engine venvs
  and OCI rootfs images have no Harbor (spike probe 4).
* The cross-subpackage import graph of `src/chamber` (every import, including deferred
  function-level ones) has no cycle, and the bottom layers only point down:
  `spec` -> nothing, `sdk` -> `spec`, `runtime` -> `spec` + `sdk`.
"""

import ast
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "chamber"

HARBOR_FREE = (
    "chamber.spec",
    "chamber.spec.wire",
    "chamber.spec.schema",
    "chamber.spec.runtime_spec",
    "chamber.spec.entry",
    "chamber.spec.packs",
    "chamber.spec.digest",
    "chamber.spec.engines",
    "chamber.spec.conventions",
    "chamber.spec.scene",
    "chamber.sdk",
    "chamber.sdk.world",
    "chamber.sdk.vector_world",
    "chamber.sdk.record",
    "chamber.runtime.world",
    "chamber.runtime.world_main",
    "chamber.runtime.server",
    "chamber.runtime.judge",
    "chamber.runtime.verify_runner",
    "chamber.datasets",
    "chamber.gpu.pool",
    "chamber.gpu.broker",
    "chamber.rollout.atif",
    # Track 1 of the VLM RL rollouts (physical coding through an upstream harness).
    "chamber.rollout.chamber_session",
    "chamber.rollout.session_bridge",
    "chamber.rollout.harness",
    "chamber.rollout.skyrl_adapter",
    # Build-task episodes and upstream EFE task dirs in `--mode rl`.
    "chamber.rollout.task_env",
    "chamber.rollout.external_efe",
    "chamber.rollout.workers",
    "chamber.rollout.workers.efe",
    # chamber/0.2 import paths of the contract layer (aliases) stay Harbor-free too.
    "chamber.format.schema",
    "chamber.spec.conventions",
    "chamber.engines.registry",
    "chamber.engines.mujoco.base",
)
# What each bottom layer may import from the rest of Chamber (besides itself).
ALLOWED = {
    "spec": set(),
    "sdk": {"spec"},
    "runtime": {"spec", "sdk"},
}

_PROBE = """
import importlib, json, sys
importlib.import_module(sys.argv[1])
if sys.argv[1] == "chamber.sdk":
    import chamber.sdk as sdk
    [getattr(sdk, name) for name in sdk.__all__]  # The lazy names too.
print(json.dumps(sorted(m for m in sys.modules if m == "harbor" or m.startswith("harbor."))))
"""


@pytest.mark.parametrize("module", HARBOR_FREE)
def test_module_loads_no_harbor(module: str) -> None:
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, module], capture_output=True, text=True, cwd=REPO
    )
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == [], f"{module} loads Harbor"


def test_the_harbor_free_layers_together_load_no_harbor() -> None:
    code = (
        "import sys, chamber.spec.schema, chamber.sdk, chamber.gpu.pool\n"
        "assert not any(m == 'harbor' or m.startswith('harbor.') for m in sys.modules)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def _subpackage(path: Path) -> str:
    """`src/chamber/<sub>/...` -> `<sub>`; `src/chamber/<mod>.py` -> `<mod>`."""
    return path.relative_to(SRC).parts[0].removesuffix(".py")


def _imported_modules(tree: ast.AST) -> list[str]:
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.append(node.module)
            if node.module == "chamber":
                names += [f"chamber.{a.name}" for a in node.names]
    return names


def import_graph() -> dict[str, dict[str, list[str]]]:
    """`{subpackage: {imported subpackage: [file:line, ...]}}` over every import."""
    graph: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for path in sorted(SRC.rglob("*.py")):
        source = _subpackage(path)
        if source == "__init__":
            continue
        tree = ast.parse(path.read_text(), str(path))
        for name in _imported_modules(tree):
            parts = name.split(".")
            if parts[0] != "chamber" or len(parts) < 2:
                continue
            target = parts[1]
            if target != source:
                graph[source][target].append(str(path.relative_to(REPO)))
        graph.setdefault(source, defaultdict(list))
    return graph


def strongly_connected(graph: dict[str, dict[str, list[str]]]) -> list[set[str]]:
    """Tarjan's SCCs with more than one node (import cycles between subpackages)."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    found: list[set[str]] = []
    counter = [0]

    def visit(node: str) -> None:
        index[node] = low[node] = counter[0]
        counter[0] += 1
        stack.append(node)
        on_stack.add(node)
        for succ in graph.get(node, {}):
            if succ not in index:
                visit(succ)
                low[node] = min(low[node], low[succ])
            elif succ in on_stack:
                low[node] = min(low[node], index[succ])
        if low[node] == index[node]:
            component = set()
            while True:
                item = stack.pop()
                on_stack.discard(item)
                component.add(item)
                if item == node:
                    break
            if len(component) > 1:
                found.append(component)

    for node in sorted(graph):
        if node not in index:
            visit(node)
    return found


def test_subpackage_import_graph_has_no_cycles() -> None:
    graph = import_graph()
    assert {"spec", "sdk", "runtime", "format", "environments", "cli"} <= set(graph)
    cycles = strongly_connected(graph)
    detail = {tuple(sorted(c)): {a: dict(graph[a]) for a in c if set(graph[a]) & c} for c in cycles}
    assert cycles == [], detail


@pytest.mark.parametrize("layer", sorted(ALLOWED))
def test_bottom_layers_only_depend_downwards(layer: str) -> None:
    edges = import_graph()[layer]
    extra = {target: files for target, files in edges.items() if target not in ALLOWED[layer]}
    assert extra == {}, f"{layer} may only import {sorted(ALLOWED[layer])}: {extra}"


def test_no_layer_imports_the_cli() -> None:
    graph = import_graph()
    users = {source for source, targets in graph.items() if "cli" in targets}
    assert users == set(), users


def test_tarjan_finds_a_planted_cycle() -> None:
    graph = {"a": {"b": []}, "b": {"c": []}, "c": {"a": []}, "d": {"a": []}}
    assert strongly_connected(graph) == [{"a", "b", "c"}]
