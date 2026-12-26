"""Sculta part tasks -> the chamber/0.4 `sculta` suite (`kind = "build"`, `sculta@0.1`).

    python -m converters.sculta --out benchmarks [--task NAME]

Each task is one part of a family in `converters/families/sculta_gear.py`. Besides the
templated files the converter writes:

* `input/<spec>.json`: the part spec, a read-only `build.inputs` entry for the agent and
  the verifier (its sha256 is computed when the task is lowered),
* `solution/sculta_gear.py` + `solution/chamber_mesh.py`: the pure-Python reference kernel
  (and a verbatim copy of `chamber.sdk.mesh` it falls back to) for the oracle.

The verifier is a plain `verify(ctx)` (`chamber.runtime.verify_runner`), so `verify/` holds
only `checks.py`.
"""

import argparse
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from converters.base import (
    GeneratedConverter,
    LazyParams,
    Param,
    SuiteSpec,
    TaskSpec,
    family_module,
    family_source,
    plain,
    str_list,
)

ROOT = Path(__file__).resolve().parents[1]
SUITE = SuiteSpec(
    name="sculta",
    description="Sculta (headless polyhedral / B-rep modeller over MCP): parametric parts "
    "checked as watertight meshes.",
    kind="build",
    engines=("sculta@0.1",),
)
REWARD_KEYS = (
    "watertight",
    "single_body",
    "diameter_score",
    "thickness_score",
    "bore_score",
    "teeth_score",
    "success",
)
TOLERANCES = {"diameter_tol": 0.02, "thickness_tol": 0.02, "bore_tol": 0.05}


def sdk_source(module: str) -> str:
    """The source of a stdlib-only `chamber.sdk` module (vendored verbatim)."""
    return (ROOT / "src" / "chamber" / "sdk" / f"{module}.py").read_text()


@dataclass(frozen=True)
class GearTask:
    name: str
    source_task: str
    headline: str
    teeth: int
    module_mm: float
    thickness_mm: float
    bore_mm: float
    stem: str = "gear"
    spec_name: str = "gear_spec.json"


TASKS = (
    GearTask(
        name="sculta/mcp-gear",
        source_task="spur-gear/z18-m2",
        headline="an 18-tooth spur gear through MCP",
        teeth=18,
        module_mm=2.0,
        thickness_mm=6.0,
        bore_mm=8.0,
    ),
)
_BY_NAME = {t.name: t for t in TASKS}


@cache
def gear_files(name: str) -> dict[str, bytes]:
    t = _BY_NAME[name]
    gear = family_module("sculta_gear")
    spec = gear.GearSpec(t.teeth, t.module_mm, t.thickness_mm, t.bore_mm)
    return {
        f"input/{t.spec_name}": spec.to_json().encode(),
        "solution/chamber_mesh.py": sdk_source("mesh").encode(),
        "solution/sculta_gear.py": family_source("sculta_gear").encode(),
    }


def spec(t: GearTask) -> TaskSpec:
    files = {
        "task.toml": "sculta/task.toml.tmpl",
        "instruction.md": "sculta/instruction.md.tmpl",
        "verify/checks.py": "sculta/checks.py.tmpl",
        "solution/solve.sh": "sculta/solve.sh.tmpl",
        f"solution/make_{t.stem}.py": "sculta/make_part.py.tmpl",
    }

    def params() -> dict[str, Param]:
        description = (
            f"Sculta build task: model {t.headline} (module {t.module_mm:g} mm, "
            f"{t.thickness_mm:g} mm thick, {t.bore_mm:g} mm bore) as one watertight STL "
            "from the read-only part spec."
        )
        return {
            "name": plain(t.name),
            "description": plain(description),
            "source_task": plain(t.source_task),
            "headline": plain(t.headline),
            "stem": plain(t.stem),
            "spec_name": plain(t.spec_name),
            "reward_keys": str_list(REWARD_KEYS),
            **TOLERANCES,
        }

    return TaskSpec(t.name, files, LazyParams(params))


class ScultaConverter(GeneratedConverter):
    name = "sculta"

    def tasks(self) -> dict[str, TaskSpec]:
        return {t.name: spec(t) for t in TASKS}

    def suites(self) -> dict[str, SuiteSpec]:
        return {SUITE.name: SUITE}

    def extra_files(self, name: str) -> dict[str, bytes]:
        return gear_files(name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m converters.sculta",
        description="Render the Sculta benchmark suite (chamber/0.4 task dirs).",
    )
    parser.add_argument("--out", required=True, type=Path, help="parent dir of the task dirs")
    parser.add_argument("--task", help="only this task (default: all)")
    args = parser.parse_args(argv)
    conv = ScultaConverter()
    names = [n for n in conv.tasks() if args.task in (None, n)]
    if not names:
        parser.error(f"no task {args.task!r}; have {sorted(conv.tasks())}")
    args.out.mkdir(parents=True, exist_ok=True)
    conv.write_suite(SUITE.name, args.out)
    for name in names:
        result = conv.write(name, args.out)
        print(f"sculta: {result.task_dir} {result.engine_lock}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
