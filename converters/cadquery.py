"""CadQuery part tasks -> the chamber/0.4 `cadquery` suite (`kind = "build"`, `cadquery@2.4`).

    python -m converters.cadquery --out benchmarks [--task NAME]

Each task is one part of a family in `converters/families/cadquery_flange.py`. Besides the
templated files (the task, the verifier, the oracle's CadQuery program and its runner) the
converter writes:

* `input/<spec>.json`: the part spec, a read-only `build.inputs` entry for the agent and
  the verifier,
* `solution/cadquery_<stem>.py` (+ a verbatim copy of `chamber.sdk.mesh` it falls back
  to): the pure-Python reference kernel, used by the oracle where CadQuery does not import.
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
from converters.sculta import sdk_source

SUITE = SuiteSpec(
    name="cadquery",
    description="CadQuery (Python parametric CAD over OpenCASCADE): parametric parts "
    "delivered as a CadQuery program plus its watertight STL.",
    kind="build",
    engines=("cadquery@2.4",),
)
REWARD_KEYS = (
    "watertight",
    "single_body",
    "diameter_score",
    "thickness_score",
    "bore_score",
    "bolt_count_score",
    "bolt_circle_score",
    "bolt_hole_score",
    "code_score",
    "success",
)
TOLERANCES = {
    "diameter_tol": 0.02,
    "thickness_tol": 0.02,
    "bore_tol": 0.03,
    "pattern_tol": 0.02,
    "hole_tol": 0.06,
}


@dataclass(frozen=True)
class FlangeTask:
    name: str
    source_task: str
    headline: str
    outer_diameter_mm: float
    thickness_mm: float
    bore_mm: float
    bolt_count: int
    bolt_circle_mm: float
    bolt_hole_mm: float
    stem: str = "flange"
    spec_name: str = "flange_spec.json"


TASKS = (
    FlangeTask(
        name="cadquery/flange-mount",
        source_task="bolted-flange/d80-6xm6",
        headline="a six-bolt mounting flange",
        outer_diameter_mm=80.0,
        thickness_mm=8.0,
        bore_mm=20.0,
        bolt_count=6,
        bolt_circle_mm=60.0,
        bolt_hole_mm=6.6,
    ),
)
_BY_NAME = {t.name: t for t in TASKS}


def flange_spec(t: FlangeTask):
    flange = family_module("cadquery_flange")
    return flange.FlangeSpec(
        t.outer_diameter_mm,
        t.thickness_mm,
        t.bore_mm,
        t.bolt_count,
        t.bolt_circle_mm,
        t.bolt_hole_mm,
    )


@cache
def part_files(name: str) -> dict[str, bytes]:
    t = _BY_NAME[name]
    return {
        f"input/{t.spec_name}": flange_spec(t).to_json().encode(),
        "solution/chamber_mesh.py": sdk_source("mesh").encode(),
        f"solution/cadquery_{t.stem}.py": family_source("cadquery_flange").encode(),
    }


def spec(t: FlangeTask) -> TaskSpec:
    files = {
        "task.toml": "cadquery/task.toml.tmpl",
        "instruction.md": "cadquery/instruction.md.tmpl",
        "verify/checks.py": "cadquery/checks.py.tmpl",
        "solution/solve.sh": "cadquery/solve.sh.tmpl",
        f"solution/make_{t.stem}.py": "cadquery/make_part.py.tmpl",
        f"solution/{t.stem}.py": "cadquery/flange.py.tmpl",
    }

    def params() -> dict[str, Param]:
        description = (
            f"CadQuery build task: model {t.headline} ({t.outer_diameter_mm:g} mm, "
            f"{t.thickness_mm:g} mm thick, {t.bore_mm:g} mm bore, {t.bolt_count} x "
            f"{t.bolt_hole_mm:g} mm bolt holes on {t.bolt_circle_mm:g} mm) as a CadQuery "
            "program and its watertight STL, from the read-only part spec."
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


class CadQueryConverter(GeneratedConverter):
    name = "cadquery"

    def tasks(self) -> dict[str, TaskSpec]:
        return {t.name: spec(t) for t in TASKS}

    def suites(self) -> dict[str, SuiteSpec]:
        return {SUITE.name: SUITE}

    def extra_files(self, name: str) -> dict[str, bytes]:
        return part_files(name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m converters.cadquery",
        description="Render the CadQuery benchmark suite (chamber/0.4 task dirs).",
    )
    parser.add_argument("--out", required=True, type=Path, help="parent dir of the task dirs")
    parser.add_argument("--task", help="only this task (default: all)")
    args = parser.parse_args(argv)
    conv = CadQueryConverter()
    names = [n for n in conv.tasks() if args.task in (None, n)]
    if not names:
        parser.error(f"no task {args.task!r}; have {sorted(conv.tasks())}")
    args.out.mkdir(parents=True, exist_ok=True)
    conv.write_suite(SUITE.name, args.out)
    for name in names:
        result = conv.write(name, args.out)
        print(f"cadquery: {result.task_dir} {result.engine_lock}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
