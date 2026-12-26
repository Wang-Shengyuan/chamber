"""Bob scene tasks -> the chamber/0.4 `bob` suite (`kind = "build"`, `bob@0.1`).

    python -m converters.bob --out benchmarks [--task NAME]

Each task is one object of a family in `converters/families/bob_rattle.py`, modelled,
checked and rendered by one Bob script. Besides the templated files the converter writes:

* `input/<brief>.json`: the scene brief, a read-only `build.inputs` entry for the agent
  and the verifier,
* `solution/bob_rattle.py` (+ verbatim copies of the stdlib-only `chamber.sdk.mesh` /
  `chamber.sdk.png` it falls back to): the pure-Python reference kernel for the oracle.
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
    name="bob",
    description="Bob (single-binary modeller and path tracer): lathe-turned objects "
    "modelled, checked and rendered from one script.",
    kind="build",
    engines=("bob@0.1",),
)
REWARD_KEYS = (
    "watertight",
    "single_body",
    "height_score",
    "bulb_score",
    "handle_score",
    "render_valid",
    "success",
)
TOLERANCES = {"size_tol": 0.02, "handle_tol": 0.08, "min_cover": 0.05, "max_cover": 0.8}


def sdk_source(module: str) -> str:
    """The source of a stdlib-only `chamber.sdk` module (vendored verbatim)."""
    return (ROOT / "src" / "chamber" / "sdk" / f"{module}.py").read_text()


@dataclass(frozen=True)
class RattleTask:
    name: str
    source_task: str
    headline: str
    height_mm: float
    bulb_diameter_mm: float
    handle_diameter_mm: float
    image_width: int = 128
    image_height: int = 96
    stem: str = "rattle"
    brief_name: str = "scene_brief.json"


TASKS = (
    RattleTask(
        name="bob/rattle-scene",
        source_task="revolved-object/baby-rattle",
        headline="a lathe-turned baby rattle, modelled and rendered",
        height_mm=120.0,
        bulb_diameter_mm=50.0,
        handle_diameter_mm=14.0,
    ),
)
_BY_NAME = {t.name: t for t in TASKS}


@cache
def scene_files(name: str) -> dict[str, bytes]:
    t = _BY_NAME[name]
    rattle = family_module("bob_rattle")
    spec = rattle.RattleSpec(
        t.height_mm, t.bulb_diameter_mm, t.handle_diameter_mm, t.image_width, t.image_height
    )
    mesh, png = sdk_source("mesh").encode(), sdk_source("png").encode()
    return {
        f"input/{t.brief_name}": spec.to_json().encode(),
        "solution/chamber_mesh.py": mesh,
        "solution/chamber_png.py": png,
        "solution/bob_rattle.py": family_source("bob_rattle").encode(),
    }


def spec(t: RattleTask) -> TaskSpec:
    files = {
        "task.toml": "bob/task.toml.tmpl",
        "instruction.md": "bob/instruction.md.tmpl",
        "verify/checks.py": "bob/checks.py.tmpl",
        "solution/solve.sh": "bob/solve.sh.tmpl",
        f"solution/make_{t.stem}.py": "bob/make_scene.py.tmpl",
    }

    def params() -> dict[str, Param]:
        description = (
            f"Bob build task: {t.headline}: one watertight {t.height_mm:g} mm STL plus a "
            f"{t.image_width}x{t.image_height} render, from the read-only scene brief."
        )
        return {
            "name": plain(t.name),
            "description": plain(description),
            "source_task": plain(t.source_task),
            "headline": plain(t.headline),
            "stem": plain(t.stem),
            "brief_name": plain(t.brief_name),
            "reward_keys": str_list(REWARD_KEYS),
            "image_width": int(t.image_width),
            "image_height": int(t.image_height),
            **TOLERANCES,
        }

    return TaskSpec(t.name, files, LazyParams(params))


class BobConverter(GeneratedConverter):
    name = "bob"

    def tasks(self) -> dict[str, TaskSpec]:
        return {t.name: spec(t) for t in TASKS}

    def suites(self) -> dict[str, SuiteSpec]:
        return {SUITE.name: SUITE}

    def extra_files(self, name: str) -> dict[str, bytes]:
        return scene_files(name)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m converters.bob",
        description="Render the Bob benchmark suite (chamber/0.4 task dirs).",
    )
    parser.add_argument("--out", required=True, type=Path, help="parent dir of the task dirs")
    parser.add_argument("--task", help="only this task (default: all)")
    args = parser.parse_args(argv)
    conv = BobConverter()
    names = [n for n in conv.tasks() if args.task in (None, n)]
    if not names:
        parser.error(f"no task {args.task!r}; have {sorted(conv.tasks())}")
    args.out.mkdir(parents=True, exist_ok=True)
    conv.write_suite(SUITE.name, args.out)
    for name in names:
        result = conv.write(name, args.out)
        print(f"bob: {result.task_dir} {result.engine_lock}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
