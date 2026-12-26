"""Blender 4.2 3D build tasks -> the chamber/0.4 `chamber-blender` suite (`blender@4.2`).

Both tasks share `task.toml` and `solve.sh`; the instruction, the spec, the grader and
the oracle builder are per-task templates under `templates/blender/<variant>/`.
"""

from dataclasses import dataclass

from converters.base import Converter, SuiteSpec, TaskSpec, plain, str_list

SUITE = SuiteSpec(
    name="chamber-blender",
    description="Chamber 3D physical coding on headless Blender 4.2: parametric parts and "
    "stable scenes graded from the agent's .blend and STL.",
    kind="build",
    engines=("blender@4.2",),
)


@dataclass(frozen=True)
class BlenderTask:
    name: str
    variant: str  # templates/blender/<variant>/
    description: str
    stem: str  # deliverables <stem>.blend + <stem>.stl
    builder: str  # solution/<builder>: the oracle's bpy script
    spec_stem: str  # /tmp/<spec_stem>-spec.json in solve.sh
    oracle_comment: str  # solve.sh header comment lines
    reward_keys: tuple[str, ...]


TASKS = (
    BlenderTask(
        name="chamber-blender/bracket-build",
        variant="bracket",
        description=(
            "3D physical coding: model a watertight parametric L-bracket with two M6 clearance "
            "holes in headless Blender (bracket.blend + bracket.stl) matching world/spec.yaml."
        ),
        stem="bracket",
        builder="build_bracket.py",
        spec_stem="bracket",
        oracle_comment=(
            "# Oracle: build the bracket parametrically from world/spec.yaml in headless Blender\n"
            "# (L-profile prism, Boolean-cut M6 clearance holes) and save "
            "bracket.blend + bracket.stl.\n"
        ),
        reward_keys=(
            "watertight",
            "bbox_score",
            "thickness_score",
            "volume_score",
            "clearance_score",
            "consistency_score",
            "render_score",
            "success",
        ),
    ),
    BlenderTask(
        name="chamber-blender/scene-stack",
        variant="stack",
        description=(
            "3D physical coding: build a stable 3-tier colour-coded block tower on a tabletop "
            "in headless Blender (scene.blend + scene.stl) matching world/spec.yaml."
        ),
        stem="scene",
        builder="build_scene.py",
        spec_stem="stack",
        oracle_comment=(
            "# Oracle: build the table + block tower parametrically from world/spec.yaml "
            "in headless\n"
            "# Blender and save scene.blend + scene.stl.\n"
        ),
        reward_keys=(
            "object_count",
            "dims_score",
            "color_score",
            "placement_score",
            "contact_score",
            "penetration_score",
            "stability_score",
            "consistency_score",
            "render_score",
            "success",
        ),
    ),
)


def spec(t: BlenderTask) -> TaskSpec:
    files = {
        "task.toml": "blender/task.toml.tmpl",
        "instruction.md": f"blender/{t.variant}/instruction.md.tmpl",
        "world/spec.yaml": f"blender/{t.variant}/spec.yaml.tmpl",
        "verify/checks.py": f"blender/{t.variant}/checks.py.tmpl",
        "solution/solve.sh": "blender/solve.sh.tmpl",
        f"solution/{t.builder}": f"blender/{t.variant}/{t.builder}.tmpl",
    }
    params = {
        "name": plain(t.name),
        "description": plain(t.description),
        "stem": plain(t.stem),
        "builder": plain(t.builder),
        "spec_stem": plain(t.spec_stem),
        "oracle_comment": t.oracle_comment,
        "reward_keys": str_list(t.reward_keys),
        "variant": plain(t.variant),
    }
    return TaskSpec(t.name, files, params)


class BlenderConverter(Converter):
    name = "blender"

    def suites(self) -> dict[str, SuiteSpec]:
        return {SUITE.name: SUITE}

    def tasks(self) -> dict[str, TaskSpec]:
        return {t.name: spec(t) for t in TASKS}
