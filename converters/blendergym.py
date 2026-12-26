"""BlenderGym scene-editing tasks -> the chamber/0.4 `blendergym` suite (`blender@3.6`).

Its tasks are hand-ported upstream BlenderGym instances (`benchmarks/blendergym/upstream-*`,
verbatim upstream bytes from the host asset store), so no converter renders them; this
module only declares the suite's `dataset.toml`.
"""

from converters.base import Converter, SuiteSpec, TaskSpec

SUITE = SuiteSpec(
    name="blendergym",
    description="BlenderGym-style 3D scene editing: edit an initial Blender scene until its "
    "render matches a target image.",
    kind="build",
    engines=("blender@3.6",),
)


class BlenderGymConverter(Converter):
    name = "blendergym"

    def tasks(self) -> dict[str, TaskSpec]:
        return {}

    def suites(self) -> dict[str, SuiteSpec]:
        return {SUITE.name: SUITE}
