"""The chamber/0.4 `3dcodebench` suite (`blender@4.2`): its `dataset.toml` only.

Its tasks are hand-ported upstream 3DCodeBench instances (`benchmarks/3dcodebench/upstream-*`,
verbatim upstream bytes from the host asset store), so no converter renders them.
"""

from converters.base import Converter, SuiteSpec, TaskSpec

SUITE = SuiteSpec(
    name="3dcodebench",
    description="3DCodeBench image-to-3D: procedural generators for the objects in "
    "reference views, graded by silhouette, structure and parameters.",
    kind="build",
    engines=("blender@4.2",),
)


class CodeBench3DConverter(Converter):
    name = "codebench3d"

    def tasks(self) -> dict[str, TaskSpec]:
        return {}

    def suites(self) -> dict[str, SuiteSpec]:
        return {SUITE.name: SUITE}
