"""The chamber/0.4 `4dcodebench` suite (`blender@4.2`): its `dataset.toml` only.

Its tasks are hand-ported upstream 4DCodeBench instances (`benchmarks/4dcodebench/upstream-*`,
verbatim upstream bytes from the host asset store), so no converter renders them.
"""

from converters.base import Converter, SuiteSpec, TaskSpec

SUITE = SuiteSpec(
    name="4dcodebench",
    description="4DCodeBench video-to-4D: inverse physical graphics, re-simulating and "
    "rendering the dynamics of a reference video.",
    kind="build",
    engines=("blender@4.2",),
)


class CodeBench4DConverter(Converter):
    name = "codebench4d"

    def tasks(self) -> dict[str, TaskSpec]:
        return {}

    def suites(self) -> dict[str, SuiteSpec]:
        return {SUITE.name: SUITE}
