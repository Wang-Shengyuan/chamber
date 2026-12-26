"""`chamber.generate`: virtual environment generation and the scene sanity gate.

* `mutate`: seeded perturbation factory over an existing task (`chamber generate mutate`).
* `real2sim`: scene bundle (Real2Sim / 3DGS / Blender / USD / MJCF) -> Chamber v0.3 task
  (`chamber generate from-assets`).
* `validate`: physical / visual sanity checks (`chamber validate-scene`).
* `cli`: the Typer commands (`generate_app`, `validate_scene_command`).
"""

from chamber.generate.mutate import (
    GenerateError,
    MutationBatchResult,
    MutationSpec,
    load_mutation_spec,
    mutate_task,
)
from chamber.generate.real2sim import (
    CompiledSceneResult,
    SceneBundleManifest,
    compile_scene_bundle,
    load_scene_bundle,
)
from chamber.generate.validate import (
    CheckResult,
    SceneValidationReport,
    validate_scene,
)

__all__ = [
    "CheckResult",
    "CompiledSceneResult",
    "GenerateError",
    "MutationBatchResult",
    "MutationSpec",
    "SceneBundleManifest",
    "SceneValidationReport",
    "compile_scene_bundle",
    "load_mutation_spec",
    "load_scene_bundle",
    "mutate_task",
    "validate_scene",
]
