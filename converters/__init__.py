"""Offline benchmark converters: concise per-task specs -> Chamber task dirs.

Inspired by Harbor's `adapters/`: one converter per benchmark family. Each renders
the author files of its tasks from `templates/`. All 18 benchmark suites are zero-pack
chamber/0.4 suites (`benchmarks/<suite>/<task>`, plus their `dataset.toml`) that stay free
of generated files: 20 converted tasks (world and build) plus the hand-ported upstream
instances (`*/upstream-*`) that no converter renders. Only `dummy` still writes a built
chamber/0.3 example (`examples/dummy-reach`).

    python -m converters <name|all> --out DIR [--task TASK] [--assets-root DIR]
"""

from importlib import import_module

from converters.base import HAND_AUTHORED, Converter, TaskSpec, WriteResult

# Converter name -> "module:class".
REGISTRY: dict[str, str] = {
    "blender": "converters.blender:BlenderConverter",
    "blendergym": "converters.blendergym:BlenderGymConverter",
    "bob": "converters.bob:BobConverter",
    "cadquery": "converters.cadquery:CadQueryConverter",
    "codebench3d": "converters.codebench3d:CodeBench3DConverter",
    "codebench4d": "converters.codebench4d:CodeBench4DConverter",
    "dummy": "converters.dummy:DummyConverter",
    "genesis": "converters.genesis:GenesisConverter",
    "libero": "converters.libero:LiberoConverter",
    "maniskill3": "converters.maniskill3:ManiSkill3Converter",
    "metaworld": "converters.metaworld:MetaWorldConverter",
    "mind2act": "converters.mind2act:Mind2ActConverter",
    "mjwarp": "converters.mjwarp:MJWarpConverter",
    "motrixsim": "converters.motrixsim:MotrixSimConverter",
    "newton": "converters.newton:NewtonConverter",
    "robocasa": "converters.robocasa:RoboCasaConverter",
    "robodojo": "converters.robodojo:RoboDojoConverter",
    "robotwin": "converters.robotwin:RoboTwinConverter",
    "sculta": "converters.sculta:ScultaConverter",
}


def get(name: str) -> Converter:
    try:
        target = REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown converter {name!r}; have {sorted(REGISTRY)}") from None
    module, cls = target.split(":")
    return getattr(import_module(module), cls)()


def converters() -> dict[str, Converter]:
    return {name: get(name) for name in sorted(REGISTRY)}


def task_index() -> dict[str, str]:
    """Task name -> converter name, over all converters."""
    index: dict[str, str] = {}
    for cname, conv in converters().items():
        for tname in conv.tasks():
            if tname in index:
                raise ValueError(f"task {tname!r} produced by {index[tname]!r} and {cname!r}")
            index[tname] = cname
    return dict(sorted(index.items()))


# Every task name the converters can produce.
ALL: list[str] = list(task_index())

__all__ = [
    "ALL",
    "HAND_AUTHORED",
    "REGISTRY",
    "Converter",
    "TaskSpec",
    "WriteResult",
    "converters",
    "get",
    "task_index",
]
