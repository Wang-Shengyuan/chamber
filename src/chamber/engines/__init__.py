"""`chamber.engines`: built-in engine manifests and engine-specific world helpers.

The registry itself is `chamber.spec.engines` (re-exported here); `manifests/*.toml` are
its built-in data: every engine Chamber ships (`dummy`, `mujoco`, `mjwarp`, `maniskill3`,
`isaacsim`, `genesis`, `newton`, `motrixsim`, `blender`, `bob`, `cadquery`, `sculta`). The
subpackages hold thin world entrypoints (`mujoco`, `maniskill3`, `isaacsim`), the Blender
build-kind helpers (`blender`) and the `BuildEngineTool`s of the CLI / MCP build engines
(`bob`, `cadquery`, `sculta`).
"""

from chamber.spec.engines import (
    ENGINES,
    EngineProfile,
    UnknownEngineError,
    register_engine,
    resolve_engine_profile,
)

__all__ = [
    "ENGINES",
    "EngineProfile",
    "UnknownEngineError",
    "register_engine",
    "resolve_engine_profile",
]
