"""Compatibility names for the control-vector world SDK (moved to `chamber.sdk`).

`MujocoWorldAdapter` is `chamber.sdk.VectorControlWorld` (the same class: it never had
MuJoCo calls), and `WorldConfig`, `SingleThreadAdapter`, `frame_png` and `load_scene_file`
are the `chamber.sdk` ones. Runtime packs pinned by content hash (`world.packs` sha256 in
`engine_lock`) keep importing these names unchanged; new code imports `chamber.sdk`.
"""

from chamber.sdk.config import WorldConfig, load_scene_file
from chamber.sdk.frames import frame_png
from chamber.sdk.vector_world import (
    CHUNK_TOOL,
    MAX_CHUNK,
    MAX_REPEAT,
    MAX_STORED_FRAMES,
    STEP_TOOL,
    VectorControlWorld,
    coerce_number,
)
from chamber.sdk.world import SingleThreadAdapter

MujocoWorldAdapter = VectorControlWorld
_number = coerce_number  # The chamber/0.2 private name (pinned pack sources use it).

__all__ = [
    "CHUNK_TOOL",
    "MAX_CHUNK",
    "MAX_REPEAT",
    "MAX_STORED_FRAMES",
    "STEP_TOOL",
    "MujocoWorldAdapter",
    "SingleThreadAdapter",
    "VectorControlWorld",
    "WorldConfig",
    "coerce_number",
    "frame_png",
    "load_scene_file",
]
