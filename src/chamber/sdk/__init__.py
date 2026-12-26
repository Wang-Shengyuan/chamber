"""`chamber.sdk`: what world, pack and engine authors import (layer 1, no Harbor).

Depends only on `chamber.spec` (plus the stdlib and pydantic; numpy / OpenCV / PyYAML are
imported lazily where a helper needs them), so it imports inside every engine Python:

* `chamber.sdk.world`: the `WorldAdapter` protocol, the wire models (`WorldSpec`,
  `Observation`, `Action`, `EpisodeRecord`, ...), adapter errors, `SingleThreadAdapter`.
* `chamber.sdk.vector_world`: `VectorControlWorld`, the engine-neutral base class for
  control-vector worlds (`step` / `step_chunk` / `hold`, step budget, keyframes, rollout
  video, the signed record), and `coerce_number`.
* `chamber.sdk.batched_world`: `BatchedWorldAdapter`, the protocol of GPU-vectorized
  worlds, plus `BatchedToSingleView` / `SingleToBatchedBridge` between it and single-env
  worlds.
* `chamber.sdk.build_tool`: `BuildEngineTool`, the protocol of `kind = "build"` engines
  (CLI or MCP-native), and `ExternalBuildTool`.
* `chamber.sdk.lifecycle`: `EngineLifecycle.prewarm()`, run when the engine's
  capabilities declare `prewarm_jit`.
* `chamber.sdk.mesh`: engine-neutral STL / watertightness / genus / volume checks.
* `chamber.sdk.config`: `WorldConfig` (`$CHAMBER_WORLD_CONFIG`) and `load_scene_file`.
* `chamber.sdk.record`: the HMAC-signed episode record and the per-trial secret.
* `chamber.sdk.track`: the active agent track's tool allowlist and step limit.
* `chamber.sdk.png`, `chamber.sdk.frames`: PNG encode/decode and frame helpers.

Names are loaded lazily (PEP 562), so `import chamber.sdk` stays cheap.
"""

from importlib import import_module
from typing import Any

_EXPORTS = {
    "Action": "chamber.sdk.world",
    "CameraSpec": "chamber.sdk.world",
    "EpisodeRecord": "chamber.sdk.world",
    "EpisodeStepRecord": "chamber.sdk.world",
    "FinishAck": "chamber.sdk.world",
    "InvalidActionError": "chamber.sdk.world",
    "Observation": "chamber.sdk.world",
    "ObserveRequest": "chamber.sdk.world",
    "SingleThreadAdapter": "chamber.sdk.world",
    "StepBudgetExceededError": "chamber.sdk.world",
    "ToolNotAllowedError": "chamber.sdk.world",
    "ToolSpec": "chamber.sdk.world",
    "WorldAdapter": "chamber.sdk.world",
    "WorldError": "chamber.sdk.world",
    "WorldFinishedError": "chamber.sdk.world",
    "WorldSpec": "chamber.sdk.world",
    "write_episode_record": "chamber.sdk.world",
    "VectorControlWorld": "chamber.sdk.vector_world",
    "coerce_number": "chamber.sdk.vector_world",
    "BatchedToSingleView": "chamber.sdk.batched_world",
    "BatchedWorldAdapter": "chamber.sdk.batched_world",
    "EnvState": "chamber.sdk.batched_world",
    "SingleToBatchedBridge": "chamber.sdk.batched_world",
    "BuildEngineTool": "chamber.sdk.build_tool",
    "BuildRequest": "chamber.sdk.build_tool",
    "BuildResult": "chamber.sdk.build_tool",
    "ExternalBuildTool": "chamber.sdk.build_tool",
    "EngineLifecycle": "chamber.sdk.lifecycle",
    "prewarm_engine": "chamber.sdk.lifecycle",
    "MeshReport": "chamber.sdk.mesh",
    "check_mesh": "chamber.sdk.mesh",
    "check_stl": "chamber.sdk.mesh",
    "WorldConfig": "chamber.sdk.config",
    "load_scene_file": "chamber.sdk.config",
    "frame_png": "chamber.sdk.frames",
    "resize_frame": "chamber.sdk.frames",
    "decode_png": "chamber.sdk.png",
    "encode_png": "chamber.sdk.png",
}


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module), name)


def __dir__() -> list[str]:
    return sorted([*globals(), *_EXPORTS])


__all__ = sorted(_EXPORTS)
