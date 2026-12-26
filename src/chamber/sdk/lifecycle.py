"""`EngineLifecycle`: the one-time prewarm hook, gated by `EngineCapabilities.prewarm_jit`.

JIT-compiled and GPU engines (GPU physics kernels compiled on first use, Isaac Sim's
Kit and shader caches) pay a large one-time cost on the first step. An engine that can do
that work up front implements `prewarm()`; whoever owns the process (the world before
it reports healthy, an RL pool before it hands out a world) calls `prewarm_engine`, which
reads the manifest's capabilities, never the engine name.
"""

import time
from typing import Protocol, runtime_checkable

from chamber.spec.engines import EngineCapabilities


@runtime_checkable
class EngineLifecycle(Protocol):
    def prewarm(self) -> None:
        """Compile / load everything the first step needs; idempotent."""
        ...


def prewarm_engine(engine: object, capabilities: EngineCapabilities) -> float | None:
    """Run `engine.prewarm()` when the capabilities declare `prewarm_jit`.

    Returns the seconds it took, or None when the engine declares no prewarm. An engine
    whose manifest declares `prewarm_jit` but that has no `prewarm()` is a manifest error.
    """
    if not capabilities.prewarm_jit:
        return None
    if not isinstance(engine, EngineLifecycle):
        raise TypeError(
            f"{type(engine).__name__} has no prewarm(), but its engine declares prewarm_jit"
        )
    start = time.perf_counter()
    engine.prewarm()
    return time.perf_counter() - start


__all__ = ["EngineLifecycle", "prewarm_engine"]
