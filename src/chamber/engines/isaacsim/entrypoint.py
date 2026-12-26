"""World process of `isaacsim@5.1`: `python -m chamber.engines.isaacsim.entrypoint`.

A thin wrapper over the generic `chamber.runtime.world_main` with the `isaacsim@5.1`
preset: the record secret is claimed before Kit exists, Kit's env is set
(`chamber.engines.isaacsim.kit`), the adapter (which starts Kit with its own args) stays
on the main thread (`serve_main_thread`), and the process ends with `os._exit()`.
"""

from collections.abc import Sequence

from chamber.engines.isaacsim.kit import (
    DEFAULT_PORTABLE_ROOT,
    KIT_ENV_DEFAULTS,
    NVIDIA_ICD,
    PORTABLE_ROOT_ENV,
    configure_kit_env,
    kit_args,
    portable_root,
)
from chamber.runtime import world_main

PRESET = world_main.WorldPreset(
    name="isaacsim",
    module="chamber.engines.isaacsim.entrypoint",
    gl_backends=("kit",),
    main_thread=True,
    exit_hard=True,
    default_adapter="chamber.engines.isaacsim.native:IsaacSimNativeWorld",
    engine="isaacsim@5.1",  # Resolves the manifest's `[graphics] kit` without $CHAMBER_ENGINE.
)


def run(argv: Sequence[str] | None = None) -> int:
    """Build the adapter, serve it on the main thread, close it; return the exit code."""
    return world_main.run(argv, PRESET)


def main(argv: Sequence[str] | None = None) -> None:
    world_main.main(argv, PRESET)


__all__ = [
    "DEFAULT_PORTABLE_ROOT",
    "KIT_ENV_DEFAULTS",
    "NVIDIA_ICD",
    "PORTABLE_ROOT_ENV",
    "PRESET",
    "configure_kit_env",
    "kit_args",
    "main",
    "portable_root",
    "run",
]

if __name__ == "__main__":
    main()
