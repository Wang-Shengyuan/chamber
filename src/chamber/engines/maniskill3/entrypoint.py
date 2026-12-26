"""World process of `maniskill3@3.0`: `python -m chamber.engines.maniskill3.entrypoint`.

A thin wrapper over the generic `chamber.runtime.world_main` with the `maniskill3@3.0`
preset (Vulkan ICD: NVIDIA on the leased GPU, else lavapipe; one simulation thread so
SAPIEN's render context never changes threads; default: the chamber/0.4 native world
`ManiSkill3NativeWorld`). chamber/0.2 tasks name their adapter explicitly
(`LEGACY_ADAPTER`, resolved through the `chamber_maniskill3` pack).
"""

from chamber.runtime import world_main
from chamber.runtime.gl import LAVAPIPE_ICDS, NVIDIA_ICDS, configure_vulkan, gpu_visible
from chamber.runtime.world_main import build_adapter

DEFAULT_ADAPTER = "chamber.engines.maniskill3.native:ManiSkill3NativeWorld"
LEGACY_ADAPTER = "chamber.engines.maniskill3.adapter:ManiSkill3WorldAdapter"
PRESET = world_main.WorldPreset(
    name="maniskill3",
    module="chamber.engines.maniskill3.entrypoint",
    gl_backends=("vulkan",),
    default_adapter=DEFAULT_ADAPTER,
)


def main(argv: list[str] | None = None) -> None:
    # Looked up at call time, so tests (and forks) can swap either hook.
    world_main.main(
        argv,
        PRESET,
        configure=lambda: configure_vulkan(),
        build=lambda config, **kw: build_adapter(config, **kw),
    )


__all__ = [
    "DEFAULT_ADAPTER",
    "LEGACY_ADAPTER",
    "LAVAPIPE_ICDS",
    "NVIDIA_ICDS",
    "PRESET",
    "gpu_visible",
    "main",
]

if __name__ == "__main__":
    main()
