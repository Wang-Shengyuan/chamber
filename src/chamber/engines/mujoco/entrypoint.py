"""World process of `mujoco@3.2`: `python -m chamber.engines.mujoco.entrypoint`.

A thin wrapper over the generic `chamber.runtime.world_main` with the `mujoco@3.2` preset
(MuJoCo EGL / OSMesa GL with the OSMesa re-exec fallback, one simulation thread). The
module path is the engine's locked `world_command`, so it stays for chamber/0.2 tasks.
"""

from chamber.runtime import world_main
from chamber.runtime.gl import configure_rendering, gpu_visible
from chamber.runtime.world_main import FALLBACK_MARK, build_adapter, load_adapter_class
from chamber.runtime.world_main import env_bool as _env_bool

MODULE = "chamber.engines.mujoco.entrypoint"
# chamber/0.4 tasks that omit `entry` run the native world (the manifest's default_adapter).
DEFAULT_ADAPTER = "chamber.engines.mujoco.native:MujocoNativeWorld"
PRESET = world_main.WorldPreset(
    name="mujoco",
    module=MODULE,
    gl_backends=("mujoco",),
    egl_fallback=True,
    default_adapter=DEFAULT_ADAPTER,
)


def main(argv: list[str] | None = None) -> None:
    world_main.main(argv, PRESET, build=lambda config, **kw: build_adapter(config, **kw))


__all__ = [
    "DEFAULT_ADAPTER",
    "FALLBACK_MARK",
    "PRESET",
    "_env_bool",
    "build_adapter",
    "configure_rendering",
    "gpu_visible",
    "load_adapter_class",
    "main",
]

if __name__ == "__main__":
    main()
