"""The `motrixsim_egl` GL backend (the `motrixsim@1.0` manifest's `[graphics]` entry).

`chamber.runtime.world_main` calls it before the simulator is imported. MotrixSim renders
through wgpu; headless, it runs on wgpu's GL backend over a surfaceless EGL display. Values
the host already set win (a GPU host may export its own).
"""

import os
from collections.abc import MutableMapping

DEFAULTS = {
    "WGPU_BACKEND": "gl",
    "EGL_PLATFORM": "surfaceless",
    "PYOPENGL_PLATFORM": "egl",
}


def configure_egl(environ: MutableMapping[str, str] | None = None) -> str:
    """Set the headless EGL variables (unless already set); return a note."""
    env = os.environ if environ is None else environ
    for key, value in DEFAULTS.items():
        env.setdefault(key, value)
    return f"motrixsim-egl:{env['WGPU_BACKEND']}/{env['EGL_PLATFORM']}"


__all__ = ["DEFAULTS", "configure_egl"]
