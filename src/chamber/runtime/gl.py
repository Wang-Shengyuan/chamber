"""Headless graphics setup for world processes, run before the simulator is imported.

`chamber.runtime.world_main` picks one backend by name (`gl_backends` in the engine
manifest, `--gl` on its command line):

* `mujoco`: `MUJOCO_GL=egl` when a GPU is visible (`CUDA_VISIBLE_DEVICES` set and a
  `/dev/nvidiaN` node bound), else `osmesa` (`configure_rendering`).
* `vulkan`: the NVIDIA Vulkan ICD when a GPU is visible, else Mesa lavapipe
  (`configure_vulkan`, for SAPIEN / ManiSkill3).
* `none`: nothing.
* `module:function`: any other zero-argument callable returning a short note.
* any other name: a backend the running engine declares in its manifest's `[graphics]`
  table (`name = "module:function"`, `chamber.spec.engines`), e.g. `isaacsim@5.1`'s `kit`
  (`chamber.engines.isaacsim.kit:configure_gl`). Only the name is in the locked
  `world_command`, so an engine can ship (or move) its backend without changing a lock,
  and this module knows no engine.

Stdlib only (the world may run on an engine Python without Chamber's dependencies).
"""

import glob
import importlib
import os
from collections.abc import Callable, MutableMapping, Sequence
from pathlib import Path

# Headless first: the EGL-backed NVIDIA ICD needs no X server (the GLX one does).
NVIDIA_ICDS: tuple[str, ...] = (
    "/usr/share/vulkan/icd.d/nvidia_icd.json",
    "/etc/vulkan/icd.d/nvidia_icd.json",
)
LAVAPIPE_ICDS: tuple[str, ...] = (
    "/usr/share/vulkan/icd.d/lvp_icd.json",
    "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json",
)


def gpu_visible(environ: MutableMapping[str, str], dev_glob: str = "/dev/nvidia[0-9]*") -> bool:
    return bool(environ.get("CUDA_VISIBLE_DEVICES", "").strip()) and bool(glob.glob(dev_glob))


def configure_rendering(
    environ: MutableMapping[str, str] | None = None, *, has_gpu: bool | None = None
) -> str:
    """Set `MUJOCO_GL` / `PYOPENGL_PLATFORM` (unless already set); return the backend."""
    env = os.environ if environ is None else environ
    backend = env.get("MUJOCO_GL", "").strip().lower()
    if not backend:
        backend = "egl" if (gpu_visible(env) if has_gpu is None else has_gpu) else "osmesa"
        env["MUJOCO_GL"] = backend
        env.setdefault("CHAMBER_GL_AUTO", "1")
    if backend in {"egl", "osmesa"}:
        env.setdefault("PYOPENGL_PLATFORM", backend)
    if backend == "egl":
        # robosuite requires the EGL device to be listed in CUDA_VISIBLE_DEVICES; in a
        # hard-pinned bwrap sandbox the leased GPU is always device 0.
        visible = env.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
        env.setdefault("MUJOCO_EGL_DEVICE_ID", visible if visible.isdigit() else "0")
    # Numba (robosuite) caches next to its sources by default; the venv is read-only.
    env.setdefault("NUMBA_CACHE_DIR", os.path.join(env.get("TMPDIR", "/tmp"), "numba-cache"))
    return backend


def configure_vulkan(
    environ: MutableMapping[str, str] | None = None,
    *,
    has_gpu: bool | None = None,
    nvidia_icds: Sequence[str] = NVIDIA_ICDS,
    lavapipe_icds: Sequence[str] = LAVAPIPE_ICDS,
) -> str:
    """Set `VK_ICD_FILENAMES` (unless already set); return `nvidia`, `lavapipe`, or a note."""
    env = os.environ if environ is None else environ
    for name in ("VK_ICD_FILENAMES", "VK_DRIVER_FILES"):
        if env.get(name, "").strip():
            return f"explicit:{env[name]}"
    gpu = gpu_visible(env) if has_gpu is None else has_gpu
    for backend, candidates in (
        ("nvidia", nvidia_icds if gpu else ()),
        ("lavapipe", lavapipe_icds),
    ):
        icd = next((p for p in candidates if Path(p).is_file()), None)
        if icd is not None:
            env["VK_ICD_FILENAMES"] = icd
            if backend == "lavapipe":
                env.setdefault("CUDA_VISIBLE_DEVICES", "")
            return backend
    return "loader-default"


def vulkan_gpu_index(environ: MutableMapping[str, str] | None = None) -> int | None:
    """Physical renderer index for CUDA device 0, even with a remapped CUDA mask.

    A UUID alone cannot identify a Vulkan ordinal. Leave selection to the driver then.
    """
    env = os.environ if environ is None else environ
    indices = env.get("CHAMBER_GPU_INDEX") or env.get("CUDA_VISIBLE_DEVICES", "")
    first = indices.partition(",")[0].strip()
    return int(first) if first.isdecimal() else None


def configure_worker_graphics(graphics: str, env: MutableMapping[str, str]) -> None:
    """Apply headless defaults after the launcher has mapped the lease into its sandbox."""
    if graphics == "egl":
        if configure_rendering(env, has_gpu=True) == "egl":
            env.setdefault("EGL_DEVICE_ID", env["MUJOCO_EGL_DEVICE_ID"])
    elif graphics in ("vulkan", "kit"):
        if graphics == "kit":
            env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
            if (index := vulkan_gpu_index(env)) is not None:
                env.setdefault("CHAMBER_GPU_INDEX", str(index))
        configure_vulkan(env, has_gpu=True, lavapipe_icds=())


BACKENDS: dict[str, Callable[[], object]] = {
    "mujoco": configure_rendering,
    "vulkan": configure_vulkan,
    "none": lambda: "none",
}


def _load_callable(target: str, name: str) -> Callable[[], object]:
    module, _, attr = target.partition(":")
    fn = getattr(importlib.import_module(module), attr, None)
    if not callable(fn):
        raise ValueError(f"world GL backend {name!r}: {target!r} is not a callable")
    return fn


def engine_backends(engine_id: str | None) -> dict[str, str]:
    """The `[graphics]` table (`name -> module:function`) of `engine_id`'s manifest."""
    if not engine_id:
        return {}
    from chamber.spec.engines import UnknownEngineError, manifest_table

    try:
        return manifest_table(engine_id, "graphics")
    except UnknownEngineError:
        return {}


def resolve_backend(name: str, engine_id: str | None = None) -> Callable[[], object]:
    """A generic backend, a `module:function`, or one engine `engine_id` names in `[graphics]`."""
    if name in BACKENDS:
        return BACKENDS[name]
    if ":" in name:
        return _load_callable(name, name)
    declared = engine_backends(engine_id)
    if name in declared:
        return _load_callable(declared[name], name)
    known = ", ".join(sorted({*BACKENDS, *declared}))
    where = f" for engine {engine_id!r}" if engine_id else " (no $CHAMBER_ENGINE)"
    raise ValueError(
        f"Unknown world GL backend {name!r}{where} (known: {known}, or module:function)"
    )


__all__ = [
    "BACKENDS",
    "LAVAPIPE_ICDS",
    "NVIDIA_ICDS",
    "configure_rendering",
    "configure_vulkan",
    "configure_worker_graphics",
    "engine_backends",
    "gpu_visible",
    "resolve_backend",
    "vulkan_gpu_index",
]
