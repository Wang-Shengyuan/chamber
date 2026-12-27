"""Environment boundary for simulator processes and dataset metrics (stdlib only)."""

import os
import re
from collections.abc import Iterable, Mapping
from string import Template
from typing import Any

# Do not inherit whole namespaces such as CHAMBER_*, PYTHON* or HF_*.
# They also contain service settings, startup hooks and authentication material.
# fmt: off
_RUNTIME = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LANGUAGE", "LC_ALL", "LC_CTYPE",
    "LC_COLLATE", "LC_MESSAGES", "LC_MONETARY", "LC_NUMERIC", "LC_TIME", "TZ", "TERM", "TMPDIR",
    "TMP", "TEMP", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH",
    "LIBRARY_PATH", "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "PYTHONHOME", "PYTHONPATH",
    "PYTHONUSERBASE", "PYTHONNOUSERSITE", "PYTHONSAFEPATH", "PYTHONUNBUFFERED",
    "PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX", "PYTHONIOENCODING", "PYTHONUTF8",
    "PYTHONHASHSEED", "PYTHONWARNINGS", "PYTHONFAULTHANDLER", "PYTHONMALLOC", "OMP_NUM_THREADS",
    "OMP_THREAD_LIMIT", "OMP_PROC_BIND", "OMP_PLACES", "OMP_WAIT_POLICY", "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS", "MKL_THREADING_LAYER", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS", "LP_NUM_THREADS", "PXR_WORK_THREAD_LIMIT", "TORCH_NUM_THREADS",
    "NUMBA_NUM_THREADS", "MALLOC_ARENA_MAX", "MALLOC_TRIM_THRESHOLD_", "MALLOC_MMAP_THRESHOLD_",
    "MALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF",
    "PYTORCH_NO_CUDA_MEMORY_CACHING", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME",
    "XDG_RUNTIME_DIR", "UV_CACHE_DIR", "NUMBA_CACHE_DIR", "MPLCONFIGDIR", "TORCH_HOME",
    "TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR", "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE",
    "HF_DATASETS_CACHE", "TRANSFORMERS_CACHE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
    "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUDA_HOME", "CUDA_PATH", "CUDA_MODULE_LOADING",
    "CUDA_CACHE_PATH", "CUDA_CACHE_MAXSIZE", "CUDA_CACHE_DISABLE", "CUDA_LAUNCH_BLOCKING",
    "CUDA_DEVICE_SM_LIMIT", "CUDA_DEVICE_MEMORY_SHARED_CACHE", "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE",
    "CUDA_DEVICE_MAX_CONNECTIONS", "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_VISIBLE_DEVICES",
    "NVIDIA_DRIVER_CAPABILITIES", "NVIDIA_REQUIRE_CUDA", "OPTIX_CACHE_PATH", "DISPLAY",
    "WAYLAND_DISPLAY", "EGL_PLATFORM", "EGL_DEVICE_ID", "PYOPENGL_PLATFORM",
    "__EGL_VENDOR_LIBRARY_FILENAMES", "__EGL_VENDOR_LIBRARY_DIRS", "__GLX_VENDOR_LIBRARY_NAME",
    "__GL_SHADER_DISK_CACHE", "__GL_SHADER_DISK_CACHE_PATH", "__GL_SHADER_DISK_CACHE_SIZE",
    "VK_ICD_FILENAMES", "VK_DRIVER_FILES", "VK_ADD_DRIVER_FILES", "VK_LAYER_PATH",
    "VK_INSTANCE_LAYERS", "LIBGL_ALWAYS_SOFTWARE", "LIBGL_DRIVERS_PATH",
    "MESA_LOADER_DRIVER_OVERRIDE", "MESA_SHADER_CACHE_DIR", "MESA_GL_VERSION_OVERRIDE",
    "GALLIUM_DRIVER", "WGPU_BACKEND", "MUJOCO_GL", "MUJOCO_EGL_DEVICE_ID", "MUJOCO_PLUGIN_PATH",
    "MUJOCO_PATH", "MUJOCO_PY_MUJOCO_PATH", "MUJOCO_PY_FORCE_CPU", "MS_ASSET_DIR", "MS_DATA_DIR",
    "SAPIEN_RENDER_SYSTEM", "ISAAC_PATH", "ISAACSIM_PATH", "ISAACLAB_PATH", "CARB_APP_PATH",
    "EXP_PATH", "KIT_ROOT", "OMNI_KIT_ACCEPT_EULA", "ACCEPT_EULA", "GS_ENABLE_ZEROCOPY",
    "CUROBO_ROOT", "INSTRUCTMOVE_ROOT", "ORCHARD_ASSET", "MAGICK_LIB_DIR", "PRO_ROOT",
    "ROBOLAB_ROOT", "ASSETS_DIR", "RUABENCH_ROOT", "RUABENCH_USD_ASSETS",
    "ASSET_DIR", "BUNDLE", "CHAMBER_ASSETS_DIR", "CHAMBER_CACHE_DIR", "CHAMBER_DATASETS_DIR",
    "CHAMBER_ENGINE", "CHAMBER_ENGINE_PATH", "CHAMBER_ENGINE_VENV", "CHAMBER_WORLD_PYTHON",
    "CHAMBER_TASK_WORLD_DIR",
    "CHAMBER_ARTIFACTS_DIR", "CHAMBER_SCRATCH_DIR", "CHAMBER_WORKER_SCRATCH", "CHAMBER_WORKER_ID",
    "CHAMBER_GPU_INDEX", "CHAMBER_WORKER_CPU_THREADS", "CHAMBER_PACE_DIR", "CHAMBER_GL_AUTO",
    "CHAMBER_GL_FALLBACK", "CHAMBER_KIT_PORTABLE_ROOT", "CHAMBER_ENGINE_CACHE_ISAACSIM",
    "CHAMBER_ENGINE_EXTRA_RO_ISAACSIM", "CHAMBER_ENGINE_OVERLAYS_ISAACSIM", "CHAMBER_BLENDER",
    "CHAMBER_BLENDER_DEVICE", "CHAMBER_BLENDER_THREADS",
})
# fmt: on
_RUNTIME_FAMILIES = re.compile(
    r"(?:CUDA_DEVICE_MEMORY_LIMIT_[0-9]+|CHAMBER_(?:ASSET|ROBOT_MODEL|ENGINE_VENV)_[A-Z0-9_]+|"
    r"(?:CHAMBER_)?(?:LIBERO|ROBO(?:SUITE|TWIN|DOJO)|MIND2ACT|MANISKILL|SAPIEN|ISAACSIM)"
    r"(?:_[A-Z0-9]+)*_(?:ROOT|PATH|DIR|HOME|REPO|ASSETS|CACHE|CONFIG|RUNTIME))"
)
_SENSITIVE = re.compile(
    r"SECRET|TOKEN|API_?KEY|PASS(?:WORD|WD)|CREDENTIAL|PRIVATE_KEY|ACCESS_KEY|PROXY|"
    r"^(?:OPENAI|ANTHROPIC|GEMINI|GOOGLE|DEEPSEEK|KIMI|MOONSHOT|DASHSCOPE|MINIMAX|"
    r"ZHIPU|AWS|AZURE|GCP|GITHUB|GH|GIT)_",
    re.IGNORECASE,
)


def _allowed(key: str) -> bool:
    return not _SENSITIVE.search(key) and bool(key in _RUNTIME or _RUNTIME_FAMILIES.fullmatch(key))


def subprocess_env(source: Mapping[str, str] | None = None) -> dict[str, str]:
    """Project a host environment onto the runtime allowlist, never modifying the host."""
    env = os.environ if source is None else source
    return {key: value for key, value in env.items() if _allowed(key)}


def validate_env_keys(keys: Iterable[str], field: str) -> None:
    """Explicit task settings must never expand the host allowlist."""
    for key in keys:
        if not _allowed(key):
            raise ValueError(f"{field}: environment variable {key!r} is not allowed in workers")


def validate_prepend_path(paths: Mapping[str, list[str]]) -> None:
    for key, entries in paths.items():
        if key not in ("PYTHONPATH", "LD_LIBRARY_PATH"):
            raise ValueError(f"prepend_path: unsupported loader path {key!r}")
        for entry in entries:
            for name in Template(entry).get_identifiers():
                if _SENSITIVE.search(name):
                    raise ValueError(f"prepend_path: credential variable {name!r} is not allowed")


def validate_runtime_env(settings: Mapping[str, Any]) -> None:
    """Validate task declarations even when a backend does not implement an overlay."""
    validate_env_keys(settings.get("required_env", ()), "required_env")
    validate_env_keys(settings.get("env", {}), "worker env")
    validate_prepend_path(settings.get("prepend_path", {}))
