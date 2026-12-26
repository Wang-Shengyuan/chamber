"""Generic Kit helpers for `isaacsim@5.1` worlds (no benchmark code, no Isaac imports).

* `configure_kit_env`: the environment Kit needs under `--clearenv` (`OMNI_KIT_ACCEPT_EULA`,
  the NVIDIA Vulkan ICD, OptiX / CUDA JIT caches under the writable Kit portable root).
* `kit_args`: generic Kit args every Isaac benchmark adapter starts Kit with.
* `portable_root`: the writable Kit portable root (`$CHAMBER_KIT_PORTABLE_ROOT`, `/tmp/kit`).
* `configure_gl`: the `kit` GL backend `isaacsim@5.1.toml` declares in `[graphics]`
  (`chamber.runtime.gl` resolves it by name; the world runs it before Kit starts).

Runtime packs add their own Kit args.
"""

import os
import shutil
import tempfile
from collections.abc import MutableMapping, Sequence
from contextlib import contextmanager
from pathlib import Path

PORTABLE_ROOT_ENV = "CHAMBER_KIT_PORTABLE_ROOT"
DEFAULT_PORTABLE_ROOT = "/tmp/kit"
NVIDIA_ICD = "/etc/vulkan/icd.d/nvidia_icd.json"
KIT_ENV_DEFAULTS: dict[str, str] = {
    "OMNI_KIT_ACCEPT_EULA": "YES",
    "PYTHONDONTWRITEBYTECODE": "1",
    "CUDA_CACHE_MAXSIZE": "4294967296",
}


def portable_root(environ: MutableMapping[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    return env.get(PORTABLE_ROOT_ENV) or DEFAULT_PORTABLE_ROOT


def _seed_cache(source: Path, target: Path) -> None:
    """Copy ordinary files only. Never share writable inodes or stale locks."""
    if not source.is_dir() or source.is_symlink():
        return
    for item in source.iterdir():
        if item.is_symlink() or item.name.endswith((".lock", ".lck", ".tmp")):
            continue
        dest = target / item.name
        if item.is_dir():
            dest.mkdir()
            _seed_cache(item, dest)
        elif item.is_file():
            shutil.copyfile(item, dest)


@contextmanager
def worker_shader_cache(
    *,
    seed_root: str | os.PathLike | None = None,
    key: str | None = None,
    environ: MutableMapping[str, str] | None = None,
):
    """Isolate one Kit process before importing the simulator, until app shutdown.

    Seed snapshots are read-only inputs at seed_root/<driver-device-Kit key>/.
    A missing snapshot is a cold boot. Only cache subtrees are imported, never
    Kit settings, extensions or logs. The parent worker also reaps scratch on kill.
    """
    env = os.environ if environ is None else environ
    if seed_root is not None and (not key or Path(key).name != key or key in (".", "..")):
        raise ValueError("a single driver-device-Kit cache key is required for seeding")
    scratch = env.get("CHAMBER_WORKER_SCRATCH") or None
    with tempfile.TemporaryDirectory(dir=scratch, prefix="kit-") as directory:
        root = Path(directory).resolve()
        paths = {
            "__GL_SHADER_DISK_CACHE_PATH": "gl",
            "OPTIX_CACHE_PATH": "optix",
            "CUDA_CACHE_PATH": "cuda",
            "XDG_CACHE_HOME": "xdg",
        }
        source = Path(seed_root) / key if seed_root is not None else None
        if source and root.is_relative_to(source.resolve()):
            raise ValueError("worker scratch must be outside the cache seed")
        for name in (*paths.values(), "cache"):
            (root / name).mkdir()
            if source and not source.is_symlink():
                _seed_cache(source / name, root / name)
        overrides = {k: str(root / name) for k, name in paths.items()}
        overrides.update({PORTABLE_ROOT_ENV: str(root), "__GL_SHADER_DISK_CACHE": "1"})
        previous = {k: env.get(k) for k in overrides}
        env.update(overrides)
        try:
            yield root
        finally:
            for name, value in previous.items():
                if value is None:
                    env.pop(name, None)
                else:
                    env[name] = value


def configure_kit_env(
    environ: MutableMapping[str, str] | None = None, *, nvidia_icd: str = NVIDIA_ICD
) -> dict[str, str]:
    """Fill in Kit's environment (explicit values win); return what Kit will see.

    Raises if the EULA was explicitly declined: Kit would block on a prompt.
    """
    env = os.environ if environ is None else environ
    if env.get("OMNI_KIT_ACCEPT_EULA", "YES").strip().upper() not in {"YES", "Y", "1", "TRUE"}:
        raise RuntimeError("isaacsim@5.1 needs OMNI_KIT_ACCEPT_EULA=YES (Kit blocks otherwise)")
    for key, value in KIT_ENV_DEFAULTS.items():
        env.setdefault(key, value)
    root = portable_root(env)
    env.setdefault(PORTABLE_ROOT_ENV, root)
    env.setdefault("OPTIX_CACHE_PATH", f"{root}/optix")
    env.setdefault("CUDA_CACHE_PATH", f"{root}/cuda")
    if not env.get("VK_ICD_FILENAMES") and os.path.isfile(nvidia_icd):
        env["VK_ICD_FILENAMES"] = nvidia_icd
    os.makedirs(root, exist_ok=True)
    keys = (
        "OMNI_KIT_ACCEPT_EULA",
        "VK_ICD_FILENAMES",
        "OPTIX_CACHE_PATH",
        "CUDA_CACHE_PATH",
        PORTABLE_ROOT_ENV,
    )
    return {k: env.get(k, "") for k in keys}


def configure_gl() -> str:
    """The `kit` world GL backend: Kit's environment, as a short note for the world log."""
    return f"kit_env={configure_kit_env()}"


def kit_args(
    extra: Sequence[str] = (), environ: MutableMapping[str, str] | None = None
) -> list[str]:
    """Generic Kit args: a writable portable root (else Kit writes into the read-only env)."""
    return ["--portable-root", portable_root(environ), *extra]


__all__ = [
    "DEFAULT_PORTABLE_ROOT",
    "KIT_ENV_DEFAULTS",
    "NVIDIA_ICD",
    "PORTABLE_ROOT_ENV",
    "configure_gl",
    "configure_kit_env",
    "kit_args",
    "portable_root",
    "worker_shader_cache",
]
