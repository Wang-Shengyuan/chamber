"""Daemonless adapter workers. Only image variables and declared inputs cross bwrap."""

import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from chamber.environments import oci_rootfs
from chamber.rollout.launch import (
    NVIDIA_CONTROL_NODES,
    WorkerLaunch,
    bwrap_proc_mode,
    chamber_package_dir,
)
from chamber.rollout.protocol import RolloutError
from chamber.sdk.subprocess_env import subprocess_env, validate_env_keys, validate_runtime_env
from chamber.spec.dataset import DATASET_FILE, load_dataset
from chamber.spec.runtime_spec import asset_env_var, asset_mount_path, store_path

_DRIVER = "/chamber/host-driver/lib"
_LIBRARY = re.compile(
    r"lib(?:cuda|nvidia-[\w-]+|nvoptix|nvcuvid|EGL_nvidia|GLX_nvidia|GLESv[12](?:_CM)?_nvidia)"
    r"\.so(?:\.\d+)*$"
)


def _image(reference, cache):
    override = os.getenv("CHAMBER_OCI_ROOTFS")
    if override:
        root = Path(override).expanduser().resolve(strict=True)
        cfg = root.parent / "config.json"
        runtime = json.loads(cfg.read_text()) if cfg.is_file() else {}
        image = oci_rootfs.OciImage(reference, "", root.parent, runtime, {}, True, 0)
        return root, image.env(), image.workdir
    cache.mkdir(parents=True, exist_ok=True)
    # Kernel releases the lock on crashes. Different tags may alias the same manifest.
    with (cache / ".pull.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        image = oci_rootfs.pull_image(reference, cache_root=cache.parent, cache_dir=cache)
    return image.rootfs, image.env(), image.workdir


def _python(root, env):
    explicit = os.getenv("CHAMBER_OCI_PYTHON")
    names = (explicit,) if explicit else ("python", "python3")
    directories = ["/"] if explicit and explicit.startswith("/") else env["PATH"].split(":")
    for directory in directories:
        if not directory.startswith("/"):
            continue
        for name in names:
            path = str(Path(directory) / name)
            target = oci_rootfs.secure_join(root, path, follow_last=True)
            if target.is_file() and os.access(target, os.X_OK):
                return path
    if explicit:
        raise RolloutError(f"CHAMBER_OCI_PYTHON is not executable in the image: {explicit}")
    raise RolloutError("No Python on image PATH. Set CHAMBER_OCI_PYTHON to the image interpreter.")


def _libraries():
    """Include loader aliases and their driver-versioned targets, never toolkit libraries."""
    paths = {}
    dirs = [
        Path("/usr/local/nvidia/lib64"),
        Path("/usr/lib/x86_64-linux-gnu"),
        Path("/usr/lib/aarch64-linux-gnu"),
        Path("/usr/lib64"),
        Path("/usr/lib"),
    ]
    if ldconfig := shutil.which("ldconfig"):
        for line in subprocess.check_output(
            [ldconfig, "-p"], text=True, env=subprocess_env()
        ).splitlines():
            name, sep, target = line.strip().partition(" => ")
            if sep and _LIBRARY.fullmatch(name.split()[0]) and "libc6," in name:
                dirs.append(Path(target).parent)
    for directory in dict.fromkeys(dirs):
        for src in directory.glob("lib*.so*"):
            if _LIBRARY.fullmatch(src.name) and src.is_file():
                real = src.resolve()
                if _LIBRARY.fullmatch(real.name):
                    paths.setdefault(src.name, real)
                    paths.setdefault(real.name, real)
    return paths


def _drivers(cache, env, binds):
    libraries = _libraries()
    if "libcuda.so.1" not in libraries:
        raise RolloutError("GPU requested but host libcuda.so.1 is missing")
    binds.extend((str(path), f"{_DRIVER}/{name}") for name, path in sorted(libraries.items()))
    env["LD_LIBRARY_PATH"] = ":".join(filter(None, [_DRIVER, env.get("LD_LIBRARY_PATH")]))
    binds.append(("/sys", "/sys"))
    for variables, candidates in (
        (
            ("VK_DRIVER_FILES", "VK_ICD_FILENAMES"),
            ("/etc/vulkan/icd.d/nvidia_icd.json", "/usr/share/vulkan/icd.d/nvidia_icd.json"),
        ),
        (("__EGL_VENDOR_LIBRARY_FILENAMES",), ("/usr/share/glvnd/egl_vendor.d/10_nvidia.json",)),
    ):
        for candidate in map(Path, candidates):
            if not candidate.is_file():
                continue
            spec = json.loads(candidate.read_text())
            name = Path(spec["ICD"]["library_path"]).name
            if name not in libraries:
                continue
            spec["ICD"]["library_path"] = f"{_DRIVER}/{name}"
            content = json.dumps(spec, sort_keys=True).encode()
            directory = cache / "icd"
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / (hashlib.sha256(content).hexdigest() + ".json")
            if not path.exists():
                with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
                    tmp.write(content)
                os.replace(tmp.name, path)
            dest = f"/chamber/host-driver/{candidate.name}"
            binds.append((str(path), dest))
            env.update(dict.fromkeys(variables, dest))
            break


def _assets(root, env, binds, mounts):
    if not (root / DATASET_FILE).exists():
        return
    for asset in load_dataset(root / DATASET_FILE).assets:
        key = asset_env_var(asset.name)
        validate_env_keys((key,), "asset mount")
        for part in (asset.name, asset.version):
            if part in {".", ".."} or "/" in part:
                raise ValueError(f"Invalid asset path component {part!r}")
        src = store_path(asset.name, asset.version)
        if asset.optional and not src.exists():
            continue
        dest = mounts.get(asset.name, asset_mount_path(asset.name, asset.version))
        if (
            not isinstance(dest, str)
            or not dest.startswith("/")
            or dest.startswith("//")
            or len(Path(dest).parts) < 2
            or ".." in Path(dest).parts
            or Path(dest).parts[1] in {"proc", "dev", "sys", "chamber"}
        ):
            raise ValueError(f"Invalid asset mount for {asset.name}")
        binds.append((str(src.resolve(strict=True)), dest))
        env[key] = dest


def native_oci_worker_launch(*, task, config, env, gpus, unshare_net, worker_args):
    validate_env_keys(env, "worker env")
    validate_runtime_env(task.runtime)
    deps = task.meta.world.deps
    if not deps or not deps.docker_image:
        raise ValueError("OCI workers require world.deps.docker_image")
    if gpus not in (0, 1):
        raise ValueError("OCI workers support at most one leased GPU per worker")
    bwrap = shutil.which("bwrap") or "bwrap"
    mode = bwrap_proc_mode(bwrap, unshare_net=unshare_net)
    if not mode:
        raise RolloutError("OCI workers require bwrap with working user namespaces")
    if (
        mode == "bind"
        and unshare_net
        and os.getenv("CHAMBER_ALLOW_SHARED_PROC", "").lower() not in {"1", "true", "yes"}
    ):
        raise RolloutError(
            "OCI eval refused host-shared /proc. Same-UID processes expose files "
            "and secrets. Set CHAMBER_ALLOW_SHARED_PROC=1 only on a trusted pod."
        )
    base = Path(os.getenv("CHAMBER_CACHE_DIR") or "~/.cache/chamber")
    cache = Path(os.getenv("CHAMBER_OCI_CACHE_DIR") or base / "oci").expanduser().resolve()
    dataset = Path(config["root"])
    binds = [(str(chamber_package_dir()), "/chamber/py/chamber"), (str(dataset), str(dataset))]
    # Reject missing inputs before downloading an image.
    assets = {}
    _assets(dataset, assets, binds, task.runtime.get("asset_mounts", {}))
    root, inner, workdir = _image(deps.docker_image, cache)
    inner.update(assets)
    inner.update(env)
    for key, paths in task.runtime.get("prepend_path", {}).items():
        inner[key] = ":".join(filter(None, [*paths, inner.get(key)]))
    inner.update(
        PYTHONPATH=":".join(filter(None, ["/chamber/py", inner.get("PYTHONPATH")])),
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONSAFEPATH="1",
        HOME="/tmp/home",
        TMPDIR="/tmp",
        XDG_CACHE_HOME="/tmp/home/.cache",
        XDG_RUNTIME_DIR="/tmp/runtime",
        CHAMBER_WORKER_ID="{worker_id}",
        CUDA_VISIBLE_DEVICES="0" if gpus else "",
        NVIDIA_VISIBLE_DEVICES="{gpu}" if gpus else "",
        CHAMBER_GPU_INDEX="{gpu}" if gpus else "",
    )
    inner = subprocess_env(inner)
    devices = []
    if gpus:
        devices = ["/dev/nvidia{gpu}", *(d for d in NVIDIA_CONTROL_NODES if Path(d).exists())]
        if Path("/dev/dri").is_dir():
            devices.append("/dev/dri")
        _drivers(cache, inner, binds)
    argv = oci_rootfs.build_oci_bwrap_argv(
        root,
        [_python(root, inner), *worker_args[1:]],
        setpriv=None,
        bwrap=bwrap,
        workdir=workdir,
        unshare_net=unshare_net,
        proc_mode=mode,
        bind_gpu_devs=devices,
        extra_ro_binds=binds,
        env=inner,
    )
    return WorkerLaunch(tuple(argv), env, "oci")
