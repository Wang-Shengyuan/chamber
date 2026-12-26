import json
from types import SimpleNamespace

import pytest

from chamber.environments import oci_rootfs, oci_worker
from chamber.rollout.protocol import RolloutError


@pytest.fixture
def launch(tmp_path, monkeypatch):
    root = tmp_path / "image"
    python = root / "opt/venv/bin/python3"
    python.parent.mkdir(parents=True)
    python.touch(mode=0o755)
    (python.parent / "python").symlink_to("/opt/venv/bin/python3")
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "config": {
                    "Env": [
                        "PATH=/opt/venv/bin",
                        "LD_LIBRARY_PATH=/image/lib",
                        "PYTHONPATH=/image/python",
                    ]
                }
            }
        )
    )
    monkeypatch.setenv("CHAMBER_OCI_ROOTFS", str(root))
    monkeypatch.setenv("CHAMBER_OCI_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("CHAMBER_OCI_PYTHON", raising=False)
    monkeypatch.delenv("CHAMBER_ALLOW_SHARED_PROC", raising=False)
    monkeypatch.setattr(oci_worker, "bwrap_proc_mode", lambda *a, **kw: "bind")
    deps = SimpleNamespace(docker_image="example:latest")
    task = SimpleNamespace(meta=SimpleNamespace(world=SimpleNamespace(deps=deps)), runtime={})
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    return {
        "task": task,
        "env": {"PYTHONUNBUFFERED": "1"},
        "config": {"root": str(dataset)},
        "gpus": 0,
        "unshare_net": False,
        "worker_args": ["python", "-m", "worker"],
    }


def test_eval_requires_opt_in(launch, monkeypatch):
    launch["unshare_net"] = True
    with pytest.raises(RolloutError, match="host-shared"):
        oci_worker.native_oci_worker_launch(**launch)
    monkeypatch.setenv("CHAMBER_ALLOW_SHARED_PROC", "1")
    cmd = oci_worker.native_oci_worker_launch(**launch).command
    assert "--unshare-net" in cmd and "--unshare-pid" not in cmd
    i = cmd.index("/proc")
    assert cmd[i - 1 : i + 2] == ("--ro-bind", "/proc", "/proc")
    assert cmd[-3:] == ("/opt/venv/bin/python", "-m", "worker")
    assert "/chamber/py:/image/python" in cmd
    assert "--die-with-parent" in cmd and "--clearenv" in cmd
    assert "/dev/nvidia{gpu}" not in cmd


def test_private_proc_and_lease(launch, monkeypatch):
    monkeypatch.setattr(oci_worker, "bwrap_proc_mode", lambda *a, **kw: "mount")
    monkeypatch.setattr(oci_worker, "_libraries", lambda: {"libcuda.so.1": "/driver/libcuda.so.1"})
    launch.update(gpus=1, unshare_net=True)
    result = oci_worker.native_oci_worker_launch(**launch)
    cmd = result.command
    assert result.sandbox == "oci"
    assert "--unshare-pid" in cmd and "--proc" in cmd
    assert "/dev/nvidia{gpu}" in cmd and "/proc/self/task" not in cmd
    assert "/chamber/host-driver/lib:/image/lib" in cmd
    assert cmd[cmd.index("CUDA_VISIBLE_DEVICES") + 1] == "0"


def test_only_declared_assets(launch, monkeypatch, tmp_path):
    root = tmp_path / "dataset"
    (root / "dataset.toml").write_text(
        '[dataset]\nname="demo"\nversion="1"\nkind="world"\ntasks=["tasks/*"]\n'
        '[[assets]]\nname="models"\nversion="1"\n'
    )
    monkeypatch.setenv("CHAMBER_ASSET_MODELS", str(root))
    monkeypatch.setenv("CHAMBER_ASSET_OTHER", "/private")
    cmd = oci_worker.native_oci_worker_launch(**launch).command
    assert "/opt/chamber/assets/models/1" in cmd
    assert "CHAMBER_ASSET_MODELS" in cmd and "/private" not in cmd
    for dest in ("/dev/nvidia0", "/chamber/py", "/foo/../proc", "/."):
        launch["task"].runtime["asset_mounts"] = {"models": dest}
        with pytest.raises(ValueError, match="Invalid asset mount"):
            oci_worker.native_oci_worker_launch(**launch)


def test_icd_prefers_glx_and_keeps_egl_separate(tmp_path, monkeypatch):
    from pathlib import Path

    glx, egl = "libGLX_nvidia.so.0", "libEGL_nvidia.so.0"
    libs = {name: tmp_path / name for name in ("libcuda.so.1", glx, egl)}
    monkeypatch.setattr(oci_worker, "_libraries", lambda: libs)

    def icd(path):
        if not path.endswith(".json"):
            return Path(path)
        library = glx if path.startswith("/etc/") else egl
        dest = tmp_path / path[1:]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps({"ICD": {"library_path": library}}))
        return dest

    monkeypatch.setattr(oci_worker, "Path", icd)
    env, binds = {}, []
    oci_worker._drivers(tmp_path, env, binds)
    assert env["VK_DRIVER_FILES"] == env["VK_ICD_FILENAMES"]
    for key, lib in (("VK_DRIVER_FILES", glx), ("__EGL_VENDOR_LIBRARY_FILENAMES", egl)):
        src = next(src for src, dest in binds if dest == env[key])
        assert json.loads(Path(src).read_text())["ICD"]["library_path"] == (
            "/chamber/host-driver/lib/" + lib
        )


def test_driver_allowlist():
    for name in [
        "libcuda.so.1",
        "libnvidia-rtcore.so.580.95.05",
        "libGLX_nvidia.so.0",
        "libnvoptix.so.1",
        "libnvidia-ptxjitcompiler.so.1",
    ]:
        assert oci_worker._LIBRARY.fullmatch(name)
    for name in ["libc.so.6", "libstdc++.so.6", "libcudart.so.12", "libvulkan.so.1"]:
        assert not oci_worker._LIBRARY.fullmatch(name)


def test_cache_serializes_pull(tmp_path, monkeypatch):
    import time
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.delenv("CHAMBER_OCI_ROOTFS", raising=False)
    active = 0

    def pull(ref, *, cache_root, cache_dir):
        nonlocal active
        assert cache_dir == tmp_path and cache_root == tmp_path.parent
        active += 1
        time.sleep(0.02)
        assert active == 1
        active -= 1
        return oci_rootfs.OciImage(ref, "", cache_dir, {}, {}, True, 0)

    monkeypatch.setattr(oci_rootfs, "pull_image", pull)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda _: oci_worker._image("test", tmp_path), range(3)))
