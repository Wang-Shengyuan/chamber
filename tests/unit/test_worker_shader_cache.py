from pathlib import Path

import pytest

from chamber.engines.isaacsim.kit import kit_args, worker_shader_cache


def test_isolated_writable_copies(tmp_path):
    key = "driver-device-kit"
    seed = tmp_path / "seeds"
    source = seed / key / "gl" / "GLCache"
    source.mkdir(parents=True)
    blob = source / "shader"
    blob.write_bytes(b"seed")
    blob.chmod(0o444)
    (source / "stale.lock").touch()
    (source / "unsafe").symlink_to(blob)
    (seed / key / "settings").touch()
    env = {"CHAMBER_WORKER_SCRATCH": str(tmp_path), "CUDA_CACHE_PATH": "original"}
    a, b = env.copy(), env.copy()
    with (
        worker_shader_cache(environ=a, seed_root=seed, key=key) as x,
        worker_shader_cache(environ=b, seed_root=seed, key=key) as y,
    ):
        assert x != y and x.parent == y.parent == tmp_path
        for root, values in ((x, a), (y, b)):
            assert kit_args(environ=values) == ["--portable-root", str(root)]
            for name in ("CUDA_CACHE_PATH", "OPTIX_CACHE_PATH", "__GL_SHADER_DISK_CACHE_PATH"):
                assert Path(values[name]).parent == root
            assert not (root / "settings").exists()
            assert [p.name for p in (root / "gl/GLCache").iterdir()] == ["shader"]
        (x / "gl/GLCache/shader").write_bytes(b"updated")
        assert (y / "gl/GLCache/shader").read_bytes() == blob.read_bytes() == b"seed"
    assert not x.exists() and not y.exists()
    assert a == b == env


def test_cold_cache_and_failed_boot(tmp_path):
    env = {"CHAMBER_WORKER_SCRATCH": str(tmp_path)}
    for key in (None, "..", "/absolute", "x/y"):
        with (
            pytest.raises(ValueError),
            worker_shader_cache(environ=env, seed_root=tmp_path, key=key),
        ):
            pass
    with (
        pytest.raises(RuntimeError, match="boot"),
        worker_shader_cache(environ=env, seed_root=tmp_path, key="missing") as root,
    ):
        assert (root / "cache").is_dir()
        raise RuntimeError("boot")
    assert not root.exists()
    assert env == {"CHAMBER_WORKER_SCRATCH": str(tmp_path)}
