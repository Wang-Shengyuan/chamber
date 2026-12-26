"""M9.1: one generic world lifecycle (`chamber.runtime.world_main`) behind every engine.

The chamber/0.2 entrypoints (`chamber.engines.{mujoco,maniskill3,isaacsim}.entrypoint`)
are thin wrappers with a preset; a new engine can run world_main directly with knobs in
its (locked) world_command.
"""

import ast
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from chamber.engines.isaacsim import entrypoint as isaac_entry
from chamber.engines.maniskill3 import entrypoint as ms3_entry
from chamber.engines.mujoco import entrypoint as mujoco_entry
from chamber.engines.mujoco.base import WorldConfig
from chamber.runtime import server as server_mod
from chamber.runtime import signing, world_main
from chamber.runtime.world_main import WorldPreset

REPO = Path(__file__).resolve().parents[2]
SECRET = "w" * 64


class FakeAdapter:
    """A `from_config` adapter recording how it was built and closed."""

    instances: list["FakeAdapter"] = []

    def __init__(self, config: WorldConfig, kwargs: dict[str, Any]) -> None:
        self.config, self.kwargs = config, kwargs
        self.secret_seen = os.environ.get(signing.SECRET_ENV)
        self.closed = False
        self.diagnostics = {"fake": True}
        FakeAdapter.instances.append(self)

    @classmethod
    def from_config(cls, config: WorldConfig, **kwargs: Any) -> "FakeAdapter":
        return cls(config, kwargs)

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def world_env(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any, dict[str, Any]]]:
    monkeypatch.setattr(signing, "_process_secret", None)
    monkeypatch.setattr(signing, "_make_non_dumpable", lambda: True)
    monkeypatch.setenv(signing.SECRET_ENV, SECRET)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delenv("CHAMBER_WORLD_CONFIG", raising=False)
    served: list[tuple[str, Any, dict[str, Any]]] = []
    monkeypatch.setattr(server_mod, "serve", lambda a, **kw: served.append(("serve", a, kw)))
    monkeypatch.setattr(
        server_mod, "serve_main_thread", lambda a, **kw: served.append(("main", a, kw))
    )
    FakeAdapter.instances.clear()
    return served


def test_entrypoint_wrappers_are_thin() -> None:
    for module in (mujoco_entry, ms3_entry, isaac_entry):
        tree = ast.parse(Path(module.__file__).read_text())
        funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        assert all(len(f.body) <= 3 for f in funcs), module.__name__
        assert not [n for n in tree.body if isinstance(n, ast.ClassDef)]
        assert len(Path(module.__file__).read_text().splitlines()) <= 60


def test_presets_match_the_m85_entrypoints() -> None:
    assert (
        WorldPreset(
            name="mujoco",
            module="chamber.engines.mujoco.entrypoint",
            gl_backends=("mujoco",),
            egl_fallback=True,
            default_adapter="chamber.engines.mujoco.native:MujocoNativeWorld",
        )
        == mujoco_entry.PRESET
    )
    assert ms3_entry.PRESET.gl_backends == ("vulkan",) and not ms3_entry.PRESET.main_thread
    assert ms3_entry.PRESET.default_adapter == ms3_entry.DEFAULT_ADAPTER
    assert isaac_entry.PRESET.gl_backends == ("kit",)
    assert isaac_entry.PRESET.main_thread and isaac_entry.PRESET.exit_hard


def test_single_thread_lifecycle_claims_secret_first_and_closes(world_env, monkeypatch) -> None:
    monkeypatch.setenv("CHAMBER_WORLD_CONFIG", json.dumps({"adapter": f"{__name__}:FakeAdapter"}))
    preset = WorldPreset(name="t", gl_backends=("none",))
    world_main.serve_world(["--port", "0", "--seed", "3", "--max-steps", "7"], preset)
    ((kind, adapter, kw),) = world_env
    assert kind == "serve" and kw["default_seed"] == 3 and kw["port"] == 0
    inner = adapter.adapter  # SingleThreadAdapter around the real adapter.
    assert inner.secret_seen is None and signing.process_secret() == SECRET
    assert inner.kwargs == {"seed": 3, "max_steps": 7, "blind": True, "artifacts_dir": None}
    assert inner.closed


def test_main_thread_lifecycle_and_default_adapter(world_env) -> None:
    preset = WorldPreset(main_thread=True, default_adapter=f"{__name__}:FakeAdapter")
    assert world_main.run(["--port", "0"], preset) == 0
    ((kind, adapter, _),) = world_env
    assert kind == "main" and isinstance(adapter, FakeAdapter)  # Built on this thread.
    assert adapter.config.adapter == f"{__name__}:FakeAdapter" and adapter.closed
    assert world_main.adapter_diagnostics(adapter) == {"fake": True}


def test_run_reports_errors_and_still_closes(world_env, monkeypatch) -> None:
    def boom(_a: Any, **_kw: Any) -> None:
        raise RuntimeError("server died")

    monkeypatch.setattr(server_mod, "serve_main_thread", boom)
    preset = WorldPreset(main_thread=True, default_adapter=f"{__name__}:FakeAdapter")
    assert world_main.run(["--port", "0"], preset) == 1
    assert FakeAdapter.instances[0].closed
    with pytest.raises(ValueError, match="module:Class"):
        world_main.serve_world(["--port", "0"], WorldPreset())


def test_exit_hard_main_uses_os_exit(world_env, monkeypatch) -> None:
    codes: list[int] = []

    class Exited(Exception):
        pass

    def fake_exit(code: int) -> None:
        codes.append(code)
        raise Exited

    monkeypatch.setattr(world_main.os, "_exit", fake_exit)
    preset = WorldPreset(
        main_thread=True, exit_hard=True, default_adapter=f"{__name__}:FakeAdapter"
    )
    with pytest.raises(Exited):
        world_main.main(["--port", "0"], preset)
    assert codes == [0]


def test_egl_failure_reexecs_with_osmesa(world_env, monkeypatch) -> None:
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("CHAMBER_GL_AUTO", "1")
    monkeypatch.delenv(world_main.FALLBACK_MARK, raising=False)
    calls: list[tuple[str, list[str], dict[str, str]]] = []

    class Reexec(Exception):
        pass

    def fake_execve(path: str, argv: list[str], env: dict[str, str]) -> None:
        calls.append((path, argv, env))
        raise Reexec

    def failing_build(config: Any, **kw: Any) -> Any:
        raise RuntimeError("EGL init failed")

    monkeypatch.setattr(world_main.os, "execve", fake_execve)
    with pytest.raises(Reexec):
        world_main.serve_world(
            ["--port", "0"], mujoco_entry.PRESET, configure=lambda: "egl", build=failing_build
        )
    ((_, argv, env),) = calls
    assert argv[1:4] == ["-m", "chamber.engines.mujoco.entrypoint", "--port"]
    assert env["MUJOCO_GL"] == "osmesa" and env[world_main.FALLBACK_MARK] == "1"
    assert env[signing.SECRET_ENV] == SECRET  # Handed to the new image, which re-claims it.
    # The generic module re-executes with its knobs.
    calls.clear()
    generic = WorldPreset(gl_backends=("mujoco",), egl_fallback=True)
    with pytest.raises(Reexec):
        world_main.serve_world(
            ["--port", "0"], generic, configure=lambda: "egl", build=failing_build
        )
    assert calls[0][1][1:6] == ["-m", world_main.MODULE, "--gl", "mujoco", "--egl-fallback"]


def test_preset_from_argv_and_env_flags() -> None:
    preset, rest = world_main.preset_from_argv(
        ["--gl", "vulkan", "--main-thread", "--default-adapter", "a.b:C", "--port", "0"], {}
    )
    assert preset.gl_backends == ("vulkan",) and preset.main_thread and not preset.exit_hard
    assert preset.default_adapter == "a.b:C" and rest == ["--port", "0"]
    assert preset.argv() == ["--gl", "vulkan", "--main-thread", "--default-adapter", "a.b:C"]
    env = {
        "CHAMBER_WORLD_GL": "kit",
        "CHAMBER_WORLD_MAIN_THREAD": "1",
        "CHAMBER_WORLD_EXIT_HARD": "1",
    }
    preset, rest = world_main.preset_from_argv(["--seed", "2"], env)
    assert preset.gl_backends == ("kit",) and preset.main_thread and preset.exit_hard
    assert rest == ["--seed", "2"]


def test_gl_backends_resolve() -> None:
    from chamber.runtime import gl

    assert gl.resolve_backend("mujoco") is gl.configure_rendering
    assert gl.resolve_backend("vulkan") is gl.configure_vulkan
    assert gl.resolve_backend("none")() == "none"
    assert gl.resolve_backend("os:getcwd") is os.getcwd
    with pytest.raises(ValueError, match="Unknown world GL backend"):
        gl.resolve_backend("directx")
    # The chamber/0.2 entrypoint names still point at the same helpers.
    assert mujoco_entry.configure_rendering is gl.configure_rendering
    assert ms3_entry.configure_vulkan is gl.configure_vulkan
    assert isaac_entry.configure_kit_env.__module__ == "chamber.engines.isaacsim.kit"


def test_world_main_serves_a_world_end_to_end(tmp_path: Path) -> None:
    """`python -m chamber.runtime.world_main` with a toy adapter answers /health."""
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    adapter_dir = tmp_path / "toy"
    adapter_dir.mkdir()
    (adapter_dir / "toy_world.py").write_text(
        "from chamber.runtime.dummy import DummyWorld\n"
        "class Toy(DummyWorld):\n"
        "    @classmethod\n"
        "    def from_config(cls, config, **kw):\n"
        "        return cls(seed=kw['seed'], max_steps=kw['max_steps'])\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("CHAMBER_")}
    env |= {
        "PYTHONPATH": str(adapter_dir),
        "PYTHONSAFEPATH": "1",
        "CHAMBER_WORLD_PORT": str(port),
        "CHAMBER_RECORD_SECRET": SECRET,
        "CHAMBER_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
        # pytest's tmp dir may be under /tmp, which world_main treats as agent-writable.
        "CHAMBER_WORLD_UNTRUSTED_ROOTS": "/app:/logs",
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "chamber.runtime.world_main", "--default-adapter", "toy_world:Toy"],
        cwd="/",
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.monotonic() + 30
        body = None
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while time.monotonic() < deadline and proc.poll() is None:
            try:
                with opener.open(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    body = json.loads(r.read())
                    break
            except OSError:
                time.sleep(0.1)
        assert body is not None and body.get("status") == "ok", proc.stdout and proc.stdout.read()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
