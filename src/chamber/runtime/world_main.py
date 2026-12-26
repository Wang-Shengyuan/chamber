"""Generic world process: `python -m chamber.runtime.world_main [knobs] [--port ...]`.

One lifecycle for every simulator engine, driven by a `WorldPreset` (the engine
manifest's world knobs: `gl_backends`, `main_thread`, `exit_hard`, `default_adapter`):

1. Hardens `sys.path` (drops `""` / the cwd and agent-writable dirs; refuses to run if
   Chamber itself was imported from one) and claims the record secret (pops
   `CHAMBER_RECORD_SECRET`, `PR_SET_DUMPABLE=0`) before any simulator code is imported.
2. Configures headless graphics (`chamber.runtime.gl`: `mujoco` EGL/OSMesa, `vulkan`
   NVIDIA/lavapipe ICD, `none`, `module:function`, or a backend the engine's manifest
   names in `[graphics]`, e.g. `isaacsim@5.1`'s `kit`).
3. Loads the adapter class named by `CHAMBER_WORLD_CONFIG` (`entry`: `pack:<pack>/<Class>`,
   `kit:<engine>/<Class>` or a task-local `world/<path>.py:<Class>`; chamber/0.2 `adapter`:
   `module:Class`; `chamber.spec.entry`), else the preset's `default_adapter`, else the
   `[locked] default_adapter` of `$CHAMBER_ENGINE`'s manifest (the engine's chamber/0.4
   native world, `chamber.engines.<engine>.native`). The class has a `from_config`
   classmethod.
4. Serves it with `chamber.runtime.server` on `127.0.0.1:$CHAMBER_WORLD_PORT`:
   `main_thread = false` builds the adapter on one dedicated simulation thread that serves
   every call (`SingleThreadAdapter`); `main_thread = true` keeps the adapter on the main
   thread (`serve_main_thread`, HTTP on a daemon thread; Kit needs the main thread).
5. Closes the adapter. `exit_hard = true` then calls `os._exit(code)` (IsaacLab's
   `simulation_app.close()` hangs; `env.close()` + `_exit` frees the GPU in ~1.5 s).

`egl_fallback` (MuJoCo): when the adapter fails to start on an auto-selected EGL backend,
the process re-executes itself once with OSMesa.

The `chamber.engines.<engine>.entrypoint` modules of the built-in engines are thin
wrappers that call `main()` with their preset, so `world_command` (and every
`engine_lock`) of chamber/0.1 and chamber/0.2 tasks is unchanged. New engines can use
`python -m chamber.runtime.world_main --gl vulkan --main-thread ...` directly.

Stdlib-only at import time (plus the stdlib-only `chamber.spec.wire`; the world may run on
an engine Python such as Isaac's 3.11).
"""

import argparse
import os
import sys
import traceback
from collections.abc import Callable, MutableMapping, Sequence
from typing import Any

from chamber.spec.wire import (
    DEFAULT_ADAPTER_ENV,
    ENGINE_ENV,
    EXIT_HARD_ENV,
    GL_ENV,
    MAIN_THREAD_ENV,
    WorldPreset,
)
from chamber.spec.wire import WORLD_MAIN_MODULE as MODULE

FALLBACK_MARK = "CHAMBER_GL_FALLBACK"
# Dirs the agent can write inside a sandbox; never on the world's import path.
UNTRUSTED_ROOTS_ENV = "CHAMBER_WORLD_UNTRUSTED_ROOTS"
DEFAULT_UNTRUSTED_ROOTS: tuple[str, ...] = ("/app", "/tmp", "/logs", "/var/tmp", "/dev/shm")

Configure = Callable[[], object]
Build = Callable[..., Any]


def env_bool(environ: MutableMapping[str, str], name: str, default: bool) -> bool:
    raw = environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


# --------------------------------------------------------------------------- sys.path


def untrusted_roots(environ: MutableMapping[str, str] | None = None) -> tuple[str, ...]:
    env = os.environ if environ is None else environ
    raw = env.get(UNTRUSTED_ROOTS_ENV)
    roots = [r for r in raw.split(":") if r] if raw is not None else list(DEFAULT_UNTRUSTED_ROOTS)
    artifacts = env.get("CHAMBER_ARTIFACTS_DIR")
    if artifacts:
        roots.append(artifacts)
    return tuple(os.path.normpath(r) for r in roots if r.startswith("/"))


def _under(path: str, roots: Sequence[str]) -> bool:
    norm = os.path.normpath(path)
    return any(norm == r or norm.startswith(r.rstrip("/") + "/") for r in roots)


def harden_sys_path(
    path: list[str] | None = None,
    *,
    cwd: str | None = None,
    environ: MutableMapping[str, str] | None = None,
) -> list[str]:
    """Drop `""` / `.` (the cwd) and agent-writable dirs from `path` in place; return them.

    Defense in depth: the host also launches the world with `PYTHONSAFEPATH=1`,
    `PYTHONNOUSERSITE=1`, cwd `/` and a PYTHONPATH of read-only dirs only.
    """
    entries = sys.path if path is None else path
    here = os.getcwd() if cwd is None else cwd
    roots = untrusted_roots(environ)
    dropped = []
    for entry in list(entries):
        resolved = os.path.join(here, entry) if not entry.startswith("/") else entry
        if entry in {"", "."} or _under(resolved, roots):
            dropped.append(entry)
            entries.remove(entry)
    return dropped


def check_chamber_origin(environ: MutableMapping[str, str] | None = None) -> None:
    """Refuse to run if Chamber (or this module) was imported from an agent-writable dir."""
    import chamber

    roots = untrusted_roots(environ)
    for origin in (getattr(chamber, "__file__", None), __file__):
        if origin and _under(origin, roots):
            raise SystemExit(f"chamber: refusing to run world code imported from {origin}")


# --------------------------------------------------------------------------- adapter


def load_adapter_class(path: str | None, environ: MutableMapping[str, str] | None = None) -> type:
    """The adapter class of a world entry (`chamber.spec.entry`) or a legacy `module:Class`.

    Task-local entries (`world/<path>.py:<Class>`) import from `$CHAMBER_TASK_WORLD_DIR`
    through a synthetic package; `sys.path` is never extended and the dir must not be
    agent-writable. `kit:` entries resolve against `$CHAMBER_ENGINE`'s manifest.
    """
    if not path:
        raise ValueError(
            "the world needs [metadata.chamber.world].entry (chamber/0.3: `pack:<pack>/<Class>`, "
            "`kit:<engine>/<Class>` or `world/<path>.py:<Class>`; chamber/0.2: `adapter = "
            f"'module:Class'`), got {path!r}"
        )
    from chamber.spec.entry import load_entry_class

    env = os.environ if environ is None else environ
    cls = load_entry_class(
        path,
        world_dir=env.get("CHAMBER_TASK_WORLD_DIR"),
        engine_id=env.get(ENGINE_ENV),
        untrusted=untrusted_roots(env),
    )
    if not hasattr(cls, "from_config"):
        raise TypeError(f"{path} is not a world adapter class (no `from_config` classmethod)")
    return cls


def manifest_default_adapter(engine_id: str | None) -> str | None:
    """`[locked] default_adapter` of an engine's manifest (stdlib only), if any."""
    if not engine_id:
        return None
    import tomllib

    from chamber.spec.engines import find_manifest

    path = find_manifest(engine_id)
    if path is None:
        return None
    value = tomllib.loads(path.read_text(encoding="utf-8")).get("locked", {}).get("default_adapter")
    return str(value) if value else None


def build_adapter(
    config: Any,
    *,
    seed: int,
    max_steps: int,
    blind: bool,
    artifacts_dir: str | None = None,
) -> Any:
    """Construct the adapter on a dedicated thread that also serves all its calls."""
    from chamber.sdk.world import SingleThreadAdapter

    cls = load_adapter_class(config.adapter)
    return SingleThreadAdapter(
        lambda: cls.from_config(
            config, seed=seed, max_steps=max_steps, blind=blind, artifacts_dir=artifacts_dir
        )
    )


def build_main_thread_adapter(
    config: Any,
    *,
    seed: int,
    max_steps: int,
    blind: bool,
    artifacts_dir: str | None = None,
) -> Any:
    """Construct the adapter on the calling (main) thread."""
    cls = load_adapter_class(config.adapter)
    return cls.from_config(
        config, seed=seed, max_steps=max_steps, blind=blind, artifacts_dir=artifacts_dir
    )


def adapter_diagnostics(adapter: Any) -> Any:
    inner = getattr(adapter, "adapter", adapter)
    diagnostics = getattr(inner, "diagnostics", None)
    if diagnostics is None:
        diagnostics = getattr(getattr(inner, "handle", None), "diagnostics", None)
    return diagnostics if diagnostics is not None else {}


# --------------------------------------------------------------------------- CLI


def _parser(prog: str) -> argparse.ArgumentParser:
    from chamber.sdk.track import effective_max_steps

    parser = argparse.ArgumentParser(prog=prog)
    parser.add_argument("--port", type=int, default=None, help="0 = OS-assigned port")
    parser.add_argument("--seed", type=int, default=int(os.environ.get("CHAMBER_SEED", "0")))
    parser.add_argument("--artifacts-dir", default=None)
    parser.add_argument(
        "--max-steps",
        type=int,
        # The active track's `max_steps` override (`$CHAMBER_TRACKS`) wins over the task's.
        default=effective_max_steps(int(os.environ.get("CHAMBER_MAX_STEPS", "300"))),
    )
    parser.add_argument(
        "--blind",
        action=argparse.BooleanOptionalAction,
        default=env_bool(os.environ, "CHAMBER_BLIND", True),
    )
    parser.add_argument(
        "--reset-budget", type=int, default=int(os.environ.get("CHAMBER_RESET_BUDGET", "0"))
    )
    return parser


def _knob_parser() -> argparse.ArgumentParser:
    """Preset knobs of `python -m chamber.runtime.world_main` (they live in world_command)."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--gl", action="append", default=None, dest="gl_backends")
    parser.add_argument("--main-thread", action="store_true", default=None)
    parser.add_argument("--exit-hard", action="store_true", default=None)
    parser.add_argument("--egl-fallback", action="store_true", default=None)
    parser.add_argument("--default-adapter", default=None)
    return parser


def preset_from_argv(
    argv: Sequence[str], environ: MutableMapping[str, str] | None = None
) -> tuple[WorldPreset, list[str]]:
    """The preset given by world_main's own knobs (then `$CHAMBER_WORLD_*`) and the rest."""
    env = os.environ if environ is None else environ
    knobs, rest = _knob_parser().parse_known_args(list(argv))
    gl = knobs.gl_backends or [g for g in env.get(GL_ENV, "none").split(",") if g.strip()]
    preset = WorldPreset(
        name=env.get(ENGINE_ENV, "world"),
        module=MODULE,
        gl_backends=tuple(g.strip() for g in gl) or ("none",),
        main_thread=bool(knobs.main_thread) or env_bool(env, MAIN_THREAD_ENV, False),
        exit_hard=bool(knobs.exit_hard) or env_bool(env, EXIT_HARD_ENV, False),
        default_adapter=knobs.default_adapter or env.get(DEFAULT_ADAPTER_ENV) or None,
        egl_fallback=bool(knobs.egl_fallback),
    )
    return preset, rest


# --------------------------------------------------------------------------- lifecycle


def configure_graphics(
    preset: WorldPreset, environ: MutableMapping[str, str] | None = None
) -> list[str]:
    """Run the preset's GL backends; named engine backends resolve against `$CHAMBER_ENGINE`."""
    from chamber.runtime.gl import resolve_backend

    env = os.environ if environ is None else environ
    engine_id = env.get(ENGINE_ENV) or preset.engine
    return [str(resolve_backend(name, engine_id)()) for name in preset.gl_backends]


def _reexec_with_osmesa(
    preset: WorldPreset, argv: Sequence[str], *, log_prefix: str = "chamber"
) -> None:
    from chamber.sdk.record import SECRET_ENV, process_secret

    env = dict(os.environ)
    secret = process_secret()
    if secret:
        env[SECRET_ENV] = secret  # execve resets dumpable; the new image claims it again.
    env |= {"MUJOCO_GL": "osmesa", "PYOPENGL_PLATFORM": "osmesa", FALLBACK_MARK: "1"}
    print(f"{log_prefix}: EGL world start failed; retrying with MUJOCO_GL=osmesa", file=sys.stderr)
    knobs = preset.argv() if preset.module == MODULE else []
    cmd = [sys.executable, "-m", preset.module, *knobs, *argv]
    os.execve(sys.executable, cmd, env)


def maybe_egl_fallback(
    preset: WorldPreset,
    argv: Sequence[str],
    *,
    log_prefix: str = "chamber",
    before_exec: Callable[[], object] | None = None,
) -> None:
    """After a failed world start: re-exec under OSMesa when `egl_fallback` applies.

    Applies when the preset declares `egl_fallback`, the GL backend was picked
    automatically (`CHAMBER_GL_AUTO=1`), EGL was the pick and this process is not
    already the fallback. Then it never returns (`before_exec` runs right before the
    exec, e.g. to restore a redirected stdout); otherwise it returns and the caller
    re-raises."""
    auto = os.environ.get("CHAMBER_GL_AUTO") == "1"
    egl = os.environ.get("MUJOCO_GL") == "egl"
    if not (preset.egl_fallback and egl and auto and not os.environ.get(FALLBACK_MARK)):
        return
    if before_exec is not None:
        before_exec()
    _reexec_with_osmesa(preset, argv, log_prefix=log_prefix)


def serve_world(
    argv: Sequence[str] | None,
    preset: WorldPreset,
    *,
    configure: Configure | None = None,
    build: Build | None = None,
) -> None:
    """Steps 1-5 above (without the hard exit); exceptions propagate."""
    harden_sys_path()
    from chamber.sdk.record import claim_process_secret

    claim_process_secret()  # Before any simulator code: pop the record secret, go non-dumpable.
    check_chamber_origin()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = _parser(f"python -m {preset.module}").parse_args(raw_argv)

    notes = configure() if configure is not None else configure_graphics(preset)

    from chamber.sdk.config import WorldConfig

    config = WorldConfig.from_env()
    if config.adapter is None:
        default = preset.default_adapter or manifest_default_adapter(
            os.environ.get(ENGINE_ENV) or preset.engine
        )
        if default:
            config = WorldConfig(**{**config.__dict__, "adapter": default})
    print(
        f"chamber: {preset.name} world adapter={config.adapter} gl={notes} "
        f"main_thread={preset.main_thread} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}",
        file=sys.stderr,
        flush=True,
    )
    if build is None:
        build = build_main_thread_adapter if preset.main_thread else build_adapter
    kwargs = {
        "seed": args.seed,
        "max_steps": args.max_steps,
        "blind": args.blind,
        "artifacts_dir": args.artifacts_dir,
    }
    try:
        adapter = build(config, **kwargs)
    except Exception:
        traceback.print_exc()
        maybe_egl_fallback(preset, raw_argv)
        raise
    print(
        f"chamber: {preset.name} engine ready {adapter_diagnostics(adapter)}",
        file=sys.stderr,
        flush=True,
    )

    from chamber.runtime import server
    from chamber.sdk.world import resolve_world_port

    serve = server.serve_main_thread if preset.main_thread else server.serve
    try:
        serve(
            adapter,
            port=resolve_world_port(args.port),
            reset_budget=args.reset_budget,
            default_seed=args.seed,
        )
    finally:
        close = getattr(adapter, "close", None)
        if close is not None:
            close()


def run(
    argv: Sequence[str] | None,
    preset: WorldPreset,
    *,
    configure: Configure | None = None,
    build: Build | None = None,
) -> int:
    """`serve_world`, with every error reported; return the exit code."""
    try:
        serve_world(argv, preset, configure=configure, build=build)
    except BaseException:  # noqa: BLE001 - reported, the caller exits with the code
        traceback.print_exc()
        return 1
    return 0


def main(
    argv: Sequence[str] | None = None,
    preset: WorldPreset | None = None,
    *,
    configure: Configure | None = None,
    build: Build | None = None,
) -> None:
    if preset is None:
        preset, rest = preset_from_argv(sys.argv[1:] if argv is None else argv)
        argv = rest
    if not preset.exit_hard:
        serve_world(argv, preset, configure=configure, build=build)
        return
    code = run(argv, preset, configure=configure, build=build)
    sys.stdout.flush()
    sys.stderr.flush()
    # Never return into the simulator's atexit handlers (IsaacLab's close() hangs).
    os._exit(code)


__all__ = [
    "DEFAULT_UNTRUSTED_ROOTS",
    "MODULE",
    "WorldPreset",
    "adapter_diagnostics",
    "build_adapter",
    "build_main_thread_adapter",
    "check_chamber_origin",
    "configure_graphics",
    "env_bool",
    "harden_sys_path",
    "load_adapter_class",
    "main",
    "manifest_default_adapter",
    "maybe_egl_fallback",
    "preset_from_argv",
    "run",
    "serve_world",
]


if __name__ == "__main__":
    main()
