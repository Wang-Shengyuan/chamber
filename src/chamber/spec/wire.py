"""The host <-> sandbox wire contract: addresses, env names, paths and world_main knobs.

One leaf module (stdlib only, no Chamber imports) that every layer reads its shared
constants from: the lowering (`chamber.spec.runtime_spec`), the SDK and the world process
(`chamber.sdk`, `chamber.runtime`), the sandbox backends (`chamber.environments`) and the
host agents (`chamber.agents`). Changing a value here changes what runs in every sandbox
(and, for the values the lowering writes into the `RuntimeSpec`, every `engine_lock`).
"""

from dataclasses import dataclass

# --------------------------------------------------------------------------- world server

WORLD_HOST = "127.0.0.1"  # The world always listens on loopback (shares main's netns).
DEFAULT_WORLD_PORT = 8765
MCP_PROXY_CMD = "chamber-mcp-stdio"  # The agent-side stdio MCP proxy (`chamber.runtime.mcp`).
HOLD_TOOL = "hold"

# --------------------------------------------------------------------------- artifacts

DEFAULT_ARTIFACTS_DIR = "/logs/artifacts"
EPISODE_RECORD_NAME = "episode_record.json"
# Opt-in full-step recording (`chamber.runtime.recording`) into `<artifacts>/trajectory/`.
RECORD_STEPS_ENV = "CHAMBER_RECORD_STEPS"
TRAJECTORY_DIR_NAME = "trajectory"
# The per-trial HMAC key of the trusted episode record (`chamber.sdk.record`).
SECRET_ENV = "CHAMBER_RECORD_SECRET"
# The ordered `verify.stages` reward keys (`,`-separated), set for the verifier only when
# the task declares stages, so graders read them instead of hard-coding the list.
STAGES_ENV = "CHAMBER_VERIFY_STAGES"

# --------------------------------------------------------------------------- agent tracks

TRACK_ENV = "CHAMBER_TRACK"  # The active track, injected into the world process only.
TRACKS_ENV = "CHAMBER_TRACKS"  # Per-track limits (JSON), part of the locked RuntimeSpec.
TRACKS = ("coding", "vlm", "policy", "oracle")
DEFAULT_TRACK = "coding"

# --------------------------------------------------------------------------- world process

ENGINE_ENV = "CHAMBER_ENGINE"  # The task's engine id (`name@version[+flavor]`).
ENGINE_PATH_ENV = "CHAMBER_ENGINE_PATH"  # Extra engine-manifest dirs (`:`-separated).
WORLD_CONFIG_ENV = "CHAMBER_WORLD_CONFIG"  # The lowered world config (JSON).
TASK_WORLD_DIR_ENV = "CHAMBER_TASK_WORLD_DIR"
# Where a `task_world` engine sees the task's `world/` dir (read-only).
TASK_WORLD_DIR = "/chamber/task/world"

WORLD_MAIN_MODULE = "chamber.runtime.world_main"
WORLD_MAIN_COMMAND: tuple[str, ...] = ("python", "-m", WORLD_MAIN_MODULE)
# `$CHAMBER_WORLD_*` flags world_main reads when no explicit preset / CLI knob is given.
GL_ENV = "CHAMBER_WORLD_GL"
MAIN_THREAD_ENV = "CHAMBER_WORLD_MAIN_THREAD"
EXIT_HARD_ENV = "CHAMBER_WORLD_EXIT_HARD"
DEFAULT_ADAPTER_ENV = "CHAMBER_WORLD_DEFAULT_ADAPTER"


@dataclass(frozen=True)
class WorldPreset:
    """How one engine's world process starts (the manifest's world knobs).

    `argv()` is the exact `world_main` command-line form of the knobs, which is how a
    manifest without an explicit `world_command` locks them (`chamber.spec.engines`).
    """

    name: str = "world"
    module: str = WORLD_MAIN_MODULE  # Re-executed (`python -m <module>`) on the EGL fallback.
    gl_backends: tuple[str, ...] = ("none",)
    main_thread: bool = False
    exit_hard: bool = False
    default_adapter: str | None = None
    egl_fallback: bool = False
    # The engine whose manifest names extra GL backends (`[graphics]`) when the process has
    # no `$CHAMBER_ENGINE`. Never a knob: not part of `argv()`, so never in a lock.
    engine: str | None = None

    def argv(self) -> list[str]:
        """This preset as `world_main` knobs (how a manifest's world knobs enter world_command)."""
        out: list[str] = []
        for backend in self.gl_backends:
            out += ["--gl", backend]
        if self.main_thread:
            out.append("--main-thread")
        if self.exit_hard:
            out.append("--exit-hard")
        if self.egl_fallback:
            out.append("--egl-fallback")
        if self.default_adapter:
            out += ["--default-adapter", self.default_adapter]
        return out


__all__ = [
    "DEFAULT_ADAPTER_ENV",
    "DEFAULT_ARTIFACTS_DIR",
    "DEFAULT_TRACK",
    "DEFAULT_WORLD_PORT",
    "ENGINE_ENV",
    "ENGINE_PATH_ENV",
    "EPISODE_RECORD_NAME",
    "EXIT_HARD_ENV",
    "GL_ENV",
    "HOLD_TOOL",
    "MAIN_THREAD_ENV",
    "MCP_PROXY_CMD",
    "RECORD_STEPS_ENV",
    "SECRET_ENV",
    "STAGES_ENV",
    "TASK_WORLD_DIR",
    "TASK_WORLD_DIR_ENV",
    "TRACKS",
    "TRACKS_ENV",
    "TRACK_ENV",
    "TRAJECTORY_DIR_NAME",
    "WORLD_CONFIG_ENV",
    "WORLD_HOST",
    "WORLD_MAIN_COMMAND",
    "WORLD_MAIN_MODULE",
    "WorldPreset",
]
