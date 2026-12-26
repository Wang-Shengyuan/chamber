"""World-side agent-track policy: which tools the active track may call (stdlib only).

The host decides the track of a trial (`chamber run --agent ...` -> `coding`,
`vlm`, `policy` or `oracle`) and injects it as `$CHAMBER_TRACK` into the
world process's own environment only (never into `main`, where agent code
runs). The task's per-track config (`[metadata.chamber.world.tracks.<name>]`)
reaches the world as `$CHAMBER_TRACKS` (JSON, part of the locked RuntimeSpec).

`WorldServer` enforces the active track's `tools` allowlist (HTTP 403, the
adapter never runs) and every entrypoint applies its optional `max_steps`
override. The track and the sorted set of tools actually executed are stamped
into the HMAC-signed `EpisodeRecord` (`track`, `used_tools`).
"""

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from chamber.spec.wire import DEFAULT_TRACK, TRACK_ENV, TRACKS, TRACKS_ENV


class TrackConfigError(ValueError):
    """`$CHAMBER_TRACK` / `$CHAMBER_TRACKS` are malformed."""


@dataclass(frozen=True)
class TrackPolicy:
    """The active track and its limits; `tools=None` allows every world tool."""

    track: str = DEFAULT_TRACK
    tools: frozenset[str] | None = None
    max_steps: int | None = None

    def allows(self, tool: str) -> bool:
        return self.tools is None or tool in self.tools

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "TrackPolicy":
        env = os.environ if environ is None else environ
        track = (env.get(TRACK_ENV) or DEFAULT_TRACK).strip()
        if track not in TRACKS:
            raise TrackConfigError(f"{TRACK_ENV}={track!r} is not one of {list(TRACKS)}")
        tracks = parse_tracks(env.get(TRACKS_ENV))
        return cls.from_tracks(track, tracks)

    @classmethod
    def from_tracks(cls, track: str, tracks: Mapping[str, Any]) -> "TrackPolicy":
        cfg = tracks.get(track) or {}
        tools = cfg.get("tools")
        max_steps = cfg.get("max_steps")
        return cls(
            track=track,
            tools=None if tools is None else frozenset(str(t) for t in tools),
            max_steps=None if max_steps is None else int(max_steps),
        )


def parse_tracks(raw: str | None) -> dict[str, dict[str, Any]]:
    """`$CHAMBER_TRACKS` JSON -> `{track: {"tools": [...]|None, "max_steps": int|None}}`."""
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise TrackConfigError(f"{TRACKS_ENV} is not valid JSON: {exc}") from None
    if not isinstance(data, dict) or not all(isinstance(v, dict) for v in data.values()):
        raise TrackConfigError(f"{TRACKS_ENV} must be a JSON object of objects")
    return data


def effective_max_steps(default: int, environ: Mapping[str, str] | None = None) -> int:
    """The active track's `max_steps` override, else `default` (entrypoint argparse default)."""
    override = TrackPolicy.from_env(environ).max_steps
    return default if override is None else override


@dataclass
class TrackSession:
    """Per-world-process track state: the policy plus the tools actually executed."""

    policy: TrackPolicy = field(default_factory=TrackPolicy)
    used: set[str] = field(default_factory=set)

    def record_use(self, tool: str) -> None:
        self.used.add(tool)

    @property
    def used_tools(self) -> list[str]:
        return sorted(self.used)


_session: TrackSession | None = None


def current_session() -> TrackSession:
    """The world process's session (created from the environment on first use)."""
    global _session
    if _session is None:
        _session = TrackSession(TrackPolicy.from_env())
    return _session


def install_session(session: TrackSession) -> TrackSession:
    """Make `session` the one `write_episode_record` stamps (the server calls this)."""
    global _session
    _session = session
    return session


def reset_session() -> None:
    """Forget the session (tests)."""
    global _session
    _session = None


__all__ = [
    "DEFAULT_TRACK",
    "TRACKS",
    "TRACKS_ENV",
    "TRACK_ENV",
    "TrackConfigError",
    "TrackPolicy",
    "TrackSession",
    "current_session",
    "effective_max_steps",
    "install_session",
    "parse_tracks",
    "reset_session",
]
