"""The trusted episode record: per-trial HMAC-SHA256 signing of `episode_record.json`.

The agent can write `/logs/artifacts`, so the verifier must not trust a bare
`episode_record.json`. Each trial gets a random secret that only the world
process and the separate verifier see:

* The host side (`BwrapEnvironment`, `ChamberDockerEnvironment`) creates
  `<trial_dir>/.chamber_record_secret` (mode 0600, outside every sandbox mount)
  for the agent environment and reads the same file for the separate verifier
  (Harbor hands both the same `trial_paths`).
* It reaches the world only as `$CHAMBER_RECORD_SECRET` in the world's own
  environment (never argv, never `main` / the agent's exec env). The world
  calls `claim_process_secret()` at startup, which pops it from `os.environ`
  and marks the process non-dumpable so same-uid code cannot read it from
  `/proc/<pid>/environ` or `/proc/<pid>/mem`.
* `write_signed_record` writes the record and `episode_record.sig`
  (`hmac-sha256:<hex>` over the exact bytes written).
* The verifier's `load_verified_record` rejects a missing signature, any
  modified byte, a wrong key and invalid JSON.

Engines and verifier images need no extra dependency: this module imports only
the standard library (and the stdlib-only `chamber.spec.wire`). Task `verify/checks.py`
files carry a copy of `load_verified_record` for verifier images without Chamber installed.
"""

import contextlib
import hashlib
import hmac
import json
import os
import secrets
import sys
import tempfile
from collections.abc import Collection, Mapping, MutableMapping
from pathlib import Path
from typing import Any

from chamber.spec.wire import EPISODE_RECORD_NAME, SECRET_ENV, TRACKS_ENV

SECRET_FILE_NAME = ".chamber_record_secret"
RECORD_NAME = EPISODE_RECORD_NAME
SIGNATURE_NAME = "episode_record.sig"
SIGNATURE_PREFIX = "hmac-sha256:"

_PR_SET_DUMPABLE = 4
_process_secret: str | None = None


def sign_record_bytes(payload: bytes, secret: str) -> str:
    """`hmac-sha256:<hex>` of `payload` under `secret`."""
    if not secret:
        raise ValueError("an empty record secret cannot sign anything")
    digest = hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()
    return SIGNATURE_PREFIX + digest


def _atomic_write(directory: Path, name: str, data: bytes) -> Path:
    # mkstemp: O_EXCL on a random name, so a planted symlink is never followed.
    fd, tmp = tempfile.mkstemp(dir=directory, prefix=f".{name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.chmod(tmp, 0o644)
        os.replace(tmp, directory / name)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
    return directory / name


def write_signed_record(artifacts_dir: Path, payload_bytes: bytes, secret: str | None) -> Path:
    """Write `episode_record.json` and, with a secret, its `episode_record.sig`.

    Without a secret any stale signature is removed, so an unsigned record is
    never paired with an old signature.
    """
    directory = Path(artifacts_dir)
    directory.mkdir(parents=True, exist_ok=True)
    sig_path = directory / SIGNATURE_NAME
    if secret:
        signature = sign_record_bytes(payload_bytes, secret)
        # Signature first: a crash between the two writes leaves a mismatch (graded 0).
        _atomic_write(directory, SIGNATURE_NAME, (signature + "\n").encode())
    else:
        with contextlib.suppress(FileNotFoundError):
            sig_path.unlink()
    return _atomic_write(directory, RECORD_NAME, payload_bytes)


def track_violation(
    record: Mapping[str, Any],
    *,
    expected_track: str | Collection[str] | None = None,
    allowed_tools: Collection[str] | None = None,
    tracks: Mapping[str, Any] | None = None,
) -> str | None:
    """Why a signed record breaks the track rules, or None.

    * `expected_track`: the record's `track` must be (one of) it.
    * `allowed_tools`: every tool in `used_tools` must be in it.
    * `tracks`: the task's declared per-track limits (`$CHAMBER_TRACKS`); the
      record's `used_tools` must fit its own track's `tools` allowlist.
    """
    track = record.get("track")
    used = record.get("used_tools")
    used = [str(t) for t in used] if isinstance(used, list) else []
    if expected_track is not None:
        wanted = {expected_track} if isinstance(expected_track, str) else set(expected_track)
        if track not in wanted:
            return f"track {track!r} is not the expected {sorted(wanted)}"
    if allowed_tools is not None:
        extra = sorted(set(used) - set(allowed_tools))
        if extra:
            return f"used tool(s) {extra} outside the allowed {sorted(allowed_tools)}"
    declared = (tracks or {}).get(track) if isinstance(track, str) else None
    tools = declared.get("tools") if isinstance(declared, Mapping) else None
    if tools is not None:
        extra = sorted(set(used) - set(tools))
        if extra:
            return f"used tool(s) {extra} not allowed on the {track!r} track"
    return None


def _env_tracks() -> dict[str, Any] | None:
    raw = os.environ.get(TRACKS_ENV)
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def load_verified_record(
    artifacts_dir: Path,
    *,
    secret: str | None = None,
    require_signature: bool = True,
    expected_track: str | Collection[str] | None = None,
    allowed_tools: Collection[str] | None = None,
    tracks: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """`(record, "ok")` for an authentic record, else `(None, reason)` (grade 0).

    Track checks (`track_violation`) run on the authenticated record; `tracks`
    defaults to the task's `$CHAMBER_TRACKS` from the verifier environment.
    """
    directory = Path(artifacts_dir)
    secret = secret or os.environ.get(SECRET_ENV) or None
    record_path = directory / RECORD_NAME
    if not record_path.is_file():
        return None, f"no {RECORD_NAME}: finish() was never called"
    raw = record_path.read_bytes()
    if require_signature:
        if not secret:
            return None, f"no {SECRET_ENV} in the verifier: cannot authenticate"
        sig_path = directory / SIGNATURE_NAME
        if not sig_path.is_file():
            return None, f"{SIGNATURE_NAME} missing: unsigned record rejected"
        actual = sig_path.read_bytes().strip()
        expected = sign_record_bytes(raw, secret).encode()
        if not hmac.compare_digest(actual, expected):
            return None, f"{SIGNATURE_NAME} mismatch: tampered or signed with another key"
    try:
        record = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"{RECORD_NAME} is not valid JSON: {exc}"
    if not isinstance(record, dict):
        return None, f"{RECORD_NAME} is not a JSON object"
    violation = track_violation(
        record,
        expected_track=expected_track,
        allowed_tools=allowed_tools,
        tracks=_env_tracks() if tracks is None else tracks,
    )
    if violation is not None:
        return None, f"track violation: {violation}"
    return record, "ok"


# --------------------------------------------------------------------------- world side


def _make_non_dumpable() -> bool:
    """`prctl(PR_SET_DUMPABLE, 0)`: hide /proc/<pid>/{environ,mem} from same-uid code."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        return libc.prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0) == 0
    except (OSError, AttributeError):
        return False


def claim_process_secret(environ: MutableMapping[str, str] | None = None) -> str | None:
    """Take `$CHAMBER_RECORD_SECRET` out of the environment (once) and keep it in memory.

    Call it first thing in a world process: children never inherit the secret,
    and the process is made non-dumpable before any agent code runs.
    """
    global _process_secret
    env = os.environ if environ is None else environ
    value = env.pop(SECRET_ENV, None)
    if value:
        _process_secret = value
        _make_non_dumpable()
    return _process_secret


def process_secret() -> str | None:
    """The claimed secret (claiming it now if it is still in the environment)."""
    return claim_process_secret()


def reset_process_secret() -> None:
    """Forget the claimed secret (tests)."""
    global _process_secret
    _process_secret = None


# --------------------------------------------------------------------------- host side


def trial_secret_path(trial_dir: Path) -> Path:
    return Path(trial_dir) / SECRET_FILE_NAME


def ensure_trial_secret(trial_dir: Path) -> str:
    """Create (or read back) the trial's secret file: 0600, owned by the host user."""
    path = trial_secret_path(trial_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        existing = read_trial_secret(trial_dir)
        if existing is None:
            raise RuntimeError(f"{path} exists but holds no secret") from None
        return existing
    value = secrets.token_hex(32)
    with os.fdopen(fd, "w") as fh:
        fh.write(value + "\n")
    return value


def read_trial_secret(trial_dir: Path) -> str | None:
    """The trial's secret, or None when the agent environment never created one."""
    path = trial_secret_path(trial_dir)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return None
    with os.fdopen(fd) as fh:
        value = fh.read().strip()
    return value or None


__all__ = [
    "RECORD_NAME",
    "SECRET_ENV",
    "SECRET_FILE_NAME",
    "SIGNATURE_NAME",
    "SIGNATURE_PREFIX",
    "TRACKS_ENV",
    "claim_process_secret",
    "ensure_trial_secret",
    "load_verified_record",
    "process_secret",
    "read_trial_secret",
    "reset_process_secret",
    "sign_record_bytes",
    "track_violation",
    "trial_secret_path",
    "write_signed_record",
]
