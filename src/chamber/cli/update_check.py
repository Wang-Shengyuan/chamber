"""Non-intrusive, 24h-cached CLI update check against GitHub Releases."""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import TextIO

from chamber import __version__
from chamber.registry import CACHE_DIR_ENV

NO_UPDATE_CHECK_ENV = "CHAMBER_NO_UPDATE_CHECK"
LATEST_RELEASE_URL = "https://api.github.com/repos/tsinghua-fib-lab/chamber/releases/latest"
RELEASE_TAG_URL_BASE = "https://github.com/tsinghua-fib-lab/chamber/releases/tag"
CHECK_INTERVAL_S = 24 * 3600
HTTP_TIMEOUT_S = 1.0


def _parse_version(raw: str) -> tuple[int, ...] | None:
    match = re.fullmatch(r"v?(\d+(?:\.\d+)*)", raw.strip())
    if not match:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def is_newer(latest: str, current: str) -> bool:
    """Return True iff `latest` is a strictly newer numeric release tag than `current`."""
    lv, cv = _parse_version(latest), _parse_version(current)
    if lv is None or cv is None:
        return False
    width = max(len(lv), len(cv))
    return lv + (0,) * (width - len(lv)) > cv + (0,) * (width - len(cv))


def _cache_file(environ: dict[str, str] | os._Environ[str]) -> Path:
    root = environ.get(CACHE_DIR_ENV) or str(Path.home() / ".cache" / "chamber")
    return Path(root) / "update_check.json"


def _should_skip(environ: dict[str, str] | os._Environ[str], stream: TextIO) -> bool:
    flag = environ.get(NO_UPDATE_CHECK_ENV, "").strip().lower()
    if flag in ("1", "true", "yes", "on"):
        return True
    if environ.get("CI") or environ.get("PYTEST_CURRENT_TEST"):
        return True
    try:
        return not stream.isatty()
    except Exception:
        return True


def _fetch_latest_tag(url: str = LATEST_RELEASE_URL) -> str | None:
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/vnd.github+json", "User-Agent": f"chamber/{__version__}"},
    )
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as resp:
        data = json.loads(resp.read())
    tag = data.get("tag_name")
    return tag if isinstance(tag, str) and tag.strip() else None


def maybe_notify_update(
    *,
    current: str = __version__,
    environ: dict[str, str] | os._Environ[str] | None = None,
    stream: TextIO | None = None,
    now: float | None = None,
    url: str = LATEST_RELEASE_URL,
) -> bool:
    """Check at most once per 24h for a newer Chamber release and print a 1-line notice.

    Never raises and silently skips offline environments, CI, pytest, non-TTY streams,
    or when `CHAMBER_NO_UPDATE_CHECK=1`.
    """
    env = os.environ if environ is None else environ
    out = sys.stderr if stream is None else stream
    if _should_skip(env, out):
        return False

    ts = time.time() if now is None else now
    cache = _cache_file(env)
    latest: str | None = None
    try:
        if cache.is_file():
            state = json.loads(cache.read_text(encoding="utf-8"))
            checked_at = float(state.get("checked_at", 0.0))
            if ts - checked_at < CHECK_INTERVAL_S:
                cached = state.get("latest")
                latest = cached if isinstance(cached, str) else None
            else:
                latest = _fetch_latest_tag(url)
                cache.write_text(json.dumps({"checked_at": ts, "latest": latest}), encoding="utf-8")
        else:
            latest = _fetch_latest_tag(url)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({"checked_at": ts, "latest": latest}), encoding="utf-8")
    except Exception:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({"checked_at": ts, "latest": None}), encoding="utf-8")
        except Exception:
            pass
        return False

    if latest and is_newer(latest, current):
        ver = latest if latest.startswith("v") else f"v{latest}"
        out.write(
            f"\nNotice: Chamber {ver} is available (current: v{current}).\n"
            "  Upgrade: uv tool upgrade chamber-framework\n"
            f"  What's new: {RELEASE_TAG_URL_BASE}/{ver}\n"
        )
        return True
    return False
