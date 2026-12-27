"""Tests for the non-intrusive 24h-cached CLI update check."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

from chamber.cli.update_check import CHECK_INTERVAL_S, is_newer, maybe_notify_update


class _TtyStringIO(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_is_newer_parses_tags() -> None:
    assert is_newer("v0.2.0", "0.1.0")
    assert is_newer("0.1.1", "0.1.0")
    assert not is_newer("v0.1.0", "0.1.0")
    assert not is_newer("v0.0.9", "0.1.0")
    assert not is_newer("nightly", "0.1.0")


def test_skips_non_tty_ci_and_opt_out(tmp_path: Path) -> None:
    buf = io.StringIO()
    with patch("chamber.cli.update_check._fetch_latest_tag") as fetch:
        assert not maybe_notify_update(
            current="0.1.0", environ={"CHAMBER_CACHE_DIR": str(tmp_path)}, stream=buf
        )
        assert not maybe_notify_update(
            current="0.1.0",
            environ={"CHAMBER_CACHE_DIR": str(tmp_path), "CHAMBER_NO_UPDATE_CHECK": "1"},
            stream=_TtyStringIO(),
        )
        assert not maybe_notify_update(
            current="0.1.0",
            environ={"CHAMBER_CACHE_DIR": str(tmp_path), "CI": "true"},
            stream=_TtyStringIO(),
        )
        fetch.assert_not_called()


def test_notifies_and_caches_for_24h(tmp_path: Path) -> None:
    env = {"CHAMBER_CACHE_DIR": str(tmp_path)}
    out1 = _TtyStringIO()
    with patch("chamber.cli.update_check._fetch_latest_tag", return_value="v0.2.0") as fetch:
        assert maybe_notify_update(current="0.1.0", environ=env, stream=out1, now=1000.0)
        assert "v0.2.0" in out1.getvalue()
        assert "uv tool upgrade chamber-framework" in out1.getvalue()
        assert "https://github.com/tsinghua-fib-lab/chamber/releases/tag/v0.2.0" in out1.getvalue()
        assert fetch.call_count == 1

        # Second call within 24h uses cache without hitting network.
        out2 = _TtyStringIO()
        assert maybe_notify_update(
            current="0.1.0", environ=env, stream=out2, now=1000.0 + CHECK_INTERVAL_S - 10
        )
        assert "v0.2.0" in out2.getvalue()
        assert fetch.call_count == 1

        # After 24h it refreshes.
        out3 = _TtyStringIO()
        assert maybe_notify_update(
            current="0.1.0", environ=env, stream=out3, now=1000.0 + CHECK_INTERVAL_S + 10
        )
        assert fetch.call_count == 2


def test_offline_error_is_silent_and_throttled(tmp_path: Path) -> None:
    env = {"CHAMBER_CACHE_DIR": str(tmp_path)}
    out = _TtyStringIO()
    with patch("chamber.cli.update_check._fetch_latest_tag", side_effect=OSError("offline")):
        assert not maybe_notify_update(current="0.1.0", environ=env, stream=out, now=2000.0)
        assert out.getvalue() == ""
    cached = json.loads((tmp_path / "update_check.json").read_text(encoding="utf-8"))
    assert cached["checked_at"] == 2000.0
    assert cached["latest"] is None
