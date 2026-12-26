"""Offline tunnel CLI tests. Every path, including the default host key, stays in tmp_path."""

import json
import os
import stat
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric import ec, rsa
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from typer.testing import CliRunner

from chamber.cli import tunnel
from chamber.cli.main import app

KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIHFHV9iTHyqQra5RUY42nOPv8c5t/gVTO4D5PJQeB7u9"
OTHER = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIK03nkGCGp6b+FCubXa9VxXlGZZxEHQVU1kcAdf0kb1s"
NOW = datetime(2026, 12, 31, 23, 30, tzinfo=UTC)
ORIGINAL = (
    b"# unrelated \xff\r\n\n"
    b'command="echo chamber-tunnel:1234567890abcdef" ssh-rsa old user\r\n'
    b"ssh-ed25519 unrelated chamber-tunnel:1234567890abcdef expires=2027-01-01T00:00:00Z"
)
GRANT = ["grant", "--public-host", "sim.example", "--ssh-user", "runner", "--confirm-sshd"]


@pytest.fixture
def keys(tmp_path, monkeypatch):
    monkeypatch.setattr(tunnel, "_HOST_KEY", tmp_path / "host.pub")
    monkeypatch.setattr(tunnel, "_now", lambda: NOW)
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path / "authorized_keys"


def invoke(keys, *args, ok=True):
    result = CliRunner().invoke(app, ["tunnel", *args, "--authorized-keys", str(keys)])
    if ok:
        assert result.exit_code == 0, (result.output, result.exception)
        return json.loads(result.output)
    assert result.exit_code != 0 and isinstance(result.exception, SystemExit), result.exception
    return result.output


def grant(keys, key=KEY, *args, ok=True):
    return invoke(keys, *GRANT, "--pubkey", key, *args, ok=ok)


def test_exact_handoff_and_restrictions(keys, monkeypatch):
    monkeypatch.setattr(tunnel.secrets, "token_hex", lambda n: "ab" * n)
    tunnel._HOST_KEY.write_bytes(f"{KEY} host\n".encode())
    model = keys.with_name("model.pub")
    model.write_bytes(f"{OTHER} model@example\r\n".encode())
    result = invoke(
        keys,
        *GRANT,
        "--pubkey-file",
        str(model),
        "--ttl",
        "30m",
        "--port",
        "1024",
        "--port",
        "65535",
        "--local-port",
        "8900",
        "--ssh-port",
        "2222",
    )
    summary = {
        "id": "ab" * 8,
        "ports": [1024, 65535],
        "base_url": "http://127.0.0.1:1024/v1",
        "base_urls": ["http://127.0.0.1:1024/v1", "http://127.0.0.1:65535/v1"],
        "expires": "2027-01-01T00:00:00Z",
        "status": "active",
    }
    assert result == summary | {
        "public_host": "sim.example",
        "ssh_user": "runner",
        "ssh_port": 2222,
        "host_pubkey": KEY,
        "host_fingerprint": "SHA256:CgACRAtA7k+4NBhVhCZ80/l8pvOqTrorT4TMjWi5H/A",
        "ssh_command": (
            "ssh -N -T -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 "
            "-o ServerAliveCountMax=3 -F /dev/null -p 2222 "
            "-R 127.0.0.1:1024:127.0.0.1:8900 -R 127.0.0.1:65535:127.0.0.1:8900 "
            "runner@sim.example"
        ),
    }
    assert keys.read_text() == (
        'restrict,port-forwarding,command="/bin/false",'
        f'expiry-time="{(NOW + timedelta(minutes=30)).astimezone():%Y%m%d%H%M%S}",'
        'permitlisten="127.0.0.1:1024",permitlisten="localhost:1024",'
        'permitlisten="127.0.0.1:65535",permitlisten="localhost:65535" '
        f"{OTHER} chamber-tunnel:abababababababab expires=2027-01-01T00:00:00Z\n"
    )
    assert invoke(keys, "list") == [summary]
    assert invoke(keys, "revoke", "65535") == {"revoked": [summary["id"]]}
    assert keys.read_bytes() == b""


def test_openssh_89_local_expiry_and_legacy_utc_roundtrip(keys, monkeypatch):
    try:
        with monkeypatch.context() as tz:
            tz.setenv("TZ", "Asia/Kolkata")
            time.tzset()
            first = grant(keys, KEY, "--ttl", "30m")
            line = keys.read_bytes()
            assert b'expiry-time="20270101053000"' in line
            assert first["expires"] == "2027-01-01T00:00:00Z"
            legacy = line.replace(b"20270101053000", b"20270101000000Z")
            keys.write_bytes(legacy)
            second = grant(keys, OTHER, "--port", "19000")
            assert [g["id"] for g in invoke(keys, "list")] == [second["id"], first["id"]]
            tz.setattr(tunnel, "_now", lambda: NOW + timedelta(minutes=30))
            assert invoke(keys, "revoke", "--expired") == {"revoked": [first["id"]]}
            assert invoke(keys, "revoke", "19000") == {"revoked": [second["id"]]}
            assert not keys.read_bytes()
    finally:
        time.tzset()


def test_defaults(keys, tmp_path):
    result = CliRunner().invoke(app, ["tunnel", *GRANT, "--pubkey", KEY])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    path = tmp_path / ".ssh" / "authorized_keys"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert data["ports"] == [18000]
    assert data["expires"] == "2027-01-01T23:30:00Z"
    assert data["host_pubkey"] is data["host_fingerprint"] is None
    assert data["ssh_command"].endswith(
        "-p 22 -R 127.0.0.1:18000:127.0.0.1:8000 runner@sim.example"
    )


@pytest.mark.parametrize("curve", [ec.SECP256R1(), ec.SECP384R1(), ec.SECP521R1(), None])
def test_supported_wire_formats(keys, curve):
    private = ec.generate_private_key(curve) if curve else rsa.generate_private_key(65537, 2048)
    key = private.public_key().public_bytes(Encoding.OpenSSH, PublicFormat.OpenSSH).decode()
    grant(keys, key + " operator@example")
    assert key in keys.read_text() and "operator" not in keys.read_text()
    assert len(invoke(keys, "list")) == 1


@pytest.mark.parametrize(
    "value",
    [
        "",
        " ",
        KEY + "\n",
        KEY + "\n" + OTHER,
        KEY + "\r",
        KEY + "\x00",
        KEY + "\tcomment",
        KEY + "\x1b[1m",
        KEY + "\u2028",
        KEY + ' "x"',
        KEY + " 'x'",
        KEY + " ,pty",
        'command="/bin/sh" ' + KEY,
        "restrict,pty " + KEY,
        KEY + ",no-pty",
        KEY + "==",
        "ssh-ed25519 !!!!",
        "ssh-ed25519 A",
        "ssh-ed25519 AAAA",
        "ssh-ed25519 YQ==",
        KEY.replace("ssh-ed25519", "ssh-rsa"),
        KEY + "AAAA",
        "ssh-dss AAAA",
        KEY + " " * 8200,
    ],
)
def test_reject_injection_or_invalid_key_without_touching_file(keys, value):
    keys.write_bytes(ORIGINAL)
    grant(keys, value, ok=False)
    assert keys.read_bytes() == ORIGINAL


@pytest.mark.parametrize("ending", [b"\n\n", b"\n\r\n", b"\r", b"\n" + OTHER.encode(), b"\x00"])
def test_reject_multiline_file(keys, ending):
    model = keys.with_name("model.pub")
    model.write_bytes(KEY.encode() + ending)
    invoke(keys, *GRANT, "--pubkey-file", str(model), ok=False)
    assert not keys.exists()


@pytest.mark.parametrize(
    "args",
    [
        ["--port", "1023"],
        ["--port", "65536"],
        ["--port", "1024", "--port", "1024"],
        ["--local-port", "0"],
        ["--ssh-port", "65536"],
        ["--ttl", "0h"],
        ["--ttl", "-1h"],
        ["--ttl", "1hr"],
        ["--ttl", "9999999999d"],
        ["--ssh-user", "bad;whoami"],
        ["--ssh-user", "-oProxyCommand=x"],
        ["--public-host", "$(id)"],
        ["--public-host", "-x"],
        ["--public-host", "host\n"],
        ["--pubkey-file", "unused"],
        ["--no-confirm-sshd"],
    ],
)
def test_invalid_grant_args(keys, args):
    grant(keys, KEY, *args, ok=False)
    assert not keys.exists()


def test_missing_key_or_invalid_host_key(keys):
    invoke(keys, *GRANT, ok=False)
    bad = keys.with_name("bad.pub")
    bad.write_bytes(KEY.encode() + b"\n\n")
    grant(keys, KEY, "--host-pubkey-file", str(bad), ok=False)
    assert not keys.exists()


@pytest.mark.parametrize("by_port", [False, True])
def test_atomic_roundtrip_preserves_unrelated_bytes(keys, by_port):
    keys.write_bytes(ORIGINAL)
    keys.chmod(0o644)
    before = keys.stat()
    first = grant(keys)
    assert keys.stat().st_ino != before.st_ino
    assert stat.S_IMODE(keys.stat().st_mode) == 0o600
    second = grant(keys, OTHER, "--port", "19000")
    assert keys.read_bytes().endswith(ORIGINAL)
    assert [g["id"] for g in invoke(keys, "list")] == [second["id"], first["id"]]
    target = "18000" if by_port else first["id"]
    assert invoke(keys, "revoke", target) == {"revoked": [first["id"]]}
    assert invoke(keys, "revoke", target) == {"revoked": []}
    assert invoke(keys, "revoke", "--all") == {"revoked": [second["id"]]}
    assert keys.read_bytes() == ORIGINAL
    assert stat.S_IMODE(keys.stat().st_mode) == 0o600


def test_only_canonical_lines_are_managed(keys):
    grant(keys)
    line = keys.read_bytes()
    untouched = (
        b"# "
        + line
        + line.replace(b"restrict,", b"")
        + line.replace(b"localhost", b"other")
        + line.replace(b"expires=2027", b"expires=2028")
        + line.replace(KEY.encode(), b"ssh-rsa X")
        + line.replace(b"restrict", b"\xffrestrict")
        + b"user\x0b"
        + line
    )
    keys.write_bytes(untouched)
    assert invoke(keys, "list") == []
    assert invoke(keys, "revoke", "--all") == {"revoked": []}
    assert keys.read_bytes() == untouched


def test_conflict_and_explicit_replacement(keys):
    keys.write_bytes(ORIGINAL)
    old = grant(keys, KEY, "--port", "17000", "--port", "18000")
    before = keys.read_bytes()
    assert old["id"] in grant(keys, OTHER, ok=False)
    assert old["id"] in grant(keys, KEY, "--port", "19000", ok=False)
    assert keys.read_bytes() == before
    new = grant(keys, OTHER, "--replace")
    assert [g["id"] for g in invoke(keys, "list")] == [new["id"]]
    assert keys.read_bytes().endswith(ORIGINAL)


def test_never_replace_unmanaged_duplicate_key(keys):
    original = f'command="unrelated task" {KEY} user\n'.encode()
    keys.write_bytes(original)
    assert "outside Chamber" in grant(keys, KEY, "--replace", ok=False)
    assert keys.read_bytes() == original


def test_expiry_reuse_and_prune(keys, monkeypatch):
    old = grant(keys, KEY, "--ttl", "6h")
    monkeypatch.setattr(tunnel, "_now", lambda: NOW + timedelta(hours=6))
    new = grant(keys, OTHER)
    assert [g["status"] for g in invoke(keys, "list")] == ["active", "expired"]
    assert invoke(keys, "revoke", "--expired") == {"revoked": [old["id"]]}
    assert [g["id"] for g in invoke(keys, "list")] == [new["id"]]


@pytest.mark.parametrize("args", [[], ["--all", "--expired"], ["18000", "--all"]])
def test_revoke_requires_one_selector(keys, args):
    grant(keys)
    before = keys.read_bytes()
    invoke(keys, "revoke", *args, ok=False)
    assert keys.read_bytes() == before


def test_missing_file_is_read_only_for_list_and_revoke(keys):
    path = keys / "missing"
    assert invoke(path, "list") == []
    assert invoke(path, "revoke", "--all") == {"revoked": []}
    assert not keys.exists()


@pytest.mark.parametrize("failure", ["replace", "fsync"])
def test_atomic_failure_cleans_temp_and_keeps_original(keys, monkeypatch, failure):
    keys.write_bytes(ORIGINAL)

    def broken(*args, **kwargs):
        raise OSError("simulated failure")

    monkeypatch.setattr(os, failure, broken)
    assert "simulated failure" in grant(keys, ok=False)
    assert keys.read_bytes() == ORIGINAL
    assert list(keys.parent.iterdir()) == [keys]


def test_concurrent_external_edit_is_not_overwritten(keys, monkeypatch):
    keys.write_bytes(ORIGINAL)
    monkeypatch.setattr(os, "fsync", lambda _: keys.write_bytes(b"edited"))
    assert "changed" in grant(keys, ok=False)
    assert keys.read_bytes() == b"edited"
    assert list(keys.parent.iterdir()) == [keys]


@pytest.mark.parametrize("unsafe", ["symlink", "hardlink", "directory", "permissions"])
def test_unsafe_targets(keys: Path, unsafe):
    target = keys.with_name("other")
    target.write_bytes(ORIGINAL)
    if unsafe == "symlink":
        keys.symlink_to(target)
    elif unsafe == "hardlink":
        keys.hardlink_to(target)
    elif unsafe == "directory":
        keys.mkdir()
    else:
        keys.write_bytes(ORIGINAL)
        keys.chmod(0o666)
    grant(keys, ok=False)
    assert target.read_bytes() == ORIGINAL
