"""Local authorized_keys management for a dedicated reverse-forwarding account."""

import base64
import hashlib
import io
import json
import os
import re
import secrets
import shlex
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated

import typer

from chamber.cli.common import fail

tunnel_app = typer.Typer(help="Manage restricted SSH reverse tunnels.", no_args_is_help=True)
_DEFAULT_KEYS = Path("~/.ssh/authorized_keys")
_HOST_KEY = Path("/etc/ssh/ssh_host_ed25519_key.pub")
_PREFIX = 'restrict,port-forwarding,command="/bin/false"'
_KEY = re.compile(
    r"(ssh-ed25519|ecdsa-sha2-nistp(?:256|384|521)|ssh-rsa) +"
    r"([A-Za-z0-9+/]+={0,2})(?: [\w.@+ /:-]*)?",
    re.ASCII,
)
_TIME = "%Y-%m-%dT%H:%M:%SZ"


def _now() -> datetime:
    return datetime.now(UTC).replace(microsecond=0)


def _public_key(value: str) -> str:
    """Accept exactly one plain key. Drop comments and require canonical wire encoding."""
    from cryptography.exceptions import UnsupportedAlgorithm
    from cryptography.hazmat.primitives.serialization import (
        Encoding,
        PublicFormat,
        load_ssh_public_key,
    )

    match = _KEY.fullmatch(value) if len(value) <= 8192 else None
    if not match:
        raise ValueError("Expected a single plain OpenSSH public key without options.")
    key = " ".join(match.groups())
    try:
        parsed = load_ssh_public_key(key.encode())
    except (ValueError, UnsupportedAlgorithm):
        raise ValueError("Invalid OpenSSH public key.") from None
    if parsed.public_bytes(Encoding.OpenSSH, PublicFormat.OpenSSH) != key.encode():
        raise ValueError("Non-canonical OpenSSH public key.")
    return key


def _key_file(path: Path) -> str:
    # A .pub file may have one terminating LF or CRLF. Do not normalize embedded CRs.
    with path.expanduser().open("rb") as source:
        raw = source.read(8195)
    ending = b"\r\n" if raw.endswith(b"\r\n") else b"\n"
    return _public_key(raw.removesuffix(ending).decode("ascii"))


def _expires(ttl: str, now: datetime) -> datetime:
    match = re.fullmatch(r"([1-9][0-9]{0,9})([mhd])", ttl)
    if not match:
        raise ValueError("Use a positive --ttl such as 30m, 6h or 1d.")
    try:
        return now + timedelta(minutes=int(match[1]) * {"m": 1, "h": 60, "d": 1440}[match[2]])
    except OverflowError:
        raise ValueError("--ttl is too large.") from None


@dataclass(frozen=True)
class _Grant:
    id: str
    key: str
    ports: tuple[int, ...]
    expires: datetime

    def line(self, *, legacy_utc: bool = False) -> bytes:
        # OpenSSH 8.9 reads the server's local wall clock. Keep the tag in UTC.
        expiry = (
            self.expires.strftime("%Y%m%d%H%M%SZ")
            if legacy_utc
            else self.expires.astimezone().strftime("%Y%m%d%H%M%S")
        )
        options = _PREFIX + f',expiry-time="{expiry}"'
        for port in self.ports:
            options += f',permitlisten="127.0.0.1:{port}",permitlisten="localhost:{port}"'
        tag = f"chamber-tunnel:{self.id} expires={self.expires.strftime(_TIME)}"
        return f"{options} {self.key} {tag}".encode()

    def summary(self, now: datetime) -> dict:
        urls = [f"http://127.0.0.1:{p}/v1" for p in self.ports]
        return {
            "id": self.id,
            "ports": self.ports,
            "base_url": urls[0],
            "base_urls": urls,
            "expires": self.expires.strftime(_TIME),
            "status": "expired" if self.expires <= now else "active",
        }


def _parse(line: bytes) -> _Grant | None:
    """Only manage complete, canonical records. Never infer ownership from a comment."""
    if not line.startswith(_PREFIX.encode()) or len(line) > 8192:
        return None
    try:
        text = line.removesuffix(b"\n").removesuffix(b"\r").decode("ascii")
        options, kind, blob, tag, expiry = text.split(" ")
        if not re.fullmatch(r"chamber-tunnel:[0-9a-f]{16}", tag):
            return None
        ports = tuple(map(int, re.findall(r'permitlisten="127\.0\.0\.1:(\d{4,5})"', options)))
        if not ports or not all(1024 <= p <= 65535 for p in ports):
            return None
        expires = datetime.strptime(expiry.removeprefix("expires="), _TIME).replace(tzinfo=UTC)
        grant = _Grant(tag.split(":")[1], _public_key(f"{kind} {blob}"), ports, expires)
        legacy = bool(re.search(r'expiry-time="[0-9]{14}Z"', options))
        return grant if grant.line(legacy_utc=legacy) == text.encode() else None
    except (ValueError, OverflowError):
        return None


@contextmanager
def _cli_errors() -> Iterator[None]:
    try:
        yield
    except (ValueError, OSError) as exc:
        fail(str(exc))
    except ModuleNotFoundError as exc:
        if exc.name != "cryptography":
            raise
        fail("Install chamber-framework[tunnel] to validate OpenSSH keys.")


def _read(path: Path, directory: int | None = None) -> bytes:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    except FileNotFoundError:
        return b""
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid():
            raise ValueError("Expected a single regular authorized_keys file owned by this user.")
        if info.st_mode & 0o022:
            raise ValueError("Refusing group/world-writable authorized_keys.")
        return source.read()


@contextmanager
def _edit(path: Path, *, create: bool = False) -> Iterator[list[bytes]]:
    """Serialize writers across inode replacement. Preserve arbitrary non-record bytes."""
    import fcntl

    path = path.expanduser()
    if create:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    elif not path.parent.exists():
        yield []
        return
    directory = os.open(path.parent, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
    try:
        info = os.fstat(directory)
        if info.st_uid != os.geteuid() or info.st_mode & 0o022:
            raise ValueError("authorized_keys needs an owned, non-group/world-writable directory.")
        fcntl.flock(directory, fcntl.LOCK_EX)
        original = _read(Path(path.name), directory)
        lines = list(io.BytesIO(original))
        yield lines
        updated = b"".join(lines)
        if updated == original:
            return
        name = f".chamber-{secrets.token_hex(16)}.tmp"
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "wb") as tmp:
                os.fchmod(tmp.fileno(), 0o600)
                tmp.write(updated)
                tmp.flush()
                os.fsync(tmp.fileno())
            if _read(Path(path.name), directory) != original:
                raise ValueError("authorized_keys changed during update. Retry.")
            os.replace(name, path.name, src_dir_fd=directory, dst_dir_fd=directory)
        except BaseException:
            os.unlink(name, dir_fd=directory)
            raise
    finally:
        os.close(directory)


def _handoff(
    grant: _Grant,
    host: str,
    user: str,
    ssh_port: int,
    local_port: int,
    host_file: Path | None,
) -> dict:
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", user):
        raise ValueError("Invalid --ssh-user.")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", host):
        raise ValueError("Expected a DNS name or IPv4 address for --public-host.")
    try:
        host_key = _key_file(host_file or _HOST_KEY)
    except (FileNotFoundError, PermissionError):
        if host_file is not None:
            raise
        host_key = None
    fingerprint = None
    if host_key:
        digest = hashlib.sha256(base64.b64decode(host_key.split()[1])).digest()
        fingerprint = "SHA256:" + base64.b64encode(digest).decode().rstrip("=")
    argv = [
        "ssh",
        "-N",
        "-T",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=3",
        "-F",
        "/dev/null",
        "-p",
        str(ssh_port),
    ]
    for port in grant.ports:
        argv.extend(["-R", f"127.0.0.1:{port}:127.0.0.1:{local_port}"])
    argv.append(f"{user}@{host}")
    return {
        "public_host": host,
        "ssh_user": user,
        "ssh_port": ssh_port,
        "host_pubkey": host_key,
        "host_fingerprint": fingerprint,
        "ssh_command": shlex.join(argv),
    }


@tunnel_app.command()
def grant(
    public_host: Annotated[str, typer.Option(help="Simulator's public DNS name or IPv4 address.")],
    confirm_sshd: Annotated[
        bool,
        typer.Option(
            help="Verify AllowTcpForwarding remote, AllowStreamLocalForwarding no, GatewayPorts no."
        ),
    ] = False,
    pubkey: str | None = None,
    pubkey_file: Path | None = None,
    port: Annotated[
        list[int] | None,
        typer.Option(
            min=1024, max=65535, help="Simulator loopback port (default 18000). Repeat for more."
        ),
    ] = None,
    local_port: Annotated[int, typer.Option(min=1024, max=65535)] = 8000,
    ttl: str = "24h",
    ssh_user: str | None = None,
    ssh_port: Annotated[int, typer.Option(min=1, max=65535)] = 22,
    host_pubkey_file: Path | None = None,
    authorized_keys: Path = _DEFAULT_KEYS,
    replace: Annotated[bool, typer.Option(help="Replace whole grants sharing a port/key.")] = False,
) -> None:
    """Authorize a dedicated key and print a JSON handoff. Never runs SSH."""
    import pwd

    # OpenSSH accepts PermitOpen none in sshd_config only. A key's port-forwarding
    # option also enables local and Unix forwarding unless sshd prohibits them.
    if not confirm_sshd:
        fail("Verify the dedicated account's sshd restrictions (see --help), then --confirm-sshd.")
    if (pubkey is None) == (pubkey_file is None):
        fail("Provide exactly one of --pubkey or --pubkey-file.")
    ports = tuple(port or [18000])
    if len(set(ports)) != len(ports):
        fail("Duplicate --port.")
    with _cli_errors():
        key = _public_key(pubkey) if pubkey is not None else _key_file(pubkey_file)
        user = ssh_user if ssh_user is not None else pwd.getpwuid(os.geteuid()).pw_name
        now = _now()
        entry = _Grant(secrets.token_hex(8), key, ports, _expires(ttl, now))
        if len(entry.line()) >= 8192:
            fail("Too many ports or key too long for authorized_keys.")
        handoff = _handoff(entry, public_host, user, ssh_port, local_port, host_pubkey_file)
        with _edit(authorized_keys, create=True) as lines:
            # Prepend to leave an unterminated final user line intact.
            result = [entry.line() + b"\n"]
            for line in lines:
                old = _parse(line)
                if old is None:
                    if not line.lstrip().startswith(b"#") and key.split()[1].encode() in line:
                        fail("Key already present outside Chamber. Use a fresh dedicated key.")
                elif old.expires > now and (old.key == key or set(ports).intersection(old.ports)):
                    if not replace:
                        fail(f"Active tunnel {old.id} uses this key or port. See --replace.")
                    continue
                result.append(line)
            lines[:] = result
        typer.echo(json.dumps(entry.summary(now) | handoff, indent=2))


@tunnel_app.command("list")
def list_grants(authorized_keys: Path = _DEFAULT_KEYS) -> None:
    """List active and expired grants as JSON, without revealing public keys."""
    with _cli_errors():
        now = _now()
        lines = io.BytesIO(_read(authorized_keys.expanduser()))
        typer.echo(json.dumps([g.summary(now) for line in lines if (g := _parse(line))], indent=2))


@tunnel_app.command()
def revoke(
    target: Annotated[str | None, typer.Argument(metavar="[ID-OR-PORT]")] = None,
    expired: bool = False,
    all_grants: Annotated[bool, typer.Option("--all")] = False,
    authorized_keys: Path = _DEFAULT_KEYS,
) -> None:
    """Remove whole matching grants. Existing SSH sessions must be closed separately."""
    if sum((target is not None, expired, all_grants)) != 1:
        fail("Specify exactly one of ID-OR-PORT, --expired or --all.")
    with _cli_errors():
        now = _now()
        removed = []
        with _edit(authorized_keys) as lines:
            kept = []
            for line in lines:
                entry = _parse(line)
                if entry and (
                    all_grants
                    or (expired and entry.expires <= now)
                    or target == entry.id
                    or target in map(str, entry.ports)
                ):
                    removed.append(entry.id)
                else:
                    kept.append(line)
            lines[:] = kept
        typer.echo(json.dumps({"revoked": removed}))
