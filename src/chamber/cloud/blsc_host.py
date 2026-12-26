"""`BlscEcsHost`: one PostPaid BLSC GPU ECS VM per `chamber run --env blsc` job.

Why a whole VM, not a remote Docker daemon: Harbor's `DockerEnvironment` bind-
mounts the trial's host directories (`logs/`, `environment/`, `tests/`, the
compose overrides it writes into temp dirs) into `main` / `world` / the
verifier, so the Docker daemon must see the same filesystem as the Harbor
process. Pointing `DOCKER_HOST` at a remote VM would mount *the VM's* empty
paths. So the whole Chamber job (Harbor + `ChamberDockerEnvironment` +
`GpuSlotPlugin`) runs on the VM with `--env docker`, exactly as on a local GPU
box; the local Mac only orchestrates:

1. resolve zone + 1-GPU instance model + Ubuntu image + disk / EIP types;
2. `InquiryPriceRunInstances` and the `max_hourly_cny` cap (and the account
   balance against `max_minutes`) - fails before `RunInstances`; `dry_run`
   stops here;
3. a pending entry in the local ledger (`~/.chamber/blsc_active.json`, atomic
   write) *before* `RunInstances` (so even a lost response is findable by
   alias), `RunInstances` (`PostPaid`, `count=1`, `autoContinue=False`, never
   retried) with an ephemeral root password that lives only in this process
   and the `ssh` child's env (never argv, logs or JSON);
4. job done -> `Running` + EIP -> SSH ready;
5. idempotent bootstrap (Docker Engine, Compose v2, NVIDIA Container Toolkit,
   `uv`), Chamber into `/opt/chamber-run/src` (`resolve_chamber_install`: an explicit
   `--blsc-wheel` / `$CHAMBER_WHEEL`, else this checkout, else the installed wheel
   re-zipped, else `chamber-framework==<version>`), task dirs via tar-over-SSH, and a
   `shutdown -h +N` dead-man timer as a second line of defence;
6. `chamber run <tasks> --env docker ...` on the VM (the local flags passed
   through; forwarded credentials go over SSH stdin into a 0600 file on
   `/dev/shm` that the remote shell sources and deletes - never argv). With
   `run(..., rollout_config=...)` (`chamber run --mode rl --env blsc`) the VM instead
   runs `chamber run --mode rl -c <job>.rollout.json`: the local `RolloutJobConfig`
   (as JSON, over SSH stdin) with the synced task paths, the VM's own sandbox and its
   rollout dir at `<remote jobs>/<job_name>`;
7. `<job_dir>` (the eval job dir, or the rollout dir) is pulled back into the local
   `--jobs-dir`;
8. teardown in `finally` (plus SIGTERM/SIGHUP -> KeyboardInterrupt and an
   `atexit` hook): `DeleteInstances` (EIP + disks too), wait until it is gone,
   drop the ledger entry, write `<job_dir>/chamber-blsc-host.json` (price,
   duration, estimated cost; no AK/SK/password). If deletion cannot be
   confirmed the ledger entry stays and `chamber cloud blsc cleanup --yes`
   finds it.

SSH is behind the `SshRunner` protocol, so the whole lifecycle is unit-tested
against a fake BLSC server and a fake runner.
"""

import atexit
import contextlib
import fcntl
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import string
import subprocess
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from chamber.cloud.blsc import (
    POSTPAID,
    BlscApiError,
    BlscClient,
    BlscError,
    DiskType,
    Image,
    Instance,
    InstanceType,
    NetworkType,
    PriceQuote,
    RunInstancesSpec,
)

RECORD_FILE = "chamber-blsc-host.json"
LEDGER_ENV = "CHAMBER_BLSC_LEDGER"
DEFAULT_LEDGER = Path("~/.chamber/blsc_active.json")
ALIAS_PREFIX = "chamber-"
REMOTE_ROOT = "/opt/chamber-run"
PASSWORD_ENV = "CHAMBER_BLSC_SSH_PASSWORD"
REDACTED = "<redacted>"
# Default zones per GPU (first one with a matching 1-GPU instance type wins).
GPU_ZONES: dict[str, tuple[str, ...]] = {
    "4090": ("cn-zhongwei-b", "cn-shandong-ac"),
    "5090": ("cn-zhongwei-e", "cn-shandong-bc"),
}
# What of this checkout the VM needs to `uv sync` Chamber (packs are workspace members).
SOURCE_INCLUDES = ("pyproject.toml", "uv.lock", "README.md", ".python-version", "src", "packs")
_ALWAYS_EXCLUDED = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "jobs"}
_PASSWORD_SPECIALS = "@$.?"


class BlscHostError(BlscError):
    """The BLSC host could not plan, provision, run or tear down a job."""


class BlscPriceCapError(BlscHostError):
    """The quoted hourly price is above `max_hourly_cny` (nothing was created)."""


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def generate_password(length: int = 16) -> str:
    """A random root password BLSC accepts: 12-16 chars, upper+lower+digit, 1-3 of `@$.?`."""
    if not 12 <= length <= 16:
        raise ValueError("BLSC passwords are 12-16 characters")
    alnum = string.ascii_letters + string.digits
    chars = [
        secrets.choice(string.ascii_uppercase),
        secrets.choice(string.ascii_lowercase),
        secrets.choice(string.digits),
        secrets.choice(_PASSWORD_SPECIALS),
        secrets.choice(_PASSWORD_SPECIALS),
    ]
    chars += [secrets.choice(alnum) for _ in range(length - len(chars))]
    secrets.SystemRandom().shuffle(chars)
    return "".join(chars)


def valid_password(password: str) -> bool:
    """The SDK's `PasswordUtils.validPassword` rule."""
    pattern = r"^(?=.*\d)(?=.*[a-z])(?=.*[A-Z])(?=.*[@$.?])[\da-zA-Z@$.?]{12,16}$"
    return bool(re.match(pattern, password)) and sum(c in _PASSWORD_SPECIALS for c in password) <= 3


def make_alias(job_name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", job_name.lower()).strip("-")[-16:].strip("-") or "job"
    return f"{ALIAS_PREFIX}{slug}-{secrets.token_hex(3)}"


def gpu_keyword(model: str) -> str:
    """`"RTX 4090"` / `"rtx4090"` / `"4090"` -> `"4090"`; other strings lower-cased."""
    compact = re.sub(r"[\s_-]+", "", model.lower()).removeprefix("rtx")
    return compact


# --------------------------------------------------------------------------- ledger


class ActiveLedger:
    """`~/.chamber/blsc_active.json`: every VM this machine created and has not deleted.

    Entries are keyed by `alias` and written atomically (temp file + `os.replace`,
    mode 0600) under an `flock`, so a crash at any point leaves a valid file.
    """

    def __init__(self, path: Path | None = None) -> None:
        env = os.environ.get(LEDGER_ENV)
        self.path = Path(path or env or DEFAULT_LEDGER).expanduser()

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_name(self.path.name + ".lock")
        with open(lock_path, "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _read(self) -> list[dict[str, Any]]:
        try:
            data = json.loads(self.path.read_text())
        except FileNotFoundError:
            return []
        except (OSError, json.JSONDecodeError) as exc:
            raise BlscHostError(f"unreadable BLSC ledger {self.path}: {exc}") from None
        entries = data.get("instances", []) if isinstance(data, dict) else []
        return [e for e in entries if isinstance(e, dict) and e.get("alias")]

    def _write(self, entries: list[dict[str, Any]]) -> None:
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name, suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as fh:
                json.dump({"instances": entries}, fh, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    def entries(self) -> list[dict[str, Any]]:
        with self._locked():
            return self._read()

    def upsert(self, alias: str, **fields: Any) -> None:
        with self._locked():
            entries = self._read()
            for entry in entries:
                if entry["alias"] == alias:
                    entry.update(fields)
                    break
            else:
                entries.append({"alias": alias, **fields})
            self._write(entries)

    def remove(self, alias: str) -> None:
        with self._locked():
            entries = self._read()
            kept = [e for e in entries if e["alias"] != alias]
            if len(kept) != len(entries):
                self._write(kept)


# --------------------------------------------------------------------------- ssh


@dataclass(frozen=True)
class SshTarget:
    host: str
    port: int = 22
    user: str = "root"


@dataclass(frozen=True)
class SshResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""


class SshRunner(Protocol):
    """How `BlscEcsHost` talks to the VM (OpenSSH in production, a fake in tests)."""

    def run(
        self,
        command: str,
        *,
        input: bytes | None = None,
        timeout: float | None = None,
        on_line: Callable[[str], None] | None = None,
    ) -> SshResult: ...

    def upload(
        self, local_dir: Path, remote_dir: str, *, include: Sequence[str] | None = None
    ) -> None: ...

    def download(self, remote_dir: str, local_parent: Path) -> bool: ...

    def close(self) -> None: ...


SshFactory = Callable[[SshTarget, str], SshRunner]


def _tar_filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    parts = Path(info.name).parts
    if any(p in _ALWAYS_EXCLUDED for p in parts) or info.name.endswith((".pyc", ".pyo")):
        return None
    return info


class OpenSshRunner:
    """`ssh` subprocesses with password auth via `SSH_ASKPASS` (password only in env).

    Uses a private known_hosts file in a temp dir (fresh VM, fresh host key) and
    never touches `~/.ssh` config, control sockets or keys.
    """

    def __init__(
        self, target: SshTarget, password: str, *, ssh_bin: str = "ssh", connect_timeout: int = 15
    ) -> None:
        self.target = target
        self.ssh_bin = ssh_bin
        self.connect_timeout = connect_timeout
        self._tmp = Path(tempfile.mkdtemp(prefix="chamber-blsc-ssh-"))
        askpass = self._tmp / "askpass.sh"
        askpass.write_text(f'#!/bin/sh\nprintf "%s\\n" "${PASSWORD_ENV}"\n')
        askpass.chmod(0o700)
        self._env = {
            **os.environ,
            "SSH_ASKPASS": str(askpass),
            "SSH_ASKPASS_REQUIRE": "force",
            "DISPLAY": os.environ.get("DISPLAY") or "chamber:0",
            PASSWORD_ENV: password,
        }

    def _argv(self, command: str) -> list[str]:
        t = self.target
        return [
            self.ssh_bin, "-T", "-p", str(t.port),
            "-F", "/dev/null",
            "-o", "StrictHostKeyChecking=no",
            "-o", f"UserKnownHostsFile={self._tmp / 'known_hosts'}",
            "-o", "PubkeyAuthentication=no",
            "-o", "PreferredAuthentications=password,keyboard-interactive",
            "-o", "NumberOfPasswordPrompts=1",
            "-o", f"ConnectTimeout={self.connect_timeout}",
            "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=6",
            "-o", "ControlMaster=no",
            "-o", "ControlPath=none",
            "-o", "LogLevel=ERROR",
            f"{t.user}@{t.host}",
            f"bash -c {shlex.quote(command)}",
        ]  # fmt: skip

    def _popen(self, command: str, **kwargs: Any) -> subprocess.Popen:
        return subprocess.Popen(
            self._argv(command), env=self._env, start_new_session=True, **kwargs
        )

    def run(self, command, *, input=None, timeout=None, on_line=None) -> SshResult:
        if on_line is None:
            try:
                proc = subprocess.run(
                    self._argv(command),
                    input=input,
                    stdin=None if input is not None else subprocess.DEVNULL,
                    capture_output=True,
                    timeout=timeout,
                    env=self._env,
                    start_new_session=True,
                )
            except subprocess.TimeoutExpired:
                raise TimeoutError(f"remote command timed out after {timeout}s") from None
            return SshResult(
                proc.returncode,
                proc.stdout.decode("utf-8", "replace"),
                proc.stderr.decode("utf-8", "replace"),
            )
        proc = self._popen(
            command,
            stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        fired = threading.Event()

        def _expire() -> None:
            fired.set()
            proc.kill()

        timer = threading.Timer(timeout, _expire) if timeout else None
        if timer:
            timer.start()
        try:
            if input is not None:
                proc.stdin.write(input)
                proc.stdin.close()
            lines = []
            for raw in proc.stdout:
                line = raw.decode("utf-8", "replace").rstrip("\n")
                lines.append(line)
                on_line(line)
            code = proc.wait()
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        finally:
            if timer:
                timer.cancel()
        if fired.is_set():
            raise TimeoutError(f"remote command timed out after {timeout}s")
        return SshResult(code, "\n".join(lines[-200:]))

    def upload(self, local_dir, remote_dir, *, include=None) -> None:
        local_dir = Path(local_dir)
        q = shlex.quote(remote_dir)
        proc = self._popen(
            f"mkdir -p {q} && tar -xzf - -C {q}",
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None and proc.stderr is not None
        try:
            with tarfile.open(fileobj=proc.stdin, mode="w|gz") as tar:
                names = include if include is not None else sorted(os.listdir(local_dir))
                for name in names:
                    if (local_dir / name).exists():
                        tar.add(local_dir / name, arcname=name, filter=_tar_filter)
            proc.stdin.close()
            err = proc.stderr.read()
            proc.stderr.close()
            proc.wait()
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        if proc.returncode:
            raise BlscHostError(f"upload to {remote_dir} failed: {err.decode()[-500:]}")

    def download(self, remote_dir, local_parent) -> bool:
        parent, name = remote_dir.rstrip("/").rsplit("/", 1)
        if self.run(f"test -d {shlex.quote(remote_dir)}").returncode != 0:
            return False
        Path(local_parent).mkdir(parents=True, exist_ok=True)
        proc = self._popen(
            f"tar -czf - -C {shlex.quote(parent)} {shlex.quote(name)}",
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdout is not None and proc.stderr is not None
        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|gz") as tar:
                tar.extractall(local_parent, filter="data")
            proc.stdout.close()
            err = proc.stderr.read()
            proc.stderr.close()
            proc.wait()
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        if proc.returncode:
            raise BlscHostError(f"download of {remote_dir} failed: {err.decode()[-500:]}")
        return True

    def close(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)


# --------------------------------------------------------------------------- config / plan


@dataclass
class BlscHostConfig:
    zone: str | None = None
    model: str = "4090"
    image: str | None = None
    disk_gb: int = 100
    max_hourly_cny: float = 10.0
    max_minutes: int = 60
    dry_run: bool = False
    gpu_exclusive: bool = False
    network_type: str | None = None  # default: BandWidth when offered
    network_size: int = 20  # Mbps (BandWidth) / quota (Flow)
    allow_prepaid: bool = False  # never set by the CLI
    remote_root: str = REMOTE_ROOT
    forward_env: tuple[str, ...] = ()
    chamber_source: Path | None = None  # default: this checkout (`resolve_chamber_install`)
    wheel: Path | None = None  # a chamber_framework-*.whl to install instead (`--blsc-wheel`)
    remote_shutdown_failsafe: bool = True
    bootstrap_prelude: str = ""  # e.g. apt / PyPI mirror setup
    boot_timeout_s: float = 900.0
    delete_timeout_s: float = 300.0
    poll_s: float = 5.0

    def __post_init__(self) -> None:
        if self.max_hourly_cny <= 0:
            raise ValueError("max_hourly_cny must be > 0")
        if self.max_minutes <= 0:
            raise ValueError("max_minutes must be > 0")
        if self.disk_gb <= 0:
            raise ValueError("disk_gb must be > 0")


@dataclass(frozen=True)
class BlscPlan:
    """The resolved VM spec and its quote (`--blsc-dry-run` prints exactly this)."""

    spec: RunInstancesSpec
    instance_type: InstanceType
    image: Image
    quote: PriceQuote
    max_hourly_cny: float
    max_minutes: int

    @property
    def hourly_price_cny(self) -> float:
        return self.quote.price_cny

    def as_dict(self) -> dict[str, Any]:
        it = self.instance_type
        return {
            "zone_code": self.spec.zone_code,
            "ecs_model": self.spec.ecs_model,
            "vhost_type": it.vhost_type,
            "gpus": it.gpus,
            "gpu_memory_gb": it.gpu_memory_gb,
            "cpus": it.cpus,
            "memory_gb": it.memory_gb,
            "image_id": self.image.image_id,
            "image_name": self.image.name,
            "root_disk_type": self.spec.root_disk_type,
            "root_disk_gb": self.spec.root_disk_size,
            "network_type": self.spec.network_type,
            "network_size": self.spec.network_size,
            "billing_type": self.spec.billing_type,
            "hourly_price_cny": self.quote.price_cny,
            "cash_balance_cny": self.quote.cash_balance_cny,
            "max_hourly_cny": self.max_hourly_cny,
            "max_minutes": self.max_minutes,
            "max_cost_cny": round(self.quote.price_cny * self.max_minutes / 60.0, 4),
        }


@dataclass
class BlscRunResult:
    plan: BlscPlan
    dry_run: bool
    exit_code: int | None = None
    job_dir: Path | None = None
    record_path: Path | None = None
    pulled: bool = False


def chamber_source_root() -> Path | None:
    """This checkout's root when Chamber runs from source (`src/chamber/...`)."""
    import chamber

    root = Path(chamber.__file__).resolve().parents[2]
    pyproject = root / "pyproject.toml"
    if pyproject.is_file() and 'name = "chamber-framework"' in pyproject.read_text():
        return root
    return None


WHEEL_ENV = "CHAMBER_WHEEL"
DIST_NAME = "chamber-framework"
_WHEEL_SKIP = {"RECORD", "INSTALLER", "REQUESTED", "direct_url.json", "uv_cache.json"}


@dataclass(frozen=True)
class ChamberInstall:
    """How the remote host gets Chamber.

    `source`: this checkout (synced, `uv sync`); `wheel`: a local wheel file uploaded to
    the remote wheelhouse; `pypi`: `chamber-framework==<version>` from the package index."""

    kind: str
    path: Path | None = None
    spec: str | None = None

    @property
    def has_wheel(self) -> bool:
        """Whether the remote wheelhouse holds a Chamber wheel (for task Docker builds)."""
        return self.kind in ("source", "wheel")


def check_wheel(path: Path) -> Path:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise BlscHostError(f"Chamber wheel not found: {path}")
    if not (path.suffix == ".whl" and path.name.startswith("chamber_framework-")):
        raise BlscHostError(f"not a chamber_framework-*.whl wheel: {path}")
    return path


def repack_installed_wheel(out_dir: Path, dist: Any = None) -> Path:
    """Re-zip the installed (non-editable) `chamber-framework` distribution into a wheel.

    Uses the files `importlib.metadata` lists for it (its RECORD), skips byte code, the
    console-script launchers outside site-packages and the installer's own metadata, and
    writes a fresh RECORD. Raises `ValueError` / `OSError` when that is impossible."""
    import base64
    import hashlib
    import importlib.metadata as md
    import zipfile

    if dist is None:
        try:
            dist = md.distribution(DIST_NAME)
        except md.PackageNotFoundError as exc:
            raise ValueError(f"{DIST_NAME} is not installed") from exc
    dist_name = dist.metadata["Name"] or DIST_NAME
    files = list(dist.files or [])
    names = {f.as_posix() for f in files}
    if "chamber/__init__.py" not in names:
        raise ValueError(f"{dist_name} {dist.version} is not a regular (non-editable) install")
    info = next((f.parts[0] for f in files if f.parts and f.parts[0].endswith(".dist-info")), None)
    if info is None or f"{info}/WHEEL" not in names:
        raise ValueError(f"{dist_name} {dist.version} has no .dist-info/WHEEL")
    out_dir.mkdir(parents=True, exist_ok=True)
    wheel = out_dir / f"chamber_framework-{dist.version}-py3-none-any.whl"
    records: list[str] = []
    with zipfile.ZipFile(wheel, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(files, key=lambda p: p.as_posix()):
            parts = f.parts
            if ".." in parts or "__pycache__" in parts or f.suffix in (".pyc", ".pyo"):
                continue
            if parts[0] == info and f.name in _WHEEL_SKIP:
                continue
            src = Path(str(dist.locate_file(f)))
            if not src.is_file():
                continue
            data = src.read_bytes()
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
            zf.writestr(f.as_posix(), data)
            records.append(f"{f.as_posix()},sha256={digest.decode()},{len(data)}")
        records.append(f"{info}/RECORD,,")
        zf.writestr(f"{info}/RECORD", "\n".join(records) + "\n")
    return wheel


def resolve_chamber_install(
    *,
    wheel: Path | None = None,
    source: Path | None = None,
    environ: dict[str, str] | None = None,
    workdir: Path | None = None,
    log: Callable[[str], None] | None = None,
) -> ChamberInstall:
    """Pick how the remote host installs Chamber (first match wins).

    1. `wheel` (`--blsc-wheel` / `--ackcs-wheel`), then `$CHAMBER_WHEEL`: that wheel;
    2. `source`, then this checkout (`chamber_source_root()`): the source tree;
    3. with `workdir`: the installed distribution re-zipped into `workdir` (a wheel or
       PyPI install of Chamber, no checkout needed);
    4. `chamber-framework==<version>` from the package index."""
    env = os.environ if environ is None else environ
    explicit = wheel or (env.get(WHEEL_ENV) or None)
    if explicit:
        return ChamberInstall("wheel", path=check_wheel(Path(explicit)))
    root = source or chamber_source_root()
    if root is not None:
        return ChamberInstall("source", path=Path(root))
    if workdir is not None:
        try:
            return ChamberInstall("wheel", path=repack_installed_wheel(workdir))
        except (ValueError, OSError) as exc:
            if log:
                log(f"warning: cannot repack the installed Chamber ({exc}); using the index")
    from chamber import __version__

    return ChamberInstall("pypi", spec=f"{DIST_NAME}=={__version__}")


def remote_install_command(
    ssh: SshRunner,
    install: ChamberInstall,
    remote_root: str,
    env_prefix: str,
    *,
    log: Callable[[str], None] | None = None,
) -> str:
    """Upload what `install` needs and return the shell command that installs Chamber into
    `<remote_root>/src/.venv` (the caller appends any post-install step)."""
    root = shlex.quote(remote_root)
    say = log or (lambda m: None)
    if install.kind == "source":
        assert install.path is not None
        say(f"syncing Chamber from {install.path}")
        ssh.upload(install.path, f"{remote_root}/src", include=SOURCE_INCLUDES)
        return (
            f"{env_prefix}; cd {root}/src "
            "&& if [ -f uv.lock ]; then "
            "sed -i "
            "-e 's#files.pythonhosted.org/packages/#pypi.tuna.tsinghua.edu.cn/packages/#g' "
            "-e 's#https://pypi.org/simple#https://pypi.tuna.tsinghua.edu.cn/simple#g' "
            "uv.lock; fi "
            "&& uv sync --frozen --no-dev --python 3.12"
        )
    venv = shlex.quote(f"{remote_root}/src/.venv")
    prepare = (
        f"{env_prefix}; mkdir -p {root}/src {root}/wheelhouse "
        f"&& uv venv --allow-existing --python 3.12 {venv}"
    )
    if install.kind == "wheel":
        assert install.path is not None
        say(f"uploading Chamber wheel {install.path.name}")
        ssh.upload(install.path.parent, f"{remote_root}/wheelhouse", include=(install.path.name,))
        target = shlex.quote(f"{remote_root}/wheelhouse/{install.path.name}")
    else:
        say(f"installing {install.spec} from the package index")
        target = shlex.quote(str(install.spec))
    return f"{prepare} && uv pip install --python {venv}/bin/python {target}"


#: `RolloutJobConfig` keys the remote host decides (never the local values).
ROLLOUT_REMOTE_KEYS = ("paths", "dataset", "task_name", "env", "jobs_dir", "job_name", "out")


def write_rollout_config(
    ssh: SshRunner,
    rollout_config: dict[str, Any],
    *,
    remote_root: str,
    remote_tasks: Sequence[str],
    job_name: str,
    out: str,
    where: str,
) -> list[str]:
    """Write a remote `--mode rl` job config (over SSH stdin, 0600) and return the remote
    `chamber run --mode rl -c <job>.rollout.json` argv. The local task selection, `env`,
    `jobs_dir` and `out` are replaced by the synced task paths and the remote job dir."""
    remote = {k: v for k, v in rollout_config.items() if k not in ROLLOUT_REMOTE_KEYS}
    remote |= {
        "mode": "rl",
        "paths": list(remote_tasks),
        "jobs_dir": f"{remote_root}/jobs",
        "job_name": job_name,
        "out": out,
    }
    path = f"{remote_root}/jobs/{job_name}.rollout.json"
    q = shlex.quote(path)
    command = f"mkdir -p {shlex.quote(f'{remote_root}/jobs')} && umask 077 && cat > {q}"
    data = (json.dumps(remote, indent=2, sort_keys=True) + "\n").encode("utf-8")
    result = ssh.run(command, input=data, timeout=60)
    if result.returncode != 0:
        raise BlscHostError(f"could not write the rollout config on {where}")
    return [f"{remote_root}/src/.venv/bin/chamber", "run", "--mode", "rl", "-c", path]


BOOTSTRAP_SCRIPT = r"""
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
SUDO=""
if [ "$(id -u)" -ne 0 ]; then
  if sudo -n true 2>/dev/null; then
    SUDO="sudo"
  else
    echo "chamber-blsc: non-root user $(id -un) needs passwordless sudo" >&2
    exit 1
  fi
fi
{prelude}
$SUDO mkdir -p {root}/tasks {root}/jobs {root}/src {root}/wheelhouse
if [ "$(id -u)" -ne 0 ]; then
  $SUDO chown -R "$(id -un):$(id -gn)" {root}
fi
if ! command -v docker >/dev/null 2>&1 || ! $SUDO docker compose version >/dev/null 2>&1; then
  $SUDO apt-get update -y
  $SUDO apt-get install -y ca-certificates curl gnupg
  $SUDO install -m 0755 -d /etc/apt/keyrings
  ARCH="$(dpkg --print-architecture)"
  CODENAME="$(. /etc/os-release && echo "${{VERSION_CODENAME:-jammy}}")"
  DOCKER_MIRROR="https://mirrors.tuna.tsinghua.edu.cn/docker-ce/linux/ubuntu"
  DK=/etc/apt/keyrings/docker.gpg
  if ! curl -fsSL "$DOCKER_MIRROR/gpg" | $SUDO gpg --batch --yes --dearmor -o "$DK"; then
    DOCKER_MIRROR="https://mirrors.aliyun.com/docker-ce/linux/ubuntu"
    curl -fsSL "$DOCKER_MIRROR/gpg" | $SUDO gpg --batch --yes --dearmor -o "$DK"
  fi
  $SUDO chmod a+r "$DK"
  echo "deb [arch=$ARCH signed-by=/etc/apt/keyrings/docker.gpg] $DOCKER_MIRROR $CODENAME stable" \
    | $SUDO tee /etc/apt/sources.list.d/docker.list >/dev/null
  $SUDO apt-get update -y
  $SUDO apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
fi
$SUDO python3 - <<'PY'
import json, pathlib
p = pathlib.Path("/etc/docker/daemon.json")
p.parent.mkdir(parents=True, exist_ok=True)
data = json.loads(p.read_text()) if p.is_file() and p.read_text().strip() else {{}}
mirrors = [
    "https://docker.m.daocloud.io",
    "https://docker.1ms.run",
    "https://docker.xuanyuan.me",
]
existing = list(data.get("registry-mirrors") or [])
for m in mirrors:
    if m not in existing:
        existing.append(m)
data["registry-mirrors"] = existing
p.write_text(json.dumps(data, indent=2) + "\n")
PY
$SUDO systemctl enable --now docker >/dev/null 2>&1 || true
$SUDO systemctl restart docker >/dev/null 2>&1 || true
# BLSC NICs use MTU 1442: clamp TCP MSS on forwarded (container) traffic to the path MTU so
# TLS / apt / pip inside containers never hang on oversized packets. Idempotent (-C first).
MSS_RULE="FORWARD -p tcp --tcp-flags SYN,RST SYN -j TCPMSS --clamp-mss-to-pmtu"
# shellcheck disable=SC2086 - $MSS_RULE is split into iptables arguments on purpose
$SUDO iptables -t mangle -C $MSS_RULE 2>/dev/null \
  || $SUDO iptables -t mangle -A $MSS_RULE || true
if [ "$(id -u)" -ne 0 ]; then
  $SUDO usermod -aG docker "$(id -un)" >/dev/null 2>&1 || true
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  if ! $SUDO docker info 2>/dev/null | grep -qi nvidia; then
    if ! command -v nvidia-ctk >/dev/null 2>&1; then
      K=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
      NV_USTC=https://mirrors.ustc.edu.cn/libnvidia-container
      NV_ORIG=https://nvidia.github.io/libnvidia-container
      if curl -fsSL "$NV_USTC/gpgkey" | $SUDO gpg --batch --yes --dearmor -o "$K"; then
        curl -fsSL "$NV_USTC/stable/deb/nvidia-container-toolkit.list" \
          | sed -e "s#https://nvidia.github.io#https://mirrors.ustc.edu.cn#g" \
                -e "s#deb https://#deb [signed-by=$K] https://#g" \
          | $SUDO tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
      else
        curl -fsSL "$NV_ORIG/gpgkey" | $SUDO gpg --batch --yes --dearmor -o "$K"
        curl -fsSL "$NV_ORIG/stable/deb/nvidia-container-toolkit.list" \
          | sed "s#deb https://#deb [signed-by=$K] https://#g" \
          | $SUDO tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
      fi
      $SUDO apt-get update -y && $SUDO apt-get install -y nvidia-container-toolkit
    fi
    $SUDO nvidia-ctk runtime configure --runtime=docker
    $SUDO systemctl restart docker
  fi
  nvidia-smi -L
else
  echo "chamber-blsc: WARNING: no nvidia-smi on this image (GPU driver missing?)" >&2
fi
if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
  if ! python3 -m pip --version >/dev/null 2>&1; then
    $SUDO apt-get update -y && $SUDO apt-get install -y python3-pip
  fi
  python3 -m pip install --user --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple uv \
    || python3 -m pip install --user --break-system-packages --no-cache-dir \
       -i https://pypi.tuna.tsinghua.edu.cn/simple uv
fi
echo chamber-blsc-bootstrap-ok
"""


# --------------------------------------------------------------------------- host


class BlscEcsHost:
    """Plan -> provision -> bootstrap -> sync -> remote run -> pull -> guaranteed teardown."""

    def __init__(
        self,
        client: BlscClient,
        config: BlscHostConfig,
        *,
        job_name: str,
        jobs_dir: Path = Path("jobs"),
        ssh_factory: SshFactory | None = None,
        ledger: ActiveLedger | None = None,
        log: Callable[[str], None] | None = None,
        environ: dict[str, str] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        password_factory: Callable[[], str] = generate_password,
    ) -> None:
        self.client = client
        self.config = config
        self.job_name = job_name
        self.jobs_dir = Path(jobs_dir)
        self.ssh_factory: SshFactory = ssh_factory or OpenSshRunner
        self.ledger = ledger or ActiveLedger()
        self._log_sink = log or (lambda msg: print(msg, flush=True))
        self.environ = os.environ if environ is None else environ
        self.clock = clock
        self.sleep = sleep
        self.password_factory = password_factory
        self.alias = make_alias(job_name)
        self.plan_: BlscPlan | None = None
        self.ecs_uuid: str | None = None
        self.job_uuid: str | None = None
        self.instance: Instance | None = None
        self.created_at: str | None = None
        self.deleted_at: str | None = None
        self._created_mono: float | None = None
        self._deleted_mono: float | None = None
        self._run_requested = False
        self._torn_down = False
        self.deleted = False
        self.remote_exit_code: int | None = None
        self.error: str | None = None
        self._ssh: SshRunner | None = None
        self._password: str | None = None
        self._secrets: set[str] = set(client.credentials.secrets)
        self.install: ChamberInstall | None = None

    # -- logging / redaction

    def redact(self, text: str) -> str:
        for value in sorted(self._secrets, key=len, reverse=True):
            if value and len(value) >= 4:
                text = text.replace(value, REDACTED)
        return text

    def log(self, message: str) -> None:
        self._log_sink(self.redact(message))

    @property
    def job_dir(self) -> Path:
        return self.jobs_dir / self.job_name

    @property
    def remote_job_dir(self) -> str:
        return f"{self.config.remote_root}/jobs/{self.job_name}"

    # -- 1-2: resolve + quote

    def _zones(self, keyword: str) -> list[str]:
        if self.config.zone:
            return [self.config.zone]
        if keyword in GPU_ZONES:
            return list(GPU_ZONES[keyword])
        return [z.zone_code for z in self.client.describe_zones()]

    def _pick_instance_type(self, types: list[InstanceType]) -> InstanceType | None:
        wanted = self.config.model
        exact = [t for t in types if t.model == wanted]
        if exact:
            return exact[0]
        keyword = gpu_keyword(wanted)
        matches = [
            t
            for t in types
            if t.gpus >= 1 and keyword in gpu_keyword(f"{t.model} {t.vhost_type or ''}")
        ]
        matches.sort(key=lambda t: (t.gpus != 1, t.gpus, t.cpus or 0, t.model))
        return matches[0] if matches else None

    def _pick_image(self, images: list[Image], itype: InstanceType) -> Image:
        if self.config.image:
            want = self.config.image.lower()
            for image in images:
                if image.image_id == self.config.image or image.name.lower() == want:
                    return image
            for image in images:
                if want in image.name.lower():
                    return image
            raise BlscHostError(
                f"no image {self.config.image!r} in {itype.zone_code}; "
                f"see `chamber cloud blsc images --zone {itype.zone_code}`"
            )

        def _matches_vhost(image: Image) -> bool:
            if not image.vhost_type or not itype.vhost_type:
                return True
            offered = {v.strip().lower() for v in image.vhost_type.split(",") if v.strip()}
            return itype.vhost_type.lower() in offered

        def score(image: Image) -> tuple:
            text = f"{image.name} {image.os or ''} {image.version or ''}".lower()
            return (
                bool(itype.vhost_type) and bool(image.vhost_type) and _matches_vhost(image),
                "cmd" in text,
                "desktop" not in text,
                "22.04" in text,
                "24.04" in text,
                any(k in text for k in ("cuda", "nvidia", "gpu", "driver")),
                image.name,
            )

        ubuntu = [
            i
            for i in images
            if "ubuntu" in f"{i.name} {i.os or ''}".lower()
            and (i.min_disk_gb or 0) <= self.config.disk_gb
            and _matches_vhost(i)
        ]
        if not ubuntu:
            raise BlscHostError(
                f"no Ubuntu image for {itype.model} in {itype.zone_code}; pass --blsc-image "
                f"(see `chamber cloud blsc images --zone {itype.zone_code}`)"
            )
        return max(ubuntu, key=score)

    @staticmethod
    def _pick_disk_type(itype: InstanceType, disks: list[DiskType]) -> str:
        offered = [d.disk_type for d in disks if d.disk_type]
        candidates = [t for t in itype.root_disk_types if not offered or t in offered]
        candidates = candidates or list(itype.root_disk_types) or offered
        if not candidates:
            raise BlscHostError(f"no root disk type for {itype.model} in {itype.zone_code}")
        ssd = [c for c in candidates if "ssd" in c.lower()]
        return (ssd or candidates)[0]

    def _pick_network_type(self, nets: list[NetworkType], zone: str) -> str:
        offered = [n.network_type for n in nets if n.network_type]
        if self.config.network_type:
            if offered and self.config.network_type not in offered:
                raise BlscHostError(
                    f"network type {self.config.network_type!r} not offered in {zone} ({offered})"
                )
            return self.config.network_type
        if not offered:
            raise BlscHostError(f"{zone} offers no EIP network type (needed for SSH)")
        return "BandWidth" if "BandWidth" in offered else offered[0]

    def resolve(self) -> tuple[RunInstancesSpec, InstanceType, Image]:
        keyword = gpu_keyword(self.config.model)
        tried: list[str] = []
        for zone in self._zones(keyword):
            tried.append(zone)
            itype = self._pick_instance_type(self.client.describe_instance_types(zone))
            if itype is None:
                continue
            itype = InstanceType(**{**asdict(itype), "zone_code": zone})
            image = self._pick_image(self.client.describe_images(zone), itype)
            disk_type = self._pick_disk_type(itype, self.client.describe_disk_types(zone))
            network = self._pick_network_type(self.client.describe_network_types(zone), zone)
            spec = RunInstancesSpec(
                zone_code=zone,
                ecs_model=itype.model,
                image_uuid=image.image_id,
                root_disk_type=disk_type,
                root_disk_size=max(self.config.disk_gb, image.min_disk_gb or 0),
                network_type=network,
                network_size=self.config.network_size,
                alias=self.alias,
                billing_type=POSTPAID,
            )
            return spec, itype, image
        raise BlscHostError(
            f"no GPU instance type matching {self.config.model!r} in zone(s) {tried}; "
            "see `chamber cloud blsc gpus`"
        )

    def plan(self, *, enforce_cap: bool = True) -> BlscPlan:
        spec, itype, image = self.resolve()
        quote = self.client.inquiry_price_run_instances(spec)
        plan = BlscPlan(
            spec, itype, image, quote, self.config.max_hourly_cny, self.config.max_minutes
        )
        if enforce_cap:
            if quote.price_cny > self.config.max_hourly_cny:
                raise BlscPriceCapError(
                    f"{spec.ecs_model} in {spec.zone_code} costs {quote.price_cny:.4f} CNY/hour, "
                    f"above --blsc-max-hourly-cny {self.config.max_hourly_cny:.2f}; nothing created"
                )
            budget = quote.price_cny * self.config.max_minutes / 60.0
            if quote.cash_balance_cny is not None and quote.cash_balance_cny < budget:
                raise BlscHostError(
                    f"account balance {quote.cash_balance_cny:.2f} CNY is below the "
                    f"{budget:.2f} CNY a {self.config.max_minutes}-minute run may cost; "
                    "nothing created"
                )
        self.plan_ = plan
        return plan

    # -- 3-4: provision

    def provision(self, plan: BlscPlan) -> Instance:
        if self.config.allow_prepaid is False and plan.spec.billing_type != POSTPAID:
            raise BlscHostError("refusing a non-PostPaid VM")
        cfg = self.config
        zone = plan.spec.zone_code
        self._password = self.password_factory()
        if not valid_password(self._password):
            raise BlscHostError("generated VM password does not satisfy BLSC's rule")
        self._secrets.add(self._password)
        self.created_at = _now_iso()
        # Recorded *before* RunInstances: a crash or lost response stays findable by alias.
        self.ledger.upsert(
            self.alias,
            status="pending",
            zone_code=zone,
            job_id=self.job_name,
            created_at=self.created_at,
            ecs_model=plan.spec.ecs_model,
            hourly_price_cny=plan.hourly_price_cny,
            ecs_uuid=None,
            job_uuid=None,
        )
        self._run_requested = True
        self._created_mono = self.clock()
        self.log(
            f"blsc: creating {plan.spec.ecs_model} in {zone} as {self.alias} "
            f"({plan.hourly_price_cny:.4f} CNY/hour, PostPaid)"
        )
        jobs = self.client.run_instances(
            plan.spec, password=self._password, allow_prepaid=cfg.allow_prepaid
        )
        job = jobs[0] if jobs else None
        self.job_uuid = job.job_uuid if job else None
        self.ecs_uuid = job.resource_uuid if job and job.resource_uuid else None
        self.ledger.upsert(
            self.alias, status="created", job_uuid=self.job_uuid, ecs_uuid=self.ecs_uuid
        )
        if self.job_uuid:

            def _log_job(j: Any) -> None:
                if j is None:
                    self.log(f"blsc: job {self.job_uuid} not listed yet")
                else:
                    self.log(
                        f"blsc: job {self.job_uuid} ({j.type}) progress={j.progress} "
                        f"done={j.done} success={j.success}"
                    )

            try:
                done = self.client.wait_job(
                    self.job_uuid,
                    zone_code=zone,
                    timeout_s=cfg.boot_timeout_s,
                    poll_s=cfg.poll_s,
                    on_poll=_log_job,
                )
                self.ecs_uuid = self.ecs_uuid or done.resource_uuid
            except BlscApiError as exc:
                if "no longer listed" not in str(exc):
                    raise
                existing = (
                    self.client.get_instance(self.ecs_uuid, zone)
                    if self.ecs_uuid
                    else self._find_by_alias(zone)
                )
                if existing is None or existing.gone:
                    raise
                self.ecs_uuid = existing.ecs_uuid
                self.log(
                    f"blsc: job {self.job_uuid} cleared but {self.ecs_uuid} is {existing.status}; "
                    "continuing"
                )
        if not self.ecs_uuid:
            found = self._find_by_alias(zone)
            self.ecs_uuid = found.ecs_uuid if found else None
        if not self.ecs_uuid:
            raise BlscHostError(f"RunInstances returned no instance id for {self.alias}")
        self.ledger.upsert(self.alias, ecs_uuid=self.ecs_uuid)
        self.instance = self.client.wait_instance_running(
            self.ecs_uuid, zone_code=zone, timeout_s=cfg.boot_timeout_s, poll_s=cfg.poll_s
        )
        self.log(f"blsc: {self.ecs_uuid} Running at {self.instance.eip}")
        return self.instance

    def _find_by_alias(self, zone: str | None) -> Instance | None:
        for inst in self.client.list_instances(zone_code=zone, alias=self.alias):
            if inst.alias == self.alias and not inst.gone:
                return inst
        return None

    def connect(self) -> SshRunner:
        assert self.instance is not None and self._password is not None
        target = SshTarget(
            self.instance.eip or "",
            self.instance.login_port or 22,
            self.instance.login_name or "root",
        )
        self._ssh = self.ssh_factory(target, self._password)
        deadline = self.clock() + self.config.boot_timeout_s
        while True:
            try:
                if self._ssh.run("true", timeout=30).returncode == 0:
                    return self._ssh
            except TimeoutError:
                pass
            if self.clock() >= deadline:
                raise BlscHostError(
                    f"SSH to {target.host}:{target.port} not ready after "
                    f"{self.config.boot_timeout_s:.0f}s"
                )
            self.sleep(self.config.poll_s)

    # -- 5: bootstrap + sync

    def _remote(self, ssh: SshRunner, command: str, what: str, timeout: float = 1800.0) -> None:
        result = ssh.run(command, timeout=timeout, on_line=lambda line: self.log(f"  [vm] {line}"))
        if result.returncode != 0:
            tail = self.redact((result.stdout + result.stderr)[-800:])
            raise BlscHostError(f"{what} failed on the VM (exit {result.returncode}): {tail}")

    def bootstrap(self, ssh: SshRunner) -> None:
        cfg = self.config
        root = shlex.quote(cfg.remote_root)
        if cfg.remote_shutdown_failsafe:
            # Second line of defence only: local teardown deletes the VM (a stopped
            # PostPaid VM may still bill its disks until DeleteInstances).
            minutes = cfg.max_minutes + 15
            ssh.run(
                f"shutdown -h +{minutes} >/dev/null 2>&1 "
                f"|| sudo -n shutdown -h +{minutes} >/dev/null 2>&1 || true",
                timeout=60,
            )
        self.log("blsc: bootstrapping Docker / Compose / NVIDIA toolkit / uv")
        script = BOOTSTRAP_SCRIPT.format(prelude=cfg.bootstrap_prelude, root=root)
        self._remote(ssh, script, "bootstrap")
        uv = (
            'export PATH="$HOME/.local/bin:$PATH" '
            'UV_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}" '
            'UV_INDEX_URL="${UV_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}" '
            'UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-60}" '
            'UV_PYTHON_INSTALL_MIRROR="${UV_PYTHON_INSTALL_MIRROR:-'
            'https://mirror.nju.edu.cn/github-release/astral-sh/python-build-standalone}"'
        )
        with tempfile.TemporaryDirectory(prefix="chamber-wheel-") as tmp:
            self.install = install = resolve_chamber_install(
                wheel=cfg.wheel,
                source=cfg.chamber_source,
                environ=self.environ,
                workdir=Path(tmp),
                log=lambda m: self.log(f"blsc: {m}"),
            )
            command = remote_install_command(
                ssh, install, cfg.remote_root, uv, log=lambda m: self.log(f"blsc: {m}")
            )
        if install.kind == "source":
            command += f" && uv build --wheel --out-dir {root}/wheelhouse"
        self._remote(ssh, f"set -euo pipefail; {command}", "installing Chamber")

    def sync_tasks(self, ssh: SshRunner, paths: Sequence[Path]) -> list[str]:
        remote: list[str] = []
        cfg = self.config
        if self.install is not None:
            from_source = self.install.has_wheel
        else:  # `sync_tasks` without `bootstrap`: the same choice, minus the repack.
            from_source = bool(cfg.wheel or self.environ.get(WHEEL_ENV) or cfg.chamber_source) or (
                chamber_source_root() is not None
            )
        wheelhouse = shlex.quote(f"{self.config.remote_root}/wheelhouse")
        patch_py = (
            "import pathlib, re, shutil, sys\n"
            "target, wheelhouse = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])\n"
            "df = target / 'environment' / 'Dockerfile'\n"
            "if not df.is_file(): sys.exit(0)\n"
            "text = df.read_text()\n"
            "if 'chamber-framework==' not in text: sys.exit(0)\n"
            "wheels = sorted(wheelhouse.glob('chamber_framework-*.whl'))\n"
            "if not wheels: sys.exit(0)\n"
            "dst = target / 'environment' / '.chamber_wheel'\n"
            "dst.mkdir(parents=True, exist_ok=True)\n"
            "for whl in wheels: shutil.copy2(whl, dst / whl.name)\n"
            "repl = (\n"
            "    'COPY .chamber_wheel /tmp/.chamber_wheel\\n'\n"
            "    'RUN pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple '\n"
            "    '/tmp/.chamber_wheel/*.whl && rm -rf /tmp/.chamber_wheel'\n"
            ")\n"
            "pat = r'RUN pip install[^\\n]*chamber-framework==[^\\n]+'\n"
            "updated, n = re.subn(pat, repl, text)\n"
            "if n == 0: raise SystemExit(f'failed to patch {df}')\n"
            "df.write_text(updated)\n"
        )
        for i, path in enumerate(paths):
            path = Path(path).resolve()
            target = f"{self.config.remote_root}/tasks/{i:02d}-{path.name}"
            ssh.upload(path, target)
            if from_source:
                # Stage the wheelhouse's Chamber wheel (built from the synced source, or the
                # uploaded one) into the remote task copy's Docker build context.
                patch = (
                    f"python3 - {shlex.quote(target)} {wheelhouse} <<'CHAMBER_PATCH_EOF'\n"
                    f"{patch_py}"
                    "CHAMBER_PATCH_EOF"
                )
                res = ssh.run(patch, timeout=60)
                if res.returncode != 0:
                    raise BlscHostError(
                        f"patching remote Dockerfile for {path.name} failed "
                        f"(exit {res.returncode}): {(res.stdout + res.stderr)[-400:]}"
                    )
            remote.append(target)
        return remote

    # -- 6: remote run

    def remote_argv(self, remote_tasks: Sequence[str], run_args: Sequence[str], n_concurrent: int):
        if self.config.gpu_exclusive and self.plan_ is not None:
            # One trial per GPU: never more concurrent trials than the VM has GPUs.
            n_concurrent = max(1, min(n_concurrent, int(self.plan_.instance_type.gpus) or 1))
        root = self.config.remote_root
        return [
            f"{root}/src/.venv/bin/chamber", "run", *remote_tasks,
            "--env", "docker",
            "--jobs-dir", f"{root}/jobs",
            "--job-name", self.job_name,
            "--n-concurrent", str(n_concurrent),
            *run_args,
        ]  # fmt: skip

    def rollout_argv(
        self, ssh: SshRunner, remote_tasks: Sequence[str], rollout_config: dict[str, Any]
    ) -> list[str]:
        """Write the VM's `--mode rl` job config and return its `chamber run` argv."""
        return write_rollout_config(
            ssh,
            rollout_config,
            remote_root=self.config.remote_root,
            remote_tasks=remote_tasks,
            job_name=self.job_name,
            out=self.remote_job_dir,
            where="the VM",
        )

    def forwarded_env(self) -> dict[str, str]:
        values: dict[str, str] = {}
        for name in self.config.forward_env:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise BlscHostError(f"invalid env var name to forward: {name!r}")
            value = self.environ.get(name)
            if value is None:
                self.log(f"blsc: warning: {name} is not set locally; not forwarded")
                continue
            values[name] = value
            self._secrets.add(value)
        return values

    def run_remote(self, ssh: SshRunner, argv: Sequence[str], *, timeout: float) -> int:
        env = self.forwarded_env()
        prefix = "export HARBOR_TELEMETRY=0; "
        if env:
            env_file = f"/dev/shm/{self.alias}.env"
            q = shlex.quote(env_file)
            payload = "".join(f"export {k}={shlex.quote(v)}\n" for k, v in env.items())
            # Over stdin into tmpfs (0600), sourced then deleted: never in argv or on disk.
            result = ssh.run(f"umask 077; cat > {q}", input=payload.encode("utf-8"), timeout=60)
            if result.returncode != 0:
                raise BlscHostError("could not write forwarded credentials on the VM")
            prefix += f"trap 'rm -f {q}' EXIT; . {q}; rm -f {q}; "
        command = f"{prefix}cd {shlex.quote(self.config.remote_root)} && {shlex.join(argv)}"
        self.log(f"blsc: remote: {shlex.join(argv)}")
        result = ssh.run(command, timeout=timeout, on_line=lambda line: self.log(f"  [vm] {line}"))
        return result.returncode

    # -- 8: teardown

    def teardown(self) -> None:
        """Delete the VM (idempotent); keep the ledger entry unless deletion is confirmed."""
        if self._torn_down:
            return
        self._torn_down = True
        previous = None
        if threading.current_thread() is threading.main_thread():
            previous = signal.signal(signal.SIGINT, self._ignore_interrupt)
        try:
            if self._ssh is not None:
                with contextlib.suppress(Exception):
                    self._ssh.close()
            if self._run_requested:
                self._delete_instance()
            self._write_record()
        finally:
            if previous is not None:
                signal.signal(signal.SIGINT, previous)

    def _ignore_interrupt(self, signum: int, frame: Any) -> None:
        self.log("blsc: teardown in progress (deleting the VM); please wait")

    def _delete_instance(self) -> None:
        cfg = self.config
        zone = self.plan_.spec.zone_code if self.plan_ else None
        try:
            if not self.ecs_uuid and self.job_uuid:
                with contextlib.suppress(BlscError):
                    jobs = self.client.describe_jobs(self.job_uuid, zone)
                    self.ecs_uuid = next((j.resource_uuid for j in jobs if j.resource_uuid), None)
            if not self.ecs_uuid:
                found = self._find_by_alias(zone)
                self.ecs_uuid = found.ecs_uuid if found else None
            if not self.ecs_uuid:
                # RunInstances never created anything under our alias.
                self.deleted = True
                self.ledger.remove(self.alias)
                self.log(f"blsc: no instance named {self.alias} exists; nothing to delete")
                return
            last: BaseException | None = None
            for attempt in range(3):
                try:
                    self.log(f"blsc: DeleteInstances {self.ecs_uuid}")
                    self.client.delete_instances([self.ecs_uuid], zone_code=zone)
                    break
                except BlscError as exc:
                    last = exc
                    with contextlib.suppress(BlscError):
                        existing = self.client.get_instance(self.ecs_uuid, zone)
                        if existing is None or existing.gone:
                            self.deleted = True
                            self.deleted_at = _now_iso()
                            self._deleted_mono = self.clock()
                            self.ledger.remove(self.alias)
                            self.log(f"blsc: {self.ecs_uuid} is already gone")
                            return
                    self.sleep(2.0 * (attempt + 1))
            else:
                raise last  # type: ignore[misc]
            self.client.wait_instance_deleted(
                self.ecs_uuid, zone_code=zone, timeout_s=cfg.delete_timeout_s, poll_s=cfg.poll_s
            )
            self.deleted = True
            self.deleted_at = _now_iso()
            self._deleted_mono = self.clock()
            self.ledger.remove(self.alias)
            self.log(f"blsc: {self.ecs_uuid} deleted; billing stopped")
        except BaseException as exc:  # noqa: BLE001 - never mask the run's own error
            self.ledger.upsert(self.alias, status="delete-failed", ecs_uuid=self.ecs_uuid)
            self.log(
                f"blsc: ERROR: could not confirm deletion of {self.ecs_uuid or self.alias}: "
                f"{exc}. It is still in {self.ledger.path}; run `chamber cloud blsc cleanup "
                "--yes` NOW to stop billing."
            )

    def record(self) -> dict[str, Any]:
        plan = self.plan_
        start = self._created_mono
        end = self._deleted_mono if self._deleted_mono is not None else self.clock()
        duration = None if start is None else round(max(0.0, end - start), 1)
        price = plan.hourly_price_cny if plan else None
        record: dict[str, Any] = {
            "provider": "blsc",
            "job_name": self.job_name,
            "alias": self.alias,
            "ecs_uuid": self.ecs_uuid,
            "job_uuid": self.job_uuid,
            "zone_code": plan.spec.zone_code if plan else None,
            "ecs_model": plan.spec.ecs_model if plan else None,
            "gpus": plan.instance_type.gpus if plan else None,
            "image_id": plan.image.image_id if plan else None,
            "image_name": plan.image.name if plan else None,
            "root_disk_gb": plan.spec.root_disk_size if plan else None,
            "billing_type": plan.spec.billing_type if plan else None,
            "hourly_price_cny": price,
            "max_hourly_cny": self.config.max_hourly_cny,
            "max_minutes": self.config.max_minutes,
            "gpu_exclusive": self.config.gpu_exclusive,
            "created_at": self.created_at,
            "deleted_at": self.deleted_at,
            "duration_s": duration,
            "estimated_cost_cny": (
                round(price * duration / 3600.0, 4)
                if price is not None and duration is not None
                else None
            ),
            "deleted": self.deleted,
            "remote_exit_code": self.remote_exit_code,
            "forwarded_env": sorted(self.config.forward_env),  # names only
            "error": self.redact(self.error) if self.error else None,
        }
        return record

    def _write_record(self) -> Path | None:
        if not self._run_requested:
            return None
        self.job_dir.mkdir(parents=True, exist_ok=True)
        path = self.job_dir / RECORD_FILE
        path.write_text(self.redact(json.dumps(self.record(), indent=2)) + "\n")
        return path

    def _atexit(self) -> None:
        if self._run_requested and not self._torn_down:
            self.teardown()

    # -- full lifecycle

    def run(
        self,
        paths: Sequence[Path],
        run_args: Sequence[str] = (),
        *,
        n_concurrent: int = 1,
        rollout_config: dict[str, Any] | None = None,
    ) -> BlscRunResult:
        """The whole lifecycle (module docstring); `rollout_config`: a `--mode rl` job."""
        plan = self.plan()
        self.log("blsc: plan " + json.dumps(plan.as_dict()))
        result = BlscRunResult(plan=plan, dry_run=self.config.dry_run)
        if self.config.dry_run:
            self.log("blsc: --blsc-dry-run: RunInstances not called; nothing billed")
            return result
        main_thread = threading.current_thread() is threading.main_thread()
        previous: dict[int, Any] = {}
        if main_thread:
            for sig in (signal.SIGTERM, signal.SIGHUP):
                if sig == signal.SIGHUP and signal.getsignal(sig) == signal.SIG_IGN:
                    continue
                previous[sig] = signal.signal(sig, _raise_interrupt)
        atexit.register(self._atexit)
        try:
            self.provision(plan)
            deadline = self.clock() + self.config.max_minutes * 60.0
            ssh = self.connect()
            self.bootstrap(ssh)
            remote_tasks = self.sync_tasks(ssh, paths)
            if rollout_config is not None:
                argv = self.rollout_argv(ssh, remote_tasks, rollout_config)
            else:
                argv = self.remote_argv(remote_tasks, run_args, n_concurrent)
            remaining = deadline - self.clock()
            if remaining <= 0:
                raise BlscHostError(
                    f"--blsc-max-minutes {self.config.max_minutes} used up before the job started"
                )
            try:
                self.remote_exit_code = self.run_remote(ssh, argv, timeout=remaining)
            except TimeoutError:
                raise BlscHostError(
                    f"remote job exceeded --blsc-max-minutes {self.config.max_minutes}"
                ) from None
            result.exit_code = self.remote_exit_code
            self.log(f"blsc: pulling {self.remote_job_dir} -> {self.jobs_dir}")
            result.pulled = ssh.download(self.remote_job_dir, self.jobs_dir)
            if not result.pulled:
                self.log("blsc: warning: the remote job produced no job directory")
        except BaseException as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            try:
                self.teardown()
            finally:
                atexit.unregister(self._atexit)
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
        result.job_dir = self.job_dir
        result.record_path = self.job_dir / RECORD_FILE
        return result


def _raise_interrupt(signum: int, frame: Any) -> None:
    raise KeyboardInterrupt


# --------------------------------------------------------------------------- cleanup


@dataclass
class CleanupItem:
    alias: str | None
    ecs_uuid: str | None
    zone_code: str | None
    status: str | None
    source: str  # "ledger" | "ledger+api" | "api"
    action: str = "delete"
    deleted: bool = False
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def cleanup_candidates(
    client: BlscClient, ledger: ActiveLedger, *, ledger_only: bool = False
) -> list[CleanupItem]:
    """Ledger entries plus (unless `ledger_only`) live `chamber-*` instances."""
    items: dict[str, CleanupItem] = {}
    entries = ledger.entries()
    zones = {e.get("zone_code") for e in entries if e.get("zone_code")}
    live: list[Instance] = []
    if ledger_only:
        for zone in sorted(zones):
            live += client.list_instances(zone_code=zone)
    else:
        live = client.list_instances()
    by_alias = {i.alias: i for i in live if i.alias}
    by_uuid = {i.ecs_uuid: i for i in live}
    for entry in entries:
        inst = by_uuid.get(entry.get("ecs_uuid") or "") or by_alias.get(entry["alias"])
        if inst is None or inst.gone:
            items[entry["alias"]] = CleanupItem(
                entry["alias"], entry.get("ecs_uuid"), entry.get("zone_code"),
                inst.status if inst else "not found", "ledger", action="forget",
            )  # fmt: skip
        else:
            items[entry["alias"]] = CleanupItem(
                entry["alias"], inst.ecs_uuid, inst.zone_code or entry.get("zone_code"),
                inst.status, "ledger+api",
            )  # fmt: skip
    if not ledger_only:
        for inst in live:
            alias = inst.alias or ""
            if alias.startswith(ALIAS_PREFIX) and alias not in items and not inst.gone:
                items[inst.alias] = CleanupItem(
                    inst.alias, inst.ecs_uuid, inst.zone_code, inst.status, "api"
                )
    return list(items.values())


def cleanup(
    client: BlscClient,
    ledger: ActiveLedger,
    items: list[CleanupItem],
    *,
    timeout_s: float = 300.0,
    poll_s: float = 5.0,
) -> list[CleanupItem]:
    """Delete every `delete` item, wait until gone, and drop finished ledger entries."""
    for item in items:
        try:
            if item.action == "delete" and item.ecs_uuid:
                client.delete_instances([item.ecs_uuid], zone_code=item.zone_code)
                client.wait_instance_deleted(
                    item.ecs_uuid, zone_code=item.zone_code, timeout_s=timeout_s, poll_s=poll_s
                )
            item.deleted = True
            if item.alias:
                ledger.remove(item.alias)
        except (BlscError, BlscApiError) as exc:
            item.error = str(exc)
    return items


__all__ = [
    "ALIAS_PREFIX",
    "GPU_ZONES",
    "RECORD_FILE",
    "ActiveLedger",
    "BlscEcsHost",
    "BlscHostConfig",
    "BlscHostError",
    "BlscPlan",
    "BlscPriceCapError",
    "BlscRunResult",
    "CleanupItem",
    "OpenSshRunner",
    "SshResult",
    "SshRunner",
    "SshTarget",
    "cleanup",
    "cleanup_candidates",
    "generate_password",
    "make_alias",
    "valid_password",
]
