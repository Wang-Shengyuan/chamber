"""Pure helpers for `BwrapEnvironment`: rootfs layout, bwrap argv, Dockerfile-lite.

Nothing here spawns processes, so all of it is unit-testable on any OS.

Rootfs (verified on 5090b in M0, report section 2): a `--tmpfs /` root with
the host's `/usr`, `/etc`, `/opt`, `/sys` read-only, `/bin` & co. as symlinks
into `/usr`, and per-sandbox writable directories bound at `/app`, `/tests`,
`/logs`, `/tmp`, `/installed-agent`, `/root` (HOME) and `/ctl`. There is no
`/solution` bind: non-oracle agents see no `/solution` at all, and Harbor's
`OracleAgent` creates it on the sandbox's private tmpfs root when it uploads
`solution/` (`upload_dir` runs `mkdir -p /solution` inside the sandbox).
Harbor's trial mounts (`/logs/agent`, `/logs/verifier`, `/logs/artifacts`)
are bound on top, deepest last.

Read-only scene assets mount under `/opt/chamber/assets` (chamber/0.3). The host's `/opt`
is read-only, so a sandbox with such binds gets a tmpfs `/opt` that re-binds every host
`/opt/<entry>` read-only, then the asset binds, then `--remount-ro /opt`.

With `system_root` (an unpacked OCI image rootfs, `chamber.environments.oci_rootfs`), `/usr`,
`/etc` and `/opt` come from that rootfs instead of the host, so an engine's standard
`docker_image` runs under bwrap without a host venv; `/bin` & co. are symlinks into its
`/usr` (merged-usr images) or binds of its real dirs.
"""

import os
import shlex
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

# Sandbox directory name (under the per-sandbox host dir) -> sandbox path.
SANDBOX_DIRS: dict[str, str] = {
    "app": "/app",
    "tests": "/tests",
    "logs": "/logs",
    "tmp": "/tmp",
    "installed-agent": "/installed-agent",
    "home": "/root",
    "ctl": "/ctl",
}
CTL_DIR = "/ctl"
# Created on demand (tmpfs root) only when Harbor's OracleAgent uploads solution/.
SOLUTION_DIR = "/solution"
# Host-owned, read-only inside the sandbox: uploads are staged here by the host
# and copied into place by an in-sandbox `cp`, so the host never writes into a
# directory the sandbox controls (which could hold planted symlinks).
XFER_DIR = "/xfer"
XFER_NAME = "xfer"
# Downloads are copied here by an in-sandbox `cp`, then read by the host.
OUTBOX_DIR = "/ctl/outbox"
SOCKET_NAME = "exec.sock"
SERVER_NAME = "server.py"
SYSTEM_RO_BINDS: tuple[str, ...] = ("/usr", "/etc", "/opt", "/sys")
OPT_DIR = "/opt"
USR_SYMLINKS: tuple[tuple[str, str], ...] = (
    ("usr/bin", "/bin"),
    ("usr/sbin", "/sbin"),
    ("usr/lib", "/lib"),
    ("usr/lib64", "/lib64"),
)
GPU_CONTROL_NODES: tuple[str, ...] = (
    "/dev/nvidiactl",
    "/dev/nvidia-uvm",
    "/dev/nvidia-uvm-tools",
    "/dev/nvidia-modeset",
)
DEFAULT_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
# Sockets are limited to 108 bytes on Linux (104 on macOS) including the NUL.
MAX_SOCKET_PATH = 100


@dataclass(frozen=True)
class Bind:
    """One bind mount: host `source` -> sandbox `target`."""

    source: str
    target: str
    read_only: bool = False
    dev: bool = False

    def args(self) -> list[str]:
        flag = "--dev-bind" if self.dev else ("--ro-bind" if self.read_only else "--bind")
        return [flag, self.source, self.target]


@dataclass
class SandboxLayout:
    """Everything needed to render one bwrap invocation."""

    sandbox_dir: Path
    server_python: str = "/usr/bin/python3"
    hostname: str = "chamber-trial"
    unshare_net: bool = True
    workdir: str = "/app"
    env: dict[str, str] = field(default_factory=dict)
    extra_binds: list[Bind] = field(default_factory=list)  # Harbor trial/user mounts.
    ro_binds: list[str] = field(default_factory=list)  # e.g. the Chamber and engine venvs.
    # Read-only host dir -> different sandbox path, e.g. the task's staged world/ dir.
    ro_mounts: list[Bind] = field(default_factory=list)
    # Engine binds (host source -> sandbox target): read-only engine dirs, possibly staged
    # (source = a root-staged mount point, `staging.py`), plus writable per-trial overlays
    # inside them. Always emitted after the writable sandbox dirs, sorted by depth, so a
    # target under `/root` or `/tmp` is not hidden by `--bind <home> /root`.
    engine_binds: list[Bind] = field(default_factory=list)
    # Root-side staging pairs (untraversable host source -> 0755 staging dir).
    staged: list[tuple[str, str]] = field(default_factory=list)
    staging_python: str | None = None
    gpu_ids: list[int] = field(default_factory=list)
    gpu_dev_root: str = "/dev"
    setpriv_uid: int | None = None
    bwrap_path: str = "bwrap"
    setpriv_path: str = "setpriv"
    # An unpacked OCI image rootfs providing /usr, /etc, /opt (None: the host's), and the
    # path bwrap binds it from (a root-staged mount point, `staging.py`; None: itself).
    system_root: str | None = None
    system_bind_root: str | None = None
    existing_paths: frozenset[str] | None = None  # Test hook; None = check the host.
    opt_entries: tuple[str, ...] | None = None  # Test hook; None = list the host's /opt.

    # ------------------------------------------------------------------ paths

    def host_dir(self, name: str) -> Path:
        return self.sandbox_dir / name

    @property
    def ctl_host_dir(self) -> Path:
        return self.host_dir("ctl")

    @property
    def socket_path(self) -> Path:
        return self.ctl_host_dir / SOCKET_NAME

    def _exists(self, path: str) -> bool:
        if self.existing_paths is not None:
            return path in self.existing_paths
        return Path(path).exists()

    def shadows_opt(self) -> bool:
        """Some engine bind (e.g. an asset) targets a path inside `/opt`."""
        opt = PurePosixPath(OPT_DIR)
        return any(
            PurePosixPath(b.target) != opt and PurePosixPath(b.target).is_relative_to(opt)
            for b in self.engine_binds
        )

    def system_path(self, path: str, *, bind: bool = False) -> str:
        """Host path of a system dir (`/usr`, ...): under `system_root`, else the host's.

        `bind=True`: the path bwrap binds it from (under `system_bind_root` when staged).
        """
        if self.system_root is None:
            return path
        root = (self.system_bind_root or self.system_root) if bind else self.system_root
        return str(Path(root) / path.lstrip("/"))

    def _opt_entries(self) -> list[str]:
        if self.opt_entries is not None:
            return list(self.opt_entries)
        try:
            return sorted(os.listdir(self.system_path(OPT_DIR)))
        except OSError:
            return []

    def _opt_args(self) -> list[str]:
        """`/opt` as a tmpfs holding read-only re-binds of every system `/opt/<entry>`."""
        args = ["--tmpfs", OPT_DIR]
        for name in self._opt_entries():
            path = f"{OPT_DIR}/{name}"
            args += ["--ro-bind-try", self.system_path(path, bind=True), path]
        return args

    def _system_args(self) -> list[str]:
        """Read-only `/usr`, `/etc`, `/opt`, `/sys` and the `/bin`-style links."""
        args: list[str] = []
        shadow_opt = self.shadows_opt()
        for path in SYSTEM_RO_BINDS:
            host = path if path == "/sys" else self.system_path(path)
            if path == OPT_DIR and shadow_opt:
                args += self._opt_args()
            elif path == "/usr" or self._exists(host):
                source = path if path == "/sys" else self.system_path(path, bind=True)
                args += ["--ro-bind", source, path]
        for link, target in USR_SYMLINKS:
            real = Path(self.system_path(target))
            if self.system_root is not None and real.is_dir() and not real.is_symlink():
                # A non-merged-usr image.
                args += ["--ro-bind", self.system_path(target, bind=True), target]
            else:
                args += ["--symlink", link, target]
        return args

    @property
    def xfer_host_dir(self) -> Path:
        return self.host_dir(XFER_NAME)

    def base_binds(self) -> list[Bind]:
        binds = [Bind(str(self.host_dir(name)), target) for name, target in SANDBOX_DIRS.items()]
        return [*binds, Bind(str(self.xfer_host_dir), XFER_DIR, read_only=True)]

    def all_binds(self) -> list[Bind]:
        """Writable sandbox dirs + Harbor mounts, parents before children."""
        binds = self.base_binds() + list(self.extra_binds)
        # Stable sort by depth: bwrap applies mounts in argv order, so a parent
        # bind must precede binds nested under it.
        return sorted(binds, key=lambda b: len(PurePosixPath(b.target).parts))

    def gpu_binds(self) -> list[Bind]:
        if not self.gpu_ids:
            return []
        nodes = [n for n in GPU_CONTROL_NODES if self._exists(n)]
        nodes += [f"{self.gpu_dev_root}/nvidia{i}" for i in self.gpu_ids]
        return [Bind(n, n, dev=True) for n in nodes]

    def sandbox_env(self) -> dict[str, str]:
        env = {
            "HOME": "/root",
            "PATH": DEFAULT_PATH,
            "HOSTNAME": self.hostname,
            "LANG": "C.UTF-8",
            "CHAMBER_SANDBOX": "bwrap",
            "CHAMBER_DEV_ONLY": "1",
            "CHAMBER_WORKDIR": self.workdir,
        }
        if self.gpu_ids:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(len(self.gpu_ids)))
            env["NVIDIA_VISIBLE_DEVICES"] = env["CUDA_VISIBLE_DEVICES"]
            env["CHAMBER_HOST_GPUS"] = ",".join(str(i) for i in self.gpu_ids)
            env["CHAMBER_HOST_GPU"] = env["CHAMBER_HOST_GPUS"]
        else:
            env["CUDA_VISIBLE_DEVICES"] = ""
        env.update(self.env)
        return env

    # ------------------------------------------------------------------ argv

    def bwrap_args(self) -> list[str]:
        args = [self.bwrap_path, "--unshare-user", "--uid", "0", "--gid", "0"]
        if self.unshare_net:
            args.append("--unshare-net")
        args += ["--unshare-ipc", "--unshare-uts", "--hostname", self.hostname]
        args += ["--die-with-parent", "--clearenv", "--tmpfs", "/"]
        shadow_opt = self.shadows_opt()
        args += self._system_args()
        system_ro, nested_ro = self.split_ro_binds()
        for path in system_ro:
            args += ["--ro-bind", path, path]
        args += ["--bind", "/proc", "/proc", "--dev", "/dev", "--tmpfs", "/dev/shm"]
        for bind in self.gpu_binds():
            args += bind.args()
        for bind in self.all_binds():
            args += bind.args()
        for bind in self.ro_mounts:
            args += ["--ro-bind", bind.source, bind.target]
        for bind in self.nested_binds(nested_ro):
            args += bind.args()
        if shadow_opt:
            args += ["--remount-ro", OPT_DIR]  # After the asset mount points were created.
        for key, value in sorted(self.sandbox_env().items()):
            args += ["--setenv", key, value]
        args += ["--chdir", "/"]
        args += [self.server_python, "-u", f"{CTL_DIR}/{SERVER_NAME}", f"{CTL_DIR}/{SOCKET_NAME}"]
        return args

    def _under_writable(self, path: str) -> bool:
        pp = PurePosixPath(path)
        return any(
            pp != PurePosixPath(b.target) and pp.is_relative_to(b.target)
            for b in self.all_binds()
            if not b.read_only and not b.dev
        )

    def split_ro_binds(self) -> tuple[list[str], list[str]]:
        """`ro_binds` -> (bound before the writable dirs, nested under one of them)."""
        system = [p for p in self.ro_binds if not self._under_writable(p)]
        nested = [p for p in self.ro_binds if self._under_writable(p)]
        return system, nested

    def nested_binds(self, nested_ro: Sequence[str] = ()) -> list[Bind]:
        """Binds emitted after every writable sandbox dir: parents before children."""
        binds = [Bind(p, p, read_only=True) for p in nested_ro] + list(self.engine_binds)
        return sorted(binds, key=lambda b: len(PurePosixPath(b.target).parts))

    def argv(self) -> list[str]:
        args = self.bwrap_args()
        if self.setpriv_uid is not None:
            uid = str(self.setpriv_uid)
            prefix = [self.setpriv_path, f"--reuid={uid}", f"--regid={uid}", "--clear-groups"]
            args = prefix + args
        if self.staged:
            from chamber.environments.bwrap.staging import staging_argv

            args = staging_argv(self.staged, args, python=self.staging_python)
        return args

    def command_line(self) -> str:
        return shlex.join(self.argv())

    # ------------------------------------------------------------------ host mapping

    def host_path(self, sandbox_path: str) -> Path | None:
        """Host path backing a writable sandbox path (deepest bind wins), else None."""
        path = PurePosixPath(sandbox_path)
        best: Bind | None = None
        for bind in self.all_binds():
            if bind.read_only or bind.dev:
                continue
            target = PurePosixPath(bind.target)
            deeper = best is None or len(target.parts) > len(PurePosixPath(best.target).parts)
            if path.is_relative_to(target) and deeper:
                best = bind
        if best is None:
            return None
        rel = path.relative_to(best.target)
        return Path(best.source).joinpath(*rel.parts)


# --------------------------------------------------------------------------- Dockerfile-lite


@dataclass(frozen=True)
class DockerfileLite:
    """The subset of a Dockerfile a host-OS sandbox can honor.

    `ENV` and `WORKDIR` are applied; `COPY` of build-context files is replayed
    as host copies; `FROM`/`RUN`/everything else is ignored (bwrap runs the
    host OS plus a pre-built venv, not the image). Ignored instructions are
    reported so the caller can log them.
    """

    env: dict[str, str]
    workdir: str | None
    copies: tuple[tuple[tuple[str, ...], str], ...]  # (sources, dest)
    ignored: tuple[str, ...]


def _logical_lines(text: str) -> Iterable[str]:
    buf = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not buf and (not line or line.startswith("#")):
            continue
        if line.endswith("\\"):
            buf += line[:-1] + " "
            continue
        yield (buf + line).strip()
        buf = ""
    if buf.strip():
        yield buf.strip()


def _parse_env(rest: str) -> dict[str, str]:
    parts = shlex.split(rest)
    if parts and "=" not in parts[0]:
        return {parts[0]: " ".join(parts[1:])}
    out: dict[str, str] = {}
    for part in parts:
        key, _, value = part.partition("=")
        out[key] = value
    return out


def parse_dockerfile(text: str) -> DockerfileLite:
    env: dict[str, str] = {}
    workdir: str | None = None
    copies: list[tuple[tuple[str, ...], str]] = []
    ignored: list[str] = []
    for line in _logical_lines(text):
        instr, _, rest = line.partition(" ")
        name = instr.upper()
        rest = rest.strip()
        if name == "ENV":
            env.update(_parse_env(rest))
        elif name == "WORKDIR":
            path = rest.strip("\"'")
            workdir = path if path.startswith("/") else str(PurePosixPath(workdir or "/") / path)
        elif name in ("COPY", "ADD"):
            parts = [p for p in shlex.split(rest) if not p.startswith("--")]
            if len(parts) >= 2 and not any("://" in p for p in parts):
                copies.append((tuple(parts[:-1]), parts[-1]))
            else:
                ignored.append(line)
        elif name in ("FROM", "RUN", "CMD", "ENTRYPOINT", "EXPOSE", "LABEL", "USER", "ARG"):
            if name != "FROM":
                ignored.append(line)
        else:
            ignored.append(line)
    return DockerfileLite(env=env, workdir=workdir, copies=tuple(copies), ignored=tuple(ignored))


def resolve_copy(
    context_dir: Path, sources: Sequence[str], dest: str, workdir: str | None
) -> list[tuple[Path, str]]:
    """Expand one `COPY` into `(host_source, sandbox_dest)` pairs.

    Follows Docker's rules for the common cases: a directory source copies its
    contents into `dest`; a file source lands at `dest` (or inside it when
    `dest` ends with `/` or there are several sources). Sources may not escape
    the build context.
    """
    base = PurePosixPath(workdir or "/")
    dest_path = PurePosixPath(dest) if dest.startswith("/") else base / dest
    into_dir = dest.endswith("/") or len(sources) > 1
    root = context_dir.resolve()
    pairs: list[tuple[Path, str]] = []
    for src in sources:
        matches = sorted(root.glob(src)) if any(c in src for c in "*?[") else [root / src]
        for match in matches:
            resolved = match.resolve()
            if not resolved.is_relative_to(root):
                raise ValueError(f"COPY source {src!r} escapes the build context")
            if not resolved.exists():
                raise FileNotFoundError(f"COPY source {src!r} not found in {context_dir}")
            if resolved.is_dir():
                pairs.append((resolved, str(dest_path)))
            elif into_dir:
                pairs.append((resolved, str(dest_path / resolved.name)))
            else:
                pairs.append((resolved, str(dest_path)))
    return pairs


def env_lines(env: Mapping[str, str]) -> str:
    return "\n".join(f"{k}={v}" for k, v in sorted(env.items()))


__all__ = [
    "CTL_DIR",
    "DEFAULT_PATH",
    "OUTBOX_DIR",
    "XFER_DIR",
    "XFER_NAME",
    "GPU_CONTROL_NODES",
    "MAX_SOCKET_PATH",
    "SANDBOX_DIRS",
    "SOLUTION_DIR",
    "SERVER_NAME",
    "SOCKET_NAME",
    "Bind",
    "DockerfileLite",
    "SandboxLayout",
    "env_lines",
    "parse_dockerfile",
    "resolve_copy",
]
