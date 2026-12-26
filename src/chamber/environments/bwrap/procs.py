"""Host-side process bookkeeping for `BwrapEnvironment` (Linux `/proc`).

There is no PID namespace on the target hosts (M0 caveat C2), so a sandbox's
processes are identified on the host by either:

* their real uid, when the sandbox runs under a dedicated per-trial uid
  (`setpriv --reuid=U`, M0 caveat C1), or
* their user-namespace inode, captured from the in-sandbox server at start
  (fallback when the host user cannot `setpriv`).

`UidAllocator` hands out per-trial uids with `flock`-held lock files, so
concurrent trials and concurrent Chamber processes never share a uid.
"""

import contextlib
import fcntl
import os
import signal
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

PROC = Path("/proc")


def _pids(proc: Path = PROC) -> Iterable[int]:
    try:
        names = os.listdir(proc)
    except OSError:
        return []
    return [int(n) for n in names if n.isdigit()]


def real_uid(pid: int, proc: Path = PROC) -> int | None:
    try:
        with open(proc / str(pid) / "status") as fh:
            for line in fh:
                if line.startswith("Uid:"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def userns(pid: int, proc: Path = PROC) -> str | None:
    try:
        return os.readlink(proc / str(pid) / "ns" / "user")
    except OSError:
        return None


def pids_with_uid(uid: int, proc: Path = PROC) -> list[int]:
    return [p for p in _pids(proc) if real_uid(p, proc) == uid]


def pids_in_userns(ns: str, proc: Path = PROC, exclude: Iterable[int] = ()) -> list[int]:
    skip = {os.getpid(), *exclude}
    return [p for p in _pids(proc) if p not in skip and userns(p, proc) == ns]


def sweep(
    members: Callable[[], list[int]],
    *,
    attempts: int = 50,
    interval_s: float = 0.1,
    kill: Callable[[int, int], None] = os.kill,
) -> list[int]:
    """SIGKILL `members()` until none remain; return survivors (empty on success)."""
    remaining = members()
    for _ in range(attempts):
        if not remaining:
            return []
        for pid in remaining:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                kill(pid, signal.SIGKILL)
        time.sleep(interval_s)
        remaining = members()
    return remaining


@dataclass
class UidLease:
    uid: int
    lock_path: Path
    _fd: int | None

    def release(self) -> None:
        if self._fd is None:
            return
        with contextlib.suppress(OSError):
            fcntl.flock(self._fd, fcntl.LOCK_UN)
        with contextlib.suppress(OSError):
            os.close(self._fd)
        self._fd = None


class UidAllocator:
    """Lease one host uid from `[base, base + slots)` for the lifetime of a sandbox."""

    def __init__(
        self,
        lock_dir: Path,
        *,
        base: int = 61000,
        slots: int = 512,
        in_use: Callable[[int], bool] | None = None,
    ) -> None:
        self.lock_dir = Path(lock_dir)
        self.base = base
        self.slots = slots
        self._in_use = in_use or (lambda uid: bool(pids_with_uid(uid)))

    def acquire(self) -> UidLease:
        self.lock_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        for uid in range(self.base, self.base + self.slots):
            path = self.lock_dir / f"uid-{uid}.lock"
            fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                continue
            if self._in_use(uid):
                # Stale processes from a crashed run still own this uid; skip it.
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
                continue
            os.ftruncate(fd, 0)
            os.write(fd, f"{os.getpid()}\n".encode())
            return UidLease(uid=uid, lock_path=path, _fd=fd)
        raise RuntimeError(
            f"No free sandbox uid in [{self.base}, {self.base + self.slots}) under {self.lock_dir}"
        )


def chown_tree(root: Path, uid: int, gid: int) -> None:
    """`lchown -R` without following symlinks; missing paths are ignored."""
    if not root.exists() and not root.is_symlink():
        return
    with contextlib.suppress(OSError):
        os.lchown(root, uid, gid)
    if root.is_symlink() or not root.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            with contextlib.suppress(OSError):
                os.lchown(os.path.join(dirpath, name), uid, gid)


__all__ = [
    "UidAllocator",
    "UidLease",
    "chown_tree",
    "pids_in_userns",
    "pids_with_uid",
    "real_uid",
    "sweep",
    "userns",
]
