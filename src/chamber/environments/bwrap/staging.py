"""Root-side staging of read-only engine paths that live under untraversable host dirs.

Some engines are installed where the unprivileged sandbox uid cannot reach them, e.g. a
conda env under a `0700` `/root` (`/root/miniconda3/envs/simulation`). `bwrap` runs *after*
`setpriv` drops to the sandbox uid, so the kernel checks path traversal as that uid and
`--ro-bind /root/... /root/...` fails with `Permission denied`.

This module is the launcher the host (root) puts in front of `setpriv ... bwrap ...`:

    python3 -I staging.py SRC=STAGE [SRC=STAGE ...] -- setpriv ... bwrap ...

1. `unshare(CLONE_NEWUSER | CLONE_NEWNS)`; a forked helper (still in the initial user
   namespace, with root's `CAP_SETUID`) writes the identity map `0 0 4294967295` into the
   launcher's `uid_map` / `gid_map`, so every uid keeps its host value.
2. `mount --make-rprivate /`, then for each pair `mount --bind SRC STAGE` and
   `mount -o remount,bind,ro STAGE`. `STAGE` is a `0755` dir under the sandbox dir, so the
   sandbox uid can reach the engine files through it.
3. `exec` the command (the launcher's pid becomes `setpriv`, then `bwrap`). `bwrap` binds
   each `STAGE` back onto the engine's original path inside the sandbox.

Nothing on the host changes: no copies, no `chmod` on `/root`, and the mounts live only in
the launcher's private mount namespace, so they vanish when the sandbox exits.

Stdlib only and runnable by path (`python3 -I .../staging.py`): it never imports Chamber.
"""

import os
import subprocess
import sys
from collections.abc import Sequence

SEPARATOR = "--"
IDENTITY_MAP = "0 0 4294967295\n"
MOUNT = "mount"


def parse_args(argv: Sequence[str]) -> tuple[list[tuple[str, str]], list[str]]:
    """`SRC=STAGE ... -- CMD...` -> (pairs, cmd)."""
    args = list(argv)
    if SEPARATOR not in args:
        raise ValueError(f"usage: staging.py SRC=STAGE [SRC=STAGE ...] {SEPARATOR} CMD...")
    sep = args.index(SEPARATOR)
    pairs = []
    for item in args[:sep]:
        src, eq, stage = item.partition("=")
        if not eq or not src.startswith("/") or not stage.startswith("/"):
            raise ValueError(f"staging pair must be /SRC=/STAGE, got {item!r}")
        pairs.append((src, stage))
    cmd = args[sep + 1 :]
    if not cmd:
        raise ValueError("staging.py needs a command after --")
    return pairs, cmd


def staging_argv(
    pairs: Sequence[tuple[str, str]], cmd: Sequence[str], *, python: str | None = None
) -> list[str]:
    """The launcher argv for `pairs` in front of `cmd` (no pairs: `cmd` unchanged)."""
    if not pairs:
        return list(cmd)
    interpreter = python or sys.executable or "/usr/bin/python3"
    staged = [f"{src}={stage}" for src, stage in pairs]
    return [interpreter, "-I", os.path.abspath(__file__), *staged, SEPARATOR, *cmd]


def mount_commands(pairs: Sequence[tuple[str, str]]) -> list[list[str]]:
    """The `mount` calls the launcher runs inside its private mount namespace."""
    cmds = [[MOUNT, "--make-rprivate", "/"]]
    for src, stage in pairs:
        cmds.append([MOUNT, "--bind", src, stage])
        cmds.append([MOUNT, "-o", "remount,bind,ro", stage])
    return cmds


def _write_identity_maps(pid: int) -> None:
    for name in ("uid_map", "gid_map"):
        with open(f"/proc/{pid}/{name}", "w") as f:
            f.write(IDENTITY_MAP)


def enter_private_namespace() -> None:
    """Unshare user + mount namespaces with an identity uid/gid map; become ns root."""
    unshared_r, unshared_w = os.pipe()
    mapped_r, mapped_w = os.pipe()
    parent = os.getpid()
    helper = os.fork()
    if helper == 0:  # Helper: stays in the initial user namespace (root, CAP_SETUID).
        os.close(unshared_w)
        os.close(mapped_r)
        code = 1
        try:
            if os.read(unshared_r, 1) == b"u":
                _write_identity_maps(parent)
                os.write(mapped_w, b"m")
                code = 0
        finally:
            os._exit(code)
    os.close(unshared_r)
    os.close(mapped_w)
    try:
        os.unshare(os.CLONE_NEWUSER | os.CLONE_NEWNS)
        os.write(unshared_w, b"u")
        ok = os.read(mapped_r, 1) == b"m"
    finally:
        os.close(unshared_w)
        os.close(mapped_r)
        _, status = os.waitpid(helper, 0)
    if not ok or os.waitstatus_to_exitcode(status) != 0:
        raise RuntimeError("staging: failed to write the identity uid/gid map")
    os.setresgid(0, 0, 0)
    os.setresuid(0, 0, 0)


def main(argv: Sequence[str] | None = None) -> int:
    pairs, cmd = parse_args(sys.argv[1:] if argv is None else argv)
    enter_private_namespace()
    for mount in mount_commands(pairs):
        subprocess.run(mount, check=True)
    os.execvp(cmd[0], cmd)
    return 127  # pragma: no cover - execvp does not return


if __name__ == "__main__":
    sys.exit(main())
