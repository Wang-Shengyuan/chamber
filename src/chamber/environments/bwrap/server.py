"""In-sandbox exec server for `BwrapEnvironment` (stdlib only, Python >= 3.10).

This file is copied into `<sandbox>/ctl/server.py` and run as the init process
of one persistent `bwrap` sandbox. It must not import Chamber or any third-party
package: it runs on the host's system Python inside the sandbox.

Protocol: one JSON request line per Unix-socket connection, one JSON reply (then EOF).

    {"op": "ping"}
    {"op": "exec", "cmd": str, "cwd": str | None, "env": {str: str} | None,
     "timeout": float | None}
        -> {"rc": int, "stdout": str, "stderr": str, "timed_out": bool}
    {"op": "shutdown"}  -> kills every process the server started, then exits.

Design points (from the M0 spike, see m0_bwrap_spike_report.md C4/C5):

* stdout/stderr go to files under `<ctl>/runs/`, never pipes. A command that
  backgrounds a long-lived child (the world server) would otherwise keep the
  pipe open and the exec would never return. The server reads the files back
  itself and returns the text inline, so the host never opens files the
  sandbox controls.
* One reaper thread owns `waitpid(-1)`. `subprocess.Popen` is only used to
  fork/exec (cwd, new session, fd hygiene); its `wait()`/`poll()` are never
  called, so nothing races the reaper for exit statuses. Spawning and
  registering a pid happen under the same lock the reaper takes before it
  records a status, so even an instantly-exiting child is attributed.
* The server is a child subreaper (Linux), so double-forked orphans re-parent
  to it and are reaped (and killed on shutdown) instead of escaping to init.
"""

import contextlib
import ctypes
import ctypes.util
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid

PR_SET_CHILD_SUBREAPER = 36
TIMEOUT_RC = 124


def _set_subreaper():
    if not sys.platform.startswith("linux"):
        return False
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or None, use_errno=True)
        return libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0
    except (OSError, AttributeError):
        return False


def _read_text(path, limit=64 << 20):
    with open(path, "rb") as fh:
        data = fh.read(limit + 1)
    text = data[:limit].decode("utf-8", errors="replace")
    if len(data) > limit:
        text += f"\n[chamber-bwrap: output truncated at {limit} bytes]\n"
    return text


def _exit_code(status):
    code = os.waitstatus_to_exitcode(status)
    return 128 - code if code < 0 else code


class Reaper:
    """Single owner of waitpid(-1); dispatches exit codes to waiters."""

    def __init__(self):
        self.cond = threading.Condition()
        self.tracked = {}  # pid -> Popen
        self.exited = {}  # pid -> exit code (tracked pids only)
        self.pgids = set()  # every session we created, for shutdown
        self.wake = threading.Event()
        threading.Thread(target=self._loop, name="reaper", daemon=True).start()

    def spawn(self, argv, *, cwd, env, stdout, stderr):
        with self.cond:
            proc = subprocess.Popen(
                argv,
                cwd=cwd,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
                close_fds=True,
            )
            self.tracked[proc.pid] = proc
            self.pgids.add(proc.pid)
        self.wake.set()
        return proc.pid

    def _loop(self):
        while True:
            try:
                pid, status = os.waitpid(-1, 0)
            except ChildProcessError:
                self.wake.wait(0.5)
                self.wake.clear()
                continue
            except InterruptedError:
                continue
            with self.cond:
                proc = self.tracked.pop(pid, None)
                if proc is None:
                    continue  # A re-parented orphan: reaped, nobody waits for it.
                code = _exit_code(status)
                proc.returncode = code  # Keeps Popen.__del__ from ever waiting on it.
                self.exited[pid] = code
                self.cond.notify_all()

    def wait(self, pid, timeout):
        deadline = None if timeout is None else time.monotonic() + timeout
        with self.cond:
            while pid not in self.exited:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                self.cond.wait(remaining if remaining is not None else 1.0)
            return self.exited.pop(pid)


def _proc_children():
    kids = {}
    try:
        entries = os.listdir("/proc")
    except OSError:
        return kids
    for name in entries:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat") as fh:
                ppid = int(fh.read().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            continue
        kids.setdefault(ppid, []).append(int(name))
    return kids


def descendants(root):
    kids = _proc_children()
    out, stack = [], [root]
    while stack:
        for child in kids.get(stack.pop(), []):
            out.append(child)
            stack.append(child)
    return out


class Server:
    def __init__(self, sock_path):
        self.sock_path = sock_path
        self.ctl_dir = os.path.dirname(os.path.abspath(sock_path))
        self.runs_dir = os.path.join(self.ctl_dir, "runs")
        os.makedirs(self.runs_dir, exist_ok=True)
        self.reaper = Reaper()
        self.base_env = dict(os.environ)
        self.subreaper = _set_subreaper()
        self.stopping = False

    # ------------------------------------------------------------------ ops

    def op_ping(self, _req):
        try:
            userns = os.readlink("/proc/self/ns/user")
        except OSError:
            userns = None
        return {"ok": True, "pid": os.getpid(), "userns": userns, "subreaper": self.subreaper}

    def op_exec(self, req):
        run_id = uuid.uuid4().hex
        out_path = os.path.join(self.runs_dir, run_id + ".out")
        err_path = os.path.join(self.runs_dir, run_id + ".err")
        env = dict(self.base_env)
        env.update(req.get("env") or {})
        cwd = req.get("cwd") or env.get("CHAMBER_WORKDIR") or "/"
        if not os.path.isdir(cwd):
            return {
                "rc": 1,
                "stdout": "",
                "stderr": f"chamber-bwrap: cwd does not exist: {cwd}\n",
                "timed_out": False,
            }
        try:
            with open(out_path, "wb") as out, open(err_path, "wb") as err:
                pid = self.reaper.spawn(
                    ["/bin/bash", "-c", req["cmd"]], cwd=cwd, env=env, stdout=out, stderr=err
                )
            timeout = req.get("timeout")
            rc = self.reaper.wait(pid, timeout)
            timed_out = rc is None
            if timed_out:
                self._killpg(pid)
                self.reaper.wait(pid, 10.0)
                rc = TIMEOUT_RC
            return {
                "rc": rc,
                "stdout": _read_text(out_path),
                "stderr": _read_text(err_path),
                "timed_out": timed_out,
            }
        finally:
            for path in (out_path, err_path):
                with contextlib.suppress(OSError):
                    os.unlink(path)

    @staticmethod
    def _killpg(pgid, sig=signal.SIGKILL):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, sig)

    def kill_all(self):
        """SIGKILL every session we started plus every /proc descendant, repeatedly."""
        me = os.getpid()
        for _ in range(20):
            with self.reaper.cond:
                pgids = list(self.reaper.pgids)
            for pgid in pgids:
                self._killpg(pgid)
            pids = descendants(me)
            for pid in pids:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(pid, signal.SIGKILL)
            if not pids:
                break
            time.sleep(0.05)

    # ------------------------------------------------------------------ transport

    def handle(self, conn):
        with conn:
            data = b""
            while not data.endswith(b"\n"):
                chunk = conn.recv(1 << 16)
                if not chunk:
                    break
                data += chunk
            try:
                req = json.loads(data or b"{}")
                op = req.get("op")
                if op == "shutdown":
                    self.stopping = True
                    self.kill_all()
                    conn.sendall(b'{"ok": true}\n')
                    os._exit(0)
                handler = {"ping": self.op_ping, "exec": self.op_exec}.get(op)
                resp = handler(req) if handler else {"error": f"unknown op {op!r}"}
            except Exception as exc:  # noqa: BLE001 - always answer the client
                resp = {"error": f"{type(exc).__name__}: {exc}"}
            with contextlib.suppress(OSError):
                conn.sendall((json.dumps(resp) + "\n").encode())

    def serve(self):
        def _term(_signum, _frame):
            self.kill_all()
            os._exit(0)

        signal.signal(signal.SIGTERM, _term)
        signal.signal(signal.SIGINT, _term)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self.sock_path)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(self.sock_path)
        sock.listen(64)
        print(f"CHAMBER_BWRAP_READY pid={os.getpid()} sock={self.sock_path}", flush=True)
        while True:
            conn, _ = sock.accept()
            threading.Thread(target=self.handle, args=(conn,), daemon=True).start()


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    os.umask(0o022)
    Server(argv[0] if argv else "/ctl/exec.sock").serve()


if __name__ == "__main__":
    main()
