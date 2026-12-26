"""Linux session leader, independent of simulator signal handlers and the Python GIL.

Run in isolated mode before importing any benchmark. An async/Ray host must not
run Python preexec hooks after fork. Keep the death signal here across worker
execs, and adopt grandchildren so a container PID 1 need not reap them.
"""

import ctypes
import os
import shutil
import signal
import subprocess
import sys
import time


def main() -> int:
    parent = int(sys.argv[1])
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    libc = ctypes.CDLL(None, use_errno=True)
    for option, value in ((1, signal.SIGTERM), (36, 1)):  # PDEATHSIG, CHILD_SUBREAPER
        if libc.prctl(option, value, 0, 0, 0):
            raise OSError(ctypes.get_errno(), "worker prctl")
    if os.getppid() != parent:  # Parent died before prctl.
        stopping = True
    status = 1
    if not stopping:
        worker = subprocess.Popen(sys.argv[2:])
        os.close(0)
        os.close(1)
        while not stopping:
            try:
                status = worker.wait(timeout=0.2)
                break
            except subprocess.TimeoutExpired:
                pass

    # The worker may already be gone while its renderer is still alive.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    os.killpg(0, signal.SIGTERM)
    deadline = time.monotonic() + 1
    try:
        while time.monotonic() < deadline:
            if os.waitpid(-1, os.WNOHANG)[0] == 0:
                time.sleep(0.02)
    except ChildProcessError:
        return status
    finally:
        if os.getppid() != parent:
            shutil.rmtree(os.environ["CHAMBER_WORKER_SCRATCH"], ignore_errors=True)
    # If a helper ignored TERM and the host died, there is no external closer.
    os.killpg(0, signal.SIGKILL)
    return status


if __name__ == "__main__":
    sys.exit(main())
