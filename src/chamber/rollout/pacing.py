"""Process-shared spacing between camera capture starts on one GPU."""

import os
import time
from pathlib import Path


class RenderPacer:
    def __init__(self, render_pace_ms=0.0, *, directory=None, gpu=None):
        self.interval = render_pace_ms / 1000
        gpu = (
            gpu
            if gpu is not None
            else os.getenv("CHAMBER_GPU_INDEX", os.getenv("CUDA_VISIBLE_DEVICES", "0")).split(",")[
                0
            ]
        )
        self.path = (
            Path(directory or os.getenv("CHAMBER_PACE_DIR") or "/tmp")
            / f"chamber-pace-{os.getuid()}-{gpu}"
        )

    def __call__(self):
        if not self.interval:
            return
        import fcntl

        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "r+") as file:
            fcntl.flock(file, fcntl.LOCK_EX)
            previous = float(file.read() or 0)
            elapsed = time.monotonic() - previous
            if 0 <= elapsed < self.interval:
                time.sleep(self.interval - elapsed)
            file.seek(0)
            file.write(str(time.monotonic()))
            file.truncate()
            file.flush()
