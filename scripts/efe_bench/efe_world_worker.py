"""Compatibility entry point of `bench_driver.py`: the worker is `chamber.rollout.workers.efe`.

    docker run -i --rm -v <chamber>/src:/chamber/py:ro <efe-verifier-image> \\
        python /chamber/efe_world_worker.py --kind mw|lmx --tests /tests

`$CHAMBER_PY` (default `/chamber/py`) is where Chamber's `src/` is mounted in the image.
"""

import os
import sys

sys.path.insert(0, os.environ.get("CHAMBER_PY", "/chamber/py"))

from chamber.rollout.workers.efe import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
