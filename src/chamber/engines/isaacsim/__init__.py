"""`isaacsim@5.1`: NVIDIA Isaac Sim 5.1 (Kit 107.3, Python 3.11) worlds.

Each adapter starts Kit with its own arguments.
`native` holds `IsaacSimNativeWorld`, the chamber/0.4 native world (the manifest's
`default_adapter`); `kit` holds the generic Kit helpers, including the `kit` GL backend
the manifest declares in `[graphics]`. Nothing here imports Isaac Sim at module import time.
"""

import sys

from chamber.engines.isaacsim import eval_layout
from chamber.spec.compat.aliases import aliases

for _alias in aliases("layout", eval_layout.__name__):
    sys.modules[f"{__name__}.{_alias}"] = eval_layout
    globals()[_alias] = eval_layout
