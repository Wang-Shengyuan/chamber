"""Compatibility alias for the original pack API, including module-level overrides."""

import sys

from chamber.spec.compat import packs as _impl

sys.modules[__name__] = _impl
