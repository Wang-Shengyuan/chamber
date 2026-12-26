"""Compatibility alias: this module is `chamber.spec.engines` (same module object).

Kept so existing imports and `module:attr` strings keep working; new code imports
`chamber.spec.engines` directly.
"""

import sys

from chamber.spec import engines as _impl

sys.modules[__name__] = _impl
