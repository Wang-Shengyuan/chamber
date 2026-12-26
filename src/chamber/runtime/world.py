"""Compatibility alias: this module is `chamber.sdk.world` (same module object).

Kept so existing imports and `module:attr` strings keep working; new code imports
`chamber.sdk.world` directly.
"""

import sys

from chamber.sdk import world as _impl

sys.modules[__name__] = _impl
