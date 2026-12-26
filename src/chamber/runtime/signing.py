"""Compatibility alias: this module is `chamber.sdk.record` (same module object).

Kept so existing imports and `module:attr` strings keep working; new code imports
`chamber.sdk.record` directly.
"""

import sys

from chamber.sdk import record as _impl

sys.modules[__name__] = _impl
