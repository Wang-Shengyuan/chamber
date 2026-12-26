"""Compatibility alias: this module is `chamber.sdk.png` (same module object).

Kept so existing imports and `module:attr` strings keep working; new code imports
`chamber.sdk.png` directly.
"""

import sys

from chamber.sdk import png as _impl

sys.modules[__name__] = _impl
