"""Compatibility alias: this module is `chamber.spec.schema` (same module object).

Kept so existing imports and `module:attr` strings keep working; new code imports
`chamber.spec.schema` directly.
"""

import sys

from chamber.spec import schema as _impl

sys.modules[__name__] = _impl
