"""`chamber.format`: Harbor-facing task tooling over the `chamber.spec` contract.

`lint` (Harbor lint rules), `build` (rendered Harbor files) and `runtime_spec` (the
`TaskConfig` -> `RuntimeSpec` adapter) need Harbor; `schema` is a compatibility alias of
`chamber.spec.schema`. Everything is
imported lazily (PEP 562), so `import chamber.format.schema` loads no Harbor module.
"""

from importlib import import_module
from typing import Any

_EXPORTS = {
    "CHAMBER_RULES": "chamber.format.lint",
    "lint_chamber_task": "chamber.format.lint",
    "EngineProfile": "chamber.spec.engines",
    "LowerResult": "chamber.format.runtime_spec",
    "RuntimeSpec": "chamber.spec.runtime_spec",
    "compute_engine_lock": "chamber.spec.runtime_spec",
    "lower": "chamber.format.runtime_spec",
    "lower_task_dir": "chamber.format.runtime_spec",
    "ChamberMeta": "chamber.spec.schema",
    "parse_chamber_meta": "chamber.spec.schema",
}


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(module), name)


def __dir__() -> list[str]:
    return sorted([*globals(), *_EXPORTS])


__all__ = sorted(_EXPORTS)
