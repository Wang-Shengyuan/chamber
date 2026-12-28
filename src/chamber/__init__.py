"""Chamber: a physical-world agent evaluation platform built on Harbor."""

import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _resolve_version() -> str:
    # Prefer the checkout's pyproject.toml when running from source (including PYTHONPATH
    # over an older installed wheel).
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    if pyproject.is_file():
        try:
            project = tomllib.loads(pyproject.read_text()).get("project", {})
            if project.get("name") == "chamber-framework" and isinstance(
                project.get("version"), str
            ):
                return project["version"]
        except (OSError, ValueError):
            pass
    try:
        return version("chamber-framework")
    except PackageNotFoundError:  # Running directly from an unpacked source tree.
        return "0.1.5"


__version__ = _resolve_version()
