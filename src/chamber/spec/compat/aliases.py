"""Resolve pre-hub public names from distribution metadata without loading plugins."""

from functools import cache
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path


@cache
def _aliases():
    try:
        entries = distribution("chamber-framework").entry_points
    except PackageNotFoundError:
        entries = ()
    groups = {}
    for entry in entries:
        if entry.group.startswith("chamber.") and entry.group.endswith("_aliases"):
            groups.setdefault(entry.group, {})[entry.name] = entry.value
    if not groups:
        # Source checkouts can run without installing the package.
        project = Path(__file__).resolve().parents[4] / "pyproject.toml"
        if project.is_file():
            import tomllib

            groups = tomllib.loads(project.read_text()).get("project", {}).get("entry-points", {})
    return groups


def aliases(group, module):
    return {
        key: value.partition(":")[2]
        for key, value in _aliases().get(f"chamber.{group}_aliases", {}).items()
        if value.partition(":")[0] == module
    }
