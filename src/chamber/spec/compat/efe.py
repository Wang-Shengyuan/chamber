"""Recognize upstream trajectory imports before applying Chamber dataset defaults."""

from collections.abc import Mapping
from typing import Any

EFE_SCHEMA_VERSION = "1.3"
EFE_TASK_TYPE = "trajectory"
EFE_NAME_PREFIX = "embodied-first-exam/"


def is_efe(data: Mapping[str, Any]) -> bool:
    meta = data.get("metadata") or {}
    if not isinstance(meta, Mapping) or "chamber" in meta:
        return False
    name = str((data.get("task") or {}).get("name") or "")
    versioned = str(data.get("schema_version")) == EFE_SCHEMA_VERSION
    return (versioned and meta.get("task_type") == EFE_TASK_TYPE) or name.startswith(
        EFE_NAME_PREFIX
    )
