"""Version gates at load time and the original engine-lock representation."""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from chamber.spec.schema import ChamberMeta

FORMAT_V01 = "chamber/0.1"
FORMAT_V02 = "chamber/0.2"
FORMAT_V03 = "chamber/0.3"


def normalize_legacy(data: dict[str, Any]) -> dict[str, Any]:
    """Unversioned tasks use v0.1 semantics. Preserve the original fields for lock hashing."""
    return data if "format" in data else {"format": FORMAT_V01, **data}


def validate_legacy(meta: "ChamberMeta") -> None:
    """Validate the original dialect before exposing the common ChamberMeta model."""
    from chamber.spec.schema import FORMAT_V04

    if meta.world is not None and meta.world.controller is not None:
        raise ValueError(f"world.controller requires format = {FORMAT_V04!r}")
    if meta.build is not None:
        missing = [i.name for i in meta.build.inputs if i.sha256 is None]
        if missing:
            raise ValueError(f"build.inputs {missing} need a `sha256`")
    used = meta.world.uses_v02_fields() if meta.world is not None else []
    if used and meta.format == FORMAT_V01:
        raise ValueError(
            f"world.{', world.'.join(used)} require format = {FORMAT_V02!r} "
            f"(this table says {FORMAT_V01!r})"
        )
    used = [f"world.{f}" for f in (meta.world.uses_v03_fields() if meta.world else [])]
    used += [name for name in ("embodiment", "source") if getattr(meta, name) is not None]
    used += meta.build.uses_v03_fields() if meta.build is not None else []
    used += meta.verify.uses_v03_fields()
    if used and not meta.is_v03:
        raise ValueError(
            f"{', '.join(used)} require format = {FORMAT_V03!r} (this table says {meta.format!r})"
        )
    w = meta.world
    if w is None:
        return
    if meta.format == FORMAT_V03 and w.entry is None:
        raise ValueError(
            'format = "chamber/0.3" world tasks need world.entry (`pack:<pack>/<Class>`, '
            "`kit:<engine>/<Class>` or `world/<path>.py:<Class>`) instead of world.adapter"
        )
    if w.entry is not None and w.entry.startswith("pack:"):
        pack = w.entry.removeprefix("pack:").partition("/")[0]
        if pack not in {p.name for p in w.packs}:
            raise ValueError(f"world.entry {w.entry!r} needs pack {pack!r} in world.packs")


# chamber/0.3 additions, absent from `chamber.runtime/0.2` JSON (keeps v0.1/v0.2 locks).
_V03_TOP_KEYS = ("embodiment", "source")
_V03_WORLD_KEYS = ("entry", "packs", "controls")


def v02_payload(data: dict) -> dict:
    """Remove fields unavailable in runtime/0.2 before computing a legacy lock."""
    for key in _V03_TOP_KEYS:
        data.pop(key, None)
    for asset in data.get("readonly_assets") or []:
        asset.pop("format", None)
    world = data.get("world")
    if world is not None:
        for key in _V03_WORLD_KEYS:
            world.pop(key, None)
        for track in (world.get("tracks") or {}).values():
            track.pop("controls", None)
    return data
