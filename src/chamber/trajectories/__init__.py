"""`chamber.trajectories`: turn Chamber / Harbor job dirs into training datasets (a library).

* `collector`: discover trials, verify records, classify success / failure / error.
* `lerobot_v3`: LeRobot v3.0 datasets (parquet + mp4) for VLA / world models.
* `atif`: Harbor ATIF trajectories and messages-format JSONL for VLM / coding agents.
* `cli`: the `export | inspect` Typer app (`pack_app`), no longer mounted on the `chamber`
  CLI (run it with `python -c "from chamber.trajectories.cli import pack_app; pack_app()"`).

Renamed from `chamber.pack` (no relation to benchmark runtime packs, `chamber.spec.packs`);
the on-disk dataset format stays `chamber.pack/1`.
"""

from chamber.trajectories.collector import (
    MANIFEST_NAME,
    Episode,
    check_integrity,
    collect,
    export_pack,
    filter_episodes,
)

__all__ = [
    "MANIFEST_NAME",
    "Episode",
    "check_integrity",
    "collect",
    "export_pack",
    "filter_episodes",
]
