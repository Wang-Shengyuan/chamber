"""Export job directories as training datasets, and inspect packs (`pack_app`).

No longer mounted on the `chamber` CLI (chamber/0.4 removed `chamber pack`); scripts run it
as `python -c "from chamber.trajectories.cli import pack_app; pack_app()" export ...`.
"""

import json
from pathlib import Path
from typing import Annotated

import typer

from chamber.trajectories.collector import (
    FILTERS,
    MANIFEST_NAME,
    check_integrity,
    export_pack,
)

FORMATS = ("lerobot-v3", "atif", "jsonl", "all")

pack_app = typer.Typer(
    help="Export Chamber / Harbor job dirs as LeRobot v3 and ATIF / JSONL datasets.",
    no_args_is_help=True,
)


def _formats(value: str) -> list[str]:
    names = [v.strip() for v in value.split(",") if v.strip()]
    bad = sorted(set(names) - set(FORMATS))
    if bad or not names:
        raise typer.BadParameter(f"--format must be one of {list(FORMATS)} (comma-separated)")
    return ["lerobot-v3", "atif", "jsonl"] if "all" in names else names


@pack_app.command("export")
def export_cmd(
    job_dirs: Annotated[list[Path], typer.Argument(help="Harbor job dir(s) (jobs/<name>).")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Output pack directory.")],
    format: Annotated[  # noqa: A002 - the CLI option name
        str, typer.Option("--format", "-f", help="lerobot-v3 | atif | jsonl | all (comma list).")
    ] = "all",
    filter: Annotated[  # noqa: A002 - the CLI option name
        str, typer.Option("--filter", help="all | success | failure | error.")
    ] = "all",
    fps: Annotated[int, typer.Option(help="LeRobot frames per second.")] = 10,
    task_dir: Annotated[
        list[Path] | None,
        typer.Option("--task-dir", help="Task dir(s) or parents, to resolve task metadata."),
    ] = None,
    threshold: Annotated[
        float, typer.Option(help="rewards[success-key] >= threshold counts as success.")
    ] = 1.0,
    success_key: Annotated[str, typer.Option(help="Reward key that defines success.")] = "success",
    video: Annotated[
        str, typer.Option(help="auto | mp4 (ffmpeg) | image (PNG cells in parquet).")
    ] = "auto",
) -> None:
    """Collect every trial (success, failure and error episodes) and write the pack."""
    if filter not in FILTERS:
        raise typer.BadParameter(f"--filter must be one of {list(FILTERS)}")
    if video not in ("auto", "mp4", "image"):
        raise typer.BadParameter("--video must be auto, mp4 or image")
    missing = [str(j) for j in job_dirs if not j.is_dir()]
    if missing:
        raise typer.BadParameter(f"not a directory: {missing}")
    report = export_pack(
        job_dirs,
        out,
        formats=_formats(format),
        outcome_filter=filter,
        fps=fps,
        task_dirs=task_dir or [],
        threshold=threshold,
        success_key=success_key,
        video=video,
    )
    c, e = report["counts"]["collected"], report["counts"]["exported"]
    typer.echo(
        f"collected {c['total']} trial(s): {c['success']} success / {c['failure']} failure / "
        f"{c['error']} error; exported {e['total']} (--filter {filter})"
    )
    for name, info in report["formats"].items():
        typer.echo(f"  {name}: {json.dumps(info, default=str)}")
    typer.echo(f"manifest: {report['manifest']}")


def inspect_pack(pack_dir: Path) -> dict:
    """A summary of a pack directory (also used by `inspect`)."""
    manifest = json.loads((pack_dir / MANIFEST_NAME).read_text())
    ok, problems = check_integrity(pack_dir)
    summary: dict = {
        "pack_dir": str(pack_dir),
        "filter": manifest.get("filter"),
        "counts": manifest.get("counts"),
        "formats": manifest.get("formats"),
        "tasks": sorted(manifest.get("tasks") or {}),
        "integrity_ok": ok,
        "integrity_problems": problems,
        "files": len(manifest.get("files") or {}),
    }
    info_path = pack_dir / "lerobot" / "meta" / "info.json"
    if info_path.is_file():
        info = json.loads(info_path.read_text())
        chamber_path = info_path.parent / "chamber.json"
        chamber = json.loads(chamber_path.read_text()) if chamber_path.is_file() else {}
        features = info.get("features") or {}
        summary["lerobot"] = {
            "codebase_version": info.get("codebase_version"),
            "episodes": info.get("total_episodes"),
            "frames": info.get("total_frames"),
            "fps": info.get("fps"),
            "robot_type": info.get("robot_type"),
            "action_dim": (features.get("action") or {}).get("shape", [0])[0],
            "state_dim": (features.get("observation.state") or {}).get("shape", [0])[0],
            "cameras": chamber.get("cameras", []),
            "video_mode": chamber.get("video_mode"),
            "outcomes": chamber.get("outcomes"),
        }
    return summary


@pack_app.command("inspect")
def inspect_cmd(
    pack_dir: Annotated[Path, typer.Argument(help="A directory written by `export`.")],
    as_json: Annotated[bool, typer.Option("--json", help="Print the summary as JSON.")] = False,
) -> None:
    """Summarize a pack: episodes, success / failure breakdown, cameras, dims, integrity."""
    if not (pack_dir / MANIFEST_NAME).is_file():
        typer.echo(f"error: {pack_dir} has no {MANIFEST_NAME}", err=True)
        raise typer.Exit(2)
    s = inspect_pack(pack_dir)
    if as_json:
        typer.echo(json.dumps(s, indent=2, default=str))
    else:
        e = (s["counts"] or {}).get("exported", {})
        typer.echo(f"pack: {s['pack_dir']} (filter={s['filter']})")
        typer.echo(
            f"episodes: {e.get('total', 0)} = {e.get('success', 0)} success / "
            f"{e.get('failure', 0)} failure / {e.get('error', 0)} error"
        )
        typer.echo(f"tasks: {', '.join(s['tasks']) or '-'}")
        lr = s.get("lerobot")
        if lr:
            typer.echo(
                f"lerobot {lr['codebase_version']}: {lr['episodes']} episodes, {lr['frames']} "
                f"frames @ {lr['fps']} fps, action_dim={lr['action_dim']}, "
                f"state_dim={lr['state_dim']}, cameras={lr['cameras']} ({lr['video_mode']})"
            )
        for name in ("atif", "jsonl"):
            if name in (s["formats"] or {}):
                typer.echo(f"{name}: {json.dumps(s['formats'][name])}")
        status = "ok" if s["integrity_ok"] else f"FAILED ({len(s['integrity_problems'])})"
        typer.echo(f"integrity: {status} over {s['files']} file(s)")
        for problem in s["integrity_problems"][:10]:
            typer.echo(f"  {problem}")
    if not s["integrity_ok"]:
        raise typer.Exit(1)


__all__ = ["inspect_pack", "pack_app"]
