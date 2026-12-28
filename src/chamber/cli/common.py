"""Helpers shared by the `chamber` CLI modules (`main`, `cloud`)."""

from typing import Annotated

import typer

FilterErrorTypeOpt = Annotated[
    list[str] | None,
    typer.Option(
        "-f",
        "--filter-error-type",
        help="Retry these error types on --resume (repeatable, replaces CancelledError).",
    ),
]
RequestTimeoutOpt = Annotated[
    float | None,
    typer.Option("--request-timeout", help="Seconds per model request, within the episode limit."),
]
EpisodeTimeoutOpt = Annotated[
    float | None,
    typer.Option(
        "--episode-timeout-s",
        help="Seconds per episode. Defaults to the largest dataset limit or 900.",
    ),
]
MaxIdleTurnsOpt = Annotated[
    int | None,
    typer.Option(min=1, help="Consecutive vlm-tools turns without a control step (default 10)."),
]


def fail(message: str, code: int = 1) -> None:
    """Print `message` in red on stderr and exit with `code`."""
    typer.secho(message, fg=typer.colors.RED, err=True)
    raise typer.Exit(code)


__all__ = [
    "EpisodeTimeoutOpt",
    "FilterErrorTypeOpt",
    "MaxIdleTurnsOpt",
    "RequestTimeoutOpt",
    "fail",
]
