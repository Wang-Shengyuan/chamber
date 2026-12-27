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


def fail(message: str, code: int = 1) -> None:
    """Print `message` in red on stderr and exit with `code`."""
    typer.secho(message, fg=typer.colors.RED, err=True)
    raise typer.Exit(code)


__all__ = ["FilterErrorTypeOpt", "fail"]
