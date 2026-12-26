"""Helpers shared by the `chamber` CLI modules (`main`, `cloud`)."""

import typer


def fail(message: str, code: int = 1) -> None:
    """Print `message` in red on stderr and exit with `code`."""
    typer.secho(message, fg=typer.colors.RED, err=True)
    raise typer.Exit(code)


__all__ = ["fail"]
