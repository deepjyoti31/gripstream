"""gripstream command line interface."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from gripstream import __version__

app = typer.Typer(
    name="gripstream",
    help="On-prem data toolkit for robot learning: ingest, pack into shards, stream into training.",
    no_args_is_help=True,
)
console = Console()


def _not_yet(milestone: str) -> None:
    console.print(
        f"[yellow]Not implemented yet[/yellow] (planned in {milestone}, see docs/PLAN.md)."
    )
    raise typer.Exit(code=2)


@app.command()
def version() -> None:
    """Print the installed version."""
    console.print(__version__)


@app.command()
def ingest(
    source: str = typer.Argument(
        ..., help="Path to an HDF5 file/folder or a LeRobot dataset path or repo id."
    ),
    out: Path = typer.Option(..., "--out", "-o", help="Output folder for normalised episodes."),
    fmt: str = typer.Option("auto", "--format", "-f", help="auto, lerobot or hdf5."),
) -> None:
    """Read a raw dataset into the common episode schema."""
    _not_yet("M1/M2")


@app.command()
def pack(
    source: Path = typer.Argument(..., help="Ingested dataset folder."),
    out: Path = typer.Option(..., "--out", "-o", help="Output folder for .gsx shards."),
    profile: str = typer.Option("compact", help="compact or random_access."),
) -> None:
    """Compress episodes into .gsx shards plus manifest and norm stats."""
    _not_yet("M3")


@app.command()
def info(path: Path = typer.Argument(..., help="Packed dataset folder.")) -> None:
    """Show episodes, streams, rates and sizes of a packed dataset."""
    _not_yet("M5")


@app.command()
def stats(path: Path = typer.Argument(..., help="Packed dataset folder.")) -> None:
    """Print or recompute normalisation stats."""
    _not_yet("M5")


@app.command()
def verify(path: Path = typer.Argument(..., help="Packed dataset folder.")) -> None:
    """Check shard integrity and that every episode decodes."""
    _not_yet("M5")


@app.command()
def bench(path: Path = typer.Argument(..., help="Packed dataset folder.")) -> None:
    """Measure loader throughput on this machine."""
    _not_yet("M6")


if __name__ == "__main__":
    app()
