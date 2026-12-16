"""`gripstream blur` (registered in gripstream.cli)."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape

console = Console()


def blur_cmd(
    path: Path = typer.Argument(..., help="Packed dataset folder."),
    out: Path = typer.Argument(..., help="Output folder for the blurred copy."),
    faces: bool = typer.Option(True, "--faces/--no-faces", help="Blur faces (YuNet)."),
    people: bool = typer.Option(False, "--people", help="Also blur whole people (YOLOX-S)."),
    streams: list[str] | None = typer.Option(
        None, "--stream", "-s", help="Camera stream to blur (repeat; default: all cameras)."
    ),
    face_score: float = typer.Option(0.4, help="Face detection threshold."),
    person_score: float = typer.Option(0.35, help="Person detection threshold."),
    margin: float = typer.Option(0.25, help="Grow boxes by this fraction on every side."),
    hold: float = typer.Option(
        0.25, help="Also blur each box this many seconds before and after it was found."
    ),
    min_side: int = typer.Option(
        1080, help="Scale frames up to this shorter side before face detection."
    ),
    tile: bool = typer.Option(
        False, help="Also detect on 2x2 tiles: smaller faces, about 2x slower."
    ),
    method: str = typer.Option("gaussian", help="gaussian, pixelate or fill."),
    face_sure: float = typer.Option(
        0.85, help="Faces below this score count only if they sit on a detected person."
    ),
    heads: bool = typer.Option(
        True,
        "--heads/--no-heads",
        help="Also blur the top of each person box with no face found (profile and "
        "downward faces; about 1.3x slower).",
    ),
    head_score: float = typer.Option(0.6, help="Person threshold for --heads."),
    face_model: Path | None = typer.Option(None, help="Local YuNet ONNX file (no download)."),
    person_model: Path | None = typer.Option(None, help="Local YOLOX-S ONNX file (no download)."),
    name: str | None = typer.Option(None, help="Dataset name (default: the folder name)."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace a non-empty output."),
) -> None:
    """Write a copy with faces (and optionally people) blurred in camera streams. Only the
    chunks with a detection are encoded again; everything else is copied byte for byte."""
    from gripstream.blur import BlurOptions, blur_dataset
    from gripstream.cli import _progress
    from gripstream.format import GsxDataset
    from gripstream.format.writer import human_bytes

    try:
        opts = BlurOptions(
            faces=faces,
            people=people,
            face_score=face_score,
            face_sure=face_sure,
            heads=heads,
            head_score=head_score,
            person_score=person_score,
            margin=margin,
            hold_s=hold,
            min_side=min_side,
            tile=tile,
            method=method,
            streams=list(streams) if streams else None,
            face_model=str(face_model) if face_model else None,
            person_model=str(person_model) if person_model else None,
        )
        n = GsxDataset(path, cache_bytes=0).num_episodes
        with _progress() as prog:
            t = prog.add_task("blurring", total=n)
            m = blur_dataset(
                path,
                out,
                opts,
                name=name,
                overwrite=overwrite,
                progress=lambda i: prog.update(t, completed=i),
            )
    except (ValueError, FileExistsError, FileNotFoundError, ImportError) as e:
        console.print(f"[red]error[/red]: {escape(str(e))}")
        raise typer.Exit(code=2) from e
    step = m["lineage"][-1]
    console.print(
        f"[green]wrote[/green] {m['num_episodes']} episodes, {human_bytes(m['total_bytes'])} "
        f"to {out} (fingerprint {m['fingerprint'][:12]})\n"
        f"blurred {step['frames']} frames in {step['episodes']} episodes: "
        f"{step['chunks_blurred']} chunks encoded again, {step['chunks_copied']} copied as is"
    )
