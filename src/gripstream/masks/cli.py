"""`gripstream masks` (registered in gripstream.cli)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

if TYPE_CHECKING:
    from gripstream.masks import Prompt

console = Console()
masks_app = typer.Typer(
    help="Object boxes and masks per frame (OWLv2 + SAM 2).", no_args_is_help=True
)


def _prompts(texts: list[str], clicks: list[str], boxes: list[str]) -> list[Prompt]:
    from gripstream.masks import Prompt

    out: list[Prompt] = []
    for t in texts:  # "label=text" or "text"
        label, _, text = t.partition("=") if "=" in t else (t, "", t)
        out.append(Prompt(label=label.strip(), text=text.strip()))
    for c in clicks:  # "label@frame:x,y[;x,y]" (a leading - marks a negative point)
        label, _, rest = c.partition("@")
        frame, _, pts = rest.partition(":")
        points, labels = [], []
        for p in pts.split(";"):
            neg = p.startswith("-")
            x, y = (float(v) for v in p.lstrip("-").split(","))
            points.append([x, y])
            labels.append(0 if neg else 1)
        out.append(Prompt(label=label, points=points, point_labels=labels, frame=int(frame)))
    for b in boxes:  # "label@frame:x0,y0,x1,y1"
        label, _, rest = b.partition("@")
        frame, _, coords = rest.partition(":")
        out.append(Prompt(label=label, box=[float(v) for v in coords.split(",")], frame=int(frame)))
    return out


@masks_app.command("track")
def track_cmd(
    path: Path = typer.Argument(..., help="Packed dataset folder."),
    camera: str = typer.Option(..., "--camera", "-c", help="Camera stream to track in."),
    text: list[str] = typer.Option(
        [], "--text", "-t", help='Text prompt, "label=words to find" or "words" (repeat).'
    ),
    click: list[str] = typer.Option(
        [], "--click", help='Click prompt "label@frame:x,y;x,y" (prefix - for a negative point).'
    ),
    box: list[str] = typer.Option([], "--box", help='Box prompt "label@frame:x0,y0,x1,y1".'),
    episodes: str | None = typer.Option(None, help="Episode positions, e.g. 0,3,5-9."),
    sam: str = typer.Option("facebook/sam2.1-hiera-tiny", help="SAM 2 model (Hugging Face id)."),
    detector: str = typer.Option(
        "google/owlv2-base-patch16-ensemble", help="Open-vocabulary detector for text prompts."
    ),
    device: str = typer.Option("cpu", help="cpu or cuda."),
    window: int = typer.Option(64, help="Frames per tracking window (memory bound)."),
    threshold: float = typer.Option(0.1, help="Detector score needed for a text prompt."),
) -> None:
    """Find objects by text, click or box and track them through each episode with SAM 2;
    masks go to the dataset's masks/ sidecar."""
    from gripstream.cli import _progress
    from gripstream.format import GsxDataset
    from gripstream.masks import Tracker, track_dataset
    from gripstream.tools import parse_episode_list

    try:
        prompts = _prompts(text, click, box)
        if not prompts:
            raise ValueError("give at least one --text, --click or --box")
        ds = GsxDataset(path, cache_bytes=0)
        eps = parse_episode_list(episodes) if episodes else list(range(ds.num_episodes))
        frames = sum(int(ds.manifest["episodes"][e]["length"]) for e in eps)
        tracker = Tracker(sam, detector, device=device, window=window, det_threshold=threshold)
        with _progress() as prog:
            t = prog.add_task("tracking", total=frames * len(prompts))
            masks = track_dataset(
                path,
                camera,
                prompts,
                episodes=eps,
                tracker=tracker,
                progress=lambda n: prog.advance(t, n),
            )
    except (ValueError, KeyError, ImportError) as e:
        console.print(f"[red]error[/red]: {escape(str(e))}")
        raise typer.Exit(code=2) from e
    console.print(
        f"[green]ok[/green]: masks for {len(eps)} episodes in {path / 'masks'} "
        f"(labels {', '.join(masks.labels)})"
    )


@masks_app.command("list")
def list_cmd(
    path: Path = typer.Argument(..., help="Packed dataset folder."),
    as_json: bool = typer.Option(False, "--json", help="Print the index as JSON."),
) -> None:
    """Show which episodes, cameras and objects have masks."""
    from gripstream.masks import Masks

    m = Masks.load(path)
    if as_json:
        typer.echo(json.dumps({"labels": m.labels, "episodes": m.index}, indent=1))
        return
    table = Table(title=f"masks ({len(m.index)} episodes, labels: {', '.join(m.labels)})")
    for col in ("episode", "camera", "objects", "frames"):
        table.add_column(col)
    for pos, info in sorted(m.index.items()):
        for cam, c in info.get("cameras", {}).items():
            table.add_row(str(pos), cam, ", ".join(c["objects"].values()), str(c["frames"]))
    console.print(table)
