"""`gripstream label` and `gripstream labels` commands (registered in gripstream.cli)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

console = Console()


def parse_episodes(spec: str | None, n: int) -> list[int] | None:
    """ "0-9,12,20-" style episode positions; None means all."""
    if spec is None or not spec.strip():
        return None
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, _, b = part.partition("-")
            lo = int(a) if a else 0
            hi = int(b) if b else n - 1
            out += list(range(lo, hi + 1))
        else:
            out.append(int(part))
    bad = [p for p in out if not 0 <= p < n]
    if bad:
        raise typer.BadParameter(f"episodes {bad} out of range; dataset has {n}")
    return sorted(set(out))


def label(
    path: Path = typer.Argument(..., help="Packed dataset folder."),
    model: str | None = typer.Option(
        None,
        help="Hugging Face model id, or the model name on --server. "
        "Default: Qwen/Qwen3-VL-4B-Instruct (use Qwen/Qwen3-VL-2B-Instruct for speed).",
    ),
    server: str | None = typer.Option(
        None,
        help="Base URL of an OpenAI-compatible server (vLLM, Ollama, llama.cpp), for example "
        "http://localhost:11434/v1. Default: run the model in this process.",
    ),
    camera: str | None = typer.Option(None, help="Camera stream to look at (default: first)."),
    episodes: str | None = typer.Option(None, help="Positions to label, e.g. 0-9,12."),
    task_hint: bool = typer.Option(
        True, help="Tell the model the dataset's task text when writing captions."
    ),
    gripper: str | None = typer.Option(
        None, help="Gripper column STREAM:DIM for step boundaries (default: named *gripper*)."
    ),
    segment_s: float = typer.Option(3.0, help="Step length when there is no gripper signal."),
    max_segments: int = typer.Option(8, help="Most steps per episode."),
    caption_frames: int = typer.Option(4, help="Frames shown for the caption."),
    success: bool = typer.Option(True, help="Ask whether each episode succeeded."),
    device: str = typer.Option("cpu", help="Torch device for the in-process model."),
    dtype: str = typer.Option("auto", help="auto, bfloat16, float16 or float32."),
    max_side: int = typer.Option(448, help="Frames are shrunk to this many pixels per side."),
    overwrite: bool = typer.Option(
        False, help="Label again episodes that this model already labelled."
    ),
) -> None:
    """Caption episodes, name their steps and guess success with a local vision-language model.

    Writes labels.json next to the manifest (the review dashboard shows it). Saves after every
    episode, so an interrupted run continues where it stopped.
    """
    from gripstream.labels import (
        DEFAULT_MODEL,
        LabelConfig,
        OpenAIBackend,
        TransformersBackend,
        label_dataset,
    )
    from gripstream.labels.backends import VLMBackend

    manifest = json.loads((path / "manifest.json").read_text())
    n = int(manifest["num_episodes"])
    todo = parse_episodes(episodes, n)
    cfg = LabelConfig(
        camera=camera,
        caption_frames=caption_frames,
        segment_s=segment_s,
        max_segments=max_segments,
        gripper=gripper,
        task_hint=task_hint,
        success=success,
    )
    backend: VLMBackend
    t0 = time.perf_counter()
    if server:
        if not model:
            raise typer.BadParameter("--server needs --model (the model name on that server)")
        backend = OpenAIBackend(server, model, max_side=max_side)
    else:
        console.print(f"loading {escape(model or DEFAULT_MODEL)} on {device}")
        backend = TransformersBackend(
            model or DEFAULT_MODEL, device=device, dtype=dtype, max_side=max_side
        )
        console.print(f"loaded in {time.perf_counter() - t0:.1f} s")
    total = n if todo is None else len(todo)
    done = 0

    def progress(pos: int, ep: object) -> None:
        nonlocal done
        done += 1
        if ep is None:
            console.print(f"[{done}/{total}] episode {pos}: already labelled, skipped")
            return
        from gripstream.labels import EpisodeLabels

        assert isinstance(ep, EpisodeLabels)
        ok = {True: "success", False: "failure", None: "unknown"}[ep.success]
        steps = " > ".join(s.label for s in ep.segments)
        console.print(
            f"[{done}/{total}] episode {pos} ({ep.seconds:.0f} s, {ok}): {escape(ep.caption)}"
            f"\n    steps: {escape(steps)}"
        )

    t1 = time.perf_counter()
    labels = label_dataset(
        path, backend, cfg, episodes=todo, overwrite=overwrite, progress=progress
    )
    console.print(
        f"labelled {total} episodes in {time.perf_counter() - t1:.0f} s; wrote {labels.path}"
    )


def labels_show(
    path: Path = typer.Argument(..., help="Packed dataset folder."),
    select: str | None = typer.Option(
        None,
        help="Print matching episode positions, comma separated: success, failure or unknown.",
    ),
) -> None:
    """Show the labels written by `gripstream label`, or list episodes by success guess."""
    from gripstream.labels import Labels

    lab = Labels.load(path)
    if select is not None:
        want = {"success": True, "failure": False, "unknown": None}
        if select not in want:
            raise typer.BadParameter("--select must be success, failure or unknown")
        typer.echo(",".join(str(p) for p in lab.select(want[select])))
        return
    if not lab.episodes:
        console.print(f"no labels in {path}; run `gripstream label {path}`")
        return
    table = Table(title=f"{lab.name}: {len(lab.episodes)} labelled by {lab.model}")
    for col in ("ep", "success", "caption", "steps"):
        table.add_column(col)
    for pos, e in sorted(lab.episodes.items()):
        ok = {True: "yes", False: "no", None: "?"}[e.success]
        if e.success_p is not None:
            ok += f" {e.success_p:.2f}"
        steps = "\n".join(f"{s.t_start:.1f}-{s.t_end:.1f} {s.label}" for s in e.segments)
        table.add_row(str(pos), ok, escape(e.caption), escape(steps))
    console.print(table)
