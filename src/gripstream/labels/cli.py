"""`gripstream label` and `gripstream labels` commands (registered in gripstream.cli)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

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
        False,
        help="Label again episodes that this model already labelled, and replace steps that "
        "people marked in the dashboard.",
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


def instructions(
    path: str = typer.Argument(..., help="Packed dataset folder or URL."),
    instruction: list[str] = typer.Option(
        ["task", "caption", "step"],
        "--instruction",
        "-i",
        help="Instruction template, repeatable, in fallback order: a field (task, caption, "
        "step, prev_step, next_step, steps) or text with fields in braces, e.g. "
        "'{task}. Now {step}'.",
    ),
    weights: str | None = typer.Option(
        None, help="Comma separated weight per template: draw among them instead of falling back."
    ),
    labels: Path | None = typer.Option(
        None, help="labels.json (or its folder) to use instead of the dataset's own."
    ),
    default: str = typer.Option("", help="Instruction when no template applies."),
    imperative: bool = typer.Option(
        False, help="Rewrite step labels and captions as commands (picks up -> pick up)."
    ),
    episodes: str | None = typer.Option(None, help="Positions to count, e.g. 0-9,12."),
    episode: int | None = typer.Option(
        None, "--episode", "-e", help="Also print the instruction timeline of this episode."
    ),
    top: int = typer.Option(15, help="How many of the most frequent instructions to print."),
) -> None:
    """Preview the language instructions the loaders give each frame (`language=` option).

    Counts how many episodes have a task, a caption and steps, and how often each instruction
    is drawn over every frame, so gaps show up before training.
    """
    from gripstream.format import GsxDataset
    from gripstream.loader.language import LanguageConfig, LanguageTable

    try:
        w = [float(x) for x in weights.split(",")] if weights else None
        cfg = LanguageConfig(
            instruction=tuple(instruction),
            weights=w,
            default=default,
            labels=labels if labels is not None else None,
            imperative=imperative,
        )
        ds = GsxDataset(path, cache_bytes=0)
        table = LanguageTable.for_dataset(ds, cfg)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    anchor = next(
        (s for s in ("action", "observation.state") if s in ds.manifest["streams"]),
        next(s for s, m in ds.manifest["streams"].items() if m["kind"] != "camera"),
    )
    todo = parse_episodes(episodes, ds.num_episodes)
    rep = table.coverage(lambda p: ds.timestamps(p, anchor), todo)
    n = rep["episodes"]
    console.print(
        f"{n} episodes: task {rep['with_task']} of {n}, caption {rep['with_caption']} of {n}, "
        f"steps {rep['with_steps']} of {n}; {rep['possible_instructions']} possible instructions"
    )
    frames = max(1, rep["frames"])
    console.print(
        f"{rep['frames']} frames; {rep['frames_with_default']} "
        f"({100 * rep['frames_with_default'] / frames:.1f}%) get the default "
        f"{escape(repr(default))}"
    )
    out = Table(title="most frequent instructions")
    out.add_column("frames", justify="right")
    out.add_column("share", justify="right")
    out.add_column("instruction")
    for text, count in list(rep["instructions"].items())[:top]:
        out.add_row(str(count), f"{100 * count / frames:.1f}%", escape(text or "(empty)"))
    console.print(out)
    if episode is not None:
        if not 0 <= episode < ds.num_episodes:
            raise typer.BadParameter(f"episode {episode} out of range")
        ts = ds.timestamps(episode, anchor).tolist()
        runs: list[list[Any]] = []
        for j, t in enumerate(ts):
            text, _ = table.instruction(episode, j, t)
            if runs and runs[-1][2] == text:
                runs[-1][1] = t
            else:
                runs.append([t, t, text])
        console.print(f"episode {episode}: {len(runs)} runs")
        for a, b, text in runs[:200]:
            console.print(f"  {a:7.2f}-{b:7.2f} s  {escape(text or '(empty)')}")
    ds.close()
