"""`gripstream embed`, `search` and `dedupe` commands (registered in gripstream.cli)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

console = Console()


def _episodes(spec: str | None, n: int) -> list[int] | None:
    from gripstream.labels.cli import parse_episodes

    return parse_episodes(spec, n)


def embed(
    path: Path = typer.Argument(..., help="Packed dataset folder."),
    model: str | None = typer.Option(
        None, help="Hugging Face SigLIP model id. Default: google/siglip2-base-patch16-224."
    ),
    cameras: str | None = typer.Option(
        None, help="Cameras to embed, comma separated (default: every camera)."
    ),
    every_s: float = typer.Option(1.0, help="About one frame per this many seconds."),
    min_frames: int = typer.Option(4, help="Fewest frames per camera and episode."),
    max_frames: int = typer.Option(16, help="Most frames per camera and episode."),
    episodes: str | None = typer.Option(None, help="Positions to embed, e.g. 0-9,12."),
    device: str = typer.Option("cpu", help="Torch device."),
    batch_size: int = typer.Option(32, help="Frames per model call."),
    overwrite: bool = typer.Option(
        False, help="Embed every episode again (needed to switch models)."
    ),
) -> None:
    """Embed sampled frames of every episode with SigLIP for visual search and dedupe.

    Writes embeddings.npz next to the manifest. Only new or changed episodes are embedded,
    so after `pack --append` it adds just the new ones.
    """
    from gripstream.embed import DEFAULT_EMBED_MODEL, EmbedConfig, SiglipEmbedder, embed_dataset

    manifest = json.loads((path / "manifest.json").read_text())
    todo = _episodes(episodes, int(manifest["num_episodes"]))
    cfg = EmbedConfig(
        cameras=[c.strip() for c in cameras.split(",") if c.strip()] if cameras else None,
        every_s=every_s,
        min_frames=min_frames,
        max_frames=max_frames,
    )
    t0 = time.perf_counter()
    name = model or DEFAULT_EMBED_MODEL
    console.print(f"loading {escape(name)} on {device}")
    try:
        embedder = SiglipEmbedder(name, device=device, batch_size=batch_size)
    except ImportError as e:
        console.print(f"[red]error[/red]: {e}")
        raise typer.Exit(code=1) from e
    console.print(f"loaded in {time.perf_counter() - t0:.1f} s")
    frames = 0
    done = 0
    t1 = time.perf_counter()

    def progress(pos: int, k: int) -> None:
        nonlocal frames, done
        frames += k
        done += 1
        if done % 10 == 0:
            rate = frames / max(time.perf_counter() - t1, 1e-9)
            console.print(f"  {done} episodes, {frames} frames ({rate:.1f} frames/s)")

    try:
        index = embed_dataset(
            path, embedder, cfg, episodes=todo, overwrite=overwrite, progress=progress
        )
    except ValueError as e:
        console.print(f"[red]error[/red]: {escape(str(e))}")
        raise typer.Exit(code=2) from e
    console.print(
        f"embedded {done} episodes ({frames} frames) in {time.perf_counter() - t1:.0f} s; "
        f"{len(index.positions())} of {manifest['num_episodes']} episodes in {index.path}"
    )


def search(
    path: Path = typer.Argument(..., help="Packed dataset folder with embeddings.npz."),
    query: str | None = typer.Argument(None, help="What to look for, in words."),
    top: int = typer.Option(10, help="Number of results."),
    camera: str | None = typer.Option(None, help="Search one camera only."),
    like: str | None = typer.Option(
        None,
        "--like",
        help="Instead of text, find moments like episode POS at time T: POS or POS@T "
        "(no model needed).",
    ),
    similar: int | None = typer.Option(
        None, "--similar", help="Instead of text, list the episodes most like this position."
    ),
    as_json: bool = typer.Option(False, "--json", help="Print JSON."),
    device: str = typer.Option("cpu", help="Torch device for the text model."),
) -> None:
    """Search episodes by a text description, by an example moment, or for similar episodes."""
    from gripstream.embed import EmbeddingIndex, similar_episodes, similar_moments

    index = EmbeddingIndex.load(path)
    if index.num_frames == 0:
        console.print(f"[red]error[/red]: no embeddings in {path}; run `gripstream embed` first")
        raise typer.Exit(code=1)
    if sum(x is not None for x in (query, like, similar)) != 1:
        raise typer.BadParameter("give a text query, or --like, or --similar (one of them)")
    manifest = json.loads((path / "manifest.json").read_text())
    eps = manifest["episodes"]
    try:
        if similar is not None:
            sims = similar_episodes(index, similar, top, camera)
            if as_json:
                typer.echo(json.dumps([{"position": p, "score": s} for p, s in sims]))
                return
            table = Table(title=f"episodes like {similar}")
            for col in ("pos", "index", "similarity", "task"):
                table.add_column(col)
            for p, s in sims:
                table.add_row(
                    str(p), str(eps[p]["index"]), f"{s:.3f}", escape(eps[p].get("task") or "")
                )
            console.print(table)
            return
        if like is not None:
            p_raw, _, t_raw = like.partition("@")
            hits = similar_moments(index, int(p_raw), float(t_raw or 0.0), camera, top)
            title = f"moments like episode {p_raw} at {float(t_raw or 0):.2f} s"
        else:
            from gripstream.embed import SiglipEmbedder, search_text

            assert query is not None
            embedder = SiglipEmbedder(index.model or "", device=device)
            hits = search_text(index, embedder, query, top, camera=camera)
            title = f"{query!r}"
    except (KeyError, ValueError) as e:
        console.print(f"[red]error[/red]: {escape(str(e))}")
        raise typer.Exit(code=2) from e
    if as_json:
        typer.echo(json.dumps([h.to_json() for h in hits]))
        return
    table = Table(title=escape(title))
    for col in ("pos", "index", "time", "camera", "score", "task"):
        table.add_column(col)
    for h in hits:
        info = eps[h.position]
        sc = f"{h.score:.3f}" + (f" ({h.probability:.0%})" if h.probability is not None else "")
        table.add_row(
            str(h.position),
            str(info["index"]),
            f"{h.t:.2f} s",
            escape(h.camera),
            sc,
            escape(info.get("task") or ""),
        )
    console.print(table)


def dedupe(
    path: Path = typer.Argument(..., help="Packed dataset folder."),
    trajectory_threshold: float = typer.Option(
        0.12,
        help="Largest RMS state difference (in standard deviations, at the best time shift) "
        "for a near-duplicate.",
    ),
    max_shift_s: float = typer.Option(
        1.0, help="Largest time shift tried when lining up two trajectories (seconds)."
    ),
    visual_threshold: float = typer.Option(
        0.9,
        help="Least mean cosine of time-aligned frames (with embeddings); a loose gate on top "
        "of the trajectory test.",
    ),
    visual_only_threshold: float = typer.Option(
        0.98, help="Least mean cosine of time-aligned frames when there is no low-dim stream."
    ),
    max_duration_ratio: float = typer.Option(1.2, help="Largest ratio of the two durations."),
    camera: str | None = typer.Option(None, help="Compare one camera only."),
    stream: str | None = typer.Option(None, help="Low-dim stream for trajectories."),
    no_embeddings: bool = typer.Option(
        False, "--no-embeddings", help="Ignore embeddings.npz (exact and trajectory only)."
    ),
    write: bool = typer.Option(True, "--write/--no-write", help="Write duplicates.json."),
    drop_list: bool = typer.Option(
        False, "--drop-list", help="Only print the positions to drop, comma separated."
    ),
) -> None:
    """Find exact and near-duplicate episodes; writes duplicates.json for review and subset.

    Uses embeddings.npz when present (run `gripstream embed` first), plus the robot
    trajectory and the episode content hashes. `subset --drop-duplicates` keeps the first
    episode of each group.
    """
    from gripstream.embed import (
        DedupeConfig,
        build_report,
        find_duplicates,
        redundant_positions,
        write_duplicates,
    )

    cfg = DedupeConfig(
        visual_threshold=visual_threshold,
        visual_only_threshold=visual_only_threshold,
        trajectory_threshold=trajectory_threshold,
        max_shift_s=max_shift_s,
        max_duration_ratio=max_duration_ratio,
        camera=camera,
        stream=stream,
    )
    try:
        pairs, method = find_duplicates(path, cfg, use_embeddings=not no_embeddings)
    except (KeyError, ValueError) as e:
        console.print(f"[red]error[/red]: {escape(str(e))}")
        raise typer.Exit(code=2) from e
    manifest = json.loads((path / "manifest.json").read_text())
    report = build_report(pairs, method, manifest.get("name"))
    if write:
        write_duplicates(report, path)
    if drop_list:
        typer.echo(",".join(str(p) for p in redundant_positions(report)))
        return
    if method["embeddings"] is None:
        console.print(
            "[yellow]note[/yellow]: no embeddings used; only exact copies and near-identical "
            "trajectories are found. Run `gripstream embed` for visual matching."
        )
    elif method["episodes_without_embeddings"]:
        console.print(
            f"[yellow]note[/yellow]: {len(method['episodes_without_embeddings'])} episodes "
            "have no current embeddings; run `gripstream embed` again to include them."
        )
    s = report["summary"]
    console.print(
        f"{manifest['num_episodes']} episodes: {s['pairs']} duplicate pairs "
        f"({s['exact_pairs']} exact) in {s['groups']} groups; "
        f"{s['redundant_episodes']} episodes are redundant"
    )
    if pairs:
        table = Table(title="duplicate pairs")
        for col in ("a", "b", "kind", "visual", "trajectory", "duration ratio"):
            table.add_column(col)
        for p in pairs[:50]:
            table.add_row(
                str(p.a),
                str(p.b),
                "exact" if p.exact else "near",
                "-" if p.visual is None else f"{p.visual:.4f}",
                "-" if p.trajectory is None else f"{p.trajectory:.3f}",
                f"{p.duration_ratio:.3f}",
            )
        console.print(table)
        if len(pairs) > 50:
            console.print(f"... and {len(pairs) - 50} more (see duplicates.json)")
    if write:
        console.print(f"wrote {path / 'duplicates.json'}")
