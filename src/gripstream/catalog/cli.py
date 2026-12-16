"""`gripstream catalog ...` (registered in gripstream.cli)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

console = Console()

catalog_app = typer.Typer(
    help="Index many packed datasets into one SQLite catalog and search across them.",
    no_args_is_help=True,
)

CatalogOpt = typer.Option(
    None,
    "--catalog",
    "-c",
    envvar="GRIPSTREAM_CATALOG",
    show_envvar=False,
    help="Catalog file (default: GRIPSTREAM_CATALOG or ./catalog.sqlite).",
)


def _open(path: Path | None) -> Any:
    from gripstream.catalog import Catalog
    from gripstream.catalog.core import default_catalog_path

    return Catalog(path or default_catalog_path())


def _fail(e: Exception) -> typer.Exit:
    console.print(f"[red]error[/red]: {escape(str(e))}")
    return typer.Exit(code=2)


def _report(results: list[Any]) -> None:
    color = {"indexed": "green", "reindexed": "green", "unchanged": "dim", "missing": "red"}
    for r in results:
        c = color.get(r.status, "yellow")
        extra = f" ({r.episodes} episodes)" if r.episodes else ""
        msg = f": {escape(r.message)}" if r.message else ""
        console.print(f"[{c}]{r.status}[/{c}] {escape(r.location)}{extra}{msg}")


@catalog_app.command("add")
def add_cmd(
    paths: list[str] = typer.Argument(
        ...,
        help="Dataset folders (or folders holding them, two levels deep), s3://, gs://, az:// "
        "or https:// URLs, or hf://datasets/<repo> Hub datasets.",
    ),
    catalog: Path | None = CatalogOpt,
    robot: str | None = typer.Option(None, help="Robot name to record for these datasets."),
    storage_options: str | None = typer.Option(
        None, help="JSON object passed to fsspec for URLs (endpoint, credentials)."
    ),
    force: bool = typer.Option(False, help="Re-index even if nothing changed."),
) -> None:
    """Index datasets into the catalog (only the ones that changed are read again)."""
    from gripstream.review.server import find_datasets

    opts = json.loads(storage_options) if storage_options else None
    locations: list[str] = []
    for p in paths:
        if "://" in p:
            locations.append(p)
        else:
            try:
                locations += [str(d) for d in find_datasets([Path(p)])]
            except FileNotFoundError as e:
                raise _fail(e) from e
    if not locations:
        raise _fail(ValueError("no packed datasets found"))
    with _open(catalog) as cat:
        results = []
        for loc in locations:
            try:
                results.append(cat.add(loc, robot=robot, storage_options=opts, force=force))
            except (OSError, ValueError, ImportError) as e:
                from gripstream.catalog import IndexResult

                results.append(IndexResult(loc, "error", message=str(e)))
        _report(results)
        s = cat.summary()
        console.print(
            f"{cat.path}: {s['datasets']} datasets, {s['episodes']} episodes, {s['frames']} frames"
        )


@catalog_app.command("update")
def update_cmd(
    catalog: Path | None = CatalogOpt,
    force: bool = typer.Option(False, help="Re-index every dataset."),
) -> None:
    """Re-index the catalogued datasets whose manifest or sidecars changed."""
    with _open(catalog) as cat:
        results = cat.update(force=force)
        _report(results)
        n = sum(r.status in ("indexed", "reindexed") for r in results)
        console.print(f"re-indexed {n} of {len(results)} datasets")


@catalog_app.command("remove")
def remove_cmd(
    location: str = typer.Argument(..., help="Dataset folder or URL as catalogued."),
    catalog: Path | None = CatalogOpt,
) -> None:
    """Drop a dataset from the catalog (its files are not touched)."""
    with _open(catalog) as cat:
        if not cat.remove(location):
            raise _fail(KeyError(f"{location} is not in the catalog"))
        console.print(f"removed {location}")


@catalog_app.command("list")
def list_cmd(
    catalog: Path | None = CatalogOpt,
    as_json: bool = typer.Option(False, "--json", help="Print JSON."),
) -> None:
    """The catalogued datasets."""
    from gripstream.format.writer import human_bytes

    with _open(catalog) as cat:
        ds = cat.datasets()
    if as_json:
        print(json.dumps(ds, indent=1, default=str))
        return
    t = Table("name", "robot", "episodes", "frames", "size", "cameras", "sidecars", "location")
    for d in ds:
        side = [
            k
            for k, flag in (
                ("quality", d["has_quality"]),
                ("labels", d["has_labels"]),
                ("scores", d["has_scores"]),
                ("dups", d["has_duplicates"]),
                ("review", d["has_annotations"]),
                ("embed", d["embed_model"]),
            )
            if flag
        ]
        t.add_row(
            escape(str(d["name"])),
            escape(str(d["robot"] or "-")),
            str(d["num_episodes"]),
            str(d["num_frames"]),
            human_bytes(d["total_bytes"] or 0),
            ", ".join(c["name"].split(".")[-1] for c in d["cameras"]),
            ", ".join(side),
            escape(d["location"]),
        )
    console.print(t)


@catalog_app.command("search")
def search_cmd(
    text: str | None = typer.Argument(None, help="Words to find (task, caption, steps, notes)."),
    catalog: Path | None = CatalogOpt,
    task: str | None = typer.Option(None, help="Regular expression on the task."),
    robot: str | None = typer.Option(None, help="Robot name."),
    camera: str | None = typer.Option(None, help="Datasets with this camera (or substring)."),
    dataset: str | None = typer.Option(None, help="Dataset name, or part of its location."),
    source_format: str | None = typer.Option(None, help="lerobot, hdf5, zarr, ros, rlds, ..."),
    min_length: int | None = typer.Option(None, help="At least this many frames."),
    max_length: int | None = typer.Option(None, help="At most this many frames."),
    select: str | None = typer.Option(
        None, help="Review selection: good, bad, unreviewed, not-bad, tag:<name> (join with +)."
    ),
    quality: str | None = typer.Option(None, help="pass or warn: worst quality status to keep."),
    min_score: float | None = typer.Option(None, help="Learned P(good) at least this."),
    drop_duplicates: bool = typer.Option(False, help="Keep one episode per duplicate group."),
    eval_run: str | None = typer.Option(None, help="Rollouts of this evaluation run (id prefix)."),
    checkpoint: str | None = typer.Option(
        None, help="Rollouts of this checkpoint (sha256 prefix)."
    ),
    eval_success: bool | None = typer.Option(
        None, "--eval-success/--eval-failure", help="Rollouts that succeeded or failed."
    ),
    visual: bool = typer.Option(
        False, help="Rank by what the cameras show (embeddings) instead of matching words."
    ),
    top_k: int = typer.Option(50, help="Visual search: episodes to return."),
    device: str | None = typer.Option(None, help="Visual search: torch device for the model."),
    as_json: bool = typer.Option(False, "--json", help="Print the hits as JSON."),
    mixture: Path | None = typer.Option(
        None, help="Write a mixture file of the result (load with gripstream.catalog.load_mixture)."
    ),
    weighting: str = typer.Option("frames", help="Mixture weights: frames, episodes or equal."),
    subset: Path | None = typer.Option(None, help="Copy the result into a new dataset here."),
    overwrite: bool = typer.Option(False, help="Replace a non-empty --subset folder."),
    common_streams: bool = typer.Option(
        False,
        "--common-streams",
        help="With --subset: keep only the streams every hit dataset has (else they must match).",
    ),
) -> None:
    """Search every catalogued dataset; optionally save the result as a mixture or subset."""
    from gripstream.catalog import Query, build_subset, mixture_spec

    try:
        q = Query(
            text=None if visual else text,
            task=task,
            robot=robot,
            camera=camera,
            dataset=dataset,
            source_format=source_format,
            min_length=min_length,
            max_length=max_length,
            annotations=select,
            quality=quality,
            min_score=min_score,
            drop_duplicates=drop_duplicates,
            eval_run=eval_run,
            checkpoint=checkpoint,
            eval_success=eval_success,
        )
        q.check()
    except ValueError as e:
        raise _fail(e) from e
    with _open(catalog) as cat:
        if visual:
            if not text:
                raise _fail(ValueError("visual search needs a text"))
            from gripstream.embed.backends import SiglipEmbedder

            loaded: dict[str, Any] = {}

            def embedder(model: str) -> Any:
                if model not in loaded:
                    loaded[model] = SiglipEmbedder(model, device=device or "cpu")
                return loaded[model]

            hits = cat.visual_search(text, embedder, top_k=top_k, query=q)
        else:
            hits = cat.search(q)
        if as_json:
            print(json.dumps([h.to_json() for h in hits], indent=1))
        else:
            t = Table("dataset", "pos", "index", "frames", "task", "rating", "quality", "score")
            for h in hits[:200]:
                t.add_row(
                    escape(h.name or ""),
                    str(h.pos),
                    str(h.index),
                    str(h.length),
                    escape((h.task or "")[:50]),
                    h.rating or "",
                    h.quality or "",
                    "" if h.score is None else f"{h.score:.3f}",
                )
            console.print(t)
            per: dict[str, int] = {}
            for h in hits:
                per[h.name] = per.get(h.name, 0) + 1
            console.print(
                f"{len(hits)} episodes in {len(per)} datasets"
                + (" (showing 200)" if len(hits) > 200 else "")
            )
        if mixture is not None:
            spec = mixture_spec(cat, hits, weighting=weighting, query=q)
            mixture.write_text(json.dumps(spec, indent=1))
            console.print(
                f"[green]wrote[/green] mixture of {len(spec['sources'])} sources to {mixture}"
            )
        if subset is not None:
            try:
                m = build_subset(
                    cat, hits, subset, overwrite=overwrite, common_streams=common_streams
                )
            except (ValueError, FileExistsError) as e:
                raise _fail(e) from e
            console.print(
                f"[green]wrote[/green] {m['num_episodes']} episodes, {m['num_frames']} frames to "
                f"{subset}"
            )


@catalog_app.command("lineage")
def lineage_cmd(
    catalog: Path | None = CatalogOpt,
    dot: bool = typer.Option(False, help="Print Graphviz DOT instead of a list."),
) -> None:
    """How the catalogued datasets were made from each other."""
    with _open(catalog) as cat:
        g = cat.lineage()
    names = {n["id"]: n["name"] for n in g["nodes"]}
    if dot:
        print("digraph lineage {")
        for n in g["nodes"]:
            shape = "box" if n.get("catalogued") else "ellipse"
            print(f'  "{n["id"]}" [label="{n["name"]}", shape={shape}];')
        for e in g["edges"]:
            print(f'  "{e["from"]}" -> "{e["to"]}" [label="{e["op"]}"];')
        print("}")
        return
    for e in g["edges"]:
        console.print(
            f"{escape(str(names[e['from']]))} --{e['op']}--> {escape(str(names[e['to']]))}"
        )
    console.print(f"{len(g['nodes'])} datasets, {len(g['edges'])} steps")


@catalog_app.command("evals")
def evals_cmd(
    catalog: Path | None = CatalogOpt,
    as_json: bool = typer.Option(False, "--json", help="Print JSON."),
) -> None:
    """Every evaluation run in the catalog side by side (checkpoint, training data, success)."""
    from gripstream.evals.cli import print_runs

    with _open(catalog) as cat:
        runs = cat.eval_runs()
    if as_json:
        print(json.dumps(runs, indent=1, default=str))
        return
    if not runs:
        console.print("no evaluation runs catalogued (gripstream eval writes evals.json)")
        return
    for r in runs:
        r["train_name"] = (r["train_dataset"] or {}).get("name") or r.get("train_name")
    print_runs(runs, "evaluation runs in the catalog")
