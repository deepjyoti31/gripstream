"""`gripstream score` (registered in gripstream.cli)."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

console = Console()


def _pick(eps: dict[str, dict[str, object]], spec: str) -> list[int]:
    kind, _, arg = spec.partition(":")
    rows = [(int(k), float(v["p_good"]), v.get("rating")) for k, v in eps.items()]  # type: ignore[arg-type]
    if kind == "below":
        return sorted(p for p, s, _ in rows if s < float(arg or 0.5))
    if kind == "above":
        return sorted(p for p, s, _ in rows if s >= float(arg or 0.5))
    n = int(arg or 20)
    unrated = [r for r in rows if r[2] is None]
    if kind == "worst":
        return [p for p, _, _ in sorted(unrated, key=lambda r: (r[1], r[0]))[:n]]
    if kind == "best":
        return [p for p, _, _ in sorted(unrated, key=lambda r: (-r[1], r[0]))[:n]]
    if kind == "uncertain":
        return [p for p, _, _ in sorted(unrated, key=lambda r: (abs(r[1] - 0.5), r[0]))[:n]]
    raise typer.BadParameter(
        f"unknown selection {spec!r}: use below:P, above:P, worst:N, best:N or uncertain:N"
    )


def score(
    path: Path = typer.Argument(..., help="Packed dataset folder."),
    model: Path | None = typer.Option(
        None,
        "--model",
        help="Score with a model trained on another dataset (its scores.json) instead of "
        "training on this dataset's ratings.",
    ),
    min_ratings: int = typer.Option(4, help="Fewest good and fewest bad ratings to train."),
    use_quality: bool = typer.Option(True, "--quality/--no-quality", help="Use quality.json."),
    use_labels: bool = typer.Option(True, "--labels/--no-labels", help="Use labels.json."),
    use_embeddings: bool = typer.Option(
        True, "--embeddings/--no-embeddings", help="Use embeddings.npz."
    ),
    select: str | None = typer.Option(
        None,
        help="Only print positions, comma separated: below:P or above:P (all episodes), "
        "worst:N, best:N or uncertain:N (unrated episodes; uncertain ones are the most "
        "useful to rate next).",
    ),
    top: int = typer.Option(10, help="Rows in the lowest-scoring table."),
    write: bool = typer.Option(True, "--write/--no-write", help="Write scores.json."),
) -> None:
    """Learn a quality score from your good and bad ratings and score every episode.

    Features come from the robot motion plus quality.json, labels.json and embeddings.npz
    when present. Writes scores.json, which the review dashboard sorts and filters by.
    """
    from gripstream.scoring import (
        apply_model,
        episode_features,
        load_scores,
        train_scores,
        write_scores,
    )

    table = episode_features(
        path, quality=use_quality, labels=use_labels, embeddings=use_embeddings
    )
    try:
        if model is not None:
            report = apply_model(path, load_scores(model), source=str(model), table=table)
        else:
            report = train_scores(path, min_per_class=min_ratings, table=table)
    except (ValueError, FileNotFoundError) as e:
        console.print(f"[red]error[/red]: {escape(str(e))}")
        raise typer.Exit(code=2) from e
    if write:
        write_scores(report, path)
    if select is not None:
        typer.echo(",".join(str(p) for p in _pick(report["episodes"], select)))
        return
    tr = report["training"]
    if model is None:
        cv = "-" if tr["cv_auc"] is None else f"{tr['cv_auc']:.3f}"
        console.print(
            f"trained on {tr['good']} good and {tr['bad']} bad ratings "
            f"({', '.join(tr['sources'])}); cross-validated AUC {cv}, "
            f"accuracy {tr['cv_accuracy']:.0%} over {tr['cv_folds']} folds"
        )
    else:
        held = tr.get("auc_on_this_dataset")
        console.print(
            f"scored with the model from {escape(str(model))}"
            + (
                f"; AUC on this dataset's {tr['good'] + tr['bad']} ratings {held:.3f}"
                if held
                else ""
            )
        )
        if tr["missing_features"]:
            console.print(f"  features missing here: {', '.join(tr['missing_features'])}")
    wt = Table(title="strongest features (positive raises the score)")
    wt.add_column("feature")
    wt.add_column("weight", justify="right")
    wt.add_column("meaning")
    for w in report["weights"][:8]:
        wt.add_row(w["feature"], f"{w['weight']:+.2f}", escape(w["description"]))
    console.print(wt)
    manifest = json.loads((path / "manifest.json").read_text())
    eps = report["episodes"]
    low = sorted(
        ((int(k), v) for k, v in eps.items() if v["rating"] is None),
        key=lambda kv: kv[1]["p_good"],
    )[:top]
    if low:
        t = Table(title=f"lowest scoring unrated episodes (top {len(low)})")
        for col in ("pos", "episode", "P(good)", "main reasons"):
            t.add_column(col)
        for pos, v in low:
            why = ", ".join(
                f"{r['feature']} {'high' if r['z'] > 0 else 'low'}" for r in v["top"][:3]
            )
            t.add_row(str(pos), str(manifest["episodes"][pos]["index"]), f"{v['p_good']:.2f}", why)
        console.print(t)
    if write:
        console.print(f"wrote {path / 'scores.json'}")
