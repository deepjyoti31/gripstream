"""`gripstream influence` (registered in gripstream.cli)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

console = Console()


def influence(
    path: Path = typer.Argument(..., help="Packed dataset folder."),
    method: str = typer.Option(
        "combined",
        help="combined (half the held-out gradient similarity minus the episode's own loss, in "
        "and out of fold), tracin, "
        "cosine or loss.",
    ),
    heldout: str | None = typer.Option(
        None, help="Held-out episode positions, e.g. 0-19 (default: 2 folds)."
    ),
    heldout_data: Path | None = typer.Option(
        None, help="A separate held-out dataset (a clean validation set)."
    ),
    folds: int = typer.Option(2, help="Folds when no held-out set is given."),
    steps: int = typer.Option(1500, help="Probe training steps."),
    camera: str | None = typer.Option(None, help="Probe camera (default: the first)."),
    image_size: int = typer.Option(32, help="Probe image size; 0 trains on the state only."),
    horizon: int = typer.Option(8, help="Actions the probe predicts per sample."),
    checkpoints: int = typer.Option(3, help="Probe checkpoints the scores are summed over."),
    samples_per_episode: int = typer.Option(64, help="Samples per episode for its gradient."),
    adam: bool = typer.Option(
        False, "--adam/--sgd", help="Score Adam update directions instead of plain gradients."
    ),
    confirm: int = typer.Option(
        0,
        help="Retrain without the N lowest-scored episodes (and without random groups of N) "
        "and report the held-out losses.",
    ),
    policy: str | None = typer.Option(
        None,
        "--policy",
        help="Use your own model: FILE.py:FACTORY or MODULE:FACTORY returning an "
        "InfluenceTarget (see gripstream.influence.target).",
    ),
    checkpoint: list[Path] = typer.Option(
        [], "--checkpoint", help="Checkpoints of --policy (repeatable)."
    ),
    policy_arg: list[str] = typer.Option(
        [], "--policy-arg", help="KEY=VALUE passed to the factory (repeatable)."
    ),
    seed: int = typer.Option(0, help="Seed for folds, sampling and probe training."),
    top: int = typer.Option(10, help="Lowest-scored episodes to list."),
    write: bool = typer.Option(True, "--write/--no-write", help="Write influence.json."),
) -> None:
    """Score each episode's effect on a policy's held-out loss (lowest = most harmful).

    Trains a small probe policy on the dataset (or takes your model and checkpoints with
    --policy), estimates from gradients at a few checkpoints how a training step on each
    episode changes the loss on held-out episodes, and writes influence.json. Low scores are
    the episodes to look at first; `gripstream subset --min-influence -2` leaves them out.
    """
    from gripstream.influence import write_influence
    from gripstream.labels.cli import parse_episodes

    m = json.loads((path / "manifest.json").read_text())
    n = len(m["episodes"])
    ho = parse_episodes(heldout, n) if heldout else None
    try:
        if policy is not None:
            from gripstream.evals.cli import _kv, load_factory
            from gripstream.influence import score_with_target

            if not checkpoint:
                raise ValueError("--policy needs at least one --checkpoint")
            target = load_factory(policy)(path, list(checkpoint), ho, **_kv(policy_arg))
            positions = [p for p in range(n) if ho is None or p not in set(ho)]
            report = score_with_target(
                path,
                target,
                list(checkpoint),
                positions,
                method=method,
                progress=lambda s: console.print(escape(s)),
            )
        else:
            from gripstream.influence import ProbeConfig, score_dataset

            cfg = ProbeConfig(
                horizon=horizon,
                image_size=image_size,
                camera=camera,
                steps=steps,
                checkpoints=checkpoints,
                samples_per_episode=samples_per_episode,
                seed=seed,
            )
            report = score_dataset(
                path,
                cfg,
                method=method,
                folds=folds,
                heldout=ho,
                heldout_root=heldout_data,
                confirm=confirm,
                precondition=adam,
                progress=lambda s: console.print(escape(s)),
            )
    except (ValueError, FileNotFoundError, ImportError) as e:
        console.print(f"[red]error[/red]: {escape(str(e))}")
        raise typer.Exit(code=2) from e
    _print(report, top)
    if write:
        console.print(f"wrote {write_influence(report, path)}")


def _print(report: dict[str, Any], top: int) -> None:
    eps = report["episodes"]
    rows = sorted(eps.items(), key=lambda kv: kv[1]["score"])[:top]
    t = Table(title=f"lowest influence ({report['method']}): most likely to hurt")
    for c in ("pos", "index", "score", "held-out term", "loss term", "final loss"):
        t.add_column(c, justify="right")
    for p, e in rows:

        def f(v: Any) -> str:
            return "-" if v is None else f"{v:+.2f}"

        t.add_row(
            p,
            str(e["index"]),
            f(e["score"]),
            f(e.get("heldout_term")),
            "-" if e.get("loss_term") is None else f"{-e['loss_term']:+.2f}",
            "-" if e.get("final_loss") is None else f"{e['final_loss']:.3f}",
        )
    console.print(t)
    for c in report.get("confirmation") or []:
        console.print(
            f"without {c['group']} ({len(c['positions'])} episodes): held-out loss "
            f"{c['heldout_loss_without']:.4f} vs {c['heldout_loss_all']:.4f} with all "
            f"({c['delta']:+.4f})"
        )
