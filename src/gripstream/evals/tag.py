"""Attach evaluation results to episodes that were recorded some other way."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from gripstream.evals.runner import (
    describe_checkpoint,
    describe_preprocessor,
    describe_training,
    load_manifest,
)
from gripstream.evals.sidecar import EpisodeResult, EvalRun, Evals


def tag_episodes(
    root: str | Path,
    positions: Sequence[int],
    *,
    checkpoint: str | Path,
    successes: Sequence[bool | None] | None = None,
    metrics: Sequence[Mapping[str, float]] | None = None,
    seeds: Sequence[int | None] | None = None,
    train_data: str | Path | None = None,
    train_fingerprint: str | None = None,
    preprocessor: str | Path | None = None,
    env: Mapping[str, Any] | None = None,
    policy: str | None = None,
    name: str = "",
    settings: Mapping[str, Any] | None = None,
) -> EvalRun:
    """Make `positions` of a local dataset one evaluation run of `checkpoint`.

    Writes the `"eval"` link into those manifest episodes (the fingerprint does not change:
    it covers samples only) and the run and outcomes into `evals.json`. `successes` defaults
    to unknown (None); `gripstream eval tag --success-from ratings` reads the review ratings.
    Episodes that already belong to a run move to the new one.
    """
    from gripstream.versioning import write_manifest

    root = Path(root)
    manifest = load_manifest(root)
    eps = manifest["episodes"]
    n = len(positions)
    for p in positions:
        if not 0 <= p < len(eps):
            raise ValueError(f"episode position {p} is out of range (0 to {len(eps) - 1})")
    for label, seq in (("successes", successes), ("metrics", metrics), ("seeds", seeds)):
        if seq is not None and len(seq) != n:
            raise ValueError(f"{label}: {len(seq)} values for {n} episodes")
    pre = describe_preprocessor(preprocessor)
    evals = Evals.load(root)
    if evals.name is None:
        evals.name = str(manifest.get("name"))
    run = evals.new_run(
        checkpoint=describe_checkpoint(checkpoint),
        train_dataset=describe_training(train_data, train_fingerprint, pre),
        preprocessor=pre,
        env={"kind": "real", **dict(env or {})},
        policy=policy,
        name=name,
        settings={"episodes": n, **dict(settings or {})},
    )
    for k, p in enumerate(positions):
        seed = seeds[k] if seeds is not None else None
        eps[p]["eval"] = {**run.link(), "seed": seed}
        evals.episodes[p] = EpisodeResult(
            run=run.id,
            index=int(eps[p]["index"]),
            seed=seed,
            success=None if successes is None or successes[k] is None else bool(successes[k]),
            metrics=dict(metrics[k]) if metrics is not None else {},
        )
    known = [s for s in (successes or []) if s is not None]
    run.env_reported = {"episodes": len(known), "successes": sum(1 for s in known if s)}
    # runs left without rollouts (all moved to this one) are dropped
    used = {r.run for r in evals.episodes.values()}
    evals.runs = {rid: r for rid, r in evals.runs.items() if rid in used}
    write_manifest(root, manifest)
    evals.save()
    return evals.runs[run.id]
