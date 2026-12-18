"""Influence scores for your own policy and checkpoints.

`gripstream influence DATA --policy FILE.py:FACTORY --checkpoint a.pt --checkpoint b.pt`
scores episodes with your model instead of the built-in probe. The factory returns an
`InfluenceTarget`:

```python
def make_target(dataset, checkpoints, heldout, **args):
    return MyTarget(...)   # has the attributes and methods below
```

- `model`: the torch module.
- `load(checkpoint)`: load one checkpoint's weights into `model`.
- `loss(model, batch)`: mean loss of a batch (fix any sampling noise, such as diffusion
  timesteps, with a seeded generator so every call on the same batch gives the same loss).
- `episode_batches(positions)`: (position, batch) pairs, a few samples per episode.
- `heldout_batches()`: batches of held-out samples.
- `weights` (optional): per-checkpoint weights, e.g. the learning rate at each one.

Batches must be dicts of tensors with a leading batch dimension for the per-sample term.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Protocol

from gripstream.influence.core import CheckpointScores, loss_term, standardize, tracin


class InfluenceTarget(Protocol):
    model: Any

    def load(self, checkpoint: Any) -> None: ...

    def loss(self, model: Any, batch: Any) -> Any: ...

    def episode_batches(self, positions: Sequence[int]) -> Iterable[tuple[int, Any]]: ...

    def heldout_batches(self) -> Iterable[Any]: ...


def score_with_target(
    root: str | Path,
    target: InfluenceTarget,
    checkpoints: Sequence[Any],
    positions: Sequence[int],
    *,
    method: str = "combined",
    weights: Sequence[float] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Score `positions` of a dataset with a user model at `checkpoints`; returns the
    `influence.json` content (no folds: the target defines its own held-out set)."""
    say = progress or (lambda msg: None)
    w = list(weights or getattr(target, "weights", None) or [1.0] * len(checkpoints))

    def load(_model: Any, ck: Any) -> None:
        say(f"checkpoint {ck}")
        target.load(ck)

    tr_method = "cosine" if method == "cosine" else "tracin"
    raw, per = tracin(
        target.model,
        checkpoints,
        target.loss,
        lambda: target.episode_batches(positions),
        target.heldout_batches,
        weights=w,
        method=tr_method,
        load=load,
    )
    si: dict[int, float] = {}
    if method in ("combined", "loss"):
        si = loss_term(
            target.model,
            checkpoints,
            w,
            target.loss,
            lambda: target.episode_batches(positions),
            load=lambda _m, ck: target.load(ck),
        )
    return build_report(
        root,
        method,
        raw,
        si,
        model={"kind": "custom", "checkpoints": [str(c) for c in checkpoints]},
        heldout={"kind": "custom"},
        folds=[_fold_info(len(positions), None, per, w)],
        fold_of={p: 0 for p in raw},
    )


def _fold_info(
    n_train: int, n_heldout: int | None, per: list[CheckpointScores], weights: list[float]
) -> dict[str, Any]:
    return {
        "train": n_train,
        "heldout": n_heldout,
        "checkpoint_heldout_loss": [c.heldout_loss for c in per],
        "checkpoint_weights": weights,
    }


# Weight of the held-out (TracIn) term against the loss term in the combined score. On
# planted PushT corruptions the loss term finds most bad episodes and the held-out term adds
# a few (benchmarks/m40_influence_real.py); equal weights let TracIn noise push some out.
HELDOUT_WEIGHT = 0.5


def combine_terms(
    tracin_raw: dict[int, float], loss_raw: dict[int, float], method: str
) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
    """(score, standardised held-out term, standardised loss term) per episode.

    combined: half the held-out influence minus the episode's own loss, as robust z-scores
    tracin / cosine: held-out influence only; loss: minus the episode's loss only.
    """
    zt = standardize(tracin_raw) if tracin_raw else {}
    zs = standardize(loss_raw) if loss_raw else {}
    if method == "combined":
        score = {p: HELDOUT_WEIGHT * zt[p] - zs.get(p, 0.0) for p in zt}
    elif method == "loss":
        score = {p: -v for p, v in zs.items()}
    else:
        score = dict(zt)
    return standardize(score), zt, zs


def build_report(
    root: str | Path,
    method: str,
    tracin_raw: dict[int, float],
    loss_raw: dict[int, float],
    *,
    model: dict[str, Any],
    heldout: dict[str, Any],
    folds: list[dict[str, Any]],
    fold_of: dict[int, int],
    final_loss: dict[int, float] | None = None,
    confirmation: list[dict[str, Any]] | None = None,
    standardized: bool = False,
    oof_raw: dict[int, float] | None = None,
) -> dict[str, Any]:
    """The `influence.json` content. With `standardized`, the raw terms were already
    standardised (per fold) by the caller. `oof_raw` holds each episode's standardised
    out-of-fold loss (cross-fitted folds only); it joins the loss term."""
    eps = json.loads((Path(root) / "manifest.json").read_text())["episodes"]
    zo = oof_raw or {}
    if standardized:
        zt, zs = tracin_raw, loss_raw
        if zo and method in ("combined", "loss"):
            zs = {p: v + zo.get(p, 0.0) for p, v in zs.items()}
        if method == "combined":
            score = standardize({p: HELDOUT_WEIGHT * zt[p] - zs.get(p, 0.0) for p in zt})
        elif method == "loss":
            score = standardize({p: -v for p, v in zs.items()})
        else:
            score = standardize(zt)
    else:
        score, zt, zs = combine_terms(tracin_raw, loss_raw, method)
    order = sorted(score, key=lambda p: (score[p], p))
    rank = {p: r for r, p in enumerate(order)}
    sl = final_loss or {}
    return {
        "method": method,
        "model": model,
        "heldout": heldout,
        "folds": folds,
        "episodes": {
            str(p): {
                "index": int(eps[p]["index"]),
                "score": float(score[p]),
                "heldout_term": float(zt[p]) if p in zt else None,
                "loss_term": float(zs[p]) if p in zs else None,
                "oof_loss_term": float(zo[p]) if p in zo else None,
                "rank": int(rank[p]),
                "final_loss": float(sl[p]) if p in sl else None,
                "fold": int(fold_of.get(p, 0)),
            }
            for p in sorted(score)
        },
        "confirmation": confirmation or [],
    }
