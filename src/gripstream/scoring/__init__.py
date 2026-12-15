"""A learned episode quality score, trained on your own good and bad ratings.

The review dashboard (or a team of reviewers, see `gripstream review --team`) rates some
episodes good or bad in `annotations.json`. `train_scores` turns every episode into a row of
features (robot motion, the rule checks in `quality.json`, the labelling model's success
guess in `labels.json`, the look of the episode from `embeddings.npz`), fits a small
logistic model on the rated rows and writes `scores.json` with each episode's probability of
being rated good and the features that moved it most. Rate the episodes the model is least
sure about, retrain, repeat: a few rounds rank the rest of the dataset.

Typical use::

    from gripstream.scoring import train_scores, write_scores

    report = train_scores("packed/")          # needs a few good and a few bad ratings
    write_scores(report, "packed/")
    worst = sorted(report["episodes"].items(), key=lambda kv: kv[1]["p_good"])[:20]
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.scoring.features import FEATURES, FeatureTable, episode_features
from gripstream.scoring.model import LogisticScorer, auc, cross_validate

SCORES_FILE = "scores.json"
SCORES_VERSION = 1
MIN_PER_CLASS = 4

__all__ = [
    "FEATURES",
    "MIN_PER_CLASS",
    "SCORES_FILE",
    "FeatureTable",
    "LogisticScorer",
    "apply_model",
    "auc",
    "episode_features",
    "load_ratings",
    "load_scores",
    "train_scores",
    "write_scores",
]


def load_ratings(root: str | Path) -> dict[int, int]:
    """Episode position -> 1 (rated good) or 0 (rated bad), from `annotations.json`."""
    from gripstream.annotations import Annotations

    ann = Annotations.load(root)
    return {p: 1 if a.rating == "good" else 0 for p, a in ann.episodes.items() if a.rating}


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _episodes(
    model: LogisticScorer,
    table: FeatureTable,
    manifest: dict[str, Any],
    ratings: dict[int, int],
    top: int = 3,
) -> dict[str, Any]:
    x = model.align(table.names, table.values)
    p = model.predict(x)
    contrib = model.contributions(x)
    z = model.transform(x)
    out: dict[str, Any] = {}
    for pos in range(table.num_episodes):
        order = np.argsort(-np.abs(contrib[pos]), kind="stable")[:top]
        out[str(pos)] = {
            "index": int(manifest["episodes"][pos]["index"]),
            "p_good": round(float(p[pos]), 4),
            "rating": {1: "good", 0: "bad"}.get(ratings.get(pos, -1)),
            "top": [
                {
                    "feature": model.features[j],
                    "contribution": round(float(contrib[pos, j]), 4),
                    "z": round(float(z[pos, j]), 3),
                }
                for j in order
                if abs(contrib[pos, j]) > 1e-6
            ],
        }
    return out


def _weights(model: LogisticScorer, table: FeatureTable) -> list[dict[str, Any]]:
    order = np.argsort(-np.abs(model.weights), kind="stable")
    return [
        {
            "feature": model.features[j],
            "weight": round(float(model.weights[j]), 4),
            "description": table.descriptions.get(model.features[j], model.features[j]),
        }
        for j in order
    ]


def train_scores(
    root: str | Path,
    *,
    min_per_class: int = MIN_PER_CLASS,
    quality: bool = True,
    labels: bool = True,
    embeddings: bool = True,
    embed_components: int = 8,
    table: FeatureTable | None = None,
    ratings: dict[int, int] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Train on the dataset's ratings and score every episode; returns the `scores.json` body.

    Raises ValueError when there are fewer than `min_per_class` good or bad ratings.
    """
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if table is None:
        table = episode_features(
            root,
            quality=quality,
            labels=labels,
            embeddings=embeddings,
            embed_components=embed_components,
        )
    ratings = load_ratings(root) if ratings is None else ratings
    ratings = {p: r for p, r in ratings.items() if 0 <= p < table.num_episodes}
    good = sum(ratings.values())
    bad = len(ratings) - good
    if good < min_per_class or bad < min_per_class:
        raise ValueError(
            f"rate at least {min_per_class} good and {min_per_class} bad episodes first "
            f"(have {good} good, {bad} bad)"
        )
    rated = np.array(sorted(ratings), dtype=np.int64)
    y = np.array([ratings[p] for p in rated], dtype=np.float64)
    base = LogisticScorer.standardiser(table.names, table.values)
    cv = cross_validate(base, table.values[rated], y, seed=seed)
    model = LogisticScorer(base.features, base.center, base.scale, l2=cv.l2)
    model.fit(table.values[rated], y)
    return {
        "format": "gsx-scores",
        "version": SCORES_VERSION,
        "created": _now(),
        "dataset": manifest.get("name"),
        "model": model.to_json(),
        "training": {
            "labels": "annotations.json",
            "good": good,
            "bad": bad,
            "cv_auc": None if not np.isfinite(cv.auc) else round(cv.auc, 4),
            "cv_accuracy": round(cv.accuracy, 4),
            "cv_folds": cv.folds,
            "l2": cv.l2,
            "l2_grid": {str(k): v for k, v in cv.grid.items()},
            "sources": table.sources,
        },
        "features": table.descriptions,
        "weights": _weights(model, table),
        "episodes": _episodes(model, table, manifest, ratings),
    }


def apply_model(
    root: str | Path,
    model: dict[str, Any] | LogisticScorer,
    *,
    source: str | None = None,
    table: FeatureTable | None = None,
) -> dict[str, Any]:
    """Score a dataset with a model trained elsewhere (`scores.json` or its "model" part)."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if isinstance(model, dict):
        model = LogisticScorer.from_json(model.get("model", model))
    table = table or episode_features(root)
    ratings = load_ratings(root)
    eps = _episodes(model, table, manifest, ratings)
    y = np.array([ratings[p] for p in sorted(ratings)], dtype=np.float64)
    p = np.array([eps[str(k)]["p_good"] for k in sorted(ratings)])
    held = auc(y, p) if len(ratings) else float("nan")
    return {
        "format": "gsx-scores",
        "version": SCORES_VERSION,
        "created": _now(),
        "dataset": manifest.get("name"),
        "model": model.to_json(),
        "training": {
            "labels": f"model from {source}" if source else "model from another dataset",
            "good": int(y.sum()),
            "bad": int(len(y) - y.sum()),
            "auc_on_this_dataset": None if not np.isfinite(held) else round(held, 4),
            "missing_features": [f for f in model.features if f not in table.names],
        },
        "features": {f: table.descriptions.get(f, FEATURES.get(f, f)) for f in model.features},
        "weights": _weights(model, table),
        "episodes": eps,
    }


def write_scores(report: dict[str, Any], root: str | Path) -> Path:
    path = Path(root) / SCORES_FILE
    fd, tmp = tempfile.mkstemp(prefix=".scores-", suffix=".json", dir=root)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(report, f, indent=1)
            f.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def load_scores(root: str | Path) -> dict[str, Any]:
    path = Path(root)
    if path.is_dir():
        path = path / SCORES_FILE
    data: dict[str, Any] = json.loads(path.read_text())
    if data.get("format") != "gsx-scores":
        raise ValueError(f"{path}: not a gripstream scores file")
    if int(data.get("version", 0)) > SCORES_VERSION:
        raise ValueError(f"{path}: version {data['version']} is newer than this reader")
    return data
