"""Learned quality score against the rule-based score, on robomimic's operator-quality labels.

robomimic's multi-human ("mh") datasets come with a quality mask per demonstration: 100
"better", 100 "okay" and 100 "worse" operators per task. Treat "better" as a good rating and
"worse" as a bad one, give the learned score a few of them as ratings, and measure how well it
ranks the held-out better and worse demonstrations (ROC AUC, 0.5 is chance):

    uv run gripstream pack can_mh_low_dim.hdf5 -o data/rm_can_mh --layout robomimic --check
    uv run python benchmarks/score_real_data.py data/rm_can_mh can_mh_low_dim.hdf5

Reported: AUC after 10, 20, 40 and 80 random ratings (mean and spread over 10 draws), the
rule-based `quality.json` score on the same episodes, the best single feature picked in
hindsight, active learning (rate the episodes the model is least sure about) against random
picks, and the mean predicted P(good) per operator tier, "okay" included although it never
appears in training.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.scoring import auc, episode_features, train_scores

BUDGETS = (10, 20, 40, 80)
DRAWS = 10


def _natural(s: str) -> list[Any]:
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", s)]


def tiers(hdf5: Path) -> dict[int, str]:
    """Episode position -> better | okay | worse (the reader packs demos in natural order)."""
    import h5py

    with h5py.File(hdf5, "r") as f:
        names = sorted(f["data"].keys(), key=_natural)
        pos = {n: i for i, n in enumerate(names)}
        out = {}
        for tier in ("better", "okay", "worse"):
            for d in f["mask"][tier][()]:
                out[pos[d.decode()]] = tier
    return out


def held_out_auc(report: dict[str, Any], test: list[int], y: dict[int, int]) -> float:
    p = np.array([report["episodes"][str(i)]["p_good"] for i in test])
    return auc(np.array([y[i] for i in test], dtype=np.float64), p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="Packed robomimic mh dataset (pack --check)")
    ap.add_argument("hdf5", type=Path, help="The source HDF5, for its quality masks")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    tier = tiers(args.hdf5)
    y = {p: 1 if t == "better" else 0 for p, t in tier.items() if t != "okay"}
    good = [p for p, v in y.items() if v == 1]
    bad = [p for p, v in y.items() if v == 0]
    t0 = time.perf_counter()
    table = episode_features(args.root)
    feat_s = time.perf_counter() - t0
    res: dict[str, Any] = {
        "dataset": args.root.name,
        "episodes": table.num_episodes,
        "features": table.names,
        "sources": table.sources,
        "feature_seconds": round(feat_s, 2),
    }

    # random ratings, balanced, held-out AUC over the other better/worse episodes
    random_auc: dict[str, Any] = {}
    for n in BUDGETS:
        scores = []
        for s in range(DRAWS):
            rng = np.random.default_rng(s)
            train = [int(p) for p in rng.choice(good, n // 2, replace=False)]
            train += [int(p) for p in rng.choice(bad, n // 2, replace=False)]
            rep = train_scores(args.root, table=table, ratings={p: y[p] for p in train})
            test = [p for p in y if p not in set(train)]
            scores.append(held_out_auc(rep, test, y))
        random_auc[str(n)] = {
            "mean": round(float(np.mean(scores)), 4),
            "std": round(float(np.std(scores)), 4),
        }
    res["learned_auc_random_ratings"] = random_auc

    # the rule-based score of the quality checks on the same episodes
    quality = json.loads((args.root / "quality.json").read_text())["episodes"]
    rule = np.array([float(quality[str(p)]["score"]) for p in y])
    res["rule_based_auc"] = round(auc(np.array(list(y.values()), dtype=np.float64), rule), 4)

    # best single feature, either direction, chosen with all the labels (an upper bound for
    # anyone hand-picking one metric)
    yy = np.array(list(y.values()), dtype=np.float64)
    cols = list(y)
    single = {}
    for j, name in enumerate(table.names):
        a = auc(yy, table.values[cols, j])
        single[name] = round(max(a, 1 - a), 4)
    best = max(single, key=lambda k: single[k])
    res["best_single_feature"] = {"feature": best, "auc": single[best]}

    # active learning: start from 4 good and 4 bad, add 4 ratings per round
    def run(strategy: str, seed: int) -> list[float]:
        rng = np.random.default_rng(100 + seed)
        rated = [int(p) for p in rng.choice(good, 4, replace=False)]
        rated += [int(p) for p in rng.choice(bad, 4, replace=False)]
        curve = []
        while len(rated) <= 40:
            rep = train_scores(args.root, table=table, ratings={p: y[p] for p in rated})
            test = [p for p in y if p not in set(rated)]
            curve.append(held_out_auc(rep, test, y))
            if strategy == "uncertain":
                pool = sorted(test, key=lambda p: abs(rep["episodes"][str(p)]["p_good"] - 0.5))
                rated += pool[:4]
            else:
                rated += [int(p) for p in rng.choice(test, 4, replace=False)]
        return curve

    active: dict[str, Any] = {}
    for strategy in ("uncertain", "random"):
        curves = np.array([run(strategy, s) for s in range(DRAWS)])
        active[strategy] = {
            str(8 + 4 * k): round(float(v), 4) for k, v in enumerate(curves.mean(0))
        }
    res["active_learning_auc"] = active

    # predicted P(good) per tier after 40 random ratings (okay never trained on)
    rng = np.random.default_rng(7)
    train = [int(p) for p in rng.choice(good, 20, replace=False)]
    train += [int(p) for p in rng.choice(bad, 20, replace=False)]
    rep = train_scores(args.root, table=table, ratings={p: y[p] for p in train})
    per_tier = {}
    for t in ("better", "okay", "worse"):
        ps = [
            rep["episodes"][str(p)]["p_good"]
            for p, tt in tier.items()
            if tt == t and p not in set(train)
        ]
        per_tier[t] = round(float(np.mean(ps)), 4)
    res["mean_p_good_by_tier"] = per_tier
    res["top_weights_40_ratings"] = rep["weights"][:5]
    print(json.dumps(res, indent=1))
    if args.out:
        args.out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
