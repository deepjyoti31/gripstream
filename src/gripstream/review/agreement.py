"""Agreement between reviewers who rated the same episodes good or bad.

`agreement(votes)` takes `{episode: {reviewer: "good" | "bad"}}` and reports:

- per pair of reviewers: episodes both rated, share of equal ratings, and Cohen's kappa (how
  much better than chance, given how often each of them says good);
- overall: Krippendorff's alpha for nominal data (handles any number of reviewers per episode
  and missing ratings; 1 is perfect, 0 is chance) and the share of agreeing pairs;
- per reviewer: how many they rated, their share of good, and how often they agree with the
  majority of the other reviewers of the same episode;
- disputed episodes: rated both good and bad.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from itertools import combinations
from typing import Any

CATEGORIES = ("good", "bad")


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa of two equal-length rating lists; None when undefined."""
    n = len(a)
    if n == 0 or n != len(b):
        return None
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(a) | set(b)) / (n * n)
    if pe >= 1.0:
        return 1.0 if po == 1.0 else None  # both always said the same one thing
    return (po - pe) / (1.0 - pe)


def krippendorff_alpha(units: list[list[str]]) -> float | None:
    """Krippendorff's alpha (nominal) over units, each the list of ratings it received."""
    pairable = [u for u in units if len(u) >= 2]
    coinc: dict[tuple[str, str], float] = {}
    for u in pairable:
        m = len(u)
        for i, j in combinations(range(m), 2):
            for key in ((u[i], u[j]), (u[j], u[i])):
                coinc[key] = coinc.get(key, 0.0) + 1.0 / (m - 1)
    nc: dict[str, float] = {}
    for (c, _k), v in coinc.items():
        nc[c] = nc.get(c, 0.0) + v
    n = sum(nc.values())
    if n <= 1:
        return None
    disagree = sum(v for (c, k), v in coinc.items() if c != k)
    expected = sum(nc[c] * nc[k] for c in nc for k in nc if c != k)
    if expected == 0:
        return 1.0 if disagree == 0 else None
    return 1.0 - (n - 1) * disagree / expected


def agreement(votes: Mapping[int, Mapping[str, str]]) -> dict[str, Any]:
    """Agreement statistics for `{episode: {reviewer: rating}}` (ratings good or bad)."""
    votes = {p: {u: r for u, r in v.items() if r in CATEGORIES} for p, v in votes.items()}
    reviewers = sorted({u for v in votes.values() for u in v})
    pairs = []
    for a, b in combinations(reviewers, 2):
        shared = sorted(p for p, v in votes.items() if a in v and b in v)
        ra = [votes[p][a] for p in shared]
        rb = [votes[p][b] for p in shared]
        k = cohen_kappa(ra, rb)
        pairs.append(
            {
                "a": a,
                "b": b,
                "episodes": len(shared),
                "agreement": None
                if not shared
                else round(sum(x == y for x, y in zip(ra, rb, strict=True)) / len(shared), 4),
                "kappa": None if k is None else round(k, 4),
            }
        )
    people = []
    for u in reviewers:
        mine = {p: v[u] for p, v in votes.items() if u in v}
        agree = n_cmp = 0
        for p, r in mine.items():
            others = Counter(rr for uu, rr in votes[p].items() if uu != u)
            if not others:
                continue
            top = others.most_common()
            if len(top) > 1 and top[0][1] == top[1][1]:
                continue  # the others are split: no majority to compare with
            n_cmp += 1
            agree += top[0][0] == r
        people.append(
            {
                "reviewer": u,
                "rated": len(mine),
                "good": sum(r == "good" for r in mine.values()),
                "bad": sum(r == "bad" for r in mine.values()),
                "compared": n_cmp,
                "agrees_with_others": None if not n_cmp else round(agree / n_cmp, 4),
            }
        )
    units = [list(v.values()) for v in votes.values() if len(v) >= 2]
    pair_total = sum(len(u) * (len(u) - 1) // 2 for u in units)
    pair_agree = sum(sum(x == y for x, y in combinations(u, 2)) for u in units)
    alpha = krippendorff_alpha(units)
    disputed = sorted(p for p, v in votes.items() if len(set(v.values())) > 1)
    return {
        "reviewers": reviewers,
        "episodes_rated": sum(1 for v in votes.values() if v),
        "episodes_multi": len(units),
        "alpha": None if alpha is None else round(alpha, 4),
        "pairwise_agreement": None if not pair_total else round(pair_agree / pair_total, 4),
        "pairs": pairs,
        "people": people,
        "disputed": disputed,
    }
