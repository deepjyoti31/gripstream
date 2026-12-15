"""A small, explainable classifier for the learned quality score (NumPy only).

L2-regularised logistic regression on standardised features, fitted by Newton's method with
balanced class weights, the regularisation strength picked by stratified cross-validation.
With a few dozen ratings and about thirty features this is about as much model as the data
supports, and each prediction splits into per-feature contributions that the dashboard shows.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]
L2_GRID = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)


def _sigmoid(z: F64) -> F64:
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(z, -40, 40))), dtype=np.float64)


def auc(y: npt.NDArray[Any], p: npt.NDArray[Any]) -> float:
    """Area under the ROC curve (ties count half); NaN without both classes."""
    y = np.asarray(y, dtype=bool)
    p = np.asarray(p, dtype=np.float64)
    pos, neg = p[y], p[~y]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    allp = np.concatenate([pos, neg])[order]
    i = 0
    while i < len(allp):  # average ranks over ties
        j = i
        while j + 1 < len(allp) and allp[j + 1] == allp[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    r_pos = ranks[: len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


@dataclass
class LogisticScorer:
    """P(good) = sigmoid(bias + weights . (x - center) / scale), NaN features at the center."""

    features: list[str]
    center: F64
    scale: F64
    weights: F64 = field(default_factory=lambda: np.zeros(0))
    bias: float = 0.0
    l2: float = 1.0

    # -- fitting -------------------------------------------------------------------------------

    @classmethod
    def standardiser(cls, names: Sequence[str], x: F64, l2: float = 1.0) -> LogisticScorer:
        """A scorer with centre and scale taken from `x` (all episodes, rated or not)."""
        center = np.nanmedian(x, axis=0) if len(x) else np.zeros(x.shape[1])
        center = np.where(np.isfinite(center), center, 0.0)
        q1, q3 = np.nanpercentile(x, [25, 75], axis=0) if len(x) else (center, center)
        iqr = np.where(np.isfinite(q3 - q1), q3 - q1, 0.0)
        std = np.nanstd(x, axis=0) if len(x) else np.zeros(x.shape[1])
        scale = np.where(iqr > 1e-12, iqr / 1.349, np.where(std > 1e-12, std, 1.0))
        return cls(
            list(names),
            center.astype(np.float64),
            np.asarray(scale, dtype=np.float64),
            np.zeros(len(names)),
            0.0,
            l2,
        )

    def transform(self, x: F64) -> F64:
        z = (np.asarray(x, dtype=np.float64) - self.center) / self.scale
        z = np.where(np.isfinite(z), z, 0.0)
        return np.asarray(np.clip(z, -6.0, 6.0), dtype=np.float64)

    def fit(self, x: F64, y: npt.NDArray[Any], iters: int = 50) -> LogisticScorer:
        """Fit weights and bias on rated rows (y: 1 good, 0 bad) by Newton's method."""
        z = self.transform(x)
        y = np.asarray(y, dtype=np.float64)
        n, d = z.shape
        npos = max(float(y.sum()), 1.0)
        nneg = max(float(n - y.sum()), 1.0)
        sw = np.where(y > 0.5, n / (2 * npos), n / (2 * nneg))  # balanced class weights
        a = np.hstack([np.ones((n, 1)), z])
        w = np.zeros(d + 1)
        reg = np.full(d + 1, self.l2)
        reg[0] = 1e-6  # leave the bias almost free
        for _ in range(iters):
            p = _sigmoid(a @ w)
            g = a.T @ (sw * (p - y)) + reg * w
            h = (a * np.reshape(sw * p * (1 - p), (-1, 1))).T @ a + np.diag(reg)
            step = np.linalg.solve(h, g)
            w -= step
            if np.max(np.abs(step)) < 1e-8:
                break
        self.bias = float(w[0])
        self.weights = np.asarray(w[1:], dtype=np.float64)
        return self

    # -- use -----------------------------------------------------------------------------------

    def predict(self, x: F64) -> F64:
        return _sigmoid(self.bias + self.transform(x) @ self.weights)

    def contributions(self, x: F64) -> F64:
        """Per-feature log-odds contribution of each row (weights times standardised value)."""
        return self.transform(x) * self.weights

    def to_json(self) -> dict[str, Any]:
        return {
            "kind": "logistic",
            "features": self.features,
            "center": [round(float(v), 8) for v in self.center],
            "scale": [round(float(v), 8) for v in self.scale],
            "weights": [round(float(v), 8) for v in self.weights],
            "bias": round(self.bias, 8),
            "l2": self.l2,
        }

    @classmethod
    def from_json(cls, d: dict[str, Any]) -> LogisticScorer:
        if d.get("kind") != "logistic":
            raise ValueError(f"unknown score model kind {d.get('kind')!r}")
        return cls(
            list(d["features"]),
            np.asarray(d["center"], dtype=np.float64),
            np.asarray(d["scale"], dtype=np.float64),
            np.asarray(d["weights"], dtype=np.float64),
            float(d["bias"]),
            float(d.get("l2", 1.0)),
        )

    def align(self, names: Sequence[str], x: F64) -> F64:
        """Columns of `x` (named `names`) in this model's feature order; missing ones NaN."""
        where = {n: i for i, n in enumerate(names)}
        out = np.full((len(x), len(self.features)), np.nan)
        for j, f in enumerate(self.features):
            if f in where:
                out[:, j] = x[:, where[f]]
        return out


def stratified_folds(y: npt.NDArray[Any], k: int, seed: int = 0) -> list[npt.NDArray[np.int64]]:
    """Index arrays of k test folds with the classes spread evenly."""
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(k)]
    for cls in (0, 1):
        idx = np.flatnonzero(np.asarray(y) == cls)
        rng.shuffle(idx)
        for i, j in enumerate(idx):
            folds[i % k].append(int(j))
    return [np.asarray(sorted(f), dtype=np.int64) for f in folds if f]


@dataclass
class CVResult:
    l2: float
    auc: float
    accuracy: float
    log_loss: float
    folds: int
    oof: F64  # out-of-fold P(good) of each rated row
    grid: dict[float, float]  # l2 -> mean log loss


def cross_validate(
    base: LogisticScorer,
    x: F64,
    y: npt.NDArray[Any],
    grid: Sequence[float] = L2_GRID,
    seed: int = 0,
) -> CVResult:
    """Pick the L2 strength by stratified k-fold log loss; report out-of-fold AUC."""
    y = np.asarray(y, dtype=np.float64)
    minority = int(min(y.sum(), len(y) - y.sum()))
    k = int(max(2, min(5, minority)))
    folds = stratified_folds(y, k, seed)
    best: tuple[float, float, F64] | None = None
    losses: dict[float, float] = {}
    for l2 in grid:
        oof: F64 = np.zeros(len(y))
        for test in folds:
            train = np.setdiff1d(np.arange(len(y)), test)
            m = LogisticScorer(base.features, base.center, base.scale, l2=l2)
            m.fit(x[train], y[train])
            oof[test] = m.predict(x[test])
        p = np.clip(oof, 1e-6, 1 - 1e-6)
        w = np.where(y > 0.5, 0.5 / max(y.mean(), 1e-9), 0.5 / max(1 - y.mean(), 1e-9))
        loss = float(np.mean(-w * (y * np.log(p) + (1 - y) * np.log(1 - p))))
        losses[l2] = round(loss, 5)
        if best is None or loss < best[1] - 1e-9:
            best = (l2, loss, oof)
    assert best is not None
    l2, loss, oof = best
    acc = float(np.mean((oof >= 0.5) == (y > 0.5)))
    return CVResult(l2, auc(y, oof), acc, loss, len(folds), oof, losses)
