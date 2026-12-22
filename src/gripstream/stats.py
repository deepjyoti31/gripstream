"""Normalisation statistics for state and action streams."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.schema import Episode, StreamKind

STAT_KINDS = (StreamKind.STATE, StreamKind.ACTION, StreamKind.WRENCH)
_KEYS = ("mean", "std", "min", "max", "p01", "p99")


class StatsAccumulator:
    """Collects values per stream and computes exact stats at the end.

    Values are kept in memory as float32 (a 1M-frame, 14-dim stream is 56 MB), which keeps
    percentiles exact rather than approximated.
    """

    def __init__(self) -> None:
        self._values: dict[str, list[npt.NDArray[np.float32]]] = {}

    def add(self, episode: Episode) -> None:
        for name, s in episode.streams.items():
            if s.kind in STAT_KINDS and s.data.size:
                self._values.setdefault(name, []).append(
                    np.asarray(s.data, dtype=np.float32).reshape(s.num_samples, -1)
                )

    def add_array(self, name: str, data: npt.NDArray[Any]) -> None:
        """Add the samples of one stream directly (first axis is time)."""
        if data.size:
            self._values.setdefault(name, []).append(
                np.asarray(data, dtype=np.float32).reshape(data.shape[0], -1)
            )

    def compute(self) -> dict[str, dict[str, Any]]:
        """Stats per stream and dimension over its finite values.

        NaN and inf samples are left out of each dimension's stats (one bad sample would
        otherwise make the mean inf and the std NaN, and normalisation would turn every sample
        into NaN); a dimension with no finite value gets 0 for every stat. `count` is the
        number of samples, finite or not.
        """
        out: dict[str, dict[str, Any]] = {}
        for name, chunks in self._values.items():
            v = np.concatenate(chunks).astype(np.float64)
            ok = np.isfinite(v)
            if ok.all():
                cols = {
                    "mean": v.mean(axis=0),
                    "std": v.std(axis=0),
                    "min": v.min(axis=0),
                    "max": v.max(axis=0),
                    "p01": np.percentile(v, 1, axis=0),
                    "p99": np.percentile(v, 99, axis=0),
                }
            else:
                cols = {k: np.zeros(v.shape[1]) for k in _KEYS}
                for j in range(v.shape[1]):
                    x = v[ok[:, j], j]
                    if x.size:
                        cols["mean"][j], cols["std"][j] = x.mean(), x.std()
                        cols["min"][j], cols["max"][j] = x.min(), x.max()
                        cols["p01"][j], cols["p99"][j] = np.percentile(x, [1, 99])
            out[name] = {"count": int(v.shape[0])} | {k: c.tolist() for k, c in cols.items()}
        return out
