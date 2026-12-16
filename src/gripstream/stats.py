"""Normalisation statistics for state and action streams."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.schema import Episode, StreamKind

STAT_KINDS = (StreamKind.STATE, StreamKind.ACTION, StreamKind.WRENCH)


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
        out: dict[str, dict[str, Any]] = {}
        for name, chunks in self._values.items():
            v = np.concatenate(chunks).astype(np.float64)
            out[name] = {
                "count": int(v.shape[0]),
                "mean": v.mean(axis=0).tolist(),
                "std": v.std(axis=0).tolist(),
                "min": v.min(axis=0).tolist(),
                "max": v.max(axis=0).tolist(),
                "p01": np.percentile(v, 1, axis=0).tolist(),
                "p99": np.percentile(v, 99, axis=0).tolist(),
            }
        return out
