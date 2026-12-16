"""Normalisation of low-dim streams and camera images, shared by the loaders and the deploy-time
preprocessor so both apply the same arithmetic.

Modes follow LeRobot's names and formulas (eps = 1e-8):

    mean_std   (x - mean) / (std + eps)
    min_max    2 (x - min) / (max - min) - 1, to [-1, 1]; a zero range is replaced by eps
    quantiles  2 (x - p01) / (p99 - p01) - 1, the same with the 1st and 99th percentiles
    identity   unchanged

Stats use the keys of `norm_stats.json` (`mean`, `std`, `min`, `max`, `p01`, `p99`); LeRobot's
`q01` and `q99` are accepted for the percentiles. Camera stats are per channel: shape `(C,)`,
`(C, 1, 1)` or `(1, 1, C)`, applied to images already scaled to [0, 1].
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = ["EPS", "MODES", "Normalizer", "clean_stats", "resolve_modes"]

MODES = ("mean_std", "min_max", "quantiles", "identity")
EPS = np.float32(1e-8)
_ALIASES = {"q01": "p01", "q99": "p99"}


def _as_array(v: Any) -> npt.NDArray[np.float32]:
    if hasattr(v, "detach"):  # a torch tensor
        v = v.detach().cpu().numpy()
    return np.asarray(v, dtype=np.float32)


def clean_stats(stats: Mapping[str, Any]) -> dict[str, npt.NDArray[np.float32]]:
    """One stream's stats as float32 arrays, with LeRobot's quantile names mapped to ours."""
    out: dict[str, npt.NDArray[np.float32]] = {}
    for k, v in stats.items():
        key = _ALIASES.get(k, k)
        if key in ("mean", "std", "min", "max", "p01", "p99"):
            out[key] = _as_array(v)
    return out


class Normalizer:
    """Forward and inverse normalisation of one stream.

    channel_axis: for images, the channel axis of the arrays it is applied to (-3 for CHW,
        -1 for HWC); per-channel stats are reshaped to broadcast over it. None for low-dim
        streams, whose stats broadcast over the last axis.
    """

    def __init__(
        self, mode: str, stats: Mapping[str, Any] | None = None, channel_axis: int | None = None
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"normalisation mode must be one of {MODES}, not {mode!r}")
        self.mode = mode
        s = clean_stats(stats or {})
        need = {"mean_std": ("mean", "std"), "min_max": ("min", "max"), "quantiles": ("p01", "p99")}
        missing = [k for k in need.get(mode, ()) if k not in s]
        if missing:
            raise ValueError(f"{mode} normalisation needs stats {missing}")
        if mode == "mean_std":
            self.a, self.b = s["mean"], s["std"] + EPS
        elif mode in ("min_max", "quantiles"):
            lo, hi = (s["min"], s["max"]) if mode == "min_max" else (s["p01"], s["p99"])
            span = hi - lo
            self.a, self.b = lo, np.where(span == 0, EPS, span).astype(np.float32)
        else:
            self.a = self.b = np.zeros((), dtype=np.float32)
        self.std = s.get("std")
        if channel_axis is not None and mode != "identity":
            self.a, self.b = (
                self._per_channel(self.a, channel_axis),
                self._per_channel(self.b, channel_axis),
            )
            if self.std is not None:
                self.std = self._per_channel(self.std, channel_axis)

    @staticmethod
    def _per_channel(v: npt.NDArray[np.float32], axis: int) -> npt.NDArray[np.float32]:
        flat = v.reshape(-1)
        return flat.reshape(-1, 1, 1) if axis == -3 else flat

    def __call__(self, x: npt.NDArray[Any]) -> npt.NDArray[np.float32]:
        x = np.asarray(x, dtype=np.float32)
        if self.mode == "mean_std":
            return np.asarray((x - self.a) / self.b, dtype=np.float32)
        if self.mode in ("min_max", "quantiles"):
            return np.asarray(2 * (x - self.a) / self.b - 1, dtype=np.float32)
        return x

    def inverse(self, x: npt.NDArray[Any]) -> npt.NDArray[np.float32]:
        """Back to the stream's own units (LeRobot's un-normalisation, as its policies use)."""
        x = np.asarray(x, dtype=np.float32)
        if self.mode == "mean_std":
            assert self.std is not None
            return np.asarray(x * self.std + self.a, dtype=np.float32)
        if self.mode in ("min_max", "quantiles"):
            return np.asarray((x + 1) / 2 * self.b + self.a, dtype=np.float32)
        return x


def resolve_modes(
    normalize: bool | Mapping[str, str], lowdim: list[str], cameras: list[str]
) -> dict[str, str]:
    """{stream: mode} from a loader's `normalize` argument: True means mean_std for state and
    action streams (cameras untouched); a mapping names a mode per stream."""
    if normalize is True:
        return {s: "mean_std" for s in lowdim}
    if not normalize:
        return {}
    if not isinstance(normalize, Mapping):
        raise TypeError("normalize must be True, False or a {stream: mode} mapping")
    out: dict[str, str] = {}
    for s, mode in normalize.items():
        if mode not in MODES:
            raise ValueError(f"normalize[{s!r}]: mode must be one of {MODES}, not {mode!r}")
        if s not in lowdim and s not in cameras:
            raise KeyError(f"normalize names {s!r}, which is not a loaded state, action or camera")
        if mode != "identity":
            out[s] = mode
    return out
