"""Compact per-episode signals that the checks run on.

Cameras are reduced to a few numbers per frame (grey-level motion, mean, std) as soon as they
are read, so checking a dataset never holds more than one chunk of decoded video at a time.
Low-dim streams are kept whole: they are small, and some checks need dataset-wide percentiles.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.schema import Episode, StreamKind

F64 = npt.NDArray[np.float64]
_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)
CAMERA_CHUNK = 128  # frames decoded at a time when reading cameras from a packed dataset


@dataclass
class CameraSignal:
    """Per-frame summary of one camera stream."""

    motion: npt.NDArray[np.float32]  # (T-1,) mean absolute grey change from the previous frame
    mean: npt.NDArray[np.float32]  # (T,) mean grey level
    std: npt.NDArray[np.float32]  # (T,) grey-level std

    @classmethod
    def from_frames(cls, chunks: Iterable[npt.NDArray[Any]]) -> CameraSignal:
        motion: list[npt.NDArray[np.float32]] = []
        means: list[npt.NDArray[np.float32]] = []
        stds: list[npt.NDArray[np.float32]] = []
        prev: npt.NDArray[np.float32] | None = None
        for frames in chunks:
            if frames.shape[0] == 0:
                continue
            h, w = frames.shape[1], frames.shape[2]
            step = max(1, max(h, w) // 160)  # about 160 px on the long side is plenty
            small = frames[:, ::step, ::step]
            if small.ndim == 4 and small.shape[-1] >= 3:
                grey = small[..., :3].astype(np.float32) @ _LUMA
            else:
                grey = small.reshape(small.shape[:3]).astype(np.float32)
            means.append(grey.mean(axis=(1, 2)).astype(np.float32))
            stds.append(grey.std(axis=(1, 2)).astype(np.float32))
            seq = grey if prev is None else np.concatenate([prev[None], grey])
            if seq.shape[0] > 1:
                motion.append(np.abs(np.diff(seq, axis=0)).mean(axis=(1, 2)).astype(np.float32))
            prev = grey[-1]
        empty = np.zeros(0, dtype=np.float32)
        return cls(
            motion=np.concatenate(motion).astype(np.float32) if motion else empty,
            mean=np.concatenate(means).astype(np.float32) if means else empty,
            std=np.concatenate(stds).astype(np.float32) if stds else empty,
        )


@dataclass
class DepthSignal:
    """Per-frame summary of one depth stream."""

    valid: npt.NDArray[np.float32]  # (T,) fraction of pixels with a valid (finite, > 0) depth
    median: npt.NDArray[np.float32]  # (T,) median valid depth (sensor units or metres), 0 if none

    @classmethod
    def from_frames(cls, chunks: Iterable[npt.NDArray[Any]]) -> DepthSignal:
        valid: list[npt.NDArray[np.float32]] = []
        median: list[npt.NDArray[np.float32]] = []
        for frames in chunks:
            if frames.shape[0] == 0:
                continue
            h, w = frames.shape[1], frames.shape[2]
            step = max(1, max(h, w) // 160)
            small = frames[:, ::step, ::step].astype(np.float32)
            ok = np.isfinite(small) & (small > 0)
            valid.append(ok.mean(axis=(1, 2)).astype(np.float32))
            masked = np.where(ok, small, np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-invalid frames
                med = np.nan_to_num(np.nanmedian(masked.reshape(masked.shape[0], -1), axis=1))
            median.append(med.astype(np.float32))
        empty = np.zeros(0, dtype=np.float32)
        return cls(
            valid=np.concatenate(valid) if valid else empty,
            median=np.concatenate(median) if median else empty,
        )


@dataclass
class EpisodeSignals:
    """Everything the checks need from one episode."""

    position: int  # order in the dataset (manifest position for packed datasets)
    index: int  # the source's episode index
    task: str | None
    kinds: dict[str, StreamKind]
    timestamps: dict[str, F64]
    lowdim: dict[str, F64] = field(default_factory=dict)  # float (T, D), state/action/other
    cameras: dict[str, CameraSignal] = field(default_factory=dict)
    depth: dict[str, DepthSignal] = field(default_factory=dict)
    names: dict[str, list[str]] = field(default_factory=dict)  # per-dim names when known

    @property
    def length(self) -> int:
        return max((ts.shape[0] for ts in self.timestamps.values()), default=0)

    @property
    def duration_s(self) -> float:
        ends = [float(ts[-1]) for ts in self.timestamps.values() if ts.size]
        return max(ends) if ends else 0.0


def _as_2d(data: npt.NDArray[Any]) -> F64 | None:
    if data.dtype.kind not in "fiub":
        return None
    return np.asarray(data, dtype=np.float64).reshape(data.shape[0], -1)


def _chunks(frames: npt.NDArray[Any]) -> Iterator[npt.NDArray[Any]]:
    for start in range(0, frames.shape[0], CAMERA_CHUNK):
        yield frames[start : start + CAMERA_CHUNK]


def from_episode(
    episode: Episode, position: int, video: bool = True, names: dict[str, list[str]] | None = None
) -> EpisodeSignals:
    """Signals from an in-memory episode (any reader, or `pack --check`)."""
    sig = EpisodeSignals(
        position=position,
        index=episode.index,
        task=episode.task,
        kinds={n: s.kind for n, s in episode.streams.items()},
        timestamps={
            n: np.asarray(s.timestamps, dtype=np.float64) for n, s in episode.streams.items()
        },
        names=dict(names or _names_from_metadata(episode.metadata)),
    )
    for name, s in episode.streams.items():
        if s.kind is StreamKind.CAMERA:
            if video:
                sig.cameras[name] = CameraSignal.from_frames(_chunks(s.data))
        elif s.kind is StreamKind.DEPTH:
            if video:
                sig.depth[name] = DepthSignal.from_frames(_chunks(s.data))
        elif s.kind is StreamKind.POINTS:
            continue  # large and unstructured: only timestamps are checked
        else:
            arr = _as_2d(s.data)
            if arr is not None:
                sig.lowdim[name] = arr
    return sig


def from_gsx(ds: Any, position: int, video: bool = True) -> EpisodeSignals:
    """Signals from episode `position` of a `GsxDataset`, decoding cameras chunk by chunk."""
    info = ds.manifest["episodes"][position]
    footer = ds._episode_footer(position)
    manifest_streams = ds.manifest.get("streams", {})
    sig = EpisodeSignals(
        position=position,
        index=int(info["index"]),
        task=info.get("task"),
        kinds={},
        timestamps={},
        names={
            n: list(s["names"]) for n, s in manifest_streams.items() if s.get("names") is not None
        },
    )
    for name in footer["streams"]:
        idx = ds._stream(position, name)
        sig.kinds[name] = idx.kind
        sig.timestamps[name] = np.asarray(ds.timestamps(position, name), dtype=np.float64)
        if idx.kind in (StreamKind.CAMERA, StreamKind.DEPTH):
            if video:
                n = idx.length
                parts = (
                    ds.read(position, name, s, min(s + CAMERA_CHUNK, n))
                    for s in range(0, n, CAMERA_CHUNK)
                )
                if idx.kind is StreamKind.CAMERA:
                    sig.cameras[name] = CameraSignal.from_frames(parts)
                else:
                    sig.depth[name] = DepthSignal.from_frames(parts)
        elif idx.kind is StreamKind.POINTS:
            continue
        else:
            arr = _as_2d(ds.read(position, name))
            if arr is not None:
                sig.lowdim[name] = arr
    return sig


def _names_from_metadata(meta: dict[str, object]) -> dict[str, list[str]]:
    raw = meta.get("names")
    if not isinstance(raw, dict):
        return {}
    return {str(k): [str(x) for x in v] for k, v in raw.items() if isinstance(v, list | tuple)}
