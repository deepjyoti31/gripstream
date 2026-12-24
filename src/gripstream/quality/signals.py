"""Compact per-episode signals that the checks run on.

Cameras are reduced to a few numbers per frame (grey-level motion, mean, std) as soon as they
are read, so checking a dataset never holds more than one chunk of decoded video at a time.
Low-dim streams are kept whole: they are small, and some checks need dataset-wide percentiles.
Tactile frames and audio are not small, and the signals of every episode of a dataset or of a
recording session are held at once: only their samples with NaN or inf are noted.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.frames import iter_windows, window_frames
from gripstream.schema import IMAGE_KINDS, LOWDIM_KINDS, Episode, StreamKind

F64 = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]
_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)
CAMERA_CHUNK = 128  # frames decoded at a time when reading cameras from a packed dataset
_NOTED_KINDS = (StreamKind.TACTILE, StreamKind.AUDIO)  # see `EpisodeSignals.non_finite`


@dataclass
class CameraSignal:
    """Per-frame summary of one camera stream."""

    motion: npt.NDArray[np.float32]  # (T-1,) mean absolute grey change from the previous frame
    mean: npt.NDArray[np.float32]  # (T,) mean grey level
    std: npt.NDArray[np.float32]  # (T,) grey-level std

    @classmethod
    def from_frames(cls, chunks: Iterable[npt.NDArray[Any]]) -> CameraSignal:
        reducer = _CameraReducer()
        for frames in chunks:
            reducer.add(frames)
        return reducer.signal()


class _CameraReducer:
    """`CameraSignal` of frames that come in parts, in order."""

    def __init__(self) -> None:
        self._motion: list[npt.NDArray[np.float32]] = []
        self._means: list[npt.NDArray[np.float32]] = []
        self._stds: list[npt.NDArray[np.float32]] = []
        self._prev: npt.NDArray[np.float32] | None = None

    def add(self, frames: npt.NDArray[Any]) -> None:
        if frames.shape[0] == 0:
            return
        h, w = frames.shape[1], frames.shape[2]
        step = max(1, max(h, w) // 160)  # about 160 px on the long side is plenty
        small = frames[:, ::step, ::step]
        if small.ndim == 4 and small.shape[-1] >= 3:
            grey = small[..., :3].astype(np.float32) @ _LUMA
        else:
            grey = small.reshape(small.shape[:3]).astype(np.float32)
        self._means.append(grey.mean(axis=(1, 2)).astype(np.float32))
        self._stds.append(grey.std(axis=(1, 2)).astype(np.float32))
        seq = grey if self._prev is None else np.concatenate([self._prev[None], grey])
        if seq.shape[0] > 1:
            step_change = np.abs(np.diff(seq, axis=0)).mean(axis=(1, 2))
            self._motion.append(step_change.astype(np.float32))
        self._prev = grey[-1].copy()

    def signal(self) -> CameraSignal:
        return CameraSignal(
            motion=_joined(self._motion), mean=_joined(self._means), std=_joined(self._stds)
        )


def _joined(parts: list[npt.NDArray[np.float32]]) -> npt.NDArray[np.float32]:
    return np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, dtype=np.float32)


@dataclass
class DepthSignal:
    """Per-frame summary of one depth stream."""

    valid: npt.NDArray[np.float32]  # (T,) fraction of pixels with a valid (finite, > 0) depth
    median: npt.NDArray[np.float32]  # (T,) median valid depth (sensor units or metres), 0 if none

    @classmethod
    def from_frames(cls, chunks: Iterable[npt.NDArray[Any]]) -> DepthSignal:
        reducer = _DepthReducer()
        for frames in chunks:
            reducer.add(frames)
        return reducer.signal()


class _DepthReducer:
    """`DepthSignal` of frames that come in parts, in order."""

    def __init__(self) -> None:
        self._valid: list[npt.NDArray[np.float32]] = []
        self._median: list[npt.NDArray[np.float32]] = []

    def add(self, frames: npt.NDArray[Any]) -> None:
        if frames.shape[0] == 0:
            return
        h, w = frames.shape[1], frames.shape[2]
        step = max(1, max(h, w) // 160)
        small = frames[:, ::step, ::step].astype(np.float32)
        ok = np.isfinite(small) & (small > 0)
        self._valid.append(ok.mean(axis=(1, 2)).astype(np.float32))
        masked = np.where(ok, small, np.nan)
        masked[~ok.any(axis=(1, 2))] = 0.0  # frames without any valid depth count as 0
        med = np.nanmedian(masked.reshape(masked.shape[0], -1), axis=1)
        self._median.append(med.astype(np.float32))

    def signal(self) -> DepthSignal:
        return DepthSignal(valid=_joined(self._valid), median=_joined(self._median))


@dataclass
class _Runs:
    """Timestamps of a steady stream: runs of evenly spaced samples, as the first sample of each
    (`starts`) and the times of its first and last."""

    starts: npt.NDArray[np.int64]
    first: F64
    last: F64
    samples: int

    EVEN = 0.01  # steps this close to the median one, as a share of it, are the same
    LONGEST = 65536  # samples per run, so that a clock that drifts is followed

    @classmethod
    def of(cls, ts: F64) -> _Runs | None:
        """None if it would take more than a run per 64 samples."""
        n = ts.shape[0]
        steps = np.diff(ts)
        if n < 64 or (step := float(np.median(steps))) <= 0:
            return None
        breaks = np.flatnonzero(np.abs(steps - step) > cls.EVEN * step) + 1
        starts = np.union1d(np.arange(0, n, cls.LONGEST), breaks).astype(np.int64)
        if len(starts) > n // 64:
            return None
        return cls(starts, ts[starts], ts[np.append(starts[1:], n) - 1], n)

    def times(self) -> F64:
        out = np.empty(self.samples, dtype=np.float64)
        stops = np.append(self.starts[1:], self.samples)
        for a, b, t0, t1 in zip(self.starts, stops, self.first, self.last, strict=True):
            out[a:b] = np.linspace(t0, t1, b - a)
        return out


class Timestamps(Mapping[str, F64]):
    """The timestamps of every stream. Audio has one per PCM sample, 20 MB a minute, so those are
    kept as runs of evenly spaced samples and written out when they are asked for. That keeps
    every gap and repeat, and drops jitter below a hundredth of a sample."""

    def __init__(self) -> None:
        self._kept: dict[str, F64 | _Runs] = {}

    def add(self, name: str, ts: npt.NDArray[Any], kind: StreamKind) -> None:
        full: F64 = np.asarray(ts, dtype=np.float64)
        self._kept[name] = (_Runs.of(full) if kind is StreamKind.AUDIO else None) or full

    def __getitem__(self, name: str) -> F64:
        kept = self._kept[name]
        return kept.times() if isinstance(kept, _Runs) else kept

    def __iter__(self) -> Iterator[str]:
        return iter(self._kept)

    def __len__(self) -> int:
        return len(self._kept)

    def samples(self, name: str) -> int:
        kept = self._kept[name]
        return kept.samples if isinstance(kept, _Runs) else int(kept.shape[0])

    def end(self, name: str) -> float:
        """Time of the last sample (0.0 without any)."""
        kept = self._kept[name]
        last = kept.last if isinstance(kept, _Runs) else kept
        return float(last[-1]) if last.size else 0.0


@dataclass
class EpisodeSignals:
    """Everything the checks need from one episode."""

    position: int  # order in the dataset (manifest position for packed datasets)
    index: int  # the source's episode index
    task: str | None
    kinds: dict[str, StreamKind]
    timestamps: Timestamps
    lowdim: dict[str, F64] = field(default_factory=dict)  # float (T, D), state/action/other
    cameras: dict[str, CameraSignal] = field(default_factory=dict)
    depth: dict[str, DepthSignal] = field(default_factory=dict)
    names: dict[str, list[str]] = field(default_factory=dict)  # per-dim names when known
    # tactile and audio samples (T,) with NaN or inf, for the streams that have any
    non_finite: dict[str, Mask] = field(default_factory=dict)

    @property
    def length(self) -> int:
        """Samples of the longest stream. Audio, with one per PCM sample, only counts if there is
        nothing else, as in the manifest."""
        framed = [n for n in self.timestamps if self.kinds[n] is not StreamKind.AUDIO]
        return max((self.timestamps.samples(n) for n in framed or self.timestamps), default=0)

    @property
    def duration_s(self) -> float:
        return max((self.timestamps.end(n) for n in self.timestamps), default=0.0)


def _non_finite(windows: Iterable[npt.NDArray[Any]]) -> Mask | None:
    """Which samples hold NaN or inf, or None if none does."""
    parts = [~np.isfinite(w).reshape(len(w), -1).all(axis=1) for w in windows if len(w)]
    bad: Mask = np.concatenate(parts) if parts else np.zeros(0, dtype=bool)
    return bad if bad.any() else None


def _as_2d(data: npt.NDArray[Any]) -> F64 | None:
    if data.dtype.kind not in "fiub":
        return None
    return np.asarray(data, dtype=np.float64).reshape(data.shape[0], -1)


class SignalTap:
    """The signals of an episode whose images are being read for something else, such as packing:
    give `watch` every window of its camera and depth streams, in order within a stream."""

    def __init__(self, episode: Episode, video: bool = True) -> None:
        self._signals = _plain_signals(episode, None)
        self._reducers: dict[str, _CameraReducer | _DepthReducer] = {}
        if video:
            for name, s in episode.streams.items():
                if s.kind in IMAGE_KINDS:
                    camera = s.kind is StreamKind.CAMERA
                    self._reducers[name] = _CameraReducer() if camera else _DepthReducer()
        self.watch = self._window if self._reducers else None  # None: needs no images

    def _window(self, name: str, frames: npt.NDArray[Any]) -> None:
        reducer = self._reducers.get(name)
        if reducer is not None:
            reducer.add(frames)

    def signals(self, position: int) -> EpisodeSignals:
        """What `from_episode` gives, once every window has been seen."""
        sig = self._signals
        sig.position = position
        for name, reducer in self._reducers.items():
            if isinstance(reducer, _CameraReducer):
                sig.cameras[name] = reducer.signal()
            else:
                sig.depth[name] = reducer.signal()
        return sig


def from_episode(
    episode: Episode, position: int, video: bool = True, names: dict[str, list[str]] | None = None
) -> EpisodeSignals:
    """Signals from an episode of any reader. Image streams are read in windows."""
    tap = SignalTap(episode, video)
    if tap.watch is not None:
        for name, s in episode.streams.items():
            if s.kind in IMAGE_KINDS:
                for frames in iter_windows(s.data, window_frames(s.data)):
                    tap.watch(name, frames)
    sig = tap.signals(position)
    if names:
        sig.names = dict(names)
    return sig


def _plain_signals(episode: Episode, names: dict[str, list[str]] | None) -> EpisodeSignals:
    """The signals of an episode without those of its images."""
    sig = EpisodeSignals(
        position=0,
        index=episode.index,
        task=episode.task,
        kinds={n: s.kind for n, s in episode.streams.items()},
        timestamps=Timestamps(),
        names=dict(names or _names_from_metadata(episode.metadata)),
    )
    for name, s in episode.streams.items():
        sig.timestamps.add(name, s.timestamps, s.kind)
        if s.kind in LOWDIM_KINDS:
            arr = _as_2d(s.data)
            if arr is not None:
                sig.lowdim[name] = arr
        elif s.kind in _NOTED_KINDS and s.data.dtype.kind == "f":
            bad = _non_finite(iter_windows(s.data, window_frames(s.data, 65536)))
            if bad is not None:
                sig.non_finite[name] = bad
        # points are large and unstructured: only their timestamps are checked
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
        timestamps=Timestamps(),
        names={
            n: list(s["names"]) for n, s in manifest_streams.items() if s.get("names") is not None
        },
    )
    for name in footer["streams"]:
        idx = ds._stream(position, name)
        sig.kinds[name] = idx.kind
        sig.timestamps.add(name, ds.timestamps(position, name), idx.kind)
        if idx.kind in IMAGE_KINDS:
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
        elif idx.kind in LOWDIM_KINDS:
            arr = _as_2d(ds.read(position, name))
            if arr is not None:
                sig.lowdim[name] = arr
        elif idx.kind in _NOTED_KINDS and np.dtype(idx.dtype).kind == "f":
            bad = _non_finite(ds.windows(position, name))
            if bad is not None:
                sig.non_finite[name] = bad
    return sig


def _names_from_metadata(meta: dict[str, object]) -> dict[str, list[str]]:
    raw = meta.get("names")
    if not isinstance(raw, dict):
        return {}
    return {str(k): [str(x) for x in v] for k, v in raw.items() if isinstance(v, list | tuple)}
