"""Core in-memory data model shared by every reader, the packer and the loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import numpy.typing as npt


class StreamKind(str, Enum):
    """What a stream carries. Decides how pack compresses it."""

    CAMERA = "camera"  # uint8 frames, shape (T, H, W, C); encoded with a video codec
    STATE = "state"  # float array, shape (T, D)
    ACTION = "action"  # float array, shape (T, D)
    OTHER = "other"  # any other numeric array, shape (T, ...)
    DEPTH = "depth"  # depth images, shape (T, H, W): integer sensor units or float metres
    POINTS = "points"  # fixed-size point clouds, shape (T, N, C) with x, y, z first
    WRENCH = "wrench"  # 6-axis force-torque, shape (T, 6): fx, fy, fz, tx, ty, tz
    TACTILE = "tactile"  # image-like tactile sensors, (T, H, W) or (T, H, W, C), lossless
    AUDIO = "audio"  # PCM samples, shape (T, channels), one timestamp per sample


# Kinds stored as one image per sample (video codecs), and kinds that are plain vectors.
IMAGE_KINDS = (StreamKind.CAMERA, StreamKind.DEPTH)
LOWDIM_KINDS = (StreamKind.STATE, StreamKind.ACTION, StreamKind.OTHER, StreamKind.WRENCH)
# Kinds added in format v5 (wrench, tactile, audio): older readers cannot open them.
SENSOR_KINDS = (StreamKind.WRENCH, StreamKind.TACTILE, StreamKind.AUDIO)
# Kinds whose samples must be finite. In depth and point clouds NaN marks what was not measured.
FINITE_KINDS = (*LOWDIM_KINDS, StreamKind.TACTILE, StreamKind.AUDIO)


@dataclass
class Stream:
    """One time series inside an episode, with its own timestamps.

    `data` is an array; for camera and depth streams it can be a `gripstream.frames.Frames`, which
    has the shape and dtype of one and reads the frames when asked."""

    name: str
    kind: StreamKind
    data: npt.NDArray[np.generic]
    timestamps: npt.NDArray[np.float64]  # seconds from episode start, shape (T,)

    def __post_init__(self) -> None:
        if self.data.shape[0] != self.timestamps.shape[0]:
            raise ValueError(
                f"stream {self.name!r}: {self.data.shape[0]} samples but "
                f"{self.timestamps.shape[0]} timestamps"
            )
        if self.timestamps.ndim != 1:
            raise ValueError(f"stream {self.name!r}: timestamps must be 1-D")
        if self.timestamps.size > 1 and np.any(np.diff(self.timestamps) < 0):
            raise ValueError(f"stream {self.name!r}: timestamps must be non-decreasing")

    @property
    def num_samples(self) -> int:
        return int(self.data.shape[0])

    @property
    def rate_hz(self) -> float:
        """Measured rate from the median timestamp gap (0.0 for fewer than 2 samples)."""
        if self.timestamps.size < 2:
            return 0.0
        gap = float(np.median(np.diff(self.timestamps)))
        return 1.0 / gap if gap > 0 else 0.0


@dataclass
class Episode:
    """One demonstration: a set of streams plus metadata."""

    index: int
    streams: dict[str, Stream]
    task: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        ends = [float(s.timestamps[-1]) for s in self.streams.values() if s.num_samples]
        return max(ends) if ends else 0.0

    def stream_names(self, kind: StreamKind | None = None) -> list[str]:
        return [n for n, s in self.streams.items() if kind is None or s.kind == kind]


@dataclass
class StreamSpec:
    """Dataset-level description of a stream (shape per sample, dtype, rate)."""

    name: str
    kind: StreamKind
    shape: tuple[int, ...]
    dtype: str
    rate_hz: float


@dataclass
class DatasetSpec:
    """Dataset-level description shared by all episodes."""

    name: str
    streams: dict[str, StreamSpec]
    num_episodes: int = 0
    source_format: str | None = None

    @classmethod
    def from_episode(
        cls, name: str, episode: Episode, source_format: str | None = None
    ) -> DatasetSpec:
        specs = {
            n: StreamSpec(
                name=n,
                kind=s.kind,
                shape=tuple(int(d) for d in s.data.shape[1:]),
                dtype=str(s.data.dtype),
                rate_hz=s.rate_hz,
            )
            for n, s in episode.streams.items()
        }
        return cls(name=name, streams=specs, num_episodes=1, source_format=source_format)
