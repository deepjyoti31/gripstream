"""Image streams that are read in windows instead of as one array.

Ten minutes of four 480x640 cameras are 66 GB of pixels. Readers therefore hand out camera and
depth streams as `Frames` (see `Reader.open_episode`): an object with the `shape` and `dtype` of
the (T, H, W, ...) array it stands for, which reads the frames when they are asked for.

- `windows(size)` reads every frame once, in order, `size` at a time: what packing uses;
- `read(start, stop)`, indexing and slices read some of them;
- `numpy.asarray` reads all of them into memory.

`iter_windows` reads arrays the same way, so code that goes through it takes either.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

WINDOW_BYTES = 64 * 1024 * 1024  # frames read at a time where the caller does not say


class FrameCountError(ValueError):
    """A source held another number of frames than it announced."""


class Frames(ABC):
    """A (T, ...) array of images that is read in parts. Reading does not change it, and
    threads may read it at the same time."""

    def __init__(self, shape: Sequence[int], dtype: Any) -> None:
        self.shape: tuple[int, ...] = tuple(int(d) for d in shape)
        self.dtype: np.dtype[Any] = np.dtype(dtype)

    @abstractmethod
    def read(self, start: int, stop: int) -> npt.NDArray[Any]:
        """Frames [start, stop) as an array of their own, with 0 <= start <= stop <= T."""

    def windows(self, size: int) -> Iterator[npt.NDArray[Any]]:
        """All frames in order, `size` at a time (the last window may be shorter)."""
        for start in range(0, len(self), size):
            yield self.read(start, min(start + size, len(self)))

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64))

    @property
    def nbytes(self) -> int:
        """Bytes of all frames once read."""
        return self.size * int(self.dtype.itemsize)

    def __len__(self) -> int:
        return self.shape[0]

    def __iter__(self) -> Iterator[npt.NDArray[Any]]:
        for window in self.windows(window_frames(self)):
            yield from window

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, (int, np.integer)):
            i = int(key) + (len(self) if key < 0 else 0)
            if not 0 <= i < len(self):
                raise IndexError(key)
            return self.read(i, i + 1)[0]
        if isinstance(key, slice):
            picked = range(len(self))[key]
            if picked.step == 1 or len(picked) < 2:
                start = picked.start if len(picked) else 0
                return self.read(start, start + len(picked))
            return np.stack([self.read(i, i + 1)[0] for i in picked])
        return np.asarray(self)[key]

    def __array__(self, dtype: Any = None, copy: Any = None) -> npt.NDArray[Any]:
        if copy is False:
            raise ValueError("frames are read into a new array: copy=False is not possible")
        out = np.empty(self.shape, dtype=self.dtype if dtype is None else dtype)
        at = 0
        for window in self.windows(window_frames(self)):
            out[at : at + len(window)] = window
            at += len(window)
        return out

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.shape} {self.dtype}>"


class MappedFrames(Frames):
    """`source` (`Frames` or an array) with `fn(window, first frame)` applied to every window.
    `fn` must not depend on how the frames are divided into windows."""

    def __init__(
        self,
        source: Any,
        fn: Callable[[npt.NDArray[Any], int], npt.NDArray[Any]],
        shape: Sequence[int] | None = None,
        dtype: Any = None,
    ) -> None:
        super().__init__(
            source.shape if shape is None else shape, source.dtype if dtype is None else dtype
        )
        self.source = source
        self.fn = fn

    def read(self, start: int, stop: int) -> npt.NDArray[Any]:
        return self.fn(np.asarray(self.source[start:stop]), start)

    def windows(self, size: int) -> Iterator[npt.NDArray[Any]]:
        start = 0
        for window in iter_windows(self.source, size):
            n = len(window)
            yield self.fn(window, start)
            start += n


def iter_windows(data: Any, size: int) -> Iterator[npt.NDArray[Any]]:
    """The frames of `data` in order, `size` at a time: `Frames.windows`, or slices of anything
    that is sliced like an array."""
    if isinstance(data, Frames):
        yield from data.windows(size)
        return
    for start in range(0, data.shape[0], size):
        yield np.asarray(data[start : start + size])


def frame_bytes(data: Any) -> int:
    """Bytes of one frame of `data`."""
    return int(np.prod(data.shape[1:], dtype=np.int64)) * int(np.dtype(data.dtype).itemsize)


def window_frames(data: Any, most: int = 128) -> int:
    """How many frames of `data` to read at a time: at most `most`, and `WINDOW_BYTES`."""
    return max(1, min(most, WINDOW_BYTES // max(1, frame_bytes(data))))


def held_bytes(data: Any) -> int:
    """Bytes `data` takes up in memory before any of it is read."""
    return 0 if isinstance(data, Frames) else int(data.nbytes)
