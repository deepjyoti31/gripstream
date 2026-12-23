"""Encoding the image streams of episodes chunk by chunk, in bounded memory.

Every stream has a feeder thread that reads it in windows of one video chunk (or of a few, if
they are small) and hands the chunks to the encoder pool. `Budget` bounds the decoded frames that
wait for an encoder or are in one, so memory follows from the number of encoders and not from the
length of an episode. The encoded chunks of a stream gather in a `Track`, in memory while they are
few and in a temporary file next to the shards once there are more: a shard holds one stream after
the other, and the lossless codecs make gigabytes of chunks from a long episode.

Several episodes can be on their way at once, which keeps all cores busy while the last chunks of
one are encoded. The earliest has first call on the budget.
"""

from __future__ import annotations

import bisect
import itertools
import math
import threading
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import SpooledTemporaryFile
from typing import Any

import numpy.typing as npt

from gripstream.frames import FrameCountError, frame_bytes, iter_windows

SPOOL_BYTES = 16 * 1024 * 1024  # encoded bytes a track keeps in memory
READ_BYTES = 8 * 1024 * 1024  # frames read at a time: several chunks if they are small


def read_frames(data: Any, step: int) -> int:
    """Frames of `data` to read at a time, for chunks of `step` frames: whole chunks."""
    return step * max(1, READ_BYTES // max(1, step * frame_bytes(data)))


class Stopped(Exception):
    """The writer gave up: feeders end without an error of their own."""


class Budget:
    """Bytes of decoded frames that may be held at once. One request always fits when nothing
    else is held, however large it is."""

    def __init__(self, limit: int) -> None:
        self.limit = int(limit)
        self.used = 0
        self._cond = threading.Condition()
        self._queue: list[tuple[int, int]] = []  # (rank, ticket) of the requests that wait
        self._tickets = itertools.count()
        self._stopped = False

    def take(self, n: int, rank: int = 0) -> None:
        """Wait for `n` bytes. Requests of a lower rank go first."""
        with self._cond:
            me = (rank, next(self._tickets))
            bisect.insort(self._queue, me)
            while not self._stopped and (
                self._queue[0] != me or (self.used and self.used + n > self.limit)
            ):
                self._cond.wait()
            self._queue.remove(me)
            self._cond.notify_all()
            if self._stopped:
                raise Stopped
            self.used += n

    def give(self, n: int) -> None:
        with self._cond:
            self.used -= n
            self._cond.notify_all()

    def stop(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()


@dataclass
class Piece:
    """One encoded chunk, and what the footer and the manifest say about its stream."""

    data: bytes
    worst: float = math.inf  # cameras under a quality floor: PSNR of the worst frame checked
    error: float = 0.0  # depth: largest error in source units
    tables: int = 0  # depth: value tables used
    nan: bool = False  # depth: some pixel is NaN


class Track:
    """The encoded chunks of one stream or rendition, in order whatever order they come in."""

    def __init__(self, folder: Path) -> None:
        self._spool = SpooledTemporaryFile(max_size=SPOOL_BYTES, dir=str(folder))
        self._lock = threading.Lock()
        self._early: dict[int, tuple[bytes, int, int]] = {}  # chunks that overtook another
        self._chunks: list[tuple[int, int, int]] = []  # (bytes, first frame, frames)
        self.worst = math.inf
        self.error = 0.0
        self.tables = 0
        self.nan = False

    def put(self, i: int, piece: Piece, start: int, count: int) -> None:
        """Chunk number `i`: frames [start, start + count)."""
        with self._lock:
            self.worst = min(self.worst, piece.worst)
            self.error = max(self.error, piece.error)
            self.tables += piece.tables
            self.nan = self.nan or piece.nan
            self._early[i] = (piece.data, start, count)
            while len(self._chunks) in self._early:
                data, first, n = self._early.pop(len(self._chunks))
                self._spool.write(data)
                self._chunks.append((len(data), first, n))

    def __len__(self) -> int:
        return len(self._chunks)

    def __iter__(self) -> Iterator[tuple[bytes, int, int]]:
        """(bytes, first frame, frames) of every chunk."""
        self._spool.seek(0)
        for size, start, count in self._chunks:
            yield self._spool.read(size), start, count

    def close(self) -> None:
        self._spool.close()


# encodes the frames of one chunk, given its first frame
Job = Callable[[npt.NDArray[Any], int], Piece]


class EpisodeJobs:
    """Reads and encodes the image streams of one episode. `rank` orders episodes that share a
    budget: the lowest goes first."""

    def __init__(
        self, pool: ThreadPoolExecutor, budget: Budget, folder: Path, rank: int = 0
    ) -> None:
        self.pool = pool
        self.budget = budget
        self.folder = folder
        self.rank = rank
        self._feeders: list[threading.Thread] = []
        self._tracks: list[Track] = []
        self._cond = threading.Condition()
        self._open = 0  # chunks handed to the pool and not done
        self._error: BaseException | None = None

    def track(self) -> Track:
        t = Track(self.folder)
        self._tracks.append(t)
        return t

    def encode(
        self,
        data: Any,
        step: int,
        jobs: Mapping[Track, Job],
        watch: Callable[[npt.NDArray[Any]], None] | None = None,
    ) -> None:
        """Start reading `data`; every job turns each `step` frames into a chunk of its track.
        `watch` sees all frames too, in order."""

        def feed() -> None:
            total, per = int(data.shape[0]), frame_bytes(data)
            size = read_frames(data, step)
            windows = iter_windows(data, size)
            for start in range(0, total, size):
                count = min(size, total - start)
                self.budget.take(count * per, self.rank)
                share = _Share(self.budget, count * per, len(jobs) * len(range(0, count, step)))
                try:
                    frames = next(windows, None)
                    if frames is None or frames.shape != (count, *data.shape[1:]):
                        got = "nothing" if frames is None else f"{frames.shape}"
                        raise FrameCountError(
                            f"expected {count} frames of {data.shape[1:]} from frame {start} on, "
                            f"got {got}"
                        )
                    if watch is not None:
                        watch(frames)
                except BaseException:
                    share.drop()
                    raise
                for at in range(0, count, step):
                    chunk = frames[at : at + step]
                    for track, job in jobs.items():
                        self._submit(track, job, chunk, (start + at) // step, start + at, share)
                del frames, chunk
            if next(windows, None) is not None:  # also lets the source check its end
                raise FrameCountError(f"more than the {total} frames expected")

        self.run(feed)

    def run(self, work: Callable[[], None]) -> None:
        """Run `work` on a thread of its own; `wait` waits for it and raises its error."""

        def guarded() -> None:
            try:
                work()
            except Stopped:
                pass
            except BaseException as e:  # noqa: BLE001  raised by `wait`
                self._fail(e)

        t = threading.Thread(target=guarded, name="gs-feed", daemon=True)
        self._feeders.append(t)
        t.start()

    def _submit(
        self,
        track: Track,
        job: Job,
        frames: npt.NDArray[Any],
        i: int,
        start: int,
        share: _Share,
    ) -> None:
        def work(frames: npt.NDArray[Any], count: int) -> None:
            try:
                if self._error is None:
                    track.put(i, job(frames, start), start, count)
            except BaseException as e:  # noqa: BLE001  raised by `wait`
                self._fail(e)
            finally:
                share.done()
                with self._cond:
                    self._open -= 1
                    self._cond.notify_all()

        with self._cond:
            if self._error is not None:
                share.drop()
                raise Stopped
            self._open += 1
        try:
            self.pool.submit(work, frames, len(frames))
        except RuntimeError as e:  # the pool was shut down: the writer gave up
            share.drop()
            with self._cond:
                self._open -= 1
            raise Stopped from e

    def _fail(self, error: BaseException) -> None:
        with self._cond:
            if self._error is None:
                self._error = error
            self._cond.notify_all()

    def wait(self) -> None:
        """Until every chunk is in its track. Raises the first error of a feeder or a job."""
        for t in self._feeders:
            t.join()
        with self._cond:
            while self._open:
                self._cond.wait()
            if self._error is not None:
                raise self._error

    def close(self) -> None:
        """Let go of the encoded chunks. After `Budget.stop` also ends the feeders."""
        for t in self._feeders:
            t.join()
        for track in self._tracks:
            track.close()


class _Share:
    """Gives a window's bytes back to the budget when the last job is done with it."""

    def __init__(self, budget: Budget, size: int, jobs: int) -> None:
        self._budget, self._size, self._left = budget, size, jobs
        self._lock = threading.Lock()
        if not jobs:
            budget.give(size)

    def done(self) -> None:
        with self._lock:
            self._left -= 1
            last = self._left == 0
        if last:
            self._budget.give(self._size)

    def drop(self) -> None:
        with self._lock:
            left, self._left = self._left, 0
        if left:
            self._budget.give(self._size)
