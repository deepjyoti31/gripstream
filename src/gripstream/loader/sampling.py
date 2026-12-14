"""Index maths and samplers shared by loaders (no torch dependency)."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt


class FrameIndex:
    """Maps a global sample index to (episode, frame) over a list of episode lengths."""

    def __init__(self, lengths: Sequence[int], episodes: Sequence[int] | None = None) -> None:
        self.episodes = np.asarray(
            list(episodes) if episodes is not None else range(len(lengths)), dtype=np.int64
        )
        self.lengths = np.asarray([lengths[int(e)] for e in self.episodes], dtype=np.int64)
        self.starts = np.concatenate([[0], np.cumsum(self.lengths)]).astype(np.int64)

    def __len__(self) -> int:
        return int(self.starts[-1])

    def locate(self, i: int) -> tuple[int, int]:
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        k = int(np.searchsorted(self.starts, i, side="right") - 1)
        return int(self.episodes[k]), int(i - self.starts[k])

    def episode_range(self, k: int) -> range:
        return range(int(self.starts[k]), int(self.starts[k + 1]))


def nearest_indices(
    timestamps: npt.NDArray[np.float64], query: npt.NDArray[np.float64], tolerance: float
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
    """Nearest sample index for each query time, plus a pad mask.

    A query is padded when it lies outside the stream by more than `tolerance` seconds; padded
    queries return the clipped edge index (LeRobot's behaviour: repeat the first or last value).
    """
    n = timestamps.shape[0]
    pos = np.searchsorted(timestamps, query)
    lo = np.clip(pos - 1, 0, n - 1)
    hi = np.clip(pos, 0, n - 1)
    pick_hi = np.abs(timestamps[hi] - query) < np.abs(timestamps[lo] - query)
    idx = np.where(pick_hi, hi, lo).astype(np.int64)
    pad = (query < timestamps[0] - tolerance) | (query > timestamps[-1] + tolerance)
    return idx, pad


def block_shuffle(
    index: FrameIndex, block_episodes: int, rng: np.random.Generator
) -> Iterator[int]:
    """Shuffle episode order, then shuffle frames inside windows of `block_episodes` episodes.

    Nearby samples then share decoded video chunks, so the reader cache hits far more often
    than with a fully global shuffle, while batches still mix several episodes.
    """
    order = rng.permutation(len(index.episodes))
    for b in range(0, len(order), block_episodes):
        ids = np.concatenate([np.arange(*_bounds(index, k)) for k in order[b : b + block_episodes]])
        rng.shuffle(ids)
        yield from (int(i) for i in ids)


def _bounds(index: FrameIndex, k: int) -> tuple[int, int]:
    r = index.episode_range(int(k))
    return r.start, r.stop


def segment_batches(
    index: FrameIndex,
    episodes: Sequence[int] | None,
    segment_len: int,
    pool_segments: int,
    lanes: int,
    batch_size: int,
    rng: np.random.Generator,
    drop_last: bool = True,
) -> list[list[int]]:
    """Batches that keep each video chunk in one worker's cache while it is used.

    Episodes are cut into segments of `segment_len` frames (one video GOP), segments are
    shuffled, and dealt to `lanes` lanes (one per DataLoader worker). Each lane takes
    `pool_segments` segments at a time and draws its batches from their shuffled frames, so a
    GOP is decoded once and then served from cache to every sample that falls in it. Lane
    batches are interleaved round-robin, the order in which DataLoader hands batches to its
    workers, so every batch lands on the worker that already holds its chunks. `episodes`
    limits sampling to these positions of `index` (default: all).
    """
    segs: list[tuple[int, int]] = []
    for k in range(len(index.episodes)) if episodes is None else episodes:
        r = index.episode_range(k)
        segs.extend((s, min(s + segment_len, r.stop)) for s in range(r.start, r.stop, segment_len))
    order = rng.permutation(len(segs))
    per_lane: list[list[list[int]]] = []
    for lane in range(lanes):
        mine = order[lane::lanes]
        batches: list[list[int]] = []
        left: npt.NDArray[Any] = np.zeros(0, dtype=np.int64)
        for p in range(0, len(mine), pool_segments):
            ids = np.concatenate([np.arange(*segs[j]) for j in mine[p : p + pool_segments]])
            rng.shuffle(ids)
            ids = np.concatenate([left, ids])
            full = len(ids) - len(ids) % batch_size
            batches.extend(ids[b : b + batch_size].tolist() for b in range(0, full, batch_size))
            left = ids[full:]
        if len(left) and not drop_last:
            batches.append(left.tolist())
        per_lane.append(batches)
    out: list[list[int]] = []
    for i in range(max((len(b) for b in per_lane), default=0)):
        out.extend(b[i] for b in per_lane if i < len(b))
    return out


class BlockSampler:
    """Index sampler: shuffles episodes, then frames within blocks of episodes.

    Call `set_epoch(n)` each epoch for a new order; with the same seed and epoch every rank
    gets the same order, and `num_replicas`/`rank` split it for multi-device training.
    `dataset` is anything with an `index: FrameIndex` attribute.
    """

    def __init__(
        self,
        dataset: Any,
        block_episodes: int = 8,
        seed: int = 0,
        num_replicas: int = 1,
        rank: int = 0,
    ) -> None:
        self.index: FrameIndex = dataset.index
        self.block_episodes = block_episodes
        self.seed = seed
        self.epoch = 0
        self.num_replicas = num_replicas
        self.rank = rank

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.index) // self.num_replicas

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng((self.seed, self.epoch))
        order = list(block_shuffle(self.index, self.block_episodes, rng))
        per_rank = len(order) // self.num_replicas
        return iter(order[self.rank * per_rank : (self.rank + 1) * per_rank])


class ChunkBatchSampler:
    """Batch sampler for camera-heavy data with long GOPs (see `segment_batches`).

    Each loader worker gets its own pool of `pool_segments` GOP-long segments and samples
    batches from their shuffled frames, so each video chunk is decoded about once per epoch.
    By default the pool is as many segments as fit in the dataset's decoded-frame cache.
    Batches mix fewer distinct moments than a global shuffle; raise `cache_bytes` (and with it
    the pool) for more mixing. `dataset` needs `index`, `cache_bytes` and `video_segment()`.
    """

    def __init__(
        self,
        dataset: Any,
        batch_size: int,
        num_workers: int,
        pool_segments: int | None = None,
        seed: int = 0,
        drop_last: bool = True,
        num_replicas: int = 1,
        rank: int = 0,
    ) -> None:
        self.index: FrameIndex = dataset.index
        self.segment_len, seg_bytes = dataset.video_segment()
        if pool_segments is None:
            budget = int(dataset.cache_bytes * 0.8)
            pool_segments = min(64, max(1, budget // seg_bytes)) if seg_bytes else 64
        self.pool_segments = pool_segments
        self.batch_size = batch_size
        self.lanes = max(1, num_workers)
        self.seed = seed
        self.epoch = 0
        self.drop_last = drop_last
        self.num_replicas = num_replicas
        self.rank = rank

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _batches(self) -> list[list[int]]:
        rng = np.random.default_rng((self.seed, self.epoch))
        episodes = None
        if self.num_replicas > 1:  # same permutation on every rank, each takes a slice
            perm = rng.permutation(len(self.index.episodes))
            episodes = sorted(int(k) for k in perm[self.rank :: self.num_replicas])
        return segment_batches(
            self.index,
            episodes,
            self.segment_len,
            self.pool_segments,
            self.lanes,
            self.batch_size,
            rng,
            self.drop_last,
        )

    def __len__(self) -> int:
        return len(self._batches())

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._batches())


class RandomSampler:
    """Uniform random permutation of all indices, new each epoch (`set_epoch`)."""

    def __init__(self, dataset: Any, seed: int = 0) -> None:
        self.n = len(dataset)
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.n

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng((self.seed, self.epoch))
        return iter(rng.permutation(self.n).tolist())
