"""Index maths and samplers shared by loaders (no torch dependency)."""

from __future__ import annotations

import heapq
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

    @classmethod
    def from_pieces(cls, episodes: Sequence[int], lengths: Sequence[int]) -> FrameIndex:
        """An index over pieces of episodes (`gripstream.edits`): `episodes[k]` is the source
        position of piece k (repeats allowed) and `lengths[k]` its frame count."""
        out = cls.__new__(cls)
        out.episodes = np.asarray(list(episodes), dtype=np.int64)
        out.lengths = np.asarray(list(lengths), dtype=np.int64)
        out.starts = np.concatenate([[0], np.cumsum(out.lengths)]).astype(np.int64)
        return out

    def __len__(self) -> int:
        return int(self.starts[-1])

    def locate_piece(self, i: int) -> tuple[int, int]:
        """(k, frame within entry k) of global sample `i`."""
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        k = int(np.searchsorted(self.starts, i, side="right") - 1)
        return k, int(i - self.starts[k])

    def locate(self, i: int) -> tuple[int, int]:
        k, frame = self.locate_piece(i)
        return int(self.episodes[k]), frame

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


def rank_split(
    n: int, num_replicas: int, batch_size: int | None = None, drop_last: bool = True
) -> list[tuple[int, int]]:
    """(start, stop) of each rank's contiguous share of `n` ordered samples.

    Every rank must make the same number of batches, or distributed training hangs on the
    rank that runs out first. With `drop_last` (or no `batch_size`) every rank gets
    `n // num_replicas` samples and the few left over are skipped. Otherwise every sample is
    used exactly once: full batches are dealt evenly and the last, partial round is split as
    evenly as possible, so the shares differ by at most one sample and give the same batch
    count. Only when that last round has fewer samples than ranks do some ranks lack a sample
    for their last batch; their stop then runs past their share (callers wrap around), which
    repeats at most `num_replicas - 1` samples.
    """
    if num_replicas == 1:
        return [(0, n)]
    if drop_last or not batch_size or n == 0:
        per = n // num_replicas
        return [(r * per, (r + 1) * per) for r in range(num_replicas)]
    per = -(-n // num_replicas)
    full = (-(-per // batch_size) - 1) * batch_size  # samples in all but the last batch
    base, extra = divmod(n - num_replicas * full, num_replicas)
    out, start = [], 0
    for r in range(num_replicas):
        size = full + base + (r < extra)
        out.append((start, start + max(size, full + 1)))
        start += size
    return out


def _take(order: Sequence[int] | npt.NDArray[np.int64], span: tuple[int, int]) -> list[int]:
    """order[start:stop], wrapping around past the end."""
    start, stop = span
    n = len(order)
    return [int(order[i % n]) for i in range(start, stop)] if n else []


class BlockSampler:
    """Index sampler: shuffles episodes, then frames within blocks of episodes.

    Call `set_epoch(n)` each epoch for a new order; with the same seed and epoch every rank
    gets the same order, and `num_replicas`/`rank` split it for multi-device training (each
    rank takes a contiguous run of blocks, see `rank_split` for how `batch_size` and
    `drop_last` decide the shares). `dataset` is anything with an `index: FrameIndex`.
    """

    def __init__(
        self,
        dataset: Any,
        block_episodes: int = 8,
        seed: int = 0,
        num_replicas: int = 1,
        rank: int = 0,
        batch_size: int | None = None,
        drop_last: bool = True,
    ) -> None:
        _check_rank(num_replicas, rank)
        self.index: FrameIndex = dataset.index
        self.block_episodes = block_episodes
        self.seed = seed
        self.epoch = 0
        self.num_replicas = num_replicas
        self.rank = rank
        self.batch_size = batch_size
        self.drop_last = drop_last

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _span(self) -> tuple[int, int]:
        n = len(self.index)
        return rank_split(n, self.num_replicas, self.batch_size, self.drop_last)[self.rank]

    def __len__(self) -> int:
        start, stop = self._span()
        return stop - start

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng((self.seed, self.epoch))
        order = list(block_shuffle(self.index, self.block_episodes, rng))
        return iter(_take(order, self._span()))


def interleave_batches(
    index: FrameIndex,
    episodes: Sequence[int] | None,
    segment_len: int,
    open_segments: int,
    lanes: int,
    batch_size: int,
    rng: np.random.Generator,
    drop_last: bool = True,
) -> list[list[int]]:
    """Batches that read many video chunks side by side, each one forward only.

    Episodes are cut into segments of `segment_len` frames (one video GOP), segments are
    shuffled and dealt to `lanes` lanes (one per loader worker) exactly as `segment_batches`
    deals them. Each lane keeps `open_segments` segments open; every next sample is the next
    frame of a randomly chosen open segment, and a finished segment is replaced by the lane's
    next one. A batch therefore spans about min(open_segments, batch_size) segments from as
    many episodes, while each segment's frames are read in order, so a worker decodes every
    frame once with a forward-only decoder per open segment (`GsxDataset.set_video_access`).
    Lane batches are interleaved round-robin, as DataLoader hands batches to its workers.
    """
    segs: list[tuple[int, int]] = []
    for k in range(len(index.episodes)) if episodes is None else episodes:
        r = index.episode_range(k)
        segs.extend((s, min(s + segment_len, r.stop)) for s in range(r.start, r.stop, segment_len))
    order = rng.permutation(len(segs))
    per_lane: list[list[list[int]]] = []
    k_open = max(1, int(open_segments))
    for lane in range(lanes):
        queue = [segs[j] for j in order[lane::lanes]]
        total = sum(b - a for a, b in queue)
        ids = np.empty(total, dtype=np.int64)
        pos = [a for a, _ in queue[:k_open]]
        end = [b for _, b in queue[:k_open]]
        nxt = len(pos)
        picks = rng.random(total)  # one uniform draw per sample, scaled to the open count
        for n in range(total):
            j = int(picks[n] * len(pos))
            ids[n] = pos[j]
            pos[j] += 1
            if pos[j] >= end[j]:
                if nxt < len(queue):
                    pos[j], end[j] = queue[nxt]
                    nxt += 1
                else:  # nothing left to open: drop this slot
                    pos[j], end[j] = pos[-1], end[-1]
                    pos.pop()
                    end.pop()
        full = total - total % batch_size
        batches = [ids[b : b + batch_size].tolist() for b in range(0, full, batch_size)]
        if full < total and not drop_last:
            batches.append(ids[full:].tolist())
        per_lane.append(batches)
    out: list[list[int]] = []
    for i in range(max((len(b) for b in per_lane), default=0)):
        out.extend(b[i] for b in per_lane if i < len(b))
    return out


class ChunkBatchSampler:
    """Batch sampler for camera-heavy data with long GOPs (see `segment_batches`).

    Each loader worker gets its own pool of `pool_segments` GOP-long segments and samples
    batches from their shuffled frames, so each video chunk is decoded about once per epoch.
    By default the pool is as many segments as fit in the dataset's decoded-frame cache.
    Batches mix fewer distinct moments than a global shuffle; raise `cache_bytes` (and with it
    the pool) for more mixing. `dataset` needs `index`, `cache_bytes` and `video_segment()`.

    With `video_decode="device"` datasets, frames are decoded in the training process, so
    there is one lane and the pool is sized to the device cache (`device_cache_bytes`).

    With `num_replicas` > 1 each rank takes a share of the episodes (a random split balanced
    by frame count, new each epoch), and every rank yields the
    same number of batches, so distributed training never waits on a rank that has run out:
    with `drop_last` the larger shares stop at the smallest share's count; without it the
    smaller shares split their last batches in two until they reach the largest count, so
    every sample is still used exactly once (a few batches are smaller).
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
        _check_rank(num_replicas, rank)
        self.index: FrameIndex = dataset.index
        if num_replicas > len(self.index.episodes):
            raise ValueError(
                f"shuffle='chunk' splits episodes across ranks, but there are "
                f"{len(self.index.episodes)} episodes for {num_replicas} ranks; use 'block'"
            )
        self.segment_len, seg_bytes = dataset.video_segment()
        on_device = getattr(dataset, "video_decode", "worker") == "device"
        if pool_segments is None:
            cache = dataset.device_cache_bytes if on_device else dataset.cache_bytes
            budget = int(cache * 0.8)
            pool_segments = min(64, max(1, budget // seg_bytes)) if seg_bytes else 64
        self.pool_segments = pool_segments
        self.batch_size = batch_size
        self.lanes = 1 if on_device else max(1, num_workers)
        self.seed = seed
        self.epoch = 0
        self.drop_last = drop_last
        self.num_replicas = num_replicas
        self.rank = rank
        self._split: list[list[int]] = []
        self._split_key: tuple[int, int] | None = None

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _rank_episodes(self, rank: int) -> list[int] | None:
        """Episodes of `rank` this epoch: the same random split on every rank, balanced by
        frame count (each episode in shuffled order goes to the rank with the fewest frames
        so far), so the shares make nearly the same number of batches."""
        if self.num_replicas == 1:
            return None
        key = (self.seed, self.epoch)
        if self._split_key != key:
            rng = np.random.default_rng((self.seed, self.epoch, 1))
            heap = [(0, r) for r in range(self.num_replicas)]
            owner: list[list[int]] = [[] for _ in range(self.num_replicas)]
            for k in rng.permutation(len(self.index.episodes)).tolist():
                load, r = heapq.heappop(heap)
                owner[r].append(k)
                heapq.heappush(heap, (load + int(self.index.lengths[k]), r))
            self._split = [sorted(o) for o in owner]
            self._split_key = key
        return self._split[rank]

    def _lane_batches(
        self, episodes: list[int] | None, rng: np.random.Generator
    ) -> list[list[int]]:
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

    def _batches(self) -> list[list[int]]:
        rng = np.random.default_rng((self.seed, self.epoch))
        episodes = self._rank_episodes(self.rank)
        batches = self._lane_batches(episodes, rng)
        if self.num_replicas == 1 or not batches:
            return batches
        return _even_out(batches, len(self))

    def _count(self, rank: int) -> int:
        """Batches `rank` would make this epoch, from the same random draws as `_batches`."""
        rng = np.random.default_rng((self.seed, self.epoch))
        episodes = self._rank_episodes(rank)
        lengths = []
        for k in range(len(self.index.episodes)) if episodes is None else episodes:
            n = int(self.index.lengths[k])
            full, rest = divmod(n, self.segment_len)
            lengths.extend([self.segment_len] * full + ([rest] if rest else []))
        seg = np.asarray(lengths, dtype=np.int64)
        order = rng.permutation(len(seg))
        total = 0
        for lane in range(self.lanes):
            frames = int(seg[order[lane :: self.lanes]].sum())
            total += frames // self.batch_size if self.drop_last else -(-frames // self.batch_size)
        return total

    def __len__(self) -> int:
        if self.num_replicas == 1:
            return self._count(0)
        counts = [self._count(r) for r in range(self.num_replicas)]
        return min(counts) if self.drop_last else max(counts)

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._batches())


OPEN_SEGMENT_BYTES = 512 * 1024 * 1024  # decoder state an interleaving worker may hold


def auto_open_segments(dataset: Any, budget: int = OPEN_SEGMENT_BYTES) -> int:
    """How many segments an interleaving worker keeps open: as many as fit `budget` bytes of
    decoder state (`dataset.cursor_bytes()`), at least 16 and at most 1024."""
    per = int(getattr(dataset, "cursor_bytes", lambda: 0)() or 0)
    if per <= 0:
        return 64
    return int(min(1024, max(16, budget // per)))


class InterleaveBatchSampler(ChunkBatchSampler):
    """Batch sampler that reads `open_segments` video chunks side by side in every worker (see
    `interleave_batches`): every decoded frame is used, as in a sequential read, while a batch
    spans about min(open_segments, batch_size) episodes. Every sample appears once per epoch
    (with `drop_last`, fewer than `batch_size` per worker are skipped), in an order fixed by
    `seed`, the epoch and the rank.

    `open_segments` None picks a count from the dataset's decoder state per segment
    (`auto_open_segments`): many for small frames, fewer for large ones.

    It switches the dataset's reader to forward-only decoders (`set_video_access("cursor")`),
    which keep only their last few frames, so memory does not grow with the GOP length. With
    `video_decode="device"` datasets, frames are decoded in the training process, so it
    behaves as `ChunkBatchSampler`. Ranks split episodes as `ChunkBatchSampler` does.
    """

    def __init__(
        self,
        dataset: Any,
        batch_size: int,
        num_workers: int,
        open_segments: int | None = None,
        seed: int = 0,
        drop_last: bool = True,
        num_replicas: int = 1,
        rank: int = 0,
    ) -> None:
        super().__init__(
            dataset,
            batch_size,
            num_workers,
            None,
            seed,
            drop_last,
            num_replicas,
            rank,
        )
        if open_segments is None:
            open_segments = auto_open_segments(dataset)
        self.open_segments = max(1, int(open_segments))
        self.on_device = getattr(dataset, "video_decode", "worker") == "device"
        if not self.on_device and hasattr(dataset, "use_cursors"):
            dataset.use_cursors(max_open=self.open_segments)

    def _lane_batches(
        self, episodes: list[int] | None, rng: np.random.Generator
    ) -> list[list[int]]:
        if self.on_device:
            return super()._lane_batches(episodes, rng)
        return interleave_batches(
            self.index,
            episodes,
            self.segment_len,
            self.open_segments,
            self.lanes,
            self.batch_size,
            rng,
            self.drop_last,
        )


def _even_out(batches: list[list[int]], target: int) -> list[list[int]]:
    """Exactly `target` batches: drop the extra ones, or split the last batches in two (from
    the end, so earlier batches keep their worker) until there are enough. A share too small
    to split that far repeats single samples."""
    if len(batches) >= target:
        return batches[:target]
    out = list(batches)
    j = len(out) - 1
    while len(out) < target and j >= 0:
        b = out[j]
        if len(b) >= 2:
            half = len(b) // 2
            out[j : j + 1] = [b[:half], b[half:]]
        j -= 1
        if j < 0 and len(out) < target and any(len(x) >= 2 for x in out):
            j = len(out) - 1  # another round of splits
    while len(out) < target:
        out.append(out[len(out) % len(batches)][:1])
    return out


class RandomSampler:
    """Uniform random permutation of all indices, new each epoch (`set_epoch`).

    With `num_replicas` > 1 every rank draws the same permutation and takes its own slice
    (see `rank_split`): with `drop_last` each rank gets `len(dataset) // num_replicas`
    indices and the few left over are skipped (a different few each epoch); without it, and
    given `batch_size`, every index is used exactly once.
    """

    def __init__(
        self,
        dataset: Any,
        seed: int = 0,
        num_replicas: int = 1,
        rank: int = 0,
        batch_size: int | None = None,
        drop_last: bool = True,
    ) -> None:
        _check_rank(num_replicas, rank)
        self.n = len(dataset)
        self.seed = seed
        self.epoch = 0
        self.num_replicas = num_replicas
        self.rank = rank
        self.batch_size = batch_size
        self.drop_last = drop_last

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _span(self) -> tuple[int, int]:
        return rank_split(self.n, self.num_replicas, self.batch_size, self.drop_last)[self.rank]

    def __len__(self) -> int:
        start, stop = self._span()
        return stop - start

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng((self.seed, self.epoch))
        if self.num_replicas == 1:
            return iter(rng.permutation(self.n).tolist())
        return iter(_take(rng.permutation(self.n), self._span()))


class SequentialSampler:
    """Indices in order (for evaluation). With `num_replicas` > 1 each rank takes one
    contiguous slice, so its reads stay inside a few episodes.

    By default (`drop_last=False`) every sample is seen exactly once across the ranks and
    all ranks run the same number of steps (see `rank_split`); pass the loader's
    `batch_size` for that. With `drop_last` the tail that does not divide evenly is dropped.
    """

    def __init__(
        self,
        dataset: Any,
        num_replicas: int = 1,
        rank: int = 0,
        batch_size: int | None = None,
        drop_last: bool = False,
    ) -> None:
        _check_rank(num_replicas, rank)
        self.n = len(dataset)
        self.num_replicas = num_replicas
        self.rank = rank
        self.batch_size = batch_size
        self.drop_last = drop_last

    def set_epoch(self, epoch: int) -> None:  # same order every epoch
        pass

    def _span(self) -> tuple[int, int]:
        bs = self.batch_size or 1  # without a batch size, shares still differ by at most one
        return rank_split(self.n, self.num_replicas, bs, self.drop_last)[self.rank]

    def __len__(self) -> int:
        start, stop = self._span()
        return stop - start

    def __iter__(self) -> Iterator[int]:
        return iter(_take(range(self.n), self._span()))


def _check_rank(num_replicas: int, rank: int) -> None:
    if num_replicas < 1 or not 0 <= rank < num_replicas:
        raise ValueError(f"need num_replicas >= 1 and 0 <= rank < num_replicas, got {rank}")
