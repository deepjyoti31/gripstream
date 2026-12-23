"""Index maths and samplers shared by loaders (no torch dependency).

Samplers plan an epoch as it is read: what they hold up front is a few numbers per episode or
video segment (or, for a global shuffle, four bytes per sample), never a Python list of every
index, so starting an epoch costs about the same for a thousand and a million episodes.
"""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Callable, Iterable, Iterator, Sequence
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
        # where each entry starts in its stored episode (pieces of edited episodes)
        self.offsets: npt.NDArray[np.int64] = np.zeros(len(self.episodes), dtype=np.int64)

    @classmethod
    def from_pieces(
        cls,
        episodes: Sequence[int],
        lengths: Sequence[int],
        offsets: Sequence[int] | None = None,
    ) -> FrameIndex:
        """An index over pieces of episodes (`gripstream.edits`): `episodes[k]` is the source
        position of piece k (repeats allowed), `lengths[k]` its frame count and `offsets[k]`
        the stored frame it starts at (default 0)."""
        out = cls.__new__(cls)
        out.episodes = np.asarray(list(episodes), dtype=np.int64)
        out.lengths = np.asarray(list(lengths), dtype=np.int64)
        out.starts = np.concatenate([[0], np.cumsum(out.lengths)]).astype(np.int64)
        out.offsets = np.asarray(offsets if offsets is not None else [0] * len(out), np.int64)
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


# Bump when a sampler gives another order for the same settings, seed and epoch: loaders refuse to
# resume an epoch that was planned by a version with another order (see `loader.resume`).
ORDER_VERSION = 1


class Resumable:
    """Base of the samplers. `set_epoch(n)` picks the order, and `skip(n)` makes passes start
    after their first `n` entries (indices, or batches of a batch sampler), until `skip(0)` or
    another epoch. The entries that follow are those a full pass gives on the same rank.

    It holds for every pass, and not only for the next one, because PyTorch's DataLoader calls
    `iter` on its sampler more than once per epoch."""

    epoch: int = 0
    _skip: int = 0

    def set_epoch(self, epoch: int) -> None:
        if epoch != self.epoch:
            self._skip = 0
        self.epoch = epoch

    def skip(self, n: int) -> None:
        if n < 0:
            raise ValueError(f"cannot skip {n} entries")
        self._skip = int(n)

    def settings(self) -> dict[str, Any]:
        """What fixes the order besides the dataset and the epoch, as plain JSON values."""
        raise NotImplementedError


_RUN = 4096  # indices turned into Python ints, and random numbers drawn, at a time


def _ints(ids: npt.NDArray[Any]) -> Iterator[int]:
    """The values of an array as Python ints, converted a run at a time."""
    for a in range(0, len(ids), _RUN):
        yield from ids[a : a + _RUN].tolist()


def _seeds(rng: np.random.Generator, n: int) -> list[int]:
    """Seeds for `n` parts of an epoch that are shuffled on their own."""
    out: list[int] = rng.integers(0, 2**63, size=n).tolist()
    return out


def block_shuffle(
    index: FrameIndex,
    block_episodes: int,
    rng: np.random.Generator,
    start: int = 0,
    stop: int | None = None,
) -> Iterator[int]:
    """Shuffle episode order, then shuffle frames inside windows of `block_episodes` episodes.

    Nearby samples then share decoded video chunks, so the reader cache hits far more often
    than with a fully global shuffle, while batches still mix several episodes. `start` and
    `stop` give part of the order (a rank's share) without shuffling the blocks before it.
    """
    order = rng.permutation(len(index.episodes))
    firsts = np.arange(0, len(order), block_episodes)
    seeds = _seeds(rng, len(firsts))
    if not len(order):
        return
    ends = np.cumsum(np.add.reduceat(index.lengths[order], firsts))
    stop = int(ends[-1]) if stop is None else min(stop, int(ends[-1]))
    for b in range(int(np.searchsorted(ends, start, side="right")), len(firsts)):
        begin = int(ends[b - 1]) if b else 0
        if begin >= stop:
            return
        ks = order[firsts[b] : firsts[b] + block_episodes]
        ids = np.concatenate([np.arange(index.starts[k], index.starts[k + 1]) for k in ks])
        np.random.default_rng(seeds[b]).shuffle(ids)
        yield from _ints(ids[max(0, start - begin) : stop - begin])


def cut_segments(
    index: FrameIndex, episodes: Sequence[int] | None, chunk_len: int, run_chunks: int = 1
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """(start, stop) sample indices of every episode cut into runs of `run_chunks` video chunks
    of `chunk_len` frames. Cuts fall where stored chunks start: a piece of an episode that
    starts inside a chunk gets a shorter first run. `episodes` limits them to these positions
    of `index` (default: all)."""
    pick = slice(None) if episodes is None else np.asarray(episodes, dtype=np.int64)
    first, length = index.starts[:-1][pick], index.lengths[pick]
    lead = index.offsets[pick] % chunk_len  # frames of the first chunk before the piece
    segment_len = chunk_len * max(1, int(run_chunks))
    counts = np.where(length > 0, -(-(length + lead) // segment_len), 0)
    # number the segments of each episode 0, 1, 2, ...
    starts = np.arange(int(counts.sum()), dtype=np.int64)
    starts -= np.repeat(np.cumsum(counts) - counts, counts)
    starts *= segment_len
    starts += np.repeat(first - lead, counts)
    stops = np.minimum(starts + segment_len, np.repeat(first + length, counts))
    np.maximum(starts, np.repeat(first, counts), out=starts)
    return starts, stops


def in_turn(lanes: Sequence[Iterator[list[int]]]) -> Iterator[list[int]]:
    """One batch of every lane in turn, the order in which loaders hand batches to their
    workers; lanes that have run out are left out."""
    live = list(lanes)
    while live:
        still = []
        for lane in live:
            batch = next(lane, None)
            if batch is not None:
                yield batch
                still.append(lane)
        live = still


def lane_batch_counts(
    starts: npt.NDArray[np.int64],
    stops: npt.NDArray[np.int64],
    order: npt.NDArray[np.int64],
    lanes: int,
    batch_size: int,
    drop_last: bool,
) -> list[int]:
    """Batches each lane makes of the segments `order` deals it."""
    sizes = (stops - starts)[order]
    frames = [int(sizes[lane::lanes].sum()) for lane in range(lanes)]
    return [n // batch_size if drop_last else -(-n // batch_size) for n in frames]


def lanes_after(counts: Sequence[int], skip: int) -> list[tuple[int, int]]:
    """Where `in_turn` stands after its first `skip` batches, for lanes of `counts` batches:
    (lane, batches taken from it) of every lane with batches left, the next one first."""
    rounds, high = 0, max(counts, default=0)
    while rounds < high:  # the most full rounds that fit in `skip`
        mid = (rounds + high + 1) // 2
        if sum(min(mid, c) for c in counts) <= skip:
            rounds = mid
        else:
            high = mid - 1
    ahead = skip - sum(min(rounds, c) for c in counts)  # lanes served in the round after them
    live = [lane for lane, c in enumerate(counts) if c > rounds]
    out = [(lane, rounds) for lane in live[ahead:]]
    return out + [(lane, rounds + 1) for lane in live[:ahead] if counts[lane] > rounds + 1]


def segment_batches(
    index: FrameIndex,
    episodes: Sequence[int] | None,
    segment_len: int,
    pool_segments: int,
    lanes: int,
    batch_size: int,
    rng: np.random.Generator,
    drop_last: bool = True,
    skip: int = 0,
) -> Iterator[list[int]]:
    """Batches that keep each video chunk in one worker's cache while it is used.

    Episodes are cut into segments of `segment_len` frames (one video GOP), segments are
    shuffled, and dealt to `lanes` lanes (one per DataLoader worker). Each lane takes
    `pool_segments` segments at a time and draws its batches from their shuffled frames, so a
    GOP is decoded once and then served from cache to every sample that falls in it. Lane
    batches are interleaved round-robin, the order in which DataLoader hands batches to its
    workers, so every batch lands on the worker that already holds its chunks. `episodes`
    limits sampling to these positions of `index` (default: all). Batches are planned as they
    are asked for; the first `skip` are left out.
    """
    starts, stops = cut_segments(index, episodes, segment_len)
    order = rng.permutation(len(starts))

    def lane_batches(lane: int, used: int) -> Iterator[list[int]]:
        mine = order[lane::lanes]
        lane_rng = np.random.default_rng(seeds[lane])
        left: npt.NDArray[Any] = np.zeros(0, dtype=np.int64)
        for p in range(0, len(mine), pool_segments):
            pool = mine[p : p + pool_segments]
            spans = zip(starts[pool].tolist(), stops[pool].tolist(), strict=True)
            ids = np.concatenate([np.arange(a, b) for a, b in spans])
            lane_rng.shuffle(ids)
            ids = np.concatenate([left, ids])
            full = len(ids) - len(ids) % batch_size
            for b in range(min(used * batch_size, full), full, batch_size):
                yield ids[b : b + batch_size].tolist()
            used = max(0, used - full // batch_size)
            left = ids[full:]
        if len(left) and not drop_last and not used:
            yield left.tolist()

    seeds = _seeds(rng, lanes)
    counts = lane_batch_counts(starts, stops, order, lanes, batch_size, drop_last)
    return in_turn([lane_batches(lane, used) for lane, used in lanes_after(counts, skip)])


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


def _walk(
    span: tuple[int, int], n: int, part: Callable[[int, int], Iterator[int]]
) -> Iterator[int]:
    """Entries [start, stop) of an order of `n` samples, wrapping around past the end.
    `part(a, b)` gives entries [a, b) of it."""
    start, stop = span
    while n and start < stop:
        a = start % n
        b = min(n, a + stop - start)
        yield from part(a, b)
        start += b - a


class BlockSampler(Resumable):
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

    def settings(self) -> dict[str, Any]:
        return {
            "shuffle": "block",
            "seed": self.seed,
            "block_episodes": self.block_episodes,
            "num_replicas": self.num_replicas,
        }

    def _span(self) -> tuple[int, int]:
        n = len(self.index)
        return rank_split(n, self.num_replicas, self.batch_size, self.drop_last)[self.rank]

    def __len__(self) -> int:
        start, stop = self._span()
        return stop - start

    def __iter__(self) -> Iterator[int]:
        index, block, key = self.index, self.block_episodes, (self.seed, self.epoch)

        def part(a: int, b: int) -> Iterator[int]:
            return block_shuffle(index, block, np.random.default_rng(key), a, b)

        start, stop = self._span()
        return _walk((start + self._skip, stop), len(index), part)


def batched(ids: Iterable[int], batch_size: int, drop_last: bool) -> Iterator[list[int]]:
    """`ids` in lists of `batch_size`, with the shorter last one unless `drop_last`."""
    batch: list[int] = []
    for i in ids:
        batch.append(int(i))
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch and not drop_last:
        yield batch


def interleave_segments(
    starts: npt.NDArray[np.int64],
    stops: npt.NDArray[np.int64],
    order: npt.NDArray[np.int64],
    open_segments: int,
    rng: np.random.Generator,
) -> Iterator[int]:
    """The samples of segments `order`, read `open_segments` at a time: every next sample is
    the next frame of a randomly chosen open segment, and a finished segment is replaced by the
    next one in `order`."""
    k_open = max(1, int(open_segments))
    pos, end = starts[order[:k_open]].tolist(), stops[order[:k_open]].tolist()
    nxt = len(pos)
    while pos:
        for u in rng.random(_RUN).tolist():  # one draw per sample, scaled to the open count
            j = int(u * len(pos))
            yield pos[j]
            pos[j] += 1
            if pos[j] >= end[j]:
                if nxt < len(order):
                    pos[j], end[j] = int(starts[order[nxt]]), int(stops[order[nxt]])
                    nxt += 1
                else:  # nothing left to open: drop this slot
                    pos[j], end[j] = pos[-1], end[-1]
                    pos.pop()
                    end.pop()
                    if not pos:
                        break


def interleave_batches(
    index: FrameIndex,
    episodes: Sequence[int] | None,
    segment_len: int,
    open_segments: int,
    lanes: int,
    batch_size: int,
    rng: np.random.Generator,
    drop_last: bool = True,
    run_chunks: int = 1,
    skip: int = 0,
) -> Iterator[list[int]]:
    """Batches that read many video chunks side by side, each one forward only.

    Episodes are cut into segments of `run_chunks` video chunks (GOPs) of `segment_len` frames
    each, segments are shuffled and dealt to `lanes` lanes (one per loader worker) exactly as
    `segment_batches` deals them. Each lane keeps `open_segments` segments open; every next
    sample is the next frame of a randomly chosen open segment, and a finished segment is
    replaced by the lane's next one. A batch therefore spans about min(open_segments,
    batch_size) segments from as many episodes, while each segment's frames are read in order,
    so a worker decodes every frame once with a forward-only decoder per open segment
    (`GsxDataset.set_video_access`). Samples that also need frames before or after their own
    decode a neighbouring chunk again at the ends of a segment; longer runs make that rare.
    Lane batches are interleaved round-robin, as DataLoader hands batches to its workers.
    Batches are planned as they are asked for; the first `skip` are left out.
    """
    starts, stops = cut_segments(index, episodes, segment_len, run_chunks)
    order = rng.permutation(len(starts))
    seeds = _seeds(rng, lanes)

    def lane_batches(lane: int, used: int) -> Iterator[list[int]]:
        ids = interleave_segments(
            starts, stops, order[lane::lanes], open_segments, np.random.default_rng(seeds[lane])
        )
        return batched(itertools.islice(ids, used * batch_size, None), batch_size, drop_last)

    counts = lane_batch_counts(starts, stops, order, lanes, batch_size, drop_last)
    return in_turn([lane_batches(lane, used) for lane, used in lanes_after(counts, skip)])


class ChunkBatchSampler(Resumable):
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
        self.run_chunks = 1  # chunks per segment
        self._split: list[list[int]] = []
        self._split_key: tuple[int, int] | None = None
        self._counts: dict[int, int] = {}  # batches per rank, for the epoch of `_counts_key`
        self._counts_key: tuple[int, int] | None = None

    def settings(self) -> dict[str, Any]:
        return {
            "shuffle": "chunk",
            "seed": self.seed,
            "batch_size": self.batch_size,
            "drop_last": self.drop_last,
            "num_workers": self.lanes,
            "num_replicas": self.num_replicas,
            "chunk_frames": self.segment_len,
            "pool_segments": self.pool_segments,
        }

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
        self, episodes: list[int] | None, rng: np.random.Generator, skip: int
    ) -> Iterator[list[int]]:
        return segment_batches(
            self.index,
            episodes,
            self.segment_len,
            self.pool_segments,
            self.lanes,
            self.batch_size,
            rng,
            self.drop_last,
            skip,
        )

    def _count(self, rank: int) -> int:
        """Batches `rank` makes this epoch: its lanes get the segments the first random draw
        of `_lane_batches` deals them."""
        key = (self.seed, self.epoch)
        if self._counts_key != key:
            self._counts, self._counts_key = {}, key
        if rank not in self._counts:
            starts, stops = cut_segments(
                self.index, self._rank_episodes(rank), self.segment_len, self.run_chunks
            )
            order = np.random.default_rng(key).permutation(len(starts))
            self._counts[rank] = sum(
                lane_batch_counts(starts, stops, order, self.lanes, self.batch_size, self.drop_last)
            )
        return self._counts[rank]

    def __len__(self) -> int:
        counts = [self._count(r) for r in range(self.num_replicas)]
        return min(counts) if self.drop_last else max(counts)

    def __iter__(self) -> Iterator[list[int]]:
        skip = self._skip
        rng = np.random.default_rng((self.seed, self.epoch))
        episodes = self._rank_episodes(self.rank)
        if self.num_replicas == 1:
            return self._lane_batches(episodes, rng, skip)
        count, target = self._count(self.rank), len(self)
        # the last batches are planned even if they are skipped: they may be split
        ahead = min(skip, count - _tail(count, target, self.lanes))
        batches = self._lane_batches(episodes, rng, ahead)
        even = _even_out(batches, count - ahead, target - ahead, self.lanes)
        return itertools.islice(even, skip - ahead, None)


OPEN_SEGMENT_BYTES = 512 * 1024 * 1024  # decoder state an interleaving worker may hold


def auto_open_segments(dataset: Any, budget: int = OPEN_SEGMENT_BYTES) -> int:
    """How many segments an interleaving worker keeps open: as many as fit `budget` bytes of
    decoder state (`dataset.cursor_bytes()`), at least 8 and at most 1024."""
    per = int(getattr(dataset, "cursor_bytes", lambda: 0)() or 0)
    if per <= 0:
        return 64
    return int(min(1024, max(8, budget // per)))


def resolve_run_chunks(dataset: Any, run_chunks: int | None) -> int:
    """Video chunks per interleaved segment: as given, else what the dataset asks for."""
    if run_chunks is None:
        run_chunks = getattr(dataset, "chunks_per_run", lambda: 1)()
    if int(run_chunks) < 1:
        raise ValueError(f"run_chunks must be at least 1, got {run_chunks}")
    return int(run_chunks)


class InterleaveBatchSampler(ChunkBatchSampler):
    """Batch sampler that reads `open_segments` video chunks side by side in every worker (see
    `interleave_batches`): every decoded frame is used, as in a sequential read, while a batch
    spans about min(open_segments, batch_size) episodes. Every sample appears once per epoch
    (with `drop_last`, fewer than `batch_size` per worker are skipped), in an order fixed by
    `seed`, the epoch and the rank.

    `open_segments` None picks a count from the dataset's decoder state per segment
    (`auto_open_segments`): many for small frames, fewer for large ones.

    `run_chunks` is how many consecutive video chunks a segment covers. None asks the dataset
    (`GsxFrameDataset.chunks_per_run`): 1, unless `delta_timestamps` make samples need camera
    frames of neighbouring chunks, which are decoded again at every end of a segment. Longer
    segments keep an episode in the shuffle for longer.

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
        run_chunks: int | None = None,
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
        if not self.on_device:
            self.run_chunks = resolve_run_chunks(dataset, run_chunks)
            if hasattr(dataset, "use_cursors"):
                dataset.use_cursors(max_open=self.open_segments)

    def settings(self) -> dict[str, Any]:
        out = super().settings()
        if self.on_device:
            return out
        del out["pool_segments"]
        return out | {
            "shuffle": "interleave",
            "open_segments": self.open_segments,
            "run_chunks": self.run_chunks,
        }

    def _lane_batches(
        self, episodes: list[int] | None, rng: np.random.Generator, skip: int
    ) -> Iterator[list[int]]:
        if self.on_device:
            return super()._lane_batches(episodes, rng, skip)
        return interleave_batches(
            self.index,
            episodes,
            self.segment_len,
            self.open_segments,
            self.lanes,
            self.batch_size,
            rng,
            self.drop_last,
            self.run_chunks,
            skip,
        )


def _tail(count: int, target: int, lanes: int) -> int:
    """How many of the last of `count` batches `_even_out` leaves out, or may split, to make
    `target` of them. Only the last batch of a lane can be too small to split, so one more per
    lane than are missing is enough."""
    return max(0, count - target) if count >= target else min(count, target - count + lanes)


def _even_out(
    batches: Iterator[list[int]], count: int, target: int, lanes: int
) -> Iterator[list[int]]:
    """Exactly `target` batches out of the `count` that `batches` holds: the first ones, or
    all of them with the last ones split in two (so earlier batches keep their worker) until
    there are enough. A share too small to split that far repeats single samples."""
    if count >= target or count == 0:
        yield from itertools.islice(batches, target)
        return
    tail = _tail(count, target, lanes)
    yield from itertools.islice(batches, count - tail)
    out = list(batches)
    target -= count - tail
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
        out.append(out[len(out) % tail][:1])
    yield from out


class RandomSampler(Resumable):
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

    def settings(self) -> dict[str, Any]:
        return {"shuffle": "global", "seed": self.seed, "num_replicas": self.num_replicas}

    def _span(self) -> tuple[int, int]:
        return rank_split(self.n, self.num_replicas, self.batch_size, self.drop_last)[self.rank]

    def __len__(self) -> int:
        start, stop = self._span()
        return stop - start

    def __iter__(self) -> Iterator[int]:
        order = np.arange(self.n, dtype=np.int32 if self.n < 2**31 else np.int64)
        np.random.default_rng((self.seed, self.epoch)).shuffle(order)
        start, stop = (0, self.n) if self.num_replicas == 1 else self._span()
        return _walk((start + self._skip, stop), self.n, lambda a, b: _ints(order[a:b]))


class SequentialSampler(Resumable):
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

    def settings(self) -> dict[str, Any]:  # the order is the same every epoch
        return {"shuffle": None, "num_replicas": self.num_replicas}

    def _span(self) -> tuple[int, int]:
        bs = self.batch_size or 1  # without a batch size, shares still differ by at most one
        return rank_split(self.n, self.num_replicas, bs, self.drop_last)[self.rank]

    def __len__(self) -> int:
        start, stop = self._span()
        return stop - start

    def __iter__(self) -> Iterator[int]:
        start, stop = self._span()
        return _walk((start + self._skip, stop), self.n, lambda a, b: iter(range(a, b)))


def _check_rank(num_replicas: int, rank: int) -> None:
    if num_replicas < 1 or not 0 <= rank < num_replicas:
        raise ValueError(f"need num_replicas >= 1 and 0 <= rank < num_replicas, got {rank}")
