"""M56: what a sample and the start of an epoch cost does not grow with the dataset."""

from __future__ import annotations

import itertools
import tracemalloc
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.format import GsxDataset, PackOptions, pack, reader
from gripstream.format.shard import EpisodeTable, read_footer
from gripstream.loader import GsxFrameDataset, NumpyLoader
from gripstream.loader import frames as frames_module
from gripstream.loader.sampling import (
    BlockSampler,
    ChunkBatchSampler,
    FrameIndex,
    InterleaveBatchSampler,
    RandomSampler,
    SequentialSampler,
    _even_out,
    block_shuffle,
    cut_segments,
)
from gripstream.testing import make_episode


class _Index:
    """The parts of a frame dataset that samplers use."""

    def __init__(self, lengths: Any) -> None:
        self.index = FrameIndex(lengths)
        self.cache_bytes = self.device_cache_bytes = 1000

    def __len__(self) -> int:
        return len(self.index)

    def video_segment(self) -> tuple[int, int]:
        return 10, 100


SAMPLERS: dict[str, Callable[..., Any]] = {
    "interleave": lambda ds, **kw: InterleaveBatchSampler(ds, 64, 4, open_segments=64, **kw),
    "chunk": lambda ds, **kw: ChunkBatchSampler(ds, 64, 4, pool_segments=16, **kw),
    "block": lambda ds, **kw: BlockSampler(ds, batch_size=64, **kw),
    "global": lambda ds, **kw: RandomSampler(ds, batch_size=64, **kw),
    "sequential": lambda ds, **kw: SequentialSampler(ds, batch_size=64, **kw),
}


@pytest.mark.parametrize("name", list(SAMPLERS))
@pytest.mark.parametrize("rank", [0, 3])
def test_an_epoch_starts_without_planning_all_of_it(name: str, rank: int) -> None:
    ds = _Index([100] * 20_000)  # 2 M frames; as Python ints an epoch of them takes 70 MB
    sampler = SAMPLERS[name](ds, num_replicas=4, rank=rank)
    len(sampler)
    tracemalloc.start()
    try:
        first = list(itertools.islice(iter(sampler), 128))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert len(first) == 128
    assert peak < 16 * 2**20, f"{peak / 2**20:.0f} MB to plan the first batches"


def _segments_by_hand(index: FrameIndex, episodes: Any, n: int) -> Iterator[tuple[int, int]]:
    for k in range(len(index.episodes)) if episodes is None else episodes:
        r = index.episode_range(k)
        yield from ((s, min(s + n, r.stop)) for s in range(r.start, r.stop, n))


def test_segments_match_a_plain_loop() -> None:
    index = FrameIndex([23, 7, 0, 41, 10, 1])
    for episodes in (None, [3, 0, 5], [2], []):
        starts, stops = cut_segments(index, episodes, 10)
        got = list(zip(starts.tolist(), stops.tolist(), strict=True))
        assert got == list(_segments_by_hand(index, episodes, 10))


def test_part_of_a_block_shuffle_is_a_slice_of_it() -> None:
    index = FrameIndex([5, 7, 3, 9, 0, 4, 6])
    whole = list(block_shuffle(index, 3, np.random.default_rng(4)))
    assert sorted(whole) == list(range(len(index)))
    for start in range(len(whole) + 1):
        for stop in (start, start + 1, start + 8, None):
            part = block_shuffle(index, 3, np.random.default_rng(4), start, stop)
            assert list(part) == whole[start:stop]


def test_global_shuffle_keeps_its_order() -> None:
    """Planned with less memory, but the order for a seed and epoch is the one it always was."""
    ds = _Index([1000, 500])
    s = RandomSampler(ds, seed=3)
    s.set_epoch(2)
    assert list(s) == np.random.default_rng((3, 2)).permutation(1500).tolist()


def _even_out_by_hand(batches: list[list[int]], target: int) -> list[list[int]]:
    out = list(batches)
    j = len(out) - 1
    while len(out) < target and any(len(b) >= 2 for b in out):
        if len(out[j]) >= 2:
            half = len(out[j]) // 2
            out[j : j + 1] = [out[j][:half], out[j][half:]]
        j = j - 1 if j > 0 else len(out) - 1
    return out[:target]


def test_even_out_matches_a_plain_list() -> None:
    rng = np.random.default_rng(0)
    for _ in range(300):
        lanes, full = int(rng.integers(1, 4)), int(rng.integers(0, 8))
        size = int(rng.integers(2, 6))
        sizes = [size] * full + [int(rng.integers(1, size + 1)) for _ in range(lanes)]
        ids = itertools.count()
        batches = [[next(ids) for _ in range(n)] for n in sizes]
        most = sum(sizes)  # one sample per batch
        target = int(rng.integers(1, most + 1))
        got = list(_even_out(iter(batches), len(batches), target, lanes))
        assert got == _even_out_by_hand(batches, target)
        if target >= len(batches):
            assert sorted(i for b in got for i in b) == list(range(most))


@pytest.fixture(scope="module")
def packed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("many") / "ds"
    eps = [make_episode(i, num_frames=12 + i, fps=10.0, image_size=(32, 48)) for i in range(9)]
    pack(eps, out, PackOptions(codec="ffv1", shard_bytes=30_000))
    assert len(list((out / "shards").iterdir())) > 1
    return out


def test_episode_table_unpacks_one_entry_at_a_time(packed: Path) -> None:
    import msgpack

    for path in sorted((packed / "shards").iterdir()):
        footer = read_footer(path)
        table = EpisodeTable(msgpack.packb(footer, use_bin_type=True))
        assert list(table) == footer["episodes"] and len(table) == len(footer["episodes"])
        assert table.fields == {k: v for k, v in footer.items() if k != "episodes"}
        for i in (-1, len(table)):
            with pytest.raises(IndexError):
                table[i]
    assert len(EpisodeTable(msgpack.packb({"version": 7, "episodes": []}))) == 0


def test_reader_caches_stay_bounded(packed: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    want = GsxFrameDataset(packed, chunk_len=3)
    items = [want[i] for i in range(len(want))]
    monkeypatch.setattr(reader, "_MAX_EPISODES", 2)
    monkeypatch.setattr(reader, "_MAX_STREAMS", 5)
    monkeypatch.setattr(frames_module, "_MAX_ALIGNED", 4)
    ds = GsxFrameDataset(packed, chunk_len=3)
    for i in np.random.default_rng(0).permutation(len(ds)):
        got = ds[int(i)]
        for k, v in items[i].items():
            np.testing.assert_array_equal(got[k], v, err_msg=k)
        assert len(ds.ds._entries) <= 2 and len(ds.ds._index) <= 5 and len(ds._aligned) <= 4


def test_a_sample_does_not_copy_the_episode_list(
    packed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = GsxFrameDataset(packed, chunk_len=3)

    def copied(self: GsxDataset) -> Any:
        raise AssertionError("the episode list was copied")

    monkeypatch.setattr(GsxDataset, "episodes", property(copied))
    for shuffle in ("interleave", "block", "chunk", "global", None):
        loader = NumpyLoader(ds, 4, shuffle, 0, drop_last=False)
        assert sum(len(b["frame_index"]) for b in loader) == len(ds)


def test_mixture_order_is_planned_as_it_is_read() -> None:
    from gripstream.loader import MixtureDataset, MixtureSampler

    class Source(_Index):
        def __getitem__(self, i: int) -> dict[str, Any]:
            return {"x": np.zeros(2, np.float32), "task": ""}

    mix = MixtureDataset([Source([100] * 10_000), Source([100] * 2_000)], weights=[0.75, 0.25])
    sampler = MixtureSampler(mix, seed=1)
    tracemalloc.start()
    try:
        running = iter(sampler)
        head = list(itertools.islice(running, 1000))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 8 * 2**20
    assert abs(np.mean(np.asarray(head) < 1_000_000) - 0.75) < 0.02
    again = iter(sampler)
    sampler.set_epoch(1)  # an epoch that has started keeps its order
    assert list(itertools.islice(again, 5000)) == head + list(itertools.islice(running, 4000))


def test_torch_global_shuffle_changes_every_epoch() -> None:
    torch = pytest.importorskip("torch")
    from gripstream.loader.torch import _GlobalShuffle

    ds = _Index([3000, 2000])
    s = _GlobalShuffle(ds, generator=torch.Generator().manual_seed(0))
    a, b = list(s), list(s)
    assert a != b and sorted(a) == sorted(b) == list(range(5000)) and len(s) == 5000
    assert a == torch.randperm(5000, generator=torch.Generator().manual_seed(0)).tolist()
