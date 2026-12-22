"""M58: samples with a history of camera frames, and trimmed episodes, without decoding frames
twice. An interleaving worker reads runs of consecutive video chunks that start where stored
chunks start."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.edits import Edits, EpisodeEdits
from gripstream.format import GsxDataset, PackOptions, pack
from gripstream.loader import (
    GsxFrameDataset,
    InterleaveBatchSampler,
    MixtureDataset,
    MixtureInterleaveSampler,
    NumpyLoader,
)
from gripstream.loader.sampling import FrameIndex, cut_segments, interleave_batches
from gripstream.testing import make_episode

pytest.importorskip("av")

CAM = "observation.images.cam0"
FPS = 10.0
CHUNK = 5  # frames per video chunk: 0.5 s


@pytest.fixture(scope="module")
def packed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("runs") / "ds"
    eps = [
        make_episode(i, num_frames=n, fps=FPS, image_size=(32, 48))
        for i, n in enumerate((60, 47, 80, 33, 55, 71))
    ]
    pack(eps, out, PackOptions(codec="h264", profile="random_access"))
    return out


@pytest.fixture
def decoded(monkeypatch: pytest.MonkeyPatch) -> Callable[[], int]:
    """Counts the frames forward-only decoders decode."""
    from gripstream.video import ChunkCursor

    total = 0
    frame = ChunkCursor.frame

    def counted(self: ChunkCursor, k: int) -> Any:
        nonlocal total
        before = self._decoded
        out = frame(self, k)
        total += self._decoded - before
        return out

    monkeypatch.setattr(ChunkCursor, "frame", counted)
    return lambda: total


def _trimmed(root: Path, frames: int) -> Edits:
    """Every episode without its first `frames` frames, and episode 2 also cut in two."""
    ed = Edits(root)
    for pos in range(6):
        splits = [4.2] if pos == 2 else []
        ed.set(pos, EpisodeEdits(start=frames / FPS - 0.01, splits=splits), save=False)
    return ed


def _by_hand(index: FrameIndex, chunk: int, run: int) -> Iterator[tuple[int, int]]:
    for k in range(len(index.episodes)):
        first, begin = int(index.starts[k]), int(index.offsets[k])
        cut = first
        for i in range(first, first + int(index.lengths[k])):
            stored = begin + i - first
            chunks = stored // chunk - begin // chunk  # chunks since the one it starts in
            if i > cut and stored % chunk == 0 and chunks % run == 0:
                yield cut, i
                cut = i
        if index.lengths[k]:
            yield cut, first + int(index.lengths[k])


@pytest.mark.parametrize("run", [1, 2, 5])
def test_runs_start_where_chunks_start(run: int) -> None:
    index = FrameIndex.from_pieces([0, 0, 1, 2, 3, 4], [23, 7, 0, 41, 10, 1], [0, 23, 3, 9, 10, 4])
    starts, stops = cut_segments(index, None, 10, run)
    got = list(zip(starts.tolist(), stops.tolist(), strict=True))
    assert got == list(_by_hand(index, 10, run))
    some, _ = cut_segments(index, [3, 1], 10, run)
    assert set(some.tolist()) < set(starts.tolist())


def _ds(root: Path, *offsets: float, **kw: Any) -> GsxFrameDataset:
    return GsxFrameDataset(root, delta_timestamps={CAM: list(offsets)} if offsets else None, **kw)


@pytest.mark.parametrize(
    ("offsets", "run"),
    [
        ((), 1),  # no window: one chunk per segment, the order it always had
        ((0.0,), 1),
        ((-0.1, 0.0), 5),  # the chunk before, once per run
        ((-0.5, 0.0), 5),
        ((-0.6, 0.0), 10),  # reaches two chunks back
        ((0.0, 0.1), 1),  # one frame of the next chunk
        ((0.0, 0.5), 5),
        ((-0.1, 0.0, 0.2), 7),
    ],
)
def test_run_length_follows_the_window(packed: Path, offsets: tuple[float, ...], run: int) -> None:
    ds = _ds(packed, *offsets)
    assert ds.chunks_per_run() == run
    s = InterleaveBatchSampler(ds, 4, 1, open_segments=3)
    assert s.run_chunks == run and s.segment_len == CHUNK
    assert InterleaveBatchSampler(ds, 4, 1, open_segments=3, run_chunks=2).run_chunks == 2
    with pytest.raises(ValueError, match="run_chunks"):
        InterleaveBatchSampler(ds, 4, 1, run_chunks=0)


def test_low_dim_windows_do_not_lengthen_runs(packed: Path) -> None:
    ds = GsxFrameDataset(packed, delta_timestamps={"observation.state": [-1.0, 0.0]}, chunk_len=9)
    assert ds.chunks_per_run() == 1


@pytest.mark.parametrize("world", [1, 2])
@pytest.mark.parametrize("drop_last", [True, False])
def test_longer_runs_still_use_every_sample_once(packed: Path, world: int, drop_last: bool) -> None:
    seen: list[int] = []
    for r in range(world):
        ds = _ds(packed, -0.1, 0.0, edits=_trimmed(packed, 3))
        s = InterleaveBatchSampler(
            ds, 4, 2, open_segments=2, drop_last=drop_last, num_replicas=world, rank=r
        )
        batches = list(s)
        assert len(batches) == len(s)
        seen += [i for b in batches for i in b]
    assert len(seen) == len(set(seen))
    if not drop_last:
        assert sorted(seen) == list(range(len(ds)))


def test_public_function_takes_runs() -> None:
    idx = FrameIndex([40, 25])
    batches = interleave_batches(idx, None, 5, 1, 1, 5, np.random.default_rng(0), run_chunks=4)
    flat = [i for b in batches for i in b]
    assert sorted(flat) == list(range(65))
    jumps = [a for a, b in zip(flat, flat[1:], strict=False) if b != a + 1]
    assert len(jumps) <= 3  # 40 = 20 + 20 and 25 = 20 + 5 frames, read one run at a time


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("offsets", [(-0.1, 0.0), (-0.9, -0.2, 0.0, 0.3)])
def test_samples_equal_a_sequential_read(
    packed: Path, workers: int, offsets: tuple[float, ...]
) -> None:
    ed = _trimmed(packed, 3)
    want = _ds(packed, *offsets, edits=ed)
    items = {
        (int(x["episode_index"]), int(x["frame_index"])): x
        for x in map(want.__getitem__, range(len(want)))
    }
    ds = _ds(packed, *offsets, edits=ed)
    seen = 0
    with NumpyLoader(ds, 6, num_workers=workers, drop_last=False, image_dtype="uint8") as dl:
        for b in dl:
            for j, key in enumerate(zip(b["episode_index"], b["frame_index"], strict=True)):
                for k in (CAM, f"{CAM}_is_pad", "action", "timestamp"):
                    np.testing.assert_array_equal(b[k][j], items[int(key[0]), int(key[1])][k])
                seen += 1
    assert seen == len(want)


def _epoch(ds: Any, decoded: Callable[[], int], **kw: Any) -> float:
    """Frames decoded per frame used over one epoch."""
    before = decoded()
    n = sum(len(b["frame_index"]) for b in NumpyLoader(ds, 4, num_workers=0, drop_last=False, **kw))
    assert n == len(ds)
    return (decoded() - before) / n


def test_history_decodes_few_frames_twice(packed: Path, decoded: Callable[[], int]) -> None:
    assert _epoch(_ds(packed), decoded) == 1.0
    assert _epoch(_ds(packed, -0.1, 0.0), decoded, run_chunks=1) > 1.8  # what it used to cost
    assert _epoch(_ds(packed, -0.1, 0.0), decoded) < 1.2


def test_trims_decode_few_frames_twice(packed: Path, decoded: Callable[[], int]) -> None:
    """Trimmed episodes start inside a chunk; only that first chunk has frames to skip."""
    ds = _ds(packed, edits=_trimmed(packed, 3))
    pieces = len(ds.index.episodes)
    assert pieces == 7 and set(ds.index.offsets.tolist()) == {3, 42}
    # episode 2's second piece starts at frame 42 of 80, two frames into a chunk that the piece
    # before it may still have open
    skipped = (_epoch(ds, decoded) - 1) * len(ds)
    assert 6 * 3 <= round(skipped) <= 6 * 3 + 2


def test_windows_longer_than_a_chunk_keep_their_decoders(
    packed: Path, decoded: Callable[[], int]
) -> None:
    """A 1.2 s window touches four chunks of every open segment at once."""
    ds = _ds(packed, -1.2, -0.6, 0.0)
    assert _epoch(ds, decoded, open_segments=6) < 1.2


def test_mixtures_take_each_sources_runs(packed: Path) -> None:
    mix = MixtureDataset([_ds(packed, 0.0), _ds(packed, 0.0)])
    assert [len(a) for a, _ in MixtureInterleaveSampler(mix, 4, 1)._segments] == [71, 71]
    mix = MixtureDataset([_ds(packed, 0.0, 0.1), _ds(packed, -0.2, 0.0)])
    assert [len(a) for a, _ in MixtureInterleaveSampler(mix, 4, 1)._segments] == [71, 17]
    mix = MixtureDataset([_ds(packed, -0.1, 0.0), _ds(packed, -0.2, 0.0)])
    assert [len(a) for a, _ in MixtureInterleaveSampler(mix, 4, 1)._segments] == [17, 17]
    longer = MixtureInterleaveSampler(mix, 4, 1, run_chunks=100)
    assert [len(a) for a, _ in longer._segments] == [6, 6]


def test_point_cloud_colour_counts_as_a_camera_window(packed: Path) -> None:
    ds = _ds(packed)
    assert GsxDataset(packed).num_episodes == 6

    class Spec:
        rgb, depth = CAM, "observation.depth.cam0"

    ds.point_clouds = {"cloud": Spec()}  # type: ignore[dict-item]
    assert ds.chunks_per_run() == 1
    ds.delta["observation.depth.cam0"] = np.asarray([-0.1, 0.0])
    assert ds.chunks_per_run() == 5
