"""M50: interleaved GOP shuffle (`shuffle="interleave"`) and forward-only chunk cursors."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.format import GsxDataset, PackOptions, pack
from gripstream.loader import GsxFrameDataset, InterleaveBatchSampler, NumpyLoader
from gripstream.loader.sampling import FrameIndex, interleave_batches
from gripstream.testing import make_episode

pytest.importorskip("av")

CAM = "observation.images.cam0"
LENGTHS = [40, 13, 55, 27, 33, 8]


class _Fake:
    def __init__(self, lengths: list[int] | None = None) -> None:
        self.index = FrameIndex(lengths or LENGTHS)
        self.cache_bytes = 1000
        self.device_cache_bytes = 1000

    def __len__(self) -> int:
        return len(self.index)

    def video_segment(self) -> tuple[int, int]:
        return 5, 100


@pytest.fixture(scope="module")
def compact(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Long GOPs (4 s at 10 fps = 40 frames), so frames depend on many before them."""
    eps = [
        make_episode(i, num_frames=n, fps=10.0, image_size=(32, 48), num_cameras=2)
        for i, n in enumerate(LENGTHS)
    ]
    out = tmp_path_factory.mktemp("gsx") / "ds"
    pack(eps, out, PackOptions(profile="compact"))
    return out


@pytest.mark.parametrize("lanes", [1, 3])
def test_every_sample_once_and_segments_in_order(lanes: int) -> None:
    idx = FrameIndex(LENGTHS)
    rng = np.random.default_rng(0)
    batches = list(interleave_batches(idx, None, 10, 4, lanes, 6, rng, drop_last=False))
    flat = [i for b in batches for i in b]
    assert sorted(flat) == list(range(len(idx)))
    # within a lane, the frames of each segment come in increasing order
    for lane in range(lanes):
        mine = [i for b in batches[lane::lanes] for i in b]
        last: dict[tuple[int, int], int] = {}
        for i in mine:
            k, f = idx.locate_piece(i)
            seg = (k, f // 10)
            assert last.get(seg, -1) < i
            last[seg] = i
    same = interleave_batches(idx, None, 10, 4, lanes, 6, np.random.default_rng(0), False)
    assert list(same) == batches
    other = interleave_batches(idx, None, 10, 4, lanes, 6, np.random.default_rng(1), False)
    assert list(other) != batches


def test_batches_mix_episodes() -> None:
    idx = FrameIndex([200] * 40)
    batches = interleave_batches(idx, None, 200, 32, 1, 8, np.random.default_rng(0))
    per_batch = [len({idx.locate(i)[0] for i in b}) for b in batches]
    assert np.mean(per_batch) >= 6  # about min(open, batch) = 8, against 1 for "chunk"


@pytest.mark.parametrize("drop_last", [True, False])
@pytest.mark.parametrize("world", [1, 2, 3])
def test_sampler_counts_and_ranks(drop_last: bool, world: int) -> None:
    ds = _Fake()
    for epoch in range(3):
        per_rank = []
        for r in range(world):
            s = InterleaveBatchSampler(
                ds, 4, 2, open_segments=3, seed=5, drop_last=drop_last, num_replicas=world, rank=r
            )
            s.set_epoch(epoch)
            batches = list(s)
            assert len(batches) == len(s)
            per_rank.append(batches)
        assert len({len(b) for b in per_rank}) == 1
        flat = [i for batches in per_rank for b in batches for i in b]
        assert len(flat) == len(set(flat))
        if not drop_last:
            assert set(flat) == set(range(len(ds)))


def test_cursor_reads_match_cached_reads(compact: Path) -> None:
    ref = GsxDataset(compact)
    cur = GsxDataset(compact)
    cur.set_video_access("cursor", keep=2, max_cursors=3)
    for ep in range(ref.num_episodes):
        # forward reads, a step back inside the window, and a jump back that needs a new cursor
        n = ref.episode_length(ep)
        for i in [*range(0, n, 3), max(0, n - 2), 0, n - 1]:
            np.testing.assert_array_equal(cur.read(ep, CAM, i, i + 1), ref.read(ep, CAM, i, i + 1))
    assert len(cur._cursors) <= 3


def test_cursor_frame_window() -> None:
    from gripstream.video import ChunkCursor, encode_packets

    frames = np.random.default_rng(0).integers(0, 255, (12, 16, 16, 3), dtype=np.uint8)
    c = ChunkCursor(encode_packets(frames, 10.0, gop=12), "h264", (16, 16), keep=3)
    assert c.frame(5) is not None
    assert c.frame(4) is not None and c.frame(3) is not None  # kept
    assert c.frame(2) is None  # behind the window
    assert c.frame(11) is not None and c.frame(12) is None


def _items(dl: Any) -> dict[tuple[int, int], Any]:
    out = {}
    for b in dl:
        keys = zip(b["episode_index"].tolist(), b["frame_index"].tolist(), strict=True)
        for j, key in enumerate(keys):
            out[key] = {k: v[j] for k, v in b.items() if isinstance(v, np.ndarray)}
    return out


@pytest.mark.parametrize("workers", [0, 2])
def test_interleave_loader_matches_sequential(compact: Path, workers: int) -> None:
    kw: dict[str, Any] = {
        "chunk_len": 4,
        "delta_timestamps": {CAM: [-0.3, -0.1, 0.0]},
        "image_dtype": "uint8",
    }
    seq = _items(NumpyLoader(GsxFrameDataset(compact, **kw), 8, None, 0, drop_last=False))
    ds = GsxFrameDataset(compact, **kw)
    with NumpyLoader(ds, 8, "interleave", workers, drop_last=False, open_segments=3) as dl:
        assert isinstance(dl.batch_sampler, InterleaveBatchSampler)
        got = _items(dl)
    assert ds.ds.video_access == "cursor" and ds.ds.cursor_keep >= 5
    assert got.keys() == seq.keys()
    for key, item in seq.items():
        for k, v in item.items():
            np.testing.assert_array_equal(got[key][k], v, err_msg=f"{key} {k}")


def test_other_shuffles_switch_back_to_cache(compact: Path) -> None:
    ds = GsxFrameDataset(compact)
    NumpyLoader(ds, 4, "interleave", 0)
    assert ds.ds.video_access == "cursor"
    NumpyLoader(ds, 4, "global", 0)
    assert ds.ds.video_access == "cache"


def test_default_shuffle_is_interleave(compact: Path) -> None:
    torch = pytest.importorskip("torch")
    from gripstream.loader import GsxTorchDataset, make_dataloader

    dl = make_dataloader(GsxTorchDataset(compact), batch_size=4, num_workers=0)
    assert type(dl.batch_sampler).__name__ == "InterleaveShuffleBatchSampler"
    seen: defaultdict[int, int] = defaultdict(int)
    for b in dl:
        assert b[CAM].dtype == torch.float32
        for e in b["episode_index"].tolist():
            seen[e] += 1
    assert len(seen) == len(LENGTHS)
