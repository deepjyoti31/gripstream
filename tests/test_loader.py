from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gripstream.format import PackOptions, pack
from gripstream.loader import FrameIndex, block_shuffle, nearest_indices
from gripstream.loader.sampling import segment_batches
from gripstream.testing import make_episode

torch = pytest.importorskip("torch")
pytest.importorskip("av")

FPS = 10.0


@pytest.fixture(scope="module")
def packed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list]:
    eps = [make_episode(i, num_frames=20 + 5 * i, fps=FPS, image_size=(32, 32)) for i in range(3)]
    out = tmp_path_factory.mktemp("gsx") / "ds"
    pack(eps, out, PackOptions(profile="random_access"))
    return out, eps


def test_frame_index() -> None:
    idx = FrameIndex([3, 2, 4])
    assert len(idx) == 9
    assert idx.locate(0) == (0, 0)
    assert idx.locate(3) == (1, 0)
    assert idx.locate(8) == (2, 3)
    sub = FrameIndex([3, 2, 4], episodes=[2, 0])
    assert len(sub) == 7
    assert sub.locate(4) == (0, 0)


def test_nearest_indices() -> None:
    ts = np.arange(5) / 10
    idx, pad = nearest_indices(ts, np.array([-0.2, 0.0, 0.14, 0.16, 0.4, 0.6]), 0.05)
    assert idx.tolist() == [0, 0, 1, 2, 4, 4]
    assert pad.tolist() == [True, False, False, False, False, True]


def test_block_shuffle_is_permutation() -> None:
    idx = FrameIndex([5, 7, 3, 9])
    order = list(block_shuffle(idx, 2, np.random.default_rng(0)))
    assert sorted(order) == list(range(24))


def test_segment_batches_cover_and_stay_in_lane() -> None:
    idx = FrameIndex([23, 7, 41, 12])
    rng = np.random.default_rng(0)
    batches = list(segment_batches(idx, None, 5, 2, 3, 4, rng, drop_last=False))
    flat = [i for b in batches for i in b]
    assert sorted(flat) == list(range(83))
    seg_of = {i: (idx.locate(i)[0], idx.locate(i)[1] // 5) for i in range(83)}
    lane_segs: dict[int, set] = {}
    for k, b in enumerate(batches[:-6]):  # the tail of uneven lanes may shift
        lane_segs.setdefault(k % 3, set()).update(seg_of[i] for i in b)
    a, b_, c = lane_segs.values()
    assert not (a & b_) and not (a & c) and not (b_ & c)
    sub = segment_batches(idx, [1, 3], 5, 2, 3, 4, np.random.default_rng(0), drop_last=False)
    assert sorted(i for b in sub for i in b) == list(range(23, 30)) + list(range(71, 83))


def test_basic_item(packed: tuple[Path, list]) -> None:
    from gripstream.loader import GsxTorchDataset

    root, eps = packed
    ds = GsxTorchDataset(root)
    assert len(ds) == 20 + 25 + 30
    item = ds[20 + 7]  # episode 1, frame 7
    assert int(item["episode_index"]) == 1
    assert int(item["frame_index"]) == 7
    np.testing.assert_array_equal(item["action"].numpy(), eps[1].streams["action"].data[7])
    img = item["observation.images.cam0"]
    assert img.shape == (3, 32, 32) and img.dtype == torch.uint8  # items stay uint8 (M49)
    as_float = GsxTorchDataset(root, image_dtype="float")[20 + 7]["observation.images.cam0"]
    assert as_float.dtype == torch.float32
    assert 0.0 <= float(as_float.min()) and float(as_float.max()) <= 1.0
    torch.testing.assert_close(as_float, img.float() / 255, rtol=0, atol=0)
    assert item["task"] == eps[1].task


def test_delta_timestamps_and_padding(packed: tuple[Path, list]) -> None:
    from gripstream.loader import GsxTorchDataset

    root, eps = packed
    ds = GsxTorchDataset(
        root,
        delta_timestamps={
            "observation.state": [-0.2, -0.1, 0.0],
            "observation.images.cam0": [-0.1, 0.0],
            "action": [i / FPS for i in range(8)],
        },
        image_dtype="uint8",
    )
    item = ds[1]  # episode 0, frame 1
    state = eps[0].streams["observation.state"].data
    np.testing.assert_array_equal(item["observation.state"].numpy(), state[[0, 0, 1]])
    assert item["observation.state_is_pad"].tolist() == [True, False, False]
    assert item["observation.images.cam0"].shape == (2, 3, 32, 32)
    assert item["observation.images.cam0"].dtype == torch.uint8

    last = ds[19]  # episode 0, last frame
    assert item["action"].shape == (8, 7)
    assert last["action_is_pad"].tolist() == [False] + [True] * 7
    act = eps[0].streams["action"].data
    np.testing.assert_array_equal(last["action"].numpy(), np.repeat(act[19:20], 8, axis=0))


def test_chunk_len(packed: tuple[Path, list]) -> None:
    from gripstream.loader import GsxTorchDataset

    root, eps = packed
    ds = GsxTorchDataset(root, chunk_len=5, streams=["observation.state", "action"])
    item = ds[17]
    np.testing.assert_array_equal(
        item["action"].numpy(), eps[0].streams["action"].data[[17, 18, 19, 19, 19]]
    )
    assert item["action_is_pad"].tolist() == [False, False, False, True, True]
    assert "observation.images.cam0" not in item


def test_normalize(packed: tuple[Path, list]) -> None:
    from gripstream.loader import GsxTorchDataset

    root, _ = packed
    ds = GsxTorchDataset(root, streams=["action"], normalize=True)
    vals = torch.stack([ds[i]["action"] for i in range(len(ds))])
    assert torch.allclose(vals.mean(0), torch.zeros(7), atol=1e-4)
    assert torch.allclose(vals.std(0, unbiased=False), torch.ones(7), atol=1e-3)


@pytest.mark.parametrize("shuffle", ["interleave", "block", "chunk", "global", None])
def test_dataloader_workers(packed: tuple[Path, list], shuffle: str | None) -> None:
    from gripstream.loader import GsxTorchDataset, make_dataloader

    root, _ = packed
    ds = GsxTorchDataset(root, chunk_len=4)
    dl = make_dataloader(ds, batch_size=8, num_workers=2, shuffle=shuffle, drop_last=False)
    seen = []
    for batch in dl:
        assert batch["observation.images.cam0"].shape[1:] == (3, 32, 32)
        assert batch["action"].shape[1:] == (4, 7)
        seen.extend(
            zip(batch["episode_index"].tolist(), batch["frame_index"].tolist(), strict=True)
        )
    assert len(seen) == len(ds) == len(set(seen))


def test_sampler_ranks_split(packed: tuple[Path, list]) -> None:
    from gripstream.loader import BlockShuffleSampler, GsxTorchDataset

    root, _ = packed
    ds = GsxTorchDataset(root)
    a = list(BlockShuffleSampler(ds, num_replicas=2, rank=0))
    b = list(BlockShuffleSampler(ds, num_replicas=2, rank=1))
    assert not set(a) & set(b)
    assert len(a) == len(b) == len(ds) // 2


def test_chunk_sampler_ranks_split(packed: tuple[Path, list]) -> None:
    from gripstream.loader import ChunkShuffleBatchSampler, GsxTorchDataset

    root, _ = packed
    ds = GsxTorchDataset(root)
    seg_len, seg_bytes = ds.video_segment()
    assert seg_len == 5 and seg_bytes == 32 * 32 * 3 // 2 * 5
    parts = [
        {
            i
            for b in ChunkShuffleBatchSampler(ds, 4, 2, num_replicas=2, rank=r, drop_last=False)
            for i in b
        }
        for r in (0, 1)
    ]
    assert not parts[0] & parts[1]
    assert parts[0] | parts[1] == set(range(len(ds)))
