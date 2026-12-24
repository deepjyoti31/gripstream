from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.format import PackOptions, pack
from gripstream.loader import (
    GsxFrameDataset,
    MixtureDataset,
    MixtureInterleaveSampler,
    MixtureSampler,
    NumpyLoader,
)
from gripstream.testing import make_episode

pytest.importorskip("av")

FPS = 10.0


@pytest.fixture(scope="module")
def two(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """A pusht-like set (2-dim state and action, one 32x32 camera) and an ALOHA-like set
    (14 dims, two 24x32 cameras, other value ranges)."""
    base = tmp_path_factory.mktemp("mix")
    small = [
        make_episode(i, num_frames=30, fps=FPS, image_size=(32, 32), state_dim=2, action_dim=2)
        for i in range(4)
    ]
    big = []
    for i in range(3):
        ep = make_episode(
            10 + i,
            num_frames=20,
            fps=FPS,
            image_size=(24, 32),
            num_cameras=2,
            state_dim=14,
            action_dim=14,
        )
        for name in ("observation.state", "action"):
            ep.streams[name].data[:] = ep.streams[name].data * 50.0 + 100.0
        big.append(ep)
    a, b = base / "small", base / "big"
    pack(small, a, PackOptions(profile="random_access"))
    pack(big, b, PackOptions(profile="random_access"))
    return a, b


def _mix(two: tuple[Path, Path], **kw: Any) -> MixtureDataset:
    a, b = two
    return MixtureDataset(
        [
            GsxFrameDataset(a, chunk_len=4, normalize=True),
            GsxFrameDataset(b, chunk_len=4, normalize=True),
        ],
        weights=[0.7, 0.3],
        key_maps=[
            {"observation.images.cam0": "observation.image"},
            {"observation.images.cam0": "observation.image", "observation.images.*": None},
        ],
        image_size=(32, 32),
        **kw,
    )


def test_schema_padding_and_masks(two: tuple[Path, Path]) -> None:
    mix = _mix(two)
    assert len(mix) == 4 * 30 + 3 * 20
    assert mix.specs["observation.state"].shape == (14,)
    assert mix.specs["action"].shape == (4, 14)
    assert "observation.images.cam1" not in mix.specs
    s = mix[3]
    assert int(s["dataset_index"]) == 0
    assert s["observation.image"].shape == (3, 32, 32)
    assert s["action"].shape == (4, 14) and s["action_mask"].tolist() == [True] * 2 + [False] * 12
    assert not s["action"][:, 2:].any()
    b = mix[120 + 5]
    assert int(b["dataset_index"]) == 1
    assert b["observation.image"].shape == (3, 32, 32)
    assert b["observation.state_mask"].all()
    assert b["action_is_pad"].dtype == np.bool_


def test_each_sample_uses_its_own_norm_stats(two: tuple[Path, Path]) -> None:
    a, b = two
    mix = _mix(two)
    for d, root in enumerate((a, b)):
        raw = GsxFrameDataset(root, chunk_len=4, normalize=False)
        stats = json.loads((root / "norm_stats.json").read_text())
        mean = np.asarray(stats["observation.state"]["mean"], dtype=np.float32)
        std = np.maximum(np.asarray(stats["observation.state"]["std"], dtype=np.float32), 1e-8)
        width = mean.shape[0]
        for j in (0, 7, len(raw) - 1):
            got = mix[int(mix.offsets[d]) + j]
            want = ((raw[j]["observation.state"] - mean) / std).astype(np.float32)
            np.testing.assert_array_equal(got["observation.state"][:width], want)
    # normalised with the wrong (other source's) stats the big set would sit far from 0
    vals = np.stack([mix[int(mix.offsets[1]) + j]["observation.state"] for j in range(60)])
    assert np.abs(vals.mean(0)).max() < 0.5


@pytest.mark.parametrize("mode", ["smooth", "random"])
def test_sampler_ratio(two: tuple[Path, Path], mode: str) -> None:
    mix = _mix(two)
    n = 20000 if mode == "random" else 1000
    sampler = MixtureSampler(mix, num_samples=n, mode=mode, seed=2)
    picks = np.array([mix.locate(i)[0] for i in sampler])
    assert len(picks) == n
    frac = float((picks == 0).mean())
    assert abs(frac - 0.7) < (0.02 if mode == "random" else 0.001)
    if mode == "smooth":  # close in every batch too
        for s in range(0, n, 64):
            w = picks[s : s + 64]
            assert abs((w == 0).mean() - 0.7) < 0.15
    # small sources repeat, every source sample is used before any repeats
    seen = [mix.locate(i)[1] for i in sampler if mix.locate(i)[0] == 1]
    assert sorted(seen[:60]) == list(range(60))


def test_sampler_epochs_and_ranks(two: tuple[Path, Path]) -> None:
    mix = _mix(two)
    s = MixtureSampler(mix)
    first = list(s)
    s.set_epoch(1)
    assert list(s) != first
    r0 = list(MixtureSampler(mix, num_replicas=2, rank=0))
    r1 = list(MixtureSampler(mix, num_replicas=2, rank=1))
    assert len(r0) == len(r1) == len(mix) // 2


def test_numpy_loader_mixture_ratio(two: tuple[Path, Path]) -> None:
    """Done-when for M13 (synthetic stand-in): a 70/30 mix holds the ratio within 2 percent."""
    mix = _mix(two)
    with NumpyLoader(mix, batch_size=10, num_workers=2) as dl:
        ds_idx = np.concatenate([b["dataset_index"] for b in dl])
        batch = next(iter(dl))
    assert len(ds_idx) == len(mix) // 10 * 10
    assert abs(float((ds_idx == 0).mean()) - 0.7) < 0.02
    assert batch["observation.image"].shape == (10, 3, 32, 32)
    assert batch["action_mask"].shape == (10, 14)
    with pytest.raises(ValueError, match="chunk"):
        NumpyLoader(mix, shuffle="chunk")


def test_torch_mixture(two: tuple[Path, Path]) -> None:
    torch = pytest.importorskip("torch")
    from gripstream.loader import TorchMixtureDataset, make_dataloader

    a, b = two
    mix = TorchMixtureDataset(
        [GsxFrameDataset(a, streams=["action"]), GsxFrameDataset(b, streams=["action"])],
        weights=[1, 1],
    )
    dl = make_dataloader(mix, batch_size=8, num_workers=2)
    batch = next(iter(dl))
    assert isinstance(batch["action"], torch.Tensor) and batch["action"].shape == (8, 14)
    assert batch["action_mask"].dtype == torch.bool


def test_missing_keys_are_filled_and_flagged(two: tuple[Path, Path]) -> None:
    a, b = two
    mix = MixtureDataset(
        [
            GsxFrameDataset(a, streams=["action", "observation.images.cam0"]),
            GsxFrameDataset(b, streams=["action"]),
        ],
        image_size=(16, 16),
    )
    s0, s1 = mix[0], mix[len(mix) - 1]
    assert bool(s0["observation.images.cam0_present"]) is True
    assert bool(s1["observation.images.cam0_present"]) is False
    assert (
        s1["observation.images.cam0"].shape == (3, 16, 16)
        and not s1["observation.images.cam0"].any()
    )


def test_shape_mismatch_needs_image_size(two: tuple[Path, Path]) -> None:
    a, b = two
    with pytest.raises(ValueError, match="image_size"):
        MixtureDataset(
            [GsxFrameDataset(a), GsxFrameDataset(b)],
            key_maps=[None, {"observation.images.cam1": None}],
        )


# -- interleaved mixtures (M57) -------------------------------------------------------------------


def _where(mix: MixtureDataset, i: int) -> tuple[int, int, int]:
    """(source, segment, frame within it) of a global index; segments are 5 frames long here."""
    d, j = mix.locate(i)
    k, f = mix.sources[d].index.locate_piece(j)
    return d, k * 100 + f // 5, f % 5


@pytest.mark.parametrize("world", [1, 2])
def test_interleaved_workers_never_share_a_segment(two: tuple[Path, Path], world: int) -> None:
    mix = _mix(two)
    workers = 2
    opened: dict[tuple[int, int], set[int]] = {}
    lengths = set()
    picks: list[int] = []
    for r in range(world):
        s = MixtureInterleaveSampler(
            mix, 5, workers, 8, num_samples=120, num_replicas=world, rank=r
        )
        batches = list(s)
        assert len(batches) == len(s)
        lengths.add(len(batches))
        for w in range(workers):
            at: dict[tuple[int, int], int] = {}
            for i in (i for b in batches[w::workers] for i in b):
                d, seg, f = _where(mix, i)
                opened.setdefault((d, seg), set()).add(r * workers + w)
                assert f == at.get((d, seg), -1) + 1  # in order, no frame decoded for nothing
                at[d, seg] = f
                picks.append(d)
    assert lengths == {120 // world // 5}
    assert all(len(w) == 1 for w in opened.values())
    assert abs(np.mean(np.asarray(picks) == 0) - 0.7) < 0.02


def test_ratio_holds_over_many_workers(two: tuple[Path, Path]) -> None:
    """32 workers of 4 ranks make 30 samples each, less than one of the rare source."""
    a, _ = two
    srcs = [GsxFrameDataset(a, streams=["action"]) for _ in range(3)]
    mix = MixtureDataset(srcs, weights=[0.68, 0.3, 0.02])
    ids: list[int] = []
    for r in range(4):
        s = MixtureInterleaveSampler(mix, 10, 8, num_samples=960, num_replicas=4, rank=r)
        ids += [i for b in s for i in b]
    counts = np.bincount([mix.locate(i)[0] for i in ids], minlength=3)
    assert counts.sum() == 960
    assert np.abs(counts - 960 * mix.weights).max() <= 2


@pytest.mark.parametrize("workers", [1, 3, 8])
def test_interleaved_sources_repeat_evenly(two: tuple[Path, Path], workers: int) -> None:
    """Small sources start over, large ones are subsampled, and no part of one is left out:
    source 1 has 12 segments, fewer than two per worker with 8 workers."""
    mix = _mix(two)
    n = 4000
    s = MixtureInterleaveSampler(mix, 10, workers, 16, num_samples=n, seed=1)
    counts = np.bincount([i for b in s for i in b], minlength=len(mix))
    assert counts.sum() == n
    for d, share in enumerate((0.7, 0.3)):
        mine = counts[mix.offsets[d] : mix.offsets[d + 1]]
        assert abs(mine.sum() / n - share) < 0.01
        assert mine.min() > 0.6 * mine.mean() and mine.max() < 1.4 * mine.mean()


def test_interleaved_mixture_with_fewer_segments_than_workers(tmp_path: Path) -> None:
    for name, frames in (("one", 5), ("many", 40)):
        eps = [make_episode(0, num_frames=frames, fps=FPS, image_size=(16, 16))]
        pack(eps, tmp_path / name, PackOptions(profile="random_access"))
    mix = MixtureDataset([GsxFrameDataset(tmp_path / n) for n in ("one", "many")])
    for r in range(2):
        s = MixtureInterleaveSampler(mix, 4, 3, num_samples=400, num_replicas=2, rank=r)
        ids = np.asarray(list(s))
        assert ids.shape == (50, 4)
        assert abs((ids < 5).mean() - 0.5) < 0.05
        assert set(ids[ids < 5].tolist()) == set(range(5))


def test_interleaved_epochs_and_short_last_batch(two: tuple[Path, Path]) -> None:
    mix = _mix(two)
    s = MixtureInterleaveSampler(mix, 7, 2, num_samples=100, drop_last=False)
    first = list(s)
    assert [len(b) for b in first] == [7] * 14 + [2] and len(s) == 15
    assert list(s) == first
    running = iter(s)
    s.set_epoch(1)
    assert list(running) == first  # an epoch that has started keeps its order
    assert list(s) != first
    drop = MixtureInterleaveSampler(mix, 7, 2, num_samples=100)
    assert len(drop) == 14 and [len(b) for b in drop] == [7] * 14
    same = MixtureInterleaveSampler(mix, 7, 2, num_samples=100, mode="random")
    assert list(same) != first
    with pytest.raises(ValueError, match="mode"):
        MixtureInterleaveSampler(mix, 7, 2, mode="round")


def test_open_segments_follow_the_weights(two: tuple[Path, Path]) -> None:
    mix = _mix(two)
    assert MixtureInterleaveSampler(mix, 4, 1, 20).open_segments == [14, 6]
    assert MixtureInterleaveSampler(mix, 4, 1, 1).open_segments == [1, 1]
    auto = MixtureInterleaveSampler(mix, 4, 1).open_segments
    state = sum(k * s.cursor_bytes() for k, s in zip(auto, mix.sources, strict=True))
    assert sum(auto) >= 1000 or state > 400 * 2**20
    a, b = two
    none = MixtureDataset([GsxFrameDataset(a), GsxFrameDataset(a)], weights=[1, 0])
    s = MixtureInterleaveSampler(none, 4, 1, 16)
    assert s.open_segments == [16, 0]
    assert max(i for batch in s for i in batch) < len(none.sources[0])


@pytest.mark.parametrize("workers", [0, 2])
def test_interleaved_samples_equal_direct_reads(two: tuple[Path, Path], workers: int) -> None:
    want = _mix(two)
    items = {}
    for i in range(len(want)):
        it = want[i]
        items[tuple(int(it[k]) for k in ("dataset_index", "episode_index", "frame_index"))] = it
    mix = _mix(two)
    with NumpyLoader(mix, 8, num_workers=workers, image_dtype="uint8") as dl:
        assert isinstance(dl.batch_sampler, MixtureInterleaveSampler)
        assert all(s.ds.video_access == "cursor" for s in mix.sources)
        seen = 0
        for b in dl:
            where = zip(b["dataset_index"], b["episode_index"], b["frame_index"], strict=True)
            for j, key in enumerate(where):
                for k, v in items[tuple(int(x) for x in key)].items():
                    np.testing.assert_array_equal(b[k][j], v, err_msg=k)
                seen += 1
    assert seen == len(want) // 8 * 8
    MixtureSampler(mix)  # reads anywhere in a chunk, so back to the decoded-chunk cache
    assert all(s.ds.video_access == "cache" for s in mix.sources)


def test_interleaving_other_datasets(two: tuple[Path, Path]) -> None:
    """Sources need not be packed datasets."""

    class Plain:
        def __len__(self) -> int:
            return 30

        def __getitem__(self, i: int) -> dict[str, Any]:
            meta = {"episode_index": np.int64(0), "frame_index": np.int64(i), "task": ""}
            return {"action": np.full(2, i, np.float32), "timestamp": np.float32(i), **meta}

    mix = MixtureDataset([Plain(), GsxFrameDataset(two[0], streams=["action"])])
    with NumpyLoader(mix, 6, num_workers=0) as dl:
        got = np.concatenate([b["dataset_index"] for b in dl])
    assert abs(got.mean() - 0.5) < 0.05


@pytest.fixture(scope="module")
def same_size(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    base = tmp_path_factory.mktemp("yuv")
    for name, size in (("a", (32, 48)), ("b", (32, 48)), ("c", (24, 32))):
        eps = [make_episode(i, num_frames=20, fps=FPS, image_size=size) for i in range(2)]
        pack(eps, base / name, PackOptions())
    return base / "a", base / "b", base / "c"


def test_mixture_hands_out_yuv(same_size: tuple[Path, Path, Path]) -> None:
    torch = pytest.importorskip("torch")
    from gripstream.loader import TorchMixtureDataset, make_dataloader
    from gripstream.video import psnr

    cam = "observation.images.cam0"
    a, b, c = same_size

    def mixed(roots: list[Path], **kw: Any) -> Any:
        return TorchMixtureDataset([GsxFrameDataset(r, chunk_len=2) for r in roots], **kw)

    frames: dict[str, dict[tuple[int, ...], Any]] = {}
    for fmt in ("rgb", "yuv420"):
        mix = mixed([a, b])
        dl = make_dataloader(
            mix, 5, num_workers=0, device="cpu", image_format=fmt, image_dtype="uint8"
        )
        assert dict(mix.yuv_streams) == ({cam: (32, 48, 32, 48)} if fmt == "yuv420" else {})
        if fmt == "yuv420":
            assert mix[0][cam].shape == (32 * 48 * 3 // 2,)
        got = frames[fmt] = {}
        for batch in dl:
            assert batch[cam].shape[1:] == (3, 32, 48) and batch[cam].dtype == torch.uint8
            keys = ("dataset_index", "episode_index", "frame_index")
            for j, key in enumerate(zip(*(batch[k].tolist() for k in keys), strict=True)):
                got[key] = batch[cam][j].numpy()
    assert frames["rgb"].keys() == frames["yuv420"].keys()
    assert all(psnr(frames["yuv420"][k], v) > 45 for k, v in frames["rgb"].items())

    # one size for a key, or no YUV for it; image_size counts too
    for mix, want in (
        (mixed([a, c], image_size=(32, 48)), False),
        (mixed([a, b], image_size=(16, 16)), False),
        (mixed([a, b], image_size=(32, 48)), True),
    ):
        mix.set_image_format("yuv420")
        assert bool(mix.yuv_streams) is want
        assert mix[0][cam].ndim == (1 if want else 3)
        mix.set_image_format("rgb")
        assert not mix.yuv_streams and mix[0][cam].ndim == 3


def test_a_missing_yuv_camera_is_black(same_size: tuple[Path, Path, Path]) -> None:
    pytest.importorskip("torch")
    from gripstream.loader import TorchMixtureDataset, make_dataloader

    cam = "observation.images.cam0"
    a, b, _ = same_size
    mix = TorchMixtureDataset([GsxFrameDataset(a), GsxFrameDataset(b, streams=["action"])])
    dl = make_dataloader(
        mix, 4, num_workers=0, device="cpu", image_format="yuv420", image_dtype="uint8"
    )
    missing = 0
    for batch in dl:
        lacks = batch["dataset_index"] == 1
        assert batch[f"{cam}_present"].tolist() == (~lacks).tolist()
        assert not batch[cam][lacks].any()
        assert all(frame.any() for frame in batch[cam][~lacks])
        missing += int(lacks.sum())
    assert missing > 10


@pytest.mark.parametrize("floats", [{"image_dtype": "float"}, {"normalize": {}}])
def test_uint8_frames_are_scaled_next_to_float_ones(
    two: tuple[Path, Path], floats: dict[str, Any]
) -> None:
    """Every source's frames reach the model in the same range, whichever of them are float."""
    a, b = two
    cam = "observation.images.cam0"
    if "normalize" in floats:  # a normalised camera is float too: here mapped to [-1, 1]
        half = {"mean": [0.5] * 3, "std": [0.5] * 3}
        floats = {"normalize": {cam: "mean_std"}, "norm_stats": {cam: half}}
    maps: list[Any] = [{cam: "observation.image"}, {cam: "observation.image", "*.cam1": None}]
    first, second = GsxFrameDataset(a, **floats), GsxFrameDataset(b)
    for sources, order in (([first, second], maps), ([second, first], maps[::-1])):
        mix = MixtureDataset(sources, key_maps=order, image_size=(24, 32))
        assert mix.specs["observation.image"].dtype == np.float32
        assert mix.image_keys == ()  # nothing left for the loaders to scale
        start = int(mix.offsets[sources.index(second)])
        plain = GsxFrameDataset(b, image_dtype="float")
        for i in range(0, len(plain), 7):
            np.testing.assert_array_equal(mix[start + i]["observation.image"], plain[i][cam])
        batch = next(iter(NumpyLoader(mix, batch_size=32, num_workers=0)))
        for d in (0, 1):
            frames = batch["observation.image"][batch["dataset_index"] == d]
            assert len(frames) and 0.5 < frames.max() <= 1.0


def test_tactile_frames_are_scaled_like_images(tmp_path: Path) -> None:
    from gripstream.schema import Episode, Stream, StreamKind

    name = "observation.tactile.gel"
    t = np.arange(6) / FPS
    data = np.full((6, 8, 8, 3), 255, np.uint8)
    action = Stream("action", StreamKind.ACTION, np.zeros((6, 2), np.float32), t)
    ep = Episode(0, {"action": action, name: Stream(name, StreamKind.TACTILE, data, t.copy())})
    pack([ep], tmp_path / "t", PackOptions())
    plain = GsxFrameDataset(tmp_path / "t")
    mix = MixtureDataset([GsxFrameDataset(tmp_path / "t", image_dtype="float"), plain])
    assert mix[0][name].max() == mix[6][name].max() == 1.0
    assert MixtureDataset([plain, plain])[0][name].max() == 255  # one dtype: as the source has it


def test_image_size_leaves_pad_masks_alone(two: tuple[Path, Path]) -> None:
    cam = "observation.images.cam0"
    sources = [GsxFrameDataset(p, delta_timestamps={cam: [-0.2, -0.1, 0.0]}) for p in two]
    kept = {"observation.images.cam1": None}
    mix = MixtureDataset(sources, key_maps=[None, kept], image_size=(16, 16))
    for d in (0, 1):
        item = mix[int(mix.offsets[d])]
        assert item[cam].shape == (3, 3, 16, 16)
        assert item[f"{cam}_is_pad"].tolist() == [True, True, False]
