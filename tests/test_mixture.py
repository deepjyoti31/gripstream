from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.format import PackOptions, pack
from gripstream.loader import GsxFrameDataset, MixtureDataset, MixtureSampler, NumpyLoader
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
