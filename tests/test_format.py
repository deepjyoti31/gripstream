from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pytest

from gripstream.format import GsxDataset, PackOptions, pack
from gripstream.format.codecs import decode_array, encode_array
from gripstream.testing import make_episode
from gripstream.video import psnr

pytest.importorskip("zstandard")
pytest.importorskip("av")


def _episodes(n: int = 4, frames: int = 45) -> list:
    return [
        make_episode(i, num_frames=frames + i, image_size=(48, 64), num_cameras=2) for i in range(n)
    ]


@pytest.mark.parametrize("dtype", ["float32", "float64", "int64", "uint8", "bool"])
def test_array_codec_roundtrip(dtype: str) -> None:
    rng = np.random.default_rng(0)
    a = (rng.normal(size=(37, 5)) * 10).astype(dtype)
    b = decode_array(encode_array(a), dtype, a.shape)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("profile", ["compact", "random_access"])
def test_pack_roundtrip(tmp_path: Path, profile: str) -> None:
    eps = _episodes()
    manifest = pack(
        eps, tmp_path / "out", PackOptions(profile=profile, lowdim_chunk=16), name="synth"
    )
    assert manifest["num_episodes"] == 4
    assert (tmp_path / "out" / "norm_stats.json").exists()

    ds = GsxDataset(tmp_path / "out")
    assert ds.num_episodes == 4
    for i, src in enumerate(eps):
        got = ds.episode(i)
        assert got.task == src.task
        for name, s in src.streams.items():
            g = got.streams[name]
            np.testing.assert_array_equal(g.timestamps, s.timestamps)
            if s.kind.value == "camera":
                assert g.data.shape == s.data.shape
                assert psnr(g.data, s.data) > 30, name
            else:
                np.testing.assert_array_equal(g.data, s.data)  # bit-exact


def test_random_access_ranges(tmp_path: Path) -> None:
    eps = _episodes(2, frames=70)
    pack(eps, tmp_path / "o", PackOptions(profile="random_access", lowdim_chunk=8))
    ds = GsxDataset(tmp_path / "o")
    src = eps[1]
    np.testing.assert_array_equal(ds.read(1, "action", 5, 29), src.streams["action"].data[5:29])
    cam = "observation.images.cam1"
    frames = ds.read(1, cam, 13, 17)
    assert frames.shape == (4, 48, 64, 3)
    assert psnr(frames, src.streams[cam].data[13:17]) > 30
    idx = np.array([0, 3, 3, 60, 70])
    np.testing.assert_array_equal(
        ds.read_indices(1, "action", idx), src.streams["action"].data[idx]
    )


def test_shards_roll_over(tmp_path: Path) -> None:
    pack(_episodes(5), tmp_path / "o", PackOptions(shard_bytes=1))
    m = json.loads((tmp_path / "o" / "manifest.json").read_text())
    assert len(m["shards"]) == 5
    ds = GsxDataset(tmp_path / "o")
    np.testing.assert_array_equal(ds.read(4, "action"), _episodes(5)[4].streams["action"].data)


def test_odd_image_size(tmp_path: Path) -> None:
    ep = make_episode(0, num_frames=10, image_size=(31, 45))
    pack([ep], tmp_path / "o")
    got = GsxDataset(tmp_path / "o").read(0, "observation.images.cam0")
    assert got.shape == (10, 31, 45, 3)


def test_lossless_ffv1(tmp_path: Path) -> None:
    ep = make_episode(0, num_frames=12, image_size=(32, 32))
    pack([ep], tmp_path / "o", PackOptions(codec="ffv1"))
    got = GsxDataset(tmp_path / "o").read(0, "observation.images.cam0")
    np.testing.assert_array_equal(got, ep.streams["observation.images.cam0"].data)


def test_norm_stats(tmp_path: Path) -> None:
    eps = _episodes(3)
    pack(eps, tmp_path / "o")
    stats = json.loads((tmp_path / "o" / "norm_stats.json").read_text())
    allv = np.concatenate([e.streams["action"].data for e in eps]).astype(np.float64)
    assert stats["action"]["count"] == allv.shape[0]
    np.testing.assert_allclose(stats["action"]["mean"], allv.mean(0))
    np.testing.assert_allclose(stats["action"]["p99"], np.percentile(allv, 99, axis=0))
    assert "observation.images.cam0" not in stats


def test_dataset_pickles(tmp_path: Path) -> None:
    pack(_episodes(1), tmp_path / "o")
    ds = GsxDataset(tmp_path / "o")
    ds.read(0, "action")
    ds2 = pickle.loads(pickle.dumps(ds))
    np.testing.assert_array_equal(ds2.read(0, "action"), ds.read(0, "action"))


def test_bad_file(tmp_path: Path) -> None:
    from gripstream.format.shard import read_footer

    p = tmp_path / "x.gsx"
    p.write_bytes(b"nope" * 10)
    with pytest.raises(ValueError):
        read_footer(p)
