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


def test_norm_stats_leave_out_non_finite_values() -> None:
    from gripstream.stats import StatsAccumulator

    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3)).astype(np.float32)
    bad = x.copy()
    bad[5, 0], bad[9, 0], bad[:, 2] = np.inf, np.nan, np.nan
    acc = StatsAccumulator()
    acc.add_array("a", bad)
    s = acc.compute()["a"]
    assert s["count"] == 200
    good = x[:, 0][np.isfinite(bad[:, 0])].astype(np.float64)
    np.testing.assert_allclose(s["mean"][:2], [good.mean(), x[:, 1].astype(np.float64).mean()])
    np.testing.assert_allclose(s["std"][0], good.std())
    np.testing.assert_allclose([s["p01"][0], s["p99"][0]], np.percentile(good, [1, 99]))
    assert [s[k][2] for k in ("mean", "std", "min", "max", "p01", "p99")] == [0.0] * 6
    assert all(np.isfinite(s[k]).all() for k in ("mean", "std", "min", "max", "p01", "p99"))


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


@pytest.mark.parametrize("codec", ["h264", "ffv1"])
def test_packet_chunk_partial_decode(codec: str) -> None:
    from gripstream.video import PacketDecoder, encode_packets

    frames = (
        make_episode(0, num_frames=20, image_size=(32, 48)).streams["observation.images.cam0"].data
    )
    chunk = encode_packets(frames, 10.0, codec=codec, gop=20)
    dec = PacketDecoder()
    full = dec.decode(chunk, codec, (32, 48))
    assert len(full) == 20
    first = dec.decode(chunk, codec, (32, 48), count=7)  # same decoder, reused after a flush
    assert len(first) == 7
    for a, b in zip(first, full[:7], strict=True):
        np.testing.assert_array_equal(a.to_ndarray(format="rgb24"), b.to_ndarray(format="rgb24"))
    got = np.stack([f.to_ndarray(format="rgb24") for f in full])
    if codec == "ffv1":
        np.testing.assert_array_equal(got, frames)
    else:
        assert psnr(got, frames) > 30


def test_reads_v0_mp4_chunks(tmp_path: Path) -> None:
    """Datasets packed before v1 (one MP4 per camera chunk) still read."""
    import msgpack

    from gripstream.format.shard import _HEADER, _TRAILER, MAGIC
    from gripstream.video import PacketDecoder, encode_frames

    ep = make_episode(0, num_frames=30, image_size=(32, 48))
    pack([ep], tmp_path / "o", PackOptions(profile="random_access"))
    shard = tmp_path / "o" / "shards" / "shard-00000.gsx"
    raw = shard.read_bytes()
    off, ln, _ = _TRAILER.unpack(raw[-_TRAILER.size :])
    footer = msgpack.unpackb(raw[off : off + ln], raw=False)
    out = bytearray(_HEADER.pack(MAGIC, 0, 0, 0))
    dec = PacketDecoder()
    for e in footer["episodes"]:
        for s in e["streams"].values():
            ts = s["timestamps"]
            s["timestamps"] = [len(out), ts[1]]
            out += raw[ts[0] : ts[0] + ts[1]]
            camera = s.pop("container", None) == "packets"
            new_chunks = []
            for c_off, c_len, start, count in s["chunks"]:
                data = raw[c_off : c_off + c_len]
                if camera:
                    frames = dec.decode(data, s["codec"], (32, 48))
                    rgb = np.stack([f.to_ndarray(format="rgb24") for f in frames])
                    data = encode_frames(rgb, 10.0, gop=count)
                new_chunks.append([len(out), len(data), start, count])
                out += data
            s["chunks"] = new_chunks
    footer["version"] = 0
    packed = msgpack.packb(footer, use_bin_type=True)
    foot_off = len(out)
    out += packed + _TRAILER.pack(foot_off, len(packed), MAGIC)
    shard.write_bytes(bytes(out))

    ds = GsxDataset(tmp_path / "o")
    assert "container" not in ds._episode_footer(0)["streams"]["observation.images.cam0"]
    cam = ds.read(0, "observation.images.cam0", 3, 12)
    assert psnr(cam, ep.streams["observation.images.cam0"].data[3:12]) > 28
    np.testing.assert_array_equal(ds.read(0, "action"), ep.streams["action"].data)


def test_default_pack_is_av1_short_gop(tmp_path: Path) -> None:
    """M51: new packs store cameras as AV1 with a 1 s GOP; H.264 keeps its old defaults,
    and appending to an older H.264 dataset keeps H.264."""
    from gripstream.format.writer import DEFAULT_CRF, options_from_manifest

    opts = PackOptions()
    assert (opts.codec, opts.profile, opts.crf) == ("av1", "balanced", DEFAULT_CRF["av1"])
    h264 = PackOptions(codec="h264")
    assert (h264.profile, h264.crf) == ("compact", 23)
    assert PackOptions(codec="av1", profile="compact", crf=30).crf == 30

    eps = [make_episode(i, num_frames=30, fps=10.0, image_size=(32, 48)) for i in range(2)]
    m = pack(eps, tmp_path / "av1")
    assert m["pack"]["codec"] == "av1" and m["pack"]["gop_seconds"] == 1.0
    ds = GsxDataset(tmp_path / "av1")
    cam = "observation.images.cam0"
    assert psnr(ds.read(1, cam), eps[1].streams[cam].data) > 30
    old = pack(eps, tmp_path / "h264", PackOptions(codec="h264"))
    again = options_from_manifest(old)
    assert (again.codec, again.profile, again.crf) == ("h264", "compact", 23)
    legacy = options_from_manifest({"pack": {}})  # datasets from before the pack record
    assert legacy.codec == "h264"


def test_delta_coded_arrays_round_trip_bit_exact() -> None:
    from gripstream.format.codecs import DELTA_MAGIC

    rng = np.random.default_rng(3)
    smooth = np.cumsum(rng.normal(size=(800, 7)), axis=0).astype(np.float32)
    cases = [
        smooth,
        np.arange(600, dtype=np.float64) / 30.0,
        rng.random(300) > 0.7,
        rng.integers(-5, 5, size=(40, 2, 3)).astype(np.int16),
        np.array([np.nan, -0.0, np.inf, 1e-45], dtype=np.float32),
        rng.normal(size=(9,)),
        np.zeros((0, 4), np.float32),
    ]
    for a in cases:
        data = encode_array(a)
        b = decode_array(data, str(a.dtype), a.shape)
        assert b.shape == a.shape and b.dtype == a.dtype
        assert b.tobytes() == a.tobytes()
        if a.ndim == 1:
            assert decode_array(data, str(a.dtype), (-1,)).tobytes() == a.tobytes()
    assert encode_array(smooth)[:4] == DELTA_MAGIC  # smooth signals pick the delta layout


def test_bitshuffle_layout_follows_the_spec() -> None:
    """Mode 2 segments lay bits out as docs/FORMAT.md says: numpy's packbits formula."""
    from gripstream.format.codecs import _bitshuffle, _unbitshuffle

    rng = np.random.default_rng(5)
    for n in (1, 7, 8, 9, 65):
        for k in (1, 2, 4, 8):
            b = rng.integers(0, 256, n * k, dtype=np.uint8)
            spec = np.packbits(np.unpackbits(b.reshape(n, k), axis=1).T, axis=1).tobytes()
            assert _bitshuffle(b, k) == spec
            back = _unbitshuffle(np.frombuffer(spec, np.uint8), k, n)
            assert back.tobytes() == b.tobytes()


def test_plain_shuffle_segments_still_read() -> None:
    import zstandard

    a = np.linspace(0, 1, 50, dtype=np.float32).reshape(25, 2)
    legacy = zstandard.ZstdCompressor().compress(a.view(np.uint8).reshape(-1, 4).T.tobytes())
    assert np.array_equal(decode_array(legacy, "float32", (25, 2)), a)


def test_identical_timestamps_share_a_segment(tmp_path: Path) -> None:
    eps = [make_episode(0, num_frames=20)]
    pack(eps, tmp_path / "ds", PackOptions(codec="ffv1"))
    ds = GsxDataset(tmp_path / "ds")
    spans = {tuple(ds._stream(0, n).timestamps) for n in ds.stream_names}
    assert len(spans) < len(ds.stream_names)
    for n in ds.stream_names:
        assert np.array_equal(ds.timestamps(0, n), eps[0].streams[n].timestamps)


@pytest.mark.parametrize("access", ["cache", "cursor"])
@pytest.mark.parametrize("codec", ["h264", "ffv1"])
def test_gather_frames_in_any_order(tmp_path: Path, codec: str, access: str) -> None:
    ep = make_episode(0, num_frames=30, fps=10.0, image_size=(33, 48))  # odd: padded on disk
    pack([ep], tmp_path / "o", PackOptions(codec=codec, profile="random_access"))
    cam = "observation.images.cam0"
    whole = GsxDataset(tmp_path / "o")
    ds = GsxDataset(tmp_path / "o")
    ds.set_video_access(access, keep=8)
    for want in ([7], [7, 7, 7], [4, 5, 4, 6], [12, 3, 29, 3, 12], [0, 0, 1]):
        idx = np.asarray(want, dtype=np.int64)
        got = ds.read_indices(0, cam, idx)
        assert got.shape == (len(want), 33, 48, 3) and got.dtype == np.uint8
        np.testing.assert_array_equal(got, whole.read(0, cam)[idx])
        got = ds.read_indices(0, cam, idx, yuv=True)
        np.testing.assert_array_equal(got, whole.read(0, cam, yuv=True)[idx])
    assert ds.read_indices(0, cam, np.zeros(0, np.int64)).shape == (0, 33, 48, 3)
    for bad in ([30], [-1, 2]):
        with pytest.raises(IndexError):
            ds.read_indices(0, cam, np.asarray(bad, dtype=np.int64))
