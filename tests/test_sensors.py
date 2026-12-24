"""Wrench, tactile and audio streams (format v5): codecs, pack/read, loader, readers."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.format import GsxDataset
from gripstream.format.shard import FORMAT_VERSION
from gripstream.format.writer import PackOptions, pack
from gripstream.schema import Episode, Stream, StreamKind
from gripstream.sensors import (
    audio_codec_for,
    decode_audio,
    encode_audio,
    encode_tactile,
    even_times,
    guess_sensor,
    pcm_to_float,
    per_step_sensor,
    run_times,
    stitch_windows,
    tactile_frame,
    tactile_pix_fmt,
    timestamp_runs,
)
from gripstream.testing import make_episode

pytest.importorskip("av")

RATE = 16000


def _sensor_episode(index: int = 0, seconds: float = 2.0) -> Episode:
    """Camera-free episode with every sensor kind; each sample encodes its own position or
    time, so the loader test can check which sample it got."""
    base = make_episode(index, num_frames=int(10 * seconds), fps=10.0, num_cameras=0)
    rng = np.random.default_rng(index)
    n_w = int(500 * seconds)
    t_w = np.arange(n_w) / 500.0
    wrench = rng.normal(0, 1, (n_w, 6))
    wrench[:, 0] = t_w  # column 0 is the reading's own time
    n_t = int(30 * seconds)
    t_t = np.arange(n_t) / 30.0
    tac_rgb = rng.integers(0, 256, (n_t, 12, 16, 3), dtype=np.uint8)
    tac_rgb[:, 0, 0, 0] = np.arange(n_t)  # frame index in the corner
    tac_16 = rng.integers(0, 65535, (n_t, 8, 8), dtype=np.uint16)
    tac_f = rng.normal(0, 1, (n_t, 4, 4)).astype(np.float32)
    n_a = int(RATE * seconds)
    audio = rng.integers(-20000, 20000, (n_a, 2), dtype=np.int16)
    audio[:, 1] = np.arange(n_a) % 30000  # channel 1 counts samples
    mic = rng.uniform(-1, 1, (int(8000 * seconds), 1)).astype(np.float32)
    streams = dict(base.streams)
    streams.update(
        {
            "observation.wrench.ft": Stream(
                "observation.wrench.ft", StreamKind.WRENCH, wrench, t_w
            ),
            "observation.tactile.gel": Stream(
                "observation.tactile.gel", StreamKind.TACTILE, tac_rgb, t_t
            ),
            "observation.tactile.taxels": Stream(
                "observation.tactile.taxels", StreamKind.TACTILE, tac_16, t_t.copy()
            ),
            "observation.tactile.raw": Stream(
                "observation.tactile.raw", StreamKind.TACTILE, tac_f, t_t.copy()
            ),
            "observation.audio.mic": Stream(
                "observation.audio.mic", StreamKind.AUDIO, audio, even_times(n_a, RATE, 0.0)
            ),
            "observation.audio.float": Stream(
                "observation.audio.float",
                StreamKind.AUDIO,
                mic,
                even_times(mic.shape[0], 8000.0, 0.01),
            ),
        }
    )
    return Episode(index=index, streams=streams, task="touch")


# -- helpers -----------------------------------------------------------------------------------


def test_timestamp_runs_roundtrip() -> None:
    a = even_times(1000, RATE, 0.25)
    b = even_times(500, RATE, 0.25 + 1200 / RATE)  # a gap of 200 samples
    ts = np.concatenate([a, b])
    runs = timestamp_runs(ts, RATE)
    assert runs is not None and runs.shape == (2, 2)
    np.testing.assert_array_equal(run_times(runs, RATE, ts.shape[0]), ts)
    jitter = ts + np.random.default_rng(0).normal(0, 1e-5, ts.shape)
    assert timestamp_runs(np.sort(jitter), RATE) is None


def test_timestamp_runs_of_a_long_uneven_clock() -> None:
    """One repeated sample puts the rest of the clock off the grid by a rounding error, which
    makes thousands of short runs: each used to be searched for in all of the rest."""
    n = 960_000  # 20 s at 48 kHz
    ts = even_times(n, 48000.0, 0.25)
    ts[1000] = ts[999]
    t = time.perf_counter()
    assert timestamp_runs(ts, 48000.0) is None  # stored as they are
    assert time.perf_counter() - t < 15  # about 0.1 s; it took 46 s
    part = ts[:20_000]
    runs = timestamp_runs(part, 48000.0, max_runs=len(part))
    assert runs is not None and runs.shape[0] > len(part) // 64
    np.testing.assert_array_equal(run_times(runs, 48000.0, len(part)), part)


def test_audio_codecs() -> None:
    rng = np.random.default_rng(0)
    pcm = rng.integers(-32768, 32767, (RATE, 2), dtype=np.int16)
    assert audio_codec_for(np.int16, "flac", RATE) == "flac"
    assert audio_codec_for(np.float32, "flac", RATE).startswith("zstd")
    with pytest.raises(ValueError, match="Opus"):
        audio_codec_for(np.int16, "opus", 44100)  # Opus has no 44.1 kHz
    data = encode_audio(pcm, RATE, "flac")
    assert data is not None  # white noise: FLAC cannot shrink it, but it must round-trip
    out = decode_audio(data, "flac", np.dtype(np.int16), 2, RATE, pcm.shape[0])
    np.testing.assert_array_equal(out, pcm)
    tone = (np.sin(2 * np.pi * 440 * np.arange(RATE) / RATE) * 10000).astype(np.int16)[:, None]
    lossy = encode_audio(tone, RATE, "opus")
    assert lossy is not None and len(lossy) < tone.nbytes / 2
    back = decode_audio(lossy, "opus", np.dtype(np.int16), 1, RATE, tone.shape[0])
    assert back.shape == tone.shape
    err = back.astype(np.float64) - tone
    snr = 10 * np.log10(np.mean(tone.astype(np.float64) ** 2) / np.mean(err[2000:] ** 2))
    assert snr > 20


@pytest.mark.parametrize(
    ("dtype", "shape", "fmt"),
    [
        (np.uint8, (12, 16, 3), "bgr0"),
        (np.uint8, (12, 16), "gray"),
        (np.uint16, (8, 8), "gray16le"),
        (np.float32, (4, 4), None),
    ],
)
def test_tactile_codec(dtype: type, shape: tuple[int, ...], fmt: str | None) -> None:
    assert tactile_pix_fmt(dtype, shape) == fmt
    if fmt is None:
        return
    info = np.iinfo(dtype)
    frames = np.random.default_rng(1).integers(0, info.max, (5, *shape), dtype=dtype)
    data = encode_tactile(frames, fmt, 30.0)
    import av

    from gripstream.video import split_packets

    extradata, packets = split_packets(data)
    codec = av.CodecContext.create("ffv1", "r")
    if extradata:
        codec.extradata = extradata
    codec.height, codec.width = shape[0], shape[1]  # FFV1 needs these to open
    got = [tactile_frame(fr, fmt, shape) for p in packets for fr in codec.decode(av.Packet(p))]
    np.testing.assert_array_equal(np.stack(got), frames)


def test_guess_and_stitch() -> None:
    assert guess_sensor("observation/digit_left", (240, 320, 3), True) is StreamKind.TACTILE
    assert guess_sensor("ee_forces_continuous", (50, 6), False) is StreamKind.WRENCH
    assert guess_sensor("robot0_ft", (6,), False) is StreamKind.WRENCH
    assert guess_sensor("mic", (44100,), False) is StreamKind.AUDIO
    assert guess_sensor("agentview_image", (84, 84, 3), True) is None
    assert guess_sensor("joint_pos", (6,), False) is None
    track = np.random.default_rng(2).normal(size=(5000, 1)).astype(np.float32)
    windows = np.stack([track[k * 300 : k * 300 + 1000] for k in range(14)])
    got, hop = stitch_windows(windows)
    assert hop == 300
    np.testing.assert_array_equal(got, track[: 1000 + 13 * 300])
    steps = np.arange(14) / 10.0
    audio, ts, meta = per_step_sensor(StreamKind.AUDIO, windows, steps, 0.1)
    assert meta["sample_rate"] == pytest.approx(3000.0)
    assert ts[999] == pytest.approx(0.0) and ts.shape[0] == audio.shape[0]
    forces = np.random.default_rng(3).normal(size=(14, 5, 6)).astype(np.float32)
    w, wt, _ = per_step_sensor(StreamKind.WRENCH, forces, steps, 0.1)
    assert w.shape == (70, 6) and wt[5] == pytest.approx(0.1)


# -- pack and read -----------------------------------------------------------------------------


def test_pack_read_bit_exact(tmp_path: Path) -> None:
    eps = [_sensor_episode(0), _sensor_episode(1, seconds=1.3)]
    man = pack(eps, tmp_path / "ds")
    assert man["version"] == FORMAT_VERSION >= 5
    streams = man["streams"]
    assert streams["observation.wrench.ft"]["names"][0] == "force.x"
    assert streams["observation.audio.mic"]["sample_rate"] == RATE
    ds = GsxDataset(tmp_path / "ds")
    for pos, src in enumerate(eps):
        for name, s in src.streams.items():
            got = ds.read(pos, name)
            np.testing.assert_array_equal(got, s.data, err_msg=name)
            assert got.dtype == s.data.dtype, name
            np.testing.assert_array_equal(ds.timestamps(pos, name), s.timestamps, err_msg=name)
        # partial reads cut across chunks
        a = src.streams["observation.audio.mic"].data
        np.testing.assert_array_equal(
            ds.read(pos, "observation.audio.mic", 15990, 16010), a[15990:16010]
        )
        idx = np.array([3, 1, 17])
        tac = src.streams["observation.tactile.taxels"].data
        np.testing.assert_array_equal(
            ds.read_indices(pos, "observation.tactile.taxels", idx), tac[idx]
        )
    ep = ds.episode(0)
    assert ep.metadata["sample_rates"]["observation.audio.mic"] == RATE
    footer = ds._episode_footer(0)["streams"]
    assert footer["observation.audio.mic"]["codec"] == "flac"
    assert footer["observation.tactile.gel"]["codec"] == "ffv1"
    assert footer["observation.tactile.raw"]["codec"] != "ffv1"


def test_pack_opus(tmp_path: Path) -> None:
    ep = _sensor_episode(0)
    pack([ep], tmp_path / "ds", PackOptions(audio_codec="opus"))
    ds = GsxDataset(tmp_path / "ds")
    assert ds._episode_footer(0)["streams"]["observation.audio.mic"]["codec"] == "opus"
    got = ds.read(0, "observation.audio.mic")
    assert got.shape == ep.streams["observation.audio.mic"].data.shape
    assert ds.manifest["pack"]["audio_codec"] == "opus"


# -- loader ------------------------------------------------------------------------------------


def test_loader_alignment(tmp_path: Path) -> None:
    from gripstream.loader import GsxFrameDataset

    pack([_sensor_episode(0)], tmp_path / "ds")
    fd = GsxFrameDataset(tmp_path / "ds", anchor="action", audio_window=0.05, image_dtype="uint8")
    seen = 0
    for i in range(len(fd)):
        item = fd[i]
        t = float(item["timestamp"])
        assert abs(float(item["observation.wrench.ft"][0]) - t) <= 1 / 500 + 1e-6
        tac = item["observation.tactile.gel"]  # chw uint8
        assert tac.dtype == np.uint8
        assert abs(int(tac[0, 0, 0]) / 30.0 - t) <= 1 / 30 + 1e-6
        audio = item["observation.audio.mic"]
        assert audio.shape == (800, 2) and audio.dtype == np.float32
        last = int(round(float(audio[-1, 1]) * 32768))
        want = round(t * RATE) % 30000  # channel 1 counts samples modulo 30000
        assert min(abs(last - want), 30000 - abs(last - want)) <= 1
        pad = item["observation.audio.mic_is_pad"]
        assert pad.shape == (800,)
        if i == 0:
            assert pad[:-1].all() and not pad[-1]
        seen += 1
    assert seen == 20


# -- readers -----------------------------------------------------------------------------------


def test_ros_sensors(tmp_path: Path) -> None:
    pytest.importorskip("rosbags")
    from gripstream.ingest.ros import ROSReader
    from gripstream.testing.ros_fake import AUDIO_RATE, fake_sensor_data, write_fake_rosbag

    p = write_fake_rosbag(tmp_path / "bag", "mcap", sensors=True)
    ep = ROSReader(p).read_episode(0)
    exp = fake_sensor_data()
    w = ep.streams["observation.wrench.ft_sensor"]
    assert w.kind is StreamKind.WRENCH
    np.testing.assert_array_equal(w.data, exp["wrench"].astype(np.float32))
    t = ep.streams["observation.tactile.gelsight"]
    assert t.kind is StreamKind.TACTILE
    np.testing.assert_array_equal(t.data, exp["tactile"])
    a = ep.streams["observation.audio.audio"]
    np.testing.assert_array_equal(a.data, exp["audio"])
    assert a.rate_hz == pytest.approx(AUDIO_RATE)
    assert ep.metadata["sample_rates"]["observation.audio.audio"] == AUDIO_RATE
    pack([ep], tmp_path / "ds")
    ds = GsxDataset(tmp_path / "ds")
    for name in ("observation.wrench.ft_sensor", "observation.tactile.gelsight"):
        np.testing.assert_array_equal(ds.read(0, name), ep.streams[name].data)
    np.testing.assert_array_equal(ds.read(0, "observation.audio.audio"), exp["audio"])
    np.testing.assert_array_equal(ds.timestamps(0, "observation.audio.audio"), a.timestamps)


def test_rlds_sensors(tmp_path: Path) -> None:
    from gripstream.ingest.rlds import RLDSReader
    from gripstream.testing.rlds_fake import fake_rlds_sensors, write_fake_rlds

    root = write_fake_rlds(tmp_path, num_episodes=2, sensors=True)
    r = RLDSReader(root, fps=10.0)
    ep = r.read_episode(1)
    n = ep.streams["action"].num_samples
    exp = fake_rlds_sensors(1, n)
    w = ep.streams["observation.wrench.ee_forces_continuous"]
    np.testing.assert_array_equal(w.data, exp["wrench"].reshape(-1, 6))
    assert w.rate_hz == pytest.approx(50.0)
    np.testing.assert_array_equal(ep.streams["observation.tactile.digit_left"].data, exp["tactile"])
    a = ep.streams["observation.audio.mic"]
    np.testing.assert_array_equal(a.data[:, 0], exp["audio"])
    assert ep.metadata["sample_rates"]["observation.audio.mic"] == pytest.approx(4000.0)


def test_hdf5_sensors(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    from gripstream.ingest.hdf5 import HDF5Mapping, HDF5Reader

    rng = np.random.default_rng(4)
    p = tmp_path / "demo.hdf5"
    n = 12
    forces = rng.normal(size=(n, 6)).astype(np.float32)
    tactile = rng.integers(0, 256, (n, 12, 16, 3), dtype=np.uint8)
    with h5py.File(p, "w") as f:
        g = f.create_group("data/demo_0")
        g.create_dataset("actions", data=np.zeros((n, 7), dtype=np.float32))
        obs = g.create_group("obs")
        obs.create_dataset("robot0_eef_force_torque", data=forces)
        obs.create_dataset("gelsight_left", data=tactile)
        f["data"].attrs["env_args"] = json.dumps({"env_name": "Touch"})
        r2 = f.create_group("runs/ep0")
        r2.create_dataset("mic", data=rng.integers(-3000, 3000, 8000, dtype=np.int16))
        r2.create_dataset("cmd", data=np.zeros((10, 2)))
    ep = HDF5Reader(p, fps=10.0).read_episode(0)
    np.testing.assert_array_equal(
        ep.streams["observation.wrench.robot0_eef_force_torque"].data, forces
    )
    np.testing.assert_array_equal(ep.streams["observation.tactile.gelsight_left"].data, tactile)
    mapping = HDF5Mapping.from_dict(
        {
            "episodes": "runs",
            "fps": 10,
            "streams": {
                "action": {"path": "cmd", "kind": "action"},
                "observation.audio.mic": {"path": "mic", "kind": "audio", "sample_rate": 8000},
            },
        }
    )
    ep2 = HDF5Reader(p, mapping=mapping).read_episode(0)
    mic = ep2.streams["observation.audio.mic"]
    assert mic.data.shape == (8000, 1) and mic.data.dtype == np.int16
    assert mic.rate_hz == pytest.approx(8000.0)
    assert ep2.metadata["sample_rates"]["observation.audio.mic"] == 8000.0


def test_zarr_sensors(tmp_path: Path) -> None:
    pytest.importorskip("zarr")
    from gripstream.ingest.zarr import ZarrReader
    from gripstream.testing.zarr_fake import write_fake_zarr

    rng = np.random.default_rng(5)
    rows = 12 + 13 + 14
    forces = rng.normal(size=(rows, 6)).astype(np.float32)
    tactile = rng.integers(0, 256, (rows, 12, 16, 3), dtype=np.uint8)
    p = write_fake_zarr(tmp_path / "t.zarr", extra={"ft_wrench": forces, "tactile_img": tactile})
    r = ZarrReader(p, fps=10.0)
    ep = r.read_episode(1)
    np.testing.assert_array_equal(ep.streams["observation.wrench.ft_wrench"].data, forces[12:25])
    np.testing.assert_array_equal(
        ep.streams["observation.tactile.tactile_img"].data, tactile[12:25]
    )


# -- dashboard ---------------------------------------------------------------------------------


def test_review_sensors(tmp_path: Path) -> None:
    from gripstream.review.server import ReviewApp

    pack([_sensor_episode(0)], tmp_path / "ds")
    app = ReviewApp([tmp_path / "ds"], cache_dir=tmp_path / "cache")
    ds_id = next(iter(app.datasets))
    ep = app.dataset(ds_id).episode(0)
    assert "observation.wrench.ft" in ep["lowdim"]
    assert ep["cameras"]["observation.tactile.gel"]["kind"] == "tactile"
    assert "observation.audio.mic" not in ep["lowdim"]
    au = ep["audio"]["observation.audio.mic"]
    assert au["sample_rate"] == RATE and au["channels"] == 2 and au["bins"] == 2000
    wav = app.audio_path(ds_id, 0, "observation.audio.mic")
    import wave

    with wave.open(str(wav)) as w:
        assert w.getframerate() == RATE and w.getnchannels() == 2 and w.getnframes() == 2 * RATE
        got = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").reshape(-1, 2)
    np.testing.assert_array_equal(got, _sensor_episode(0).streams["observation.audio.mic"].data)
    for cam in ("observation.tactile.gel", "observation.tactile.taxels", "observation.tactile.raw"):
        mp4 = app.video_path(ds_id, 0, cam)
        assert mp4.stat().st_size > 0


# -- dataset tools and deploy ------------------------------------------------------------------


def test_tools_keep_frame_lengths_and_wrench_stats(tmp_path: Path) -> None:
    from gripstream.loader import GsxFrameDataset
    from gripstream.tools import subset

    pack([_sensor_episode(0), _sensor_episode(1)], tmp_path / "ds")
    subset(tmp_path / "ds", tmp_path / "sub", [1, 0])
    src, sub = GsxDataset(tmp_path / "ds"), GsxDataset(tmp_path / "sub")
    # an episode's length counts frames, not PCM samples, as `pack` writes it
    assert [e["length"] for e in sub.episodes] == [e["length"] for e in reversed(src.episodes)]
    assert len(GsxFrameDataset(tmp_path / "sub")) == len(GsxFrameDataset(tmp_path / "ds"))
    assert set(sub.norm_stats) == set(src.norm_stats)
    assert "observation.wrench.ft" in sub.norm_stats


@pytest.mark.parametrize("start", [None, 0.53])
def test_apply_edits_cuts_sensor_streams(tmp_path: Path, start: float | None) -> None:
    from gripstream.edits import Edits, EpisodeEdits
    from gripstream.tools import apply_edits

    pack([_sensor_episode(0)], tmp_path / "ds")
    Edits(tmp_path / "ds").set(0, EpisodeEdits(start=start, end=1.47))
    apply_edits(tmp_path / "ds", tmp_path / "out")
    src, out = GsxDataset(tmp_path / "ds"), GsxDataset(tmp_path / "out")
    lo_t = -1.0 if start is None else start
    for name in src.stream_names:
        ts = src.timestamps(0, name)
        keep = np.flatnonzero((ts >= lo_t) & (ts < 1.47))
        np.testing.assert_array_equal(out.timestamps(0, name), ts[keep], err_msg=name)
        np.testing.assert_array_equal(
            out.read(0, name), src.read(0, name, int(keep[0]), int(keep[-1]) + 1), err_msg=name
        )
    footer = out._episode_footer(0)["streams"]
    assert footer["observation.tactile.gel"]["codec"] == "ffv1"
    assert footer["observation.audio.mic"]["codec"] == "flac"
    if start is None:  # still evenly spaced from the first sample: stored as runs again
        assert footer["observation.audio.mic"]["timestamp_runs"] == 1


@pytest.mark.parametrize("image_dtype", [None, "float"])
@pytest.mark.parametrize("layout", ["chw", "hwc"])
def test_deploy_tactile_matches_loader(
    tmp_path: Path, image_dtype: str | None, layout: str
) -> None:
    from gripstream.deploy import Preprocessor
    from gripstream.deploy.preprocess import replay_inputs
    from gripstream.loader import GsxFrameDataset

    pack([_sensor_episode(0)], tmp_path / "ds")
    with pytest.raises(NotImplementedError, match="audio"):
        Preprocessor.from_dataset(tmp_path / "ds")
    g = GsxDataset(tmp_path / "ds")
    streams = [s for s in g.stream_names if "audio" not in s]
    fd = GsxFrameDataset(
        tmp_path / "ds",
        streams=streams,
        anchor="action",
        image_dtype=image_dtype,
        image_layout=layout,
    )
    pre = Preprocessor.from_loader(fd)
    ep = {n: (g.timestamps(0, n), g.read(0, n)) for n in streams if n != "action"}
    got = replay_inputs(pre, ep)
    spec = pre.input_spec(batch=None)
    for i in (0, 7, len(fd) - 1):
        want = fd[i]
        for k in ep:
            assert spec[k] == (got[i][k].shape, str(got[i][k].dtype)), k
            assert got[i][k].dtype == want[k].dtype, k
            np.testing.assert_array_equal(got[i][k], want[k], err_msg=k)


def test_lerobot_export_and_adapter_leave_out_audio(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    from types import SimpleNamespace

    from gripstream.export import export_lerobot
    from gripstream.integrations.lerobot import LeRobotAdapter

    ep = _sensor_episode(0)
    skipped: list[str] = []
    info = export_lerobot([ep], tmp_path / "lr", skipped=skipped)
    audio = ["observation.audio.mic", "observation.audio.float"]
    assert skipped == audio  # one PCM sample per frame would be meaningless
    assert not set(audio) & set(info["features"])
    pack([ep], tmp_path / "gsx")
    ad = LeRobotAdapter(tmp_path / "gsx")
    assert sorted(ad.specs) == ["action", "observation.state", "observation.wrench.ft"]
    # a policy with observation history (as diffusion): no audio in delta_timestamps
    cfg = SimpleNamespace(
        observation_delta_indices=[-1, 0],
        action_delta_indices=list(range(4)),
        reward_delta_indices=None,
    )
    item = ad.dataset(cfg)[3]
    assert tuple(item["observation.wrench.ft"].shape) == (2, 6)
    assert not any(k.startswith(("observation.audio", "observation.tactile")) for k in item)


def test_unsigned_audio_is_silent_in_the_middle_of_its_range(tmp_path: Path) -> None:
    """8-bit PCM holds silence as 128: loader, dashboard and playback agree on it."""
    import wave

    from gripstream.loader.frames import GsxFrameDataset
    from gripstream.review.server import ReviewApp

    name, rate = "observation.audio.mic", 8000
    pcm = np.full((rate, 1), 128, np.uint8)
    pcm[4000:4100], pcm[4100:4200] = 255, 0  # the loudest it gets, up and down
    ep = make_episode(0, num_frames=10, fps=10.0, num_cameras=0)
    times = even_times(rate, rate, 0.0)
    ep.streams[name] = Stream(name, StreamKind.AUDIO, pcm, times)
    pack([ep], tmp_path / "ds")

    ds = GsxFrameDataset(tmp_path / "ds", audio_window=0.2)
    first, middle = ds[0], ds[6]  # the windows that end at 0 s and at 0.6 s
    assert not first[name].any() and first[f"{name}_is_pad"][:-1].all()
    got = middle[name][:, 0]
    assert got.dtype == np.float32 and got.min() == -1.0 and got.max() == np.float32(127 / 128)
    assert np.count_nonzero(got) == 200

    app = ReviewApp([tmp_path / "ds"], cache_dir=tmp_path / "cache")
    ds_id = next(iter(app.datasets))
    with wave.open(str(app.audio_path(ds_id, 0, name))) as w:
        heard = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    assert not heard[:4000].any() and heard[4000] > 32000 and heard[4100] == -32767


def test_pcm_to_float_keeps_silence_and_range() -> None:
    for dt in (np.int8, np.int16, np.int32):
        info = np.iinfo(dt)
        got = pcm_to_float(np.array([info.min, 0, info.max], dt))
        np.testing.assert_allclose(got, [-1.0, 0.0, 1.0], atol=0.01)
        assert got.dtype == np.float32 and got[1] == 0
    for dt in (np.uint8, np.uint16, np.uint32):
        info = np.iinfo(dt)
        got = pcm_to_float(np.array([0, info.max // 2 + 1, info.max], dt))
        np.testing.assert_allclose(got, [-1.0, 0.0, 1.0], atol=0.01)
        assert got.dtype == np.float32 and got[1] == 0
    x = np.array([-0.5, 0.25], np.float64)
    np.testing.assert_array_equal(pcm_to_float(x), x.astype(np.float32))
    pcm = np.random.default_rng(0).integers(-32768, 32768, 1000, dtype=np.int16)
    np.testing.assert_array_equal(np.rint(pcm_to_float(pcm) * 32768), pcm)


# -- quality checks ----------------------------------------------------------------------------


def _long_sensors(index: int = 0) -> Episode:
    """20 s of a tactile camera, float taxels and 48 kHz audio, 28 MB in all."""
    ep = make_episode(index, num_frames=200, fps=10.0, num_cameras=0)
    t = np.arange(200) / 10.0
    rng = np.random.default_rng(index)
    gel = rng.integers(0, 256, (200, 120, 160, 3), dtype=np.uint8)
    taxels = rng.normal(size=(200, 32, 32)).astype(np.float32)
    n = 20 * 48000
    mic = rng.normal(0, 0.1, (n, 2)).astype(np.float32)
    half = even_times(n // 2, 48000.0, 0.25)
    clock = np.concatenate([half, even_times(n // 2, 48000.0, 0.25 + 10.4)])  # a gap of 0.4 s
    clock[1000] = clock[999]  # and two samples at one time
    taxels[50:53, 3, 3] = np.nan
    mic[70_000:70_010, 1] = np.inf
    for name, kind, data, times in (
        ("observation.tactile.gel", StreamKind.TACTILE, gel, t),
        ("observation.tactile.taxels", StreamKind.TACTILE, taxels, t.copy()),
        ("observation.audio.mic", StreamKind.AUDIO, mic, clock),
    ):
        ep.streams[name] = Stream(name, kind, data, times)
    return ep


def test_quality_signals_of_sensors_stay_small(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A recorder keeps the signals of every episode of a session: tactile frames and audio must
    not be among them, and what the checks find in those streams stays the same."""
    import pickle

    from gripstream.quality import QualityCollector
    from gripstream.quality import signals as signals_module

    ep = _long_sensors()
    pack([ep], tmp_path / "ds", PackOptions(codec="ffv1"))
    raw = sum(s.data.nbytes + s.timestamps.nbytes for s in ep.streams.values())
    kept, stored, full = (QualityCollector() for _ in range(3))
    kept.add(ep)
    stored.add_signals(signals_module.from_gsx(GsxDataset(tmp_path / "ds"), 0))
    assert raw > 20e6
    for collector in (kept, stored):
        (sig,) = collector.signals
        assert len(pickle.dumps(sig)) < 1.2e6  # mostly the masks of the samples with NaN
        assert set(sig.lowdim) == {"observation.state", "action"}
        assert sig.length == 200  # frames, as in the manifest, and not PCM samples
        assert sig.duration_s == ep.duration_s
        times = sig.timestamps["observation.audio.mic"]
        np.testing.assert_allclose(
            times, ep.streams["observation.audio.mic"].timestamps, rtol=0, atol=1e-7
        )

    with monkeypatch.context() as patch:  # every timestamp, as they were kept before
        patch.setattr(signals_module._Runs, "of", classmethod(lambda cls, ts: None))
        full.add(ep)
        assert full.signals[0].timestamps.samples("observation.audio.mic") == 960_000

    def flags(collector: QualityCollector) -> list[tuple[str, str | None, str, float | None]]:
        (result,) = collector.results()
        return [
            (f.check, f.stream, f.message, None if f.t_start is None else round(f.t_start, 6))
            for f in result.flags
        ]

    found = flags(kept)
    assert found == flags(stored) == flags(full)
    by_stream = {(check, stream): message for check, stream, message, _ in found}
    assert "3 samples" in by_stream["non_finite", "observation.tactile.taxels"]
    assert "10 samples" in by_stream["non_finite", "observation.audio.mic"]
    assert "0.400 s gap" in by_stream["timestamp_gap", "observation.audio.mic"]
    assert "1 repeated" in by_stream["irregular_timestamps", "observation.audio.mic"]


def test_audio_alone_has_a_length() -> None:
    from gripstream.quality.signals import from_episode

    mic = _sensor_episode().streams["observation.audio.mic"]
    assert from_episode(Episode(0, {mic.name: mic}), 0).length == mic.num_samples


# -- a sample rate per episode -------------------------------------------------------------------

MIC = "observation.audio.mic"


def _tone_episode(index: int, rate: int, hz: float = 440.0) -> Episode:
    """2 s of a tone that a microphone recorded at `rate`."""
    ep = make_episode(index, num_frames=20, fps=10.0, num_cameras=0)
    t = even_times(2 * rate, float(rate))
    pcm = np.round(8192 * np.sin(2 * np.pi * hz * t)).astype(np.int16)[:, None]
    ep.streams[MIC] = Stream(MIC, StreamKind.AUDIO, pcm, t)
    ep.metadata["sample_rates"] = {MIC: float(rate)}
    return ep


def _check_tone(root: Path, rates: tuple[int, ...], window_rate: int, **kwargs: Any) -> None:
    """Every episode's window has the tone at its own pitch, and ends at the frame's time."""
    from gripstream.loader import GsxFrameDataset

    ds = GsxFrameDataset(root, audio_window=0.5, **kwargs)
    n = window_rate // 2
    before_end = np.arange(n - 1, -1, -1) / window_rate
    for k in range(len(rates)):
        item = ds[20 * k + 15]  # 1.5 s into the episode
        want = 0.25 * np.sin(2 * np.pi * 440 * (1.5 - before_end))
        assert item[MIC].shape == (n, 1) and item[MIC].dtype == np.float32
        assert not item[f"{MIC}_is_pad"].any()
        away = np.abs(item[MIC][:, 0] - want)
        assert away.max() < 0.01 and away[: -n // 100].max() < 1e-4
        early = ds[20 * k + 1]  # 0.1 s: what is before the recording is silence
        pad = early[f"{MIC}_is_pad"]
        assert pad.sum() == n - 1 - window_rate // 10 and not pad[-1]
        assert not early[MIC][pad].any() and np.abs(early[MIC][~pad]).max() > 0.24


@pytest.mark.parametrize("rates", [(16000, 48000), (48000, 16000), (44100, 8000)])
@pytest.mark.parametrize("how", ["pack", "append", "merge"])
def test_audio_at_two_rates_keeps_its_pitch(
    how: str, rates: tuple[int, int], tmp_path: Path
) -> None:
    from gripstream.edits import Edits, EpisodeEdits
    from gripstream.format.writer import DatasetWriter
    from gripstream.loader import GsxFrameDataset
    from gripstream.tools import apply_edits, merge, subset

    eps = [_tone_episode(i, r) for i, r in enumerate(rates)]
    root = tmp_path / "both"
    if how == "pack":
        pack(eps, root)
    elif how == "append":
        pack(eps[:1], root)
        with DatasetWriter.resume(root) as w:
            w.add(eps[1])
    else:
        for i in (0, 1):
            pack([eps[i]], tmp_path / str(i))
        merge([tmp_path / "0", tmp_path / "1"], root)
    _check_tone(root, rates, window_rate=rates[0])
    ds = GsxDataset(root)
    assert ds.manifest["streams"][MIC]["sample_rate"] == rates[0]
    for i, rate in enumerate(rates):
        assert ds.sample_rate(i, MIC) == rate
        stored = ds._episode_footer(i)["streams"][MIC]
        assert (stored["codec"], stored["sample_rate"], stored["timestamp_runs"]) == (
            "flac",
            rate,
            1,
        )
        assert ds.episode(i).metadata["sample_rates"] == {MIC: rate}
        np.testing.assert_array_equal(ds.read(i, MIC), eps[i].streams[MIC].data)
    # a copy that starts with the second episode has windows at its rate
    subset(root, tmp_path / "second", [1])
    _check_tone(tmp_path / "second", rates[1:], window_rate=rates[1])
    # a window does not reach over a cut into what was before
    Edits.load(root).set(1, EpisodeEdits(splits=[1.0]))
    apply_edits(root, tmp_path / "edited")
    for path in (root, tmp_path / "edited"):
        pieces = GsxFrameDataset(path, audio_window=0.5)
        assert len(pieces) == 40
        assert pieces[30][f"{MIC}_is_pad"].sum() == rates[0] // 2 - 1  # 1.0 s, the first frame


def test_audio_rates_of_older_datasets_come_from_the_timestamps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """0.5.1 wrote the rate of the first episode into the footers of all."""
    import io
    import wave

    from gripstream.format.writer import DatasetWriter
    from gripstream.review.server import ReviewApp

    rates = (16000, 48000)
    monkeypatch.setattr(
        DatasetWriter, "_audio_rate", lambda self, ep, name: self._streams[name]["sample_rate"]
    )
    pack([_tone_episode(i, r) for i, r in enumerate(rates)], tmp_path / "old")
    ds = GsxDataset(tmp_path / "old")
    footers = [ds._episode_footer(i)["streams"][MIC] for i in (0, 1)]
    assert [f["sample_rate"] for f in footers] == [16000, 16000]
    assert "timestamp_runs" not in footers[1]
    assert [ds.sample_rate(i, MIC) for i in (0, 1)] == [16000, 48000]
    _check_tone(tmp_path / "old", rates, window_rate=16000)
    app = ReviewApp([tmp_path / "old"], cache_dir=tmp_path / "cache")
    (shown,) = app.datasets.values()
    for i, rate in enumerate(rates):  # and the dashboard plays each at its own speed
        with wave.open(io.BytesIO(shown.audio_wav(i, MIC))) as w:
            assert (w.getframerate(), w.getnframes()) == (rate, 2 * rate)
    app.close()


def test_tones_the_window_cannot_hold_disappear(tmp_path: Path) -> None:
    from gripstream.loader import GsxFrameDataset

    pack([_tone_episode(0, 16000), _tone_episode(1, 48000, hz=11000.0)], tmp_path / "ds")
    ds = GsxFrameDataset(tmp_path / "ds", audio_window=0.5)
    assert np.abs(ds[35][MIC][:-40]).max() < 1e-4  # taking every third sample gives 5 kHz
    assert np.abs(ds[15][MIC]).max() > 0.24


def test_an_odd_audio_rate_does_not_stop_a_pack(tmp_path: Path) -> None:
    """Readers work out the rate of per-step audio from its samples, and are wrong about silence:
    such an episode is stored with a codec that takes its rate."""
    silence = _tone_episode(1, 48000)
    s = silence.streams[MIC]
    n = 60 * 48000 // 40  # 2 s at 1.44 MHz would be large: a twentieth of that is enough
    s.data, s.timestamps = np.zeros((n, 1), np.int16), even_times(n, 1_440_000.0)
    silence.metadata["sample_rates"] = {MIC: 1_440_000.0}
    assert encode_audio(s.data[:4000], 1_440_000.0, "flac") is None
    for codec, want in (("flac", "zstd-shuffle"), ("opus", "zstd-shuffle")):
        root = tmp_path / codec
        pack(
            [_tone_episode(0, 48000), silence, _tone_episode(2, 44100)],
            root,
            PackOptions(audio_codec=codec),
        )
        ds = GsxDataset(root)
        assert [ds._stream(i, MIC).codec for i in range(3)] == [codec, want, "flac"]
        np.testing.assert_array_equal(ds.read(1, MIC), s.data)
        assert ds.sample_rate(1, MIC) == 1_440_000.0
    with pytest.raises(ValueError, match="Opus takes"):  # the first episode says so at once
        pack([_tone_episode(0, 44100)], tmp_path / "x", PackOptions(audio_codec="opus"))
