"""Hardware video (M31): access unit splitting, encoder choice, GStreamer sessions, live recording.

The GStreamer tests run the same pipelines as on a Jetson with GStreamer's own software
plugins (the "software" profile: x264enc, x265enc, avdec); they are skipped where GStreamer
or those plugins are missing. NVIDIA's plugins only exist on the board, where
`benchmarks/jetson_video_check.py` runs the "jetson" profile.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("av")

from gripstream import hwvideo  # noqa: E402
from gripstream.format import GsxDataset, PackOptions  # noqa: E402
from gripstream.hwvideo import (  # noqa: E402
    AccessUnitSplitter,
    EncodedFrames,
    HwEncoder,
    HwVideoError,
    chunk_units,
    decode_units,
    encode_chunks,
    hw_support,
    i420_to_rgb,
    is_keyframe,
    resolve_encoder,
    rgb_to_i420,
    split_access_units,
)
from gripstream.video import (  # noqa: E402
    PacketDecoder,
    encode_packets,
    psnr,
    split_packets,
    to_rgb,
)


def moving(frames: int = 40, h: int = 96, w: int = 128, seed: int = 0) -> np.ndarray:
    """Smooth frames with a moving block: codecs keep PSNR high on them."""
    yy, xx = np.mgrid[0:h, 0:w]
    out = np.empty((frames, h, w, 3), np.uint8)
    for t in range(frames):
        out[t, ..., 0] = (xx * 2 + t * 3) % 200
        out[t, ..., 1] = (yy * 2 + seed) % 200
        out[t, ..., 2] = np.where(np.abs(xx - (t * 3) % w) < 12, 230, 40)
    return out


def cpu_decode(chunks: list[bytes], codec: str, size: tuple[int, int]) -> np.ndarray:
    frames = []
    for c in chunks:
        frames += [to_rgb(f) for f in PacketDecoder().decode(c, codec, size)]
    return np.stack(frames)


SOFTWARE = {c: hw_support(c, "software") for c in ("h264", "h265")}
needs_gst = pytest.mark.skipif(
    SOFTWARE["h264"] is not None, reason=f"GStreamer software encoder: {SOFTWARE['h264']}"
)


@pytest.fixture
def software_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRIPSTREAM_HW_PROFILE", "software")


# -- access units -----------------------------------------------------------------------------


@pytest.mark.parametrize("codec", ["h264", "h265"])
def test_splitter_recovers_packets_from_pieces(codec: str) -> None:
    frames = moving(30)
    chunk = encode_packets(frames, 30.0, codec, 23, 10, 1)
    _, packets = split_packets(chunk)
    assert len(packets) == 30
    stream = b"".join(packets)
    assert split_access_units(codec, stream) == packets
    rng = np.random.default_rng(1)
    sp = AccessUnitSplitter(codec)
    got: list[bytes] = []
    pos = 0
    while pos < len(stream):  # arbitrary piece sizes, as a pipe hands them out
        n = int(rng.integers(1, 700))
        got += sp.feed(stream[pos : pos + n])
        pos += n
    got += sp.flush()
    assert got == packets
    assert [is_keyframe(codec, p) for p in packets] == [i % 10 == 0 for i in range(30)]


def test_chunk_units_checks_keyframes() -> None:
    _, packets = split_packets(encode_packets(moving(12), 30.0, "h264", 23, 6, 1))
    chunks = chunk_units("h264", packets, 6)
    assert [len(split_packets(c)[1]) for c in chunks] == [6, 6]
    with pytest.raises(HwVideoError, match="keyframe"):
        chunk_units("h264", packets, 4)


def test_i420_round_trip_matches_swscale() -> None:
    import av

    from gripstream.video import BITEXACT_SWS

    rgb = moving(1, 48, 64)[0]
    data = rgb_to_i420(rgb)
    assert len(data) == 48 * 64 * 3 // 2
    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(
        format="yuv420p", interpolation=BITEXACT_SWS
    )
    assert np.array_equal(i420_to_rgb(data, 64, 48), to_rgb(frame))


# -- choosing the encoder ---------------------------------------------------------------------


def test_resolve_encoder_without_gstreamer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("GRIPSTREAM_GST_LAUNCH", str(tmp_path / "missing" / "gst-launch-1.0"))
    assert resolve_encoder("cpu", "h264") == "cpu"
    assert resolve_encoder("auto", "h264") == "cpu"
    assert resolve_encoder("auto", "av1") == "cpu"
    with pytest.raises(HwVideoError, match="gst-launch-1.0 not found"):
        resolve_encoder("jetson", "h264")
    with pytest.raises(ValueError):
        resolve_encoder("nvenc", "h264")
    # On this machine the Jetson profile's elements do not exist, whatever GStreamer has.
    monkeypatch.delenv("GRIPSTREAM_GST_LAUNCH")
    assert resolve_encoder("auto", "h264") == "cpu"


def test_pack_cli_refuses_jetson_where_it_cannot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from typer.testing import CliRunner

    from gripstream.cli import app
    from gripstream.testing.lerobot_fake import write_fake_lerobot

    monkeypatch.setenv("GRIPSTREAM_GST_LAUNCH", str(tmp_path / "missing" / "gst-launch-1.0"))
    src = write_fake_lerobot(tmp_path / "src", version="v3.0", num_episodes=1)
    out = tmp_path / "out"
    res = CliRunner().invoke(app, ["pack", str(src), "-o", str(out), "--encoder", "jetson"])
    assert res.exit_code == 2 and "Jetson encoder" in res.output
    res = CliRunner().invoke(app, ["pack", str(src), "-o", str(out), "--encoder", "auto"])
    assert res.exit_code == 0, res.output


@pytest.mark.parametrize("encoder", ["jetson", "auto"])
def test_pack_cli_picks_a_codec_the_jetson_can_encode(
    encoder: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from typer.testing import CliRunner

    from gripstream.cli import app
    from gripstream.testing.lerobot_fake import write_fake_lerobot

    def no_board(*a: object, **k: object) -> list[bytes]:
        raise HwVideoError("no board here")  # the CPU encodes the chunk instead

    monkeypatch.setattr(hwvideo, "hw_support", lambda codec, profile=None: None)
    monkeypatch.setattr(hwvideo, "encode_chunks", no_board)
    src = write_fake_lerobot(tmp_path / "src", version="v3.0", num_episodes=1)
    out = tmp_path / "out"
    res = CliRunner().invoke(app, ["pack", str(src), "-o", str(out), "--encoder", encoder])
    assert res.exit_code == 0, res.output
    assert json.loads((out / "manifest.json").read_text())["pack"]["codec"] == "h264"


def test_writer_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A failing hardware encoder costs nothing but time: the chunks are encoded on the CPU."""
    from gripstream.format import pack
    from gripstream.format import writer as writer_mod
    from gripstream.testing import make_episode

    def broken(*a: object, **k: object) -> list[bytes]:
        raise HwVideoError("encoder process exited")

    monkeypatch.setattr(writer_mod, "_use_hw", lambda opts: True)
    monkeypatch.setattr(hwvideo, "encode_chunks", broken)
    writer_mod.hw_fallbacks.clear()
    ep = make_episode(0, num_frames=40, image_size=(48, 64))
    pack([ep], tmp_path / "ds", PackOptions(profile="random_access", encoder="jetson"))
    assert writer_mod.hw_fallbacks and "exited" in writer_mod.hw_fallbacks[0]
    ds = GsxDataset(tmp_path / "ds")
    got = ds.read(0, "observation.images.cam0")
    assert psnr(got, ep.streams["observation.images.cam0"].data) > 30


# -- GStreamer sessions (software profile) ----------------------------------------------------


@needs_gst
@pytest.mark.parametrize("codec", ["h264", "h265"])
def test_encode_chunks_and_decode(codec: str) -> None:
    if SOFTWARE[codec] is not None:
        pytest.skip(SOFTWARE[codec])
    frames = moving(40)
    chunks = encode_chunks(frames, 30.0, codec, 20, gop=16, profile="software")
    assert [len(split_packets(c)[1]) for c in chunks] == [16, 16, 8]
    dec = cpu_decode(chunks, codec, (96, 128))
    assert dec.shape == frames.shape
    assert psnr(dec, frames) > 28
    # The hardware decode path returns the same planes as FFmpeg's software decoder.
    _, units = split_packets(chunks[0])
    planes = decode_units(codec, units, (96, 128), "software", rgb=False)
    sw = PacketDecoder().decode(chunks[0], codec, (96, 128))
    for got, f in zip(planes, sw, strict=True):
        want = b"".join(
            np.frombuffer(bytes(p), np.uint8)
            .reshape(-1, p.line_size)[: p.height, : p.width]
            .tobytes()
            for p in f.planes
        )
        assert got == want


@needs_gst
def test_encoder_session_poll_close_and_abort() -> None:
    frames = moving(30)
    enc = HwEncoder(128, 96, 30.0, "h264", 20, 10, profile="software")
    units: list[bytes] = []
    for f in frames:
        enc.put(f)
        units += enc.poll()
    units += enc.close()
    assert len(units) == 30 and enc.frames_out == 30
    with pytest.raises(ValueError):
        HwEncoder(127, 96, 30.0, profile="software")

    enc = HwEncoder(128, 96, 30.0, "h264", 20, 10, profile="software")
    for f in frames[:12]:
        enc.put(f)
    got, pending = enc.abort()
    assert len(got) + len(pending) == 12  # every frame is either encoded or handed back
    assert all(len(p) == 128 * 96 * 3 // 2 for p in pending)


@needs_gst
def test_pack_with_the_jetson_profile(software_profile: None, tmp_path: Path) -> None:
    from gripstream.format import pack
    from gripstream.format import writer as writer_mod
    from gripstream.testing import make_episode

    writer_mod.hw_fallbacks.clear()
    eps = [make_episode(i, num_frames=45, image_size=(48, 64)) for i in range(2)]
    pack(eps, tmp_path / "ds", PackOptions(profile="random_access", encoder="jetson"))
    assert writer_mod.hw_fallbacks == []
    ds = GsxDataset(tmp_path / "ds")
    foot = ds._episode_footer(1)["streams"]["observation.images.cam0"]
    assert [c[3] for c in foot["chunks"]] == [15, 15, 15]
    got = ds.read(1, "observation.images.cam0")
    assert psnr(got, eps[1].streams["observation.images.cam0"].data) > 30


# -- live recording ---------------------------------------------------------------------------


def _record(path: Path, frames: np.ndarray, episodes: int = 1, **kw: object) -> object:
    from gripstream.record import Recorder

    rec = Recorder(
        path,
        options=PackOptions(profile="random_access", encoder="jetson"),
        quality=None,
        **kw,  # type: ignore[arg-type]
    )
    assert rec.live_encoder == "h264"
    for _ in range(episodes):
        rec.start_episode()
        for t in range(frames.shape[0]):
            rec.add_frame(
                {"observation.images.cam": frames[t], "observation.state": np.full(3, t, "f4")},
                t_ns=t * 33_333_333,
            )
        rec.stop_episode()
    return rec


@needs_gst
def test_live_encoding_is_stored_as_is(software_profile: None, tmp_path: Path) -> None:
    from gripstream.record import load_spilled

    frames = moving(50)
    rec = _record(tmp_path / "ds", frames, episodes=0)
    rec.start_episode()  # type: ignore[attr-defined]
    for t in range(50):
        rec.add("observation.images.cam", frames[t], t_ns=t * 33_333_333)  # type: ignore[attr-defined]
    folder = rec._ep.folder  # type: ignore[attr-defined]
    rec._ep.streams["observation.images.cam"].close(sync=True)  # type: ignore[attr-defined]
    rec._ep.write_meta("closed")  # type: ignore[attr-defined]
    live = load_spilled(folder).streams["observation.images.cam"].data
    assert isinstance(live, EncodedFrames) and live.passthrough
    assert live.counts == [15, 15, 15, 5] and len(live) == 50
    spilled = list(live.chunks)
    assert psnr(np.asarray(live), frames) > 28
    assert np.array_equal(live[17:23], np.asarray(live)[17:23])
    rec._ep = None  # type: ignore[attr-defined]
    import shutil

    shutil.rmtree(folder)

    rec2 = _record(tmp_path / "ds2", frames)
    rec2.close()  # type: ignore[attr-defined]
    ds = GsxDataset(tmp_path / "ds2")
    foot = ds._episode_footer(0)["streams"]["observation.images.cam"]
    stored = [ds.read_chunk(0, "observation.images.cam", i) for i in range(len(foot["chunks"]))]
    # Same frames, same encoder settings: the shard holds the live encoder's chunks as they
    # were spilled (x264 in the software profile is deterministic with threads=1).
    assert stored == spilled
    got = ds.read(0, "observation.images.cam")
    assert psnr(got, frames) > 28


@needs_gst
def test_encoder_failure_mid_episode_keeps_every_frame(
    software_profile: None, tmp_path: Path
) -> None:
    from gripstream.record import Recorder

    frames = moving(60)
    rec = Recorder(
        tmp_path / "ds",
        options=PackOptions(profile="random_access", encoder="jetson"),
        quality=None,
    )
    rec.start_episode()
    for t in range(60):
        if t == 25:  # the encoder process dies
            rec._ep.streams["observation.images.cam"]._enc._proc.kill()  # type: ignore[union-attr]
        rec.add("observation.images.cam", frames[t], t_ns=t * 33_333_333)
        rec.add("observation.state", np.full(3, t, "f4"), t_ns=t * 33_333_333)
    rec.stop_episode()
    rec.close()
    assert rec.encoder_errors
    ds = GsxDataset(tmp_path / "ds")
    assert ds.manifest["episodes"][0]["length"] == 60
    got = ds.read(0, "observation.images.cam")
    assert psnr(got, frames) > 30
    state = ds.read(0, "observation.state")
    assert np.array_equal(state[:, 0], np.arange(60, dtype="f4"))


@needs_gst
def test_salvage_live_encoded_episode(software_profile: None, tmp_path: Path) -> None:
    """A crash mid-episode: the salvaged camera keeps the access units that reached disk."""
    from gripstream.record import Recorder

    frames = moving(40)
    rec = Recorder(
        tmp_path / "ds",
        options=PackOptions(profile="random_access", encoder="jetson"),
        quality=None,
    )
    rec.start_episode()
    for t in range(40):
        rec.add("observation.images.cam", frames[t], t_ns=t * 33_333_333)
    stream = rec._ep.streams["observation.images.cam"]  # type: ignore[union-attr]
    import time

    deadline = time.monotonic() + 30  # the encoder's lookahead holds the last few frames
    while stream.encoded < 24 and time.monotonic() < deadline:
        time.sleep(0.05)
        stream.flush()
    stream.flush()
    encoded = stream.encoded
    assert encoded >= 24, f"only {encoded} access units out of the encoder"
    stream._enc.kill()  # the process dies with the open episode: nothing is closed
    meta = json.loads((rec._ep.folder / "meta.json").read_text())  # type: ignore[union-attr]
    assert meta["state"] == "open"
    rec2 = Recorder(tmp_path / "ds", salvage=True, quality=None)
    rec2.close()
    ds = GsxDataset(tmp_path / "ds")
    n = int(ds.manifest["episodes"][0]["length"])
    assert encoded <= n <= 40, (encoded, n)
    got = ds.read(0, "observation.images.cam")
    assert psnr(got, frames[:n]) > 28


def test_encoded_frames_behave_like_an_array() -> None:
    frames = moving(25, 48, 64)
    _, packets = split_packets(encode_packets(frames[:20], 30.0, "h264", 18, 8, 1))
    chunks = chunk_units("h264", packets, 8)
    ef = EncodedFrames(chunks, [8, 8, 4], (48, 64, 3), "h264", tail=frames[20:])
    assert ef.shape == (25, 48, 64, 3) and len(ef) == 25 and ef.dtype == np.uint8
    assert not ef.passthrough
    full = np.asarray(ef)
    assert psnr(full[:20], frames[:20]) > 28
    assert np.array_equal(full[20:], frames[20:])
    assert np.array_equal(ef[6:22], full[6:22])
    assert np.array_equal(ef[-1], frames[-1])
    assert np.array_equal(ef[::5], full[::5])


def test_env_paths_are_used(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake = tmp_path / "gst-launch-1.0"
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o755)
    monkeypatch.setenv("GRIPSTREAM_GST_LAUNCH", str(fake))
    assert hwvideo.gst_launch() == str(fake)
    hwvideo._INSPECT_CACHE.clear()
    assert hwvideo.has_element("nvv4l2h264enc") is False  # no gst-inspect beside it, or no such
    assert "missing" in (hw_support("h264", "jetson") or "")
    assert os.environ["GRIPSTREAM_GST_LAUNCH"] == str(fake)
