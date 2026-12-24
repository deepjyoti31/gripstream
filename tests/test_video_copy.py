"""`pack --copy-video`: video that every reader can decode is stored as it is, the rest encoded."""

from __future__ import annotations

import json
import re
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest

av = pytest.importorskip("av")

from typer.testing import CliRunner  # noqa: E402

from gripstream.cli import app  # noqa: E402
from gripstream.edits import Edits, EpisodeEdits  # noqa: E402
from gripstream.format import GsxDataset, PackOptions, pack  # noqa: E402
from gripstream.format.distributed import SourceSpec, create_plan  # noqa: E402
from gripstream.format.floor import stream_quality  # noqa: E402
from gripstream.format.video_copy import NotCopyable, read_packets  # noqa: E402
from gripstream.format.writer import DatasetWriter, pack_reader  # noqa: E402
from gripstream.ingest.lerobot import LeRobotReader  # noqa: E402
from gripstream.ingest.video_folder import VideoFolderReader  # noqa: E402
from gripstream.loader import GsxFrameDataset  # noqa: E402
from gripstream.renditions import add_rendition  # noqa: E402
from gripstream.review.media import export_mp4  # noqa: E402
from gripstream.testing import make_episode  # noqa: E402
from gripstream.testing.lerobot_fake import write_fake_lerobot  # noqa: E402
from gripstream.tools import apply_edits  # noqa: E402
from gripstream.video import _frames_between, decode_frames, psnr, split_packets  # noqa: E402

CAM = "observation.images.main"
COPY = PackOptions(copy_video=True)


def _frames(n: int, seed: int = 0, size: tuple[int, int] = (64, 80)) -> np.ndarray[Any, Any]:
    ep = make_episode(seed, num_frames=n, image_size=size, num_cameras=1)
    return np.asarray(ep.streams["observation.images.cam0"].data)


def _video(
    path: Path,
    frames: np.ndarray[Any, Any],
    codec: str = "av1",
    gop: int = 2,
    fps: int = 10,
    pix_fmt: str = "yuv420p",
    color: tuple[int, int] = (0, 2),
    starts: tuple[int, ...] = (),
    **options: str,
) -> None:
    """A video file as other tools write them; keyframes also at `starts`."""
    name = {"av1": "libsvtav1", "h264": "libx264", "h265": "libx265"}[codec]
    opts = {"g": str(gop), "crf": "30", **options}
    if codec == "h264":
        opts = {"bf": "0", "sc_threshold": "0", "forced-idr": "1", **opts}
    if codec == "h265":
        params = f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes=0:log-level=error:pools=none"
        opts["x265-params"] = params
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as out:
        s = out.add_stream(name, rate=fps)
        ctx = s.codec_context
        ctx.width, ctx.height, ctx.pix_fmt, ctx.options = *frames.shape[2:0:-1], pix_fmt, opts
        ctx.color_range, ctx.colorspace = color
        s.time_base = Fraction(1, fps)
        for i, f in enumerate(frames):
            vf = av.VideoFrame.from_ndarray(f, format="rgb24").reformat(format=pix_fmt)
            vf.color_range, vf.colorspace = color
            vf.pts = i
            if i in starts:
                vf.pict_type = av.video.frame.PictureType.I
            out.mux(s.encode(vf))
        out.mux(s.encode())


def _folder(root: Path, lengths: tuple[int, ...] = (23, 31), **video: Any) -> VideoFolderReader:
    for i, n in enumerate(lengths):
        _video(root / f"ep{i}.mp4", _frames(n, i), **video)
        np.savez(root / f"ep{i}.npz", action=np.random.default_rng(i).normal(size=(n, 3)))
    return VideoFolderReader(root)


def _planes(frame: Any) -> np.ndarray[Any, Any]:
    out: np.ndarray[Any, Any] = frame.to_ndarray()
    return out


def _same_video(reader: Any, root: Path) -> None:
    """Every stored frame decodes to the planes that the source file gives."""
    ds = GsxDataset(root)
    for e in range(ds.num_episodes):
        for name, s in reader.open_episode(e).streams.items():
            if not name.startswith("observation.images"):
                np.testing.assert_array_equal(ds.read(e, name), s.data)
                continue
            theirs = [_planes(f) for f, _ in _frames_between(s.data.path, s.data.start_s, None)]
            want = np.stack(theirs[: s.num_samples]).reshape(s.num_samples, -1)
            np.testing.assert_array_equal(ds.read(e, name, yuv=True), want)


def _said(manifest: dict[str, Any], name: str = CAM) -> dict[str, int]:
    said: dict[str, int] = manifest["lineage"][-1]["video"][name]
    return said


@pytest.mark.parametrize("codec", ["av1", "h264", "h265"])
def test_video_is_stored_as_it_is(tmp_path: Path, codec: str) -> None:
    reader = _folder(tmp_path / "src", codec=codec)
    manifest = pack_reader(reader, tmp_path / "gsx", COPY)
    assert _said(manifest) == {"copied": 2}
    assert manifest["pack"]["copy_video"] and "crf" not in manifest["streams"][CAM]
    _same_video(reader, tmp_path / "gsx")
    ds = GsxDataset(tmp_path / "gsx")
    lay = ds.camera_chunks(1, CAM)
    assert lay.codec == codec and lay.counts.tolist() == [10, 10, 10, 1]
    # H.264 and H.265 chunks have their parameter sets in band, as those gripstream encodes
    extradata, packets = split_packets(ds.read_chunk(1, CAM, 1))
    assert len(packets) == 10 and bool(extradata) == (codec == "av1")
    assert codec == "av1" or packets[0].startswith(b"\0\0\0\1")
    run = CliRunner().invoke(app, ["verify", str(tmp_path / "gsx")])
    assert run.exit_code == 0, run.output


def test_the_loader_and_the_dashboard_read_copied_video(tmp_path: Path) -> None:
    reader = _folder(tmp_path / "src", codec="h264")
    pack_reader(reader, tmp_path / "gsx", COPY)
    ds = GsxFrameDataset(tmp_path / "gsx", delta_timestamps={CAM: [-0.1, 0.0]}, image_layout="hwc")
    want = GsxDataset(tmp_path / "gsx").read(1, CAM)
    at = 23 + 14
    assert np.array_equal(ds[at][CAM], want[13:15])
    export_mp4(ds.ds, 1, CAM, tmp_path / "ep.mp4")
    shown = decode_frames(tmp_path / "ep.mp4")
    assert shown.shape == want.shape and psnr(shown, want) > 40


def test_chunks_start_at_the_keyframes_of_the_source(tmp_path: Path) -> None:
    """At 15 fps a chunk of 1 s would start between two keyframes: it gets 14 frames."""
    reader = _folder(tmp_path / "src", fps=15)
    manifest = pack_reader(reader, tmp_path / "gsx", COPY)
    ds = GsxFrameDataset(tmp_path / "gsx")
    assert ds.ds.camera_chunks(1, CAM).starts.tolist() == [0, 14, 28]
    assert ds.video_segment()[0] == 14  # the grid that samplers read on
    # an episode added later is on the same grid, whoever adds it
    more = pack_reader(reader, tmp_path / "gsx", positions=[0], append=True)
    assert more["pack"] == manifest["pack"] and _said(more) == {"copied": 1}
    assert GsxDataset(tmp_path / "gsx").camera_chunks(2, CAM).starts.tolist() == [0, 14]


def test_sparse_keyframes_make_longer_chunks(tmp_path: Path) -> None:
    reader = _folder(tmp_path / "src", gop=25)
    manifest = pack_reader(reader, tmp_path / "gsx", COPY)
    assert _said(manifest) == {"copied": 2} and manifest["pack"]["gop_seconds"] == 2.5
    assert GsxDataset(tmp_path / "gsx").camera_chunks(1, CAM).counts.tolist() == [25, 6]
    _same_video(reader, tmp_path / "gsx")


@pytest.mark.parametrize(
    ("video", "why"),
    [
        ({"codec": "h264", "gop": 12, "bf": "2"}, "B-frames"),
        ({"gop": 50, "lengths": (45, 60)}, "keyframes up to 4.5 s apart"),
        ({"codec": "h264", "pix_fmt": "yuv444p"}, "yuv444p pixels"),
        ({"codec": "h264", "color": (0, 1)}, "colours other than BT.601"),
        ({"codec": "h264", "color": (2, 2)}, "full-range colours|yuvj420p pixels"),
    ],
)
def test_other_video_is_encoded(tmp_path: Path, video: dict[str, Any], why: str) -> None:
    reader = _folder(tmp_path / "src", **video)
    manifest = pack_reader(reader, tmp_path / "gsx", COPY)
    said = _said(manifest)
    assert sum(said.values()) == 2 and all(
        re.fullmatch(why.replace("4.5", r"\d\.\d"), s) for s in said
    )
    ds = GsxDataset(tmp_path / "gsx")
    assert ds.camera_chunks(0, CAM).codec == "av1"
    for e in range(2):  # and holds the quality floor, as in a pack without the option
        assert psnr(ds.read(e, CAM), np.asarray(reader.read_episode(e).streams[CAM].data)) > 34
    plain = pack_reader(reader, tmp_path / "plain")
    assert [e["hash"] for e in plain["episodes"]] == [e["hash"] for e in manifest["episodes"]]


def test_arrays_are_encoded(tmp_path: Path) -> None:
    manifest = pack([make_episode(0, num_frames=12)], tmp_path / "gsx", COPY)
    said = manifest["lineage"][-1]["video"]
    assert set(said["observation.images.cam0"]) == {"the source has no video file for it"}


def test_episodes_of_one_file(tmp_path: Path) -> None:
    """LeRobot v3 keeps many episodes in a file. Each is copied if it starts at a keyframe."""
    src = write_fake_lerobot(tmp_path / "src", "v3.0", num_episodes=3, image_size=(64, 80))
    reader = LeRobotReader(src)
    cam = reader.video_keys[0]
    lengths = [20, 21, 22]
    frames = np.concatenate([_frames(n, i) for i, n in enumerate(lengths)])
    file = reader._episodes[0].videos[cam][0]
    _video(file, frames, codec="h264", gop=10, starts=(0, 20, 41))
    manifest = pack_reader(LeRobotReader(src), tmp_path / "all", COPY)
    assert _said(manifest, cam) == {"copied": 3}
    _same_video(LeRobotReader(src), tmp_path / "all")

    _video(file, frames, codec="h264", gop=10)  # keyframes at 40 and 50, the third starts at 41
    manifest = pack_reader(LeRobotReader(src), tmp_path / "two", COPY)
    late = "an episode that does not start at a keyframe"
    assert _said(manifest, cam) == {"copied": 2, late: 1}
    ds = GsxDataset(tmp_path / "two")
    assert [ds.camera_chunks(e, cam).codec for e in range(3)] == ["h264", "h264", "av1"]
    assert (
        psnr(ds.read(2, cam), np.asarray(LeRobotReader(src).read_episode(2).streams[cam].data)) > 34
    )
    # one dataset in two codecs reads like any other
    raw = GsxFrameDataset(tmp_path / "two", image_format="yuv420")
    assert raw[0][cam].shape == raw[62][cam].shape == (64 * 80 * 3 // 2,)


def test_frames_missing_from_the_file(tmp_path: Path) -> None:
    reader = _folder(tmp_path / "src", lengths=(23,))
    frames = reader.open_episode(0).streams[CAM].data
    assert len(read_packets(frames, 10).packets) == 23
    frames.shape = (22, *frames.shape[1:])
    with pytest.raises(NotCopyable, match="23 frames for 22"):
        read_packets(frames, 10)
    frames.slack = 1  # what the LeRobot reader allows: the last one is left out
    assert len(read_packets(frames, 10).packets) == 22
    frames.shape = (24, *frames.shape[1:])
    with pytest.raises(NotCopyable, match="23 frames for 24"):
        read_packets(frames, 10)


def test_an_interrupted_copy_resumes(tmp_path: Path) -> None:
    reader = _folder(tmp_path / "src", lengths=(23, 31, 27, 24), fps=15)
    whole = pack_reader(reader, tmp_path / "whole", COPY, shard_bytes=1)

    class Stop(Exception):
        pass

    def stop(done: int, total: int) -> None:
        if done == 3:
            raise Stop

    opts = PackOptions(copy_video=True, shard_bytes=30_000)
    with pytest.raises(Stop):
        pack_reader(reader, tmp_path / "gsx", opts, progress=stop)
    half = json.loads((tmp_path / "gsx" / "manifest.json").read_text())
    assert _said(half) == {"copied": half["num_episodes"]}
    manifest = pack_reader(reader, tmp_path / "gsx", resume=True)
    assert manifest["fingerprint"] == whole["fingerprint"]
    assert _said(manifest) == {"copied": 4} and not manifest["pack"].get("mixed")


def test_chunks_encoded_again_get_the_quality_of_their_codec(tmp_path: Path) -> None:
    """The dataset's CRF is for AV1. H.264 at 48 is unwatchable."""
    reader = _folder(tmp_path / "src", codec="h264", crf="18")
    pack_reader(reader, tmp_path / "gsx", PackOptions(copy_video=True, min_psnr=0))
    manifest = json.loads((tmp_path / "gsx" / "manifest.json").read_text())
    assert manifest["pack"]["codec"] == "av1" and manifest["pack"]["crf"] == 48
    assert stream_quality(manifest, CAM, "h264") == (23, 0.0)
    assert stream_quality(manifest, CAM, "av1") == stream_quality(manifest, CAM) == (48, 0.0)
    Edits.load(tmp_path / "gsx").set(1, EpisodeEdits(start=0.3))
    apply_edits(tmp_path / "gsx", tmp_path / "cut")
    was, now = GsxDataset(tmp_path / "gsx"), GsxDataset(tmp_path / "cut")
    assert now.camera_chunks(1, CAM).codec == "h264"
    assert psnr(now.read(1, CAM), was.read(1, CAM, 3)) > 38


def test_renditions_of_copied_video(tmp_path: Path) -> None:
    reader = _folder(tmp_path / "src", codec="h264")
    opts = PackOptions(copy_video=True, renditions=("32x40",))
    pack_reader(reader, tmp_path / "with", opts)
    pack_reader(reader, tmp_path / "later", COPY)
    add_rendition(tmp_path / "later", "32x40")
    for root in (tmp_path / "with", tmp_path / "later"):
        ds = GsxDataset(root)
        full, small = ds.camera_chunks(1, CAM), ds.camera_chunks(1, f"{CAM}@32x40")
        assert (full.codec, small.codec) == ("h264", "av1")
        assert full.starts.tolist() == small.starts.tolist()
        assert ds.read(1, f"{CAM}@32x40").shape == (31, 32, 40, 3)
    # keyframes off the grid: a rendition could not have the chunks of its camera
    _video(tmp_path / "odd" / "ep.mp4", _frames(31), codec="h264", gop=50, starts=(7, 20))
    odd = VideoFolderReader(tmp_path / "odd")
    assert _said(pack_reader(odd, tmp_path / "odd_gsx", COPY)) == {"copied": 1}
    said = _said(pack_reader(odd, tmp_path / "odd_small", opts))
    assert said == {"keyframes that do not suit the chunks of a rendition": 1}


def test_an_unreadable_chunk_is_encoded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every kind of video is tried once before it is copied."""
    import gripstream.format.video_copy as video_copy

    tried = []

    def broken(frames: Any, video: Any, count: int) -> None:
        tried.append(count)
        raise NotCopyable("a chunk that decodes to other frames on its own")

    monkeypatch.setattr(video_copy, "check_chunk", broken)
    manifest = pack_reader(_folder(tmp_path / "src"), tmp_path / "gsx", COPY)
    assert tried == [10]
    assert _said(manifest) == {"a chunk that decodes to other frames on its own": 2}


def test_only_the_writer_of_a_whole_dataset_copies(tmp_path: Path) -> None:
    _folder(tmp_path / "src")
    with pytest.raises(ValueError, match="copying video takes no workers"):
        create_plan(SourceSpec(str(tmp_path / "src")), tmp_path / "gsx", COPY)
    with DatasetWriter(tmp_path / "w", COPY) as w:  # options a caller holds stay as they were
        w.add(VideoFolderReader(tmp_path / "src").open_episode(0))
    assert COPY.gop_seconds is None


def test_command(tmp_path: Path) -> None:
    _folder(tmp_path / "src")
    _video(tmp_path / "src" / "ep2.mp4", _frames(20), codec="h264", gop=12, bf="2")
    np.savez(tmp_path / "src" / "ep2.npz", action=np.zeros((20, 3)))
    run = CliRunner().invoke(
        app, ["pack", str(tmp_path / "src"), "-o", str(tmp_path / "gsx"), "--copy-video"]
    )
    out = " ".join(run.output.split())
    assert run.exit_code == 0, run.output
    assert f"{CAM} was encoded as av1 in 1 of 3 episodes: B-frames" in out
    info = CliRunner().invoke(app, ["info", str(tmp_path / "gsx")])
    assert "video as in the source where possible" in " ".join(info.output.split())
    log = CliRunner().invoke(app, ["log", str(tmp_path / "gsx")])
    assert "2 of 3 videos copied" in " ".join(log.output.split())
    args = ["pack", str(tmp_path / "src"), "-o", str(tmp_path / "no"), "--copy-video"]
    assert CliRunner().invoke(app, [*args, "--distributed", "local"]).exit_code == 2
