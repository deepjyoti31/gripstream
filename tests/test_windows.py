"""M61: camera and depth streams are read and encoded in windows, so that memory does not grow
with the length of an episode, and the packs stay the same."""

from __future__ import annotations

import io
import threading
import tracemalloc
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.format import GsxDataset, PackOptions, pack
from gripstream.format import writer as writer_module
from gripstream.format.pipeline import SPOOL_BYTES, Budget, EpisodeJobs, Piece, Stopped, Track
from gripstream.format.writer import DatasetWriter, pack_reader
from gripstream.frames import FrameCountError, Frames, MappedFrames, iter_windows, window_frames
from gripstream.ingest import open_dataset
from gripstream.ingest.base import Reader
from gripstream.quality import QualityCollector, check_dataset
from gripstream.schema import IMAGE_KINDS, Episode, Stream, StreamKind
from gripstream.testing import make_episode

pytest.importorskip("av")

CAM = "observation.images.cam0"


class ArrayFrames(Frames):
    """An array that is only given out in windows."""

    def __init__(self, data: np.ndarray[Any, Any]) -> None:
        super().__init__(data.shape, data.dtype)
        self.data = data

    def read(self, start: int, stop: int) -> np.ndarray[Any, Any]:
        return self.data[start:stop].copy()


def _windowed(ep: Episode) -> Episode:
    streams = {
        n: Stream(n, s.kind, ArrayFrames(s.data), s.timestamps) if s.kind in IMAGE_KINDS else s  # type: ignore[arg-type]
        for n, s in ep.streams.items()
    }
    return Episode(ep.index, streams, ep.task, ep.metadata)


class _Reader(Reader):
    """Episodes that are opened in windows; `opened` changes what `open_episode` gives."""

    format_name = "test"

    def __init__(
        self, episodes: list[Episode], opened: Callable[[int, Episode], Episode] | None = None
    ) -> None:
        self.episodes = episodes
        self.opened = opened or (lambda i, ep: ep)
        self.whole: list[int] = []  # episodes that were read whole

    @property
    def num_episodes(self) -> int:
        return len(self.episodes)

    def read_episode(self, index: int) -> Episode:
        self.whole.append(index)
        return self.episodes[index]

    def open_episode(self, index: int) -> Episode:
        return self.opened(index, _windowed(self.episodes[index]))


def _shards(root: Path) -> list[bytes]:
    return [f.read_bytes() for f in sorted((root / "shards").iterdir())]


def _no_leftovers(root: Path) -> None:
    assert not [t for t in threading.enumerate() if t.name.startswith(("gs-feed", "gs-read"))]
    assert all(f.name.startswith("shard-") for f in (root / "shards").iterdir())


# -- frames --------------------------------------------------------------------------------------


def test_frames_stand_for_an_array() -> None:
    data = np.random.default_rng(0).integers(0, 255, (23, 4, 6, 3)).astype(np.uint8)
    f = ArrayFrames(data)
    assert (f.shape, f.dtype, f.ndim, f.size, f.nbytes, len(f)) == (
        data.shape, data.dtype, 4, data.size, data.nbytes, 23,
    )  # fmt: skip
    for key in (0, -1, np.int64(5), slice(3, 9), slice(-4, None), slice(2, 20, 5), slice(9, 3),
                slice(None, None, -4), slice(5, 6, 3)):  # fmt: skip
        np.testing.assert_array_equal(f[key], data[key])
    np.testing.assert_array_equal(f[[1, 7]], data[[1, 7]])
    np.testing.assert_array_equal(np.asarray(f), data)
    assert np.asarray(f, dtype=np.float32).dtype == np.float32
    np.testing.assert_array_equal(np.stack(list(f)), data)
    with pytest.raises(IndexError):
        f[23]
    for size in (1, 5, 23, 99):
        for source in (f, data):
            parts = list(iter_windows(source, size))
            assert [len(p) for p in parts[:-1]] == [size] * (len(parts) - 1)
            np.testing.assert_array_equal(np.concatenate(parts), data)
    number = np.arange(23, dtype=np.uint8)[:, None, None, None]
    m = MappedFrames(f, lambda w, start: w // 2 + number[start : start + len(w)])
    np.testing.assert_array_equal(np.concatenate(list(m.windows(7))), data // 2 + number)
    np.testing.assert_array_equal(m[4:9], (data // 2 + number)[4:9])
    big = ArrayFrames(np.zeros((3, 1080, 1920, 3), np.uint8))
    assert window_frames(f) == 128 and window_frames(big) == 10


# -- readers -------------------------------------------------------------------------------------


def _check_reader(reader: Reader, images: int) -> None:
    """Every episode opened in windows holds what `read_episode` reads."""
    rng = np.random.default_rng(0)
    for i in range(reader.num_episodes):
        whole, opened = reader.read_episode(i), reader.open_episode(i)
        assert list(whole.streams) == list(opened.streams)
        assert (whole.task, whole.metadata, whole.index) == (
            opened.task, opened.metadata, opened.index,
        )  # fmt: skip
        assert sum(isinstance(s.data, Frames) for s in opened.streams.values()) == images
        for name, s in whole.streams.items():
            o = opened.streams[name]
            assert (o.kind, o.data.shape, o.data.dtype) == (s.kind, s.data.shape, s.data.dtype)
            np.testing.assert_array_equal(o.timestamps, s.timestamps)
            np.testing.assert_array_equal(np.concatenate(list(iter_windows(o.data, 7))), s.data)
            for a, b in rng.integers(0, len(s.data) + 1, (5, 2)):
                part = slice(min(a, b), max(a, b))
                np.testing.assert_array_equal(o.data[part], s.data[part])
    first = reader.spec().streams
    assert {n: (s.shape, s.dtype) for n, s in first.items()} == {
        n: (s.data.shape[1:], str(s.data.dtype)) for n, s in reader.read_episode(0).streams.items()
    }


@pytest.mark.parametrize("version", ["v2.1", "v3.0"])
def test_lerobot_videos(tmp_path: Path, version: str) -> None:
    pytest.importorskip("pyarrow")
    from gripstream.testing.lerobot_fake import write_fake_lerobot

    root = write_fake_lerobot(tmp_path / "ds", version=version, num_episodes=3, num_frames=20)
    _check_reader(open_dataset(root), 1)


def test_lerobot_images_in_parquet(tmp_path: Path) -> None:
    import json

    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq
    from PIL import Image

    from gripstream.testing.lerobot_fake import write_fake_lerobot

    root = write_fake_lerobot(tmp_path / "ds", version="v3.0", num_episodes=3, num_frames=20)
    info = json.loads((root / "meta" / "info.json").read_text())
    info["features"]["observation.images.png"] = {"dtype": "image", "shape": [8, 12, 3]}
    (root / "meta" / "info.json").write_text(json.dumps(info))
    for file in (root / "data").rglob("*.parquet"):
        table = pq.read_table(file)
        cells = []
        for k in range(table.num_rows):
            buf = io.BytesIO()
            Image.fromarray(np.full((8, 12, 3), k % 251, np.uint8)).save(buf, format="PNG")
            cells.append({"bytes": buf.getvalue(), "path": None})
        table = table.append_column("observation.images.png", pa.array(cells))
        pq.write_table(table, file, row_group_size=13)  # episodes start and end inside groups
    _check_reader(open_dataset(root), 2)


def test_hdf5(aloha_dir: Path, aloha_compressed: Path, tmp_path: Path) -> None:
    import h5py

    from gripstream.ingest.hdf5 import HDF5Mapping, HDF5Reader

    _check_reader(open_dataset(aloha_dir), 2)
    _check_reader(open_dataset(aloha_compressed), 2)
    rng = np.random.default_rng(0)
    with h5py.File(tmp_path / "rm.hdf5", "w") as f:
        for i in range(2):
            g = f.create_group(f"data/demo_{i}")
            g["actions"] = rng.random((40, 7))
            obs = g.create_group("obs")
            kw = {"chunks": (16, 12, 16, 3), "compression": "gzip"}  # chunks longer than a window
            obs.create_dataset("front", data=rng.integers(0, 255, (40, 12, 16, 3), np.uint8), **kw)
            obs["front_depth"] = rng.random((40, 12, 16, 1))  # float64 with a channel axis
    _check_reader(open_dataset(tmp_path / "rm.hdf5"), 2)
    mapping = HDF5Mapping.from_dict(
        {
            "episodes": "data",
            "streams": {
                "observation.images.f": {"path": "obs/front", "kind": "camera"},
                "observation.depth.f": {"path": "obs/front_depth", "kind": "depth"},
                "action": {"path": "actions", "kind": "action"},
            },
        }
    )
    _check_reader(HDF5Reader(tmp_path / "rm.hdf5", mapping=mapping), 2)


def test_exported_hdf5(tmp_path: Path) -> None:
    pytest.importorskip("h5py")
    from gripstream.export import export_hdf5

    eps = [make_episode(i, num_frames=20, depth_cameras=1) for i in range(2)]
    res = export_hdf5(eps, tmp_path / "h.hdf5")
    _check_reader(open_dataset(res["path"]), 2)


@pytest.mark.parametrize("flavor", ["ros1", "mcap", "sqlite"])
def test_ros(tmp_path: Path, flavor: str) -> None:
    pytest.importorskip("rosbags")
    pytest.importorskip("PIL")
    from gripstream.testing.ros_fake import write_fake_rosbag

    _check_reader(open_dataset(write_fake_rosbag(tmp_path / "a", flavor)), 2)
    _check_reader(open_dataset(write_fake_rosbag(tmp_path / "b", flavor, depth=True)), 3)


def test_ros_images_recorded_out_of_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("rosbags")
    from gripstream.ingest import ros
    from gripstream.testing.ros_fake import write_fake_rosbag

    rec = write_fake_rosbag(tmp_path / "a", "ros1")
    stamp = ros._stamp_ns

    def shuffled(msg: Any) -> int | None:
        """Neighbouring messages carry each other's stamps, and every tenth comes much later."""
        ns = stamp(msg)
        if ns is None:
            return None
        k = round(ns / 1e8)
        return ns + (10**9 if k % 10 == 3 else 10**8 if k % 2 == 0 else -(10**8))

    monkeypatch.setattr(ros, "_stamp_ns", shuffled)
    _check_reader(open_dataset(rec), 2)


def _write_video(path: Path, frames: np.ndarray[Any, Any], **options: str) -> None:
    import av

    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=10)
        ctx = stream.codec_context
        ctx.width, ctx.height, ctx.pix_fmt = frames.shape[2], frames.shape[1], "yuv420p"
        ctx.options = {"crf": "10", **options}
        for f in frames:
            out.mux(stream.encode(av.VideoFrame.from_ndarray(f, format="rgb24")))
        out.mux(stream.encode())


def test_video_folder(tmp_path: Path) -> None:
    ep = make_episode(0, num_frames=60, fps=10.0, image_size=(32, 48), num_cameras=2)
    for i, (gop, b) in enumerate((("12", "3"), ("250", "2"), ("1", "0"))):
        d = tmp_path / "v" / f"ep{i}"
        d.mkdir(parents=True)
        for cam in ("cam0", "cam1"):  # B-frames: packets are not in the order of the frames
            frames = ep.streams[f"observation.images.{cam}"].data[: 60 - 7 * i]
            _write_video(d / f"{cam}.mp4", frames, g=gop, bf=b)
        np.savez(d / "data.npz", action=ep.streams["action"].data[: 60 - 7 * i])
    _check_reader(open_dataset(tmp_path / "v"), 2)


def test_video_with_other_frames_than_expected(tmp_path: Path) -> None:
    from gripstream.ingest.lerobot import _fit_length
    from gripstream.video import VideoFrames, decode_time_range

    ep = make_episode(0, num_frames=30, fps=10.0, image_size=(32, 48))
    _write_video(tmp_path / "v.mp4", ep.streams[CAM].data)
    frames, times = decode_time_range(tmp_path / "v.mp4", 0.0, None)
    np.testing.assert_allclose(VideoFrames(tmp_path / "v.mp4").times, times)
    for count in range(27, 34):
        for size in (1, 8, 40):
            v = VideoFrames(tmp_path / "v.mp4", count=count, slack=2)
            if abs(count - 30) > 2:
                with pytest.raises(FrameCountError):
                    list(v.windows(size))
                continue
            want = _fit_length(frames, count, "v", 0)
            np.testing.assert_array_equal(np.concatenate(list(v.windows(size))), want)
            np.testing.assert_array_equal(v[20:], want[20:])


# -- packing -------------------------------------------------------------------------------------


def _depth_episode(i: int, dtype: str, n: int = 45) -> Episode:
    ep = make_episode(
        i, num_frames=n, fps=10.0, image_size=(24, 32), num_cameras=2, depth_cameras=1
    )
    s = ep.streams["observation.depth.cam0"]
    mm = np.asarray(s.data).astype(np.float64)
    data = {"uint16": mm, "int32": mm + 70_000, "float32": mm / 1000, "float64": mm / 1000}[dtype]
    data = data.astype(dtype)
    if dtype == "float32" and i:
        data[-1, 3:6, 4:9] = np.nan  # only at the end
    ep.streams[s.name] = Stream(s.name, s.kind, data, s.timestamps)
    return ep


@pytest.mark.parametrize("dtype", ["uint16", "int32", "float32", "float64"])
@pytest.mark.parametrize("codec", ["ffv1", "av1"])
def test_the_pack_is_the_same(tmp_path: Path, codec: str, dtype: str) -> None:
    pytest.importorskip("zstandard")
    eps = [_depth_episode(i, dtype, 45 - 11 * i) for i in range(4)]
    opts = {"codec": codec, "renditions": ("12x16",), "min_psnr": 34.0 if codec == "av1" else 0}
    a = pack(eps, tmp_path / "a", PackOptions(**opts))  # type: ignore[arg-type]
    reader = _Reader(eps)
    for ahead in (0, 1, 3):
        b = pack_reader(reader, tmp_path / "b", PackOptions(**opts), read_workers=ahead)  # type: ignore[arg-type]
        assert _shards(tmp_path / "a") == _shards(tmp_path / "b")
        assert (a["fingerprint"], a["streams"]) == (b["fingerprint"], b["streams"])
        _no_leftovers(tmp_path / "b")
    assert not reader.whole
    if dtype == "float32":
        kinds = [GsxDataset(tmp_path / "b")._episode_footer(i) for i in (0, 1)]
        got = [k["streams"]["observation.depth.cam0"].get("depth_invalid") for k in kinds]
        assert got == ["zero", "nan"]


def test_probe_chunks_that_do_not_fit_are_read_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    eps = [make_episode(i, num_frames=60, fps=10.0, image_size=(33, 47)) for i in range(2)]
    a = pack_reader(_Reader(eps), tmp_path / "a", PackOptions(renditions=("16x16",)))
    monkeypatch.setattr(writer_module, "PROBE_BYTES", 1)
    b = pack_reader(_Reader(eps), tmp_path / "b", PackOptions(renditions=("16x16",)))
    assert _shards(tmp_path / "a") == _shards(tmp_path / "b")
    assert a["streams"] == b["streams"] and "crf" in a["streams"][CAM]


class Clip(Frames):
    """Frames made up as they are read, so that only what packing holds takes memory."""

    def __init__(self, n: int, h: int = 240, w: int = 320) -> None:
        super().__init__((n, h, w, 3), np.uint8)

    def read(self, start: int, stop: int) -> np.ndarray[Any, Any]:
        out = np.zeros((stop - start, *self.shape[1:]), np.uint8)
        for k in range(start, stop):
            out[k - start, :, (3 * k) % 300 : (3 * k) % 300 + 20] = 200
        return out


def test_memory_does_not_grow_with_the_episode(tmp_path: Path) -> None:
    def peak(n: int, codec: str) -> float:
        def clip(i: int) -> Episode:
            ts = np.arange(n) / 30.0
            streams = {
                c: Stream(c, StreamKind.CAMERA, Clip(n), ts)  # type: ignore[arg-type]
                for c in ("cam_a", "cam_b")
            }
            return Episode(i, streams)

        reader = _Reader([], None)
        reader.episodes = [clip(0), clip(1)]
        reader.opened = lambda i, ep: ep
        reader.open_episode = lambda i: reader.episodes[i]  # type: ignore[method-assign]
        opts = PackOptions(codec=codec, workers=2, gop_seconds=1.0)
        collector = QualityCollector()
        tracemalloc.start()
        try:
            pack_reader(reader, tmp_path / "x", opts, read_workers=1, collector=collector)
            return tracemalloc.get_traced_memory()[1] / 2**20
        finally:
            tracemalloc.stop()

    short, long = peak(240, "ffv1"), peak(1200, "ffv1")
    assert long < 1.2 * short + 4  # MB; decoded, an episode is 105 and 527 MB
    assert long < 160


def test_a_video_that_decodes_to_other_frames_is_read_whole(tmp_path: Path) -> None:
    eps = [make_episode(i, num_frames=30 + i, fps=10.0, image_size=(24, 32)) for i in range(4)]

    class Short(ArrayFrames):
        def windows(self, size: int) -> Iterator[np.ndarray[Any, Any]]:
            yield self.read(0, min(size, 12))
            raise FrameCountError("only 12 frames")

    def opened(i: int, ep: Episode) -> Episode:
        if i in (0, 2):
            s = ep.streams[CAM]
            ep.streams[CAM] = Stream(CAM, s.kind, Short(eps[i].streams[CAM].data), s.timestamps)  # type: ignore[arg-type]
        return ep

    a = pack(eps, tmp_path / "a", PackOptions(codec="ffv1"))
    for ahead in (0, 2):
        reader, collector = _Reader(eps, opened), QualityCollector()
        opts = PackOptions(codec="ffv1")
        b = pack_reader(reader, tmp_path / "b", opts, read_workers=ahead, collector=collector)
        assert a["fingerprint"] == b["fingerprint"] and reader.whole == [0, 2]
        assert [len(s.cameras[CAM].mean) for s in collector.signals] == [30, 31, 32, 33]
    alone = check_dataset(_Reader(eps, opened))
    assert [r.length for r in alone] == [30, 31, 32, 33]


@pytest.mark.parametrize("ahead", [0, 2])
def test_errors_keep_the_episodes_before(tmp_path: Path, ahead: int) -> None:
    eps = [make_episode(i, num_frames=40, fps=10.0, image_size=(24, 32)) for i in range(5)]

    class Broken(ArrayFrames):
        def read(self, start: int, stop: int) -> np.ndarray[Any, Any]:
            if stop > 20:
                raise OSError("disk gone")
            return super().read(start, stop)

    def broken(i: int, ep: Episode) -> Episode:
        if i == 3:
            s = ep.streams[CAM]
            ep.streams[CAM] = Stream(CAM, s.kind, Broken(eps[i].streams[CAM].data), s.timestamps)  # type: ignore[arg-type]
        return ep

    def other(i: int, ep: Episode) -> Episode:
        if i == 3:
            del ep.streams["action"]
        return ep

    opts = PackOptions(codec="ffv1")
    whole = pack(eps, tmp_path / "whole", opts, source="s")
    for opened, error, why in ((broken, OSError, "disk gone"), (other, ValueError, "action")):
        out = tmp_path / why.replace(" ", "")
        with pytest.raises(error, match=why):
            pack_reader(_Reader(eps, opened), out, opts, read_workers=ahead, source="s")
        _no_leftovers(out)
        assert GsxDataset(out).num_episodes == 3
        done = pack_reader(_Reader(eps), out, resume=True, source="s", read_workers=ahead)
        assert done["fingerprint"] == whole["fingerprint"]


def test_a_writer_goes_on_after_an_episode_it_refused(tmp_path: Path) -> None:
    eps = [make_episode(i, num_frames=20, fps=10.0, image_size=(24, 32)) for i in range(3)]
    bad = make_episode(9, num_frames=20, fps=10.0, image_size=(24, 48))
    with DatasetWriter(tmp_path / "a", PackOptions(codec="ffv1")) as w:
        w.add(eps[0])
        with pytest.raises(ValueError, match="does not match"):
            w.add(bad)
        w.add(eps[1])
        with pytest.raises(RuntimeError, match="no"):
            w.add(eps[2], lambda name, frames: (_ for _ in ()).throw(RuntimeError("no")))
        w.add(_windowed(eps[2]))
    want = pack(eps, tmp_path / "b", PackOptions(codec="ffv1"))
    assert GsxDataset(tmp_path / "a").manifest["fingerprint"] == want["fingerprint"]
    _no_leftovers(tmp_path / "a")


def test_quality_signals_from_the_windows_of_a_pack(tmp_path: Path) -> None:
    eps = [_depth_episode(i, "float32", 70) for i in range(3)]
    eps[1].streams[CAM].data[20:30] = 0  # blank frames
    collector = QualityCollector()
    pack_reader(_Reader(eps), tmp_path / "a", PackOptions(codec="ffv1"), collector=collector)
    alone = check_dataset(_Reader(eps))
    assert [r.flags for r in collector.results()] == [r.flags for r in alone]
    assert any(f.check == "blank_frames" for f in alone[1].flags)
    memory = QualityCollector()
    for ep in eps:
        memory.add(ep)
    for x, y in zip(collector.signals, memory.signals, strict=True):
        assert x.position == y.position and x.cameras.keys() == y.cameras.keys()
        for n in x.cameras:
            np.testing.assert_array_equal(x.cameras[n].motion, y.cameras[n].motion)
            np.testing.assert_array_equal(x.cameras[n].std, y.cameras[n].std)
        for n in x.depth:
            np.testing.assert_array_equal(x.depth[n].median, y.depth[n].median)


# -- pipeline ------------------------------------------------------------------------------------


def test_budget_serves_the_earliest_first() -> None:
    b = Budget(100)
    b.take(250)  # more than the budget: fits, since nothing else is held
    order: list[int] = []

    def ask(rank: int) -> None:
        b.take(60, rank)
        order.append(rank)

    threads = []
    for rank in (3, 1, 2):
        threads.append(threading.Thread(target=ask, args=(rank,)))
        threads[-1].start()
        while len(b._queue) < len(threads):
            pass
    b.give(250)
    for n in (1, 2, 3):
        while len(order) < n:
            pass
        assert b.used == 60
        b.give(60)
    for t in threads:
        t.join()
    assert order == [1, 2, 3]
    b.take(100)
    waiting = threading.Thread(target=lambda: pytest.raises(Stopped, b.take, 1))
    waiting.start()
    b.stop()
    waiting.join(5)
    assert not waiting.is_alive()


def test_track_puts_chunks_in_order(tmp_path: Path) -> None:
    t = Track(tmp_path)
    blobs = [bytes([i]) * (SPOOL_BYTES // 3 + i) for i in range(5)]
    for i in (2, 0, 4, 1, 3):
        t.put(i, Piece(blobs[i], worst=40.0 - i, error=i, tables=1, nan=i == 3), 10 * i, 10)
    assert len(t) == 5 and (t.worst, t.error, t.tables, t.nan) == (36.0, 4, 5, True)
    for _ in range(2):
        assert list(t) == [(b, 10 * i, 10) for i, b in enumerate(blobs)]
    assert not list(tmp_path.iterdir())  # on Linux the file has no name
    t.close()


def test_decoded_bytes_stay_within_the_budget(tmp_path: Path) -> None:
    data = ArrayFrames(np.zeros((400, 100, 100, 3), np.uint8))
    # 8.1 MB are read first; the other 3.9 MB wait until all of that is encoded
    budget, most = Budget(9_000_000), 0

    def job(frames: np.ndarray[Any, Any], start: int) -> Piece:
        nonlocal most
        most = max(most, budget.used)
        return Piece(bytes([start // 10]) * len(frames))

    with ThreadPoolExecutor(3) as pool:
        jobs = EpisodeJobs(pool, budget, tmp_path)
        a, b = jobs.track(), jobs.track()
        seen: list[int] = []
        jobs.encode(data, 10, {a: job, b: job}, lambda w: seen.append(len(w)))
        jobs.wait()
    assert list(a) == list(b) == [(bytes([i]) * 10, 10 * i, 10) for i in range(40)]
    assert sum(seen) == 400 and 0 < most <= budget.limit and budget.used == 0
    jobs.close()
