"""Camera intrinsics per episode: packs, appends and the dataset tools keep them; point clouds,
exports and playback use them."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.depth import PointCloudSpec
from gripstream.format import GsxDataset
from gripstream.format import distributed as dist
from gripstream.format.writer import pack, pack_reader
from gripstream.ingest.base import Reader
from gripstream.loader import GsxFrameDataset
from gripstream.schema import Episode
from gripstream.testing import make_episode
from gripstream.tools import apply_edits, merge, split, subset

pytest.importorskip("av")
pytest.importorskip("zstandard")

DEPTH = "observation.depth.cam0"
FRAMES = 6
PIXELS = 24 * 32


def _episode(index: int, focal: float | None) -> Episode:
    """A wall 1 m away from a 24x32 depth camera with this focal length in pixels (None: from a
    source without intrinsics)."""
    ep = make_episode(
        index, num_frames=FRAMES, fps=10, image_size=(24, 32), num_cameras=0, depth_cameras=1
    )
    ep.streams[DEPTH].data[:] = 1000
    if focal is None:
        del ep.metadata["intrinsics"]
    else:
        ep.metadata["intrinsics"][DEPTH].update(fx=focal, fy=focal)  # type: ignore[index]
    return ep


def _pack(root: Path, *focal: float | None, first: int = 0) -> dict[str, Any]:
    return pack([_episode(first + i, f) for i, f in enumerate(focal)], root, name=root.name)


def _clouds(root: Path, **kwargs: Any) -> np.ndarray:
    """The point cloud of every frame, with all pixels in it."""
    spec = PointCloudSpec(DEPTH, num_points=PIXELS, sampling="uniform")
    ds = GsxFrameDataset(root, point_clouds={"pc": spec}, **kwargs)
    return np.stack([ds[i]["pc"] for i in range(len(ds))])


def _focal(root: Path, name: str = DEPTH) -> list[float | None]:
    """The focal length each episode reads with, None where it has no intrinsics."""
    ds = GsxDataset(root)
    got = [ds.intrinsics(k, name) for k in range(ds.num_episodes)]
    meta = [ds.episode(k).metadata.get("intrinsics", {}) for k in range(ds.num_episodes)]
    assert got == [m.get(name) for m in meta]  # type: ignore[attr-defined]
    return [None if g is None else g["fx"] for g in got]


class _InMemory(Reader):
    def __init__(self, episodes: list[Episode]) -> None:
        self.episodes = episodes

    @property
    def num_episodes(self) -> int:
        return len(self.episodes)

    def read_episode(self, index: int) -> Episode:
        return self.episodes[index]


@pytest.mark.parametrize("how", ["merge", "append", "pack", "distributed"])
def test_clouds_are_the_same_as_in_each_source(tmp_path: Path, how: str) -> None:
    """The second camera has twice the focal length, so it sees half as much of the wall. Its
    clouds came out twice as wide, built with the intrinsics of the first."""
    a, b, out = (tmp_path / n for n in ("a", "b", "out"))
    _pack(a, 20.0)
    _pack(b, 40.0, first=1)
    want = np.concatenate([_clouds(a), _clouds(b)])
    widths = np.ptp(want[..., 0], axis=1)
    np.testing.assert_allclose(widths, [1.55] * FRAMES + [0.775] * FRAMES, rtol=1e-6)

    both = [_episode(0, 20.0), _episode(1, 40.0)]
    if how == "merge":
        m = merge([a, b], out)
    elif how == "append":
        shutil.copytree(a, out)
        m = pack_reader(_InMemory(both[1:]), out, append=True)
    elif how == "pack":
        m = pack(both, out)
    else:
        reader = _InMemory(both)
        dist.create_plan(dist.SourceSpec("memory"), out, unit_episodes=1, reader=reader)
        plan = dist.load_plan(out)
        assert [dist.pack_unit(out, plan, u, reader, "t", "w") for u in (0, 1)] == [1, 1]
        m = dist.merge(out)
    np.testing.assert_array_equal(_clouds(out), want)
    assert _focal(out) == [20.0, 40.0]
    # only the episode that differs from the stream entry says so, and hashes cover samples only
    assert m["streams"][DEPTH]["intrinsics"]["fx"] == 20.0
    assert [list(e.get("intrinsics", {})) for e in m["episodes"]] == [[], [DEPTH]]
    assert m["fingerprint"] == _pack(tmp_path / "one_camera", 20.0, 20.0)["fingerprint"]


def test_tools_keep_the_intrinsics_of_every_episode(tmp_path: Path) -> None:
    from gripstream.edits import Edits, EpisodeEdits

    src = tmp_path / "src"
    _pack(src, 20.0, 40.0, 20.0, 40.0)
    clouds = _clouds(src).reshape(4, FRAMES, PIXELS, 3)

    m = subset(src, tmp_path / "sub", [1, 2, 3])
    np.testing.assert_array_equal(_clouds(tmp_path / "sub"), np.concatenate(clouds[1:]))
    assert _focal(tmp_path / "sub") == [40.0, 20.0, 40.0]
    # the stream entry is that of the first episode, which is all that older versions read
    assert m["streams"][DEPTH]["intrinsics"]["fx"] == 40.0
    assert [DEPTH in e.get("intrinsics", {}) for e in m["episodes"]] == [False, True, False]
    assert not any("intrinsics" in e for e in subset(src, tmp_path / "b", [1, 3])["episodes"])
    m = subset(src, tmp_path / "no_depth", streams=["action"])
    assert "intrinsics" not in m["streams"]["action"]
    assert not any("intrinsics" in e for e in m["episodes"])

    for part, m in split(src, tmp_path / "parts", {"train": 0.5, "val": 0.5}).items():
        picked = [e["origin"]["position"] for e in m["episodes"]]
        assert _focal(tmp_path / "parts" / part) == [[20.0, 40.0][p % 2] for p in picked]

    _pack(tmp_path / "third", 30.0, first=4)
    front = "observation.depth.front"
    merge([src, tmp_path / "third"], tmp_path / "all", rename={DEPTH: front})
    assert _focal(tmp_path / "all", front) == [20.0, 40.0, 20.0, 40.0, 30.0]

    edits = Edits.load(src)
    edits.set(0, EpisodeEdits(end=0.35))
    edits.set(1, EpisodeEdits(splits=[0.25]))
    apply_edits(src, tmp_path / "cut")
    assert _focal(tmp_path / "cut") == [20.0, 40.0, 40.0, 20.0, 40.0]
    np.testing.assert_array_equal(_clouds(tmp_path / "cut"), _clouds(src))


@pytest.mark.parametrize("focal", [(20.0, None), (None, 40.0)])
def test_episodes_without_intrinsics_take_no_other_cameras(
    tmp_path: Path, focal: tuple[float | None, float | None]
) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _pack(a, focal[0])
    _pack(b, focal[1], first=1)
    merge([a, b], tmp_path / "merged")
    _pack(tmp_path / "packed", *focal)
    known = 0 if focal[0] else 1
    for root in (tmp_path / "merged", tmp_path / "packed"):
        assert _focal(root) == list(focal)
        with pytest.raises(
            ValueError, match=rf"no intrinsics .* for 1 of 2 episodes \({1 - known}\)"
        ):
            _clouds(root)
        np.testing.assert_array_equal(_clouds(root, episodes=[known]), _clouds([a, b][known]))
        given = PointCloudSpec(DEPTH, num_points=8, intrinsics=(30.0, 30.0, 15.5, 11.5))
        assert len(GsxFrameDataset(root, point_clouds={"pc": given})) == 2 * FRAMES


@pytest.mark.parametrize("target", ["robomimic", "aloha", "zarr", "rlds"])
def test_exports_bring_back_the_intrinsics_of_every_episode(tmp_path: Path, target: str) -> None:
    pytest.importorskip({"zarr": "zarr", "rlds": "PIL"}.get(target, "h5py"))
    from gripstream.export import export
    from gripstream.ingest import open_dataset

    focal = [20.0, 40.0, None, 20.0]
    _pack(tmp_path / "src", *focal)
    to, options = (target, {}) if target in ("zarr", "rlds") else ("hdf5", {"layout": target})
    res = export(GsxDataset(tmp_path / "src"), tmp_path / "out", to, **options)
    pack(open_dataset(res["path"]), tmp_path / "again")
    assert _focal(tmp_path / "again") == focal
    clouds = [_clouds(tmp_path / n, episodes=[0, 1, 3]) for n in ("src", "again")]
    np.testing.assert_array_equal(*clouds)


def test_exports_side_by_side_keep_their_own(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    from gripstream.export import export_hdf5
    from gripstream.ingest import open_dataset

    for k, focal in enumerate([(20.0, 30.0), (40.0, 50.0)]):
        export_hdf5([_episode(i, f) for i, f in enumerate(focal)], tmp_path / f"day{k}.hdf5")
    reader = open_dataset(tmp_path)
    got = [reader.read_episode(k).metadata["intrinsics"][DEPTH]["fx"] for k in (0, 1, 2, 3, 0)]
    assert got == [20.0, 30.0, 40.0, 50.0, 20.0]
    with h5py.File(tmp_path / "day1.hdf5", "a") as f:  # not an export: its camera is not known
        del f.attrs["gripstream"]
    assert "intrinsics" not in open_dataset(tmp_path).read_episode(2).metadata


def test_play_publishes_the_intrinsics_of_every_episode(tmp_path: Path) -> None:
    pytest.importorskip("rosbags")
    from gripstream.play import Player
    from gripstream.play.messages import typestore

    _pack(tmp_path, None, 20.0, 40.0)
    player, store = Player(tmp_path), typestore()
    got = [
        [
            float(store.deserialize_cdr(data, msgtype).k[0])
            for _, topic, msgtype, data in player.messages(pos)
            if topic == "/cam0/depth/camera_info"
        ]
        for pos in range(3)
    ]
    assert got == [[], [20.0] * FRAMES, [40.0] * FRAMES]


def test_a_recording_follows_the_camera(tmp_path: Path) -> None:
    """The camera is swapped between two episodes of one session."""
    pytest.importorskip("rosbags")
    from gripstream.play import Player
    from gripstream.record.recorder import Recorder
    from gripstream.record.ros2 import RosTopicRecorder, topic_plans

    _pack(tmp_path / "src", 20.0, 40.0, 20.0)
    player = Player(tmp_path / "src")
    topics = {topic: msgtype for topic, msgtype, _ in player.topics()}
    rec = Recorder(tmp_path / "live", quality=None)
    ros = RosTopicRecorder(rec, topic_plans(topics), info_topics=["/cam0/depth/camera_info"])
    for pos in range(3):
        rec.start_episode()
        for stamp, topic, msgtype, data in player.messages(pos, base_ns=(pos + 1) * 10**12):
            ros.handle(topic, msgtype, data, stamp)
        rec.stop_episode()
    rec.close()
    assert _focal(tmp_path / "live") == [20.0, 40.0, 20.0]
    np.testing.assert_array_equal(_clouds(tmp_path / "live"), _clouds(tmp_path / "src"))
