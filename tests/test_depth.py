"""Depth and point cloud streams: storage, readers, loader point clouds, tools and dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.depth import (
    Intrinsics,
    PointCloudSpec,
    backproject,
    colorize,
    depth_in_metres,
    depth_to_cloud,
    farthest_point_sample,
    find_exact_step,
    fits_uint16,
    guess_unit,
    quantize,
)
from gripstream.format import GsxDataset, PackOptions
from gripstream.format.shard import FORMAT_VERSION, read_footer
from gripstream.format.writer import MAX_LOWDIM_CHUNK_BYTES, pack
from gripstream.schema import Episode, Stream, StreamKind
from gripstream.testing import make_episode

pytest.importorskip("av")
pytest.importorskip("zstandard")


def _depth_episode(index: int = 0, frames: int = 30, size: tuple[int, int] = (24, 32)) -> Episode:
    return make_episode(index, num_frames=frames, fps=10, image_size=size, depth_cameras=1)


def _add(ep: Episode, name: str, kind: StreamKind, data: np.ndarray) -> None:
    ep.streams[name] = Stream(name, kind, data, ep.streams["action"].timestamps.copy())


# -- quantization ------------------------------------------------------------------------------


def test_quantize_integer_depth_is_exact() -> None:
    d = np.array([[0, 1, 65535], [812, 1000, 7]], dtype=np.uint16)
    q = quantize(d[None])
    assert q.exact and q.max_error == 0 and q.data.dtype == np.uint16
    assert fits_uint16(d.astype(np.int32))
    assert not fits_uint16(np.array([-1, 5], dtype=np.int32))
    assert not fits_uint16(np.array([70000], dtype=np.int64))
    with pytest.raises(ValueError):
        quantize(np.array([[70000]], dtype=np.int32))


def test_quantize_float_finds_exact_step() -> None:
    mm = np.random.default_rng(0).integers(300, 3000, size=(4, 8, 8))
    metres = (mm / 1000.0).astype(np.float32)
    metres[:, 0, 0] = np.nan
    q = quantize(metres)
    assert q.step == pytest.approx(0.001) and q.exact and q.invalid == "nan"
    tum = (np.arange(1, 200) / 5000.0).astype(np.float32)[None]  # TUM's 1/5000 m PNG unit
    assert find_exact_step(tum) == pytest.approx(0.0002)
    floats_mm = mm.astype(np.float32)  # float millimetres: unit 1 mm, step of one value
    assert guess_unit(floats_mm) == pytest.approx(0.001)
    assert guess_unit(metres) == 1.0
    assert quantize(floats_mm, None, 0.001).exact


def test_quantize_float_error_is_half_a_step() -> None:
    rng = np.random.default_rng(1)
    d = rng.uniform(0.2, 3.0, size=(5, 16, 16)).astype(np.float32)
    d[0, 0, :4] = [0.0, -1.0, np.inf, 1e-7]  # invalid, and below half a step
    q = quantize(d, step=0.001)
    assert not q.exact and q.invalid == "zero"
    assert q.max_error <= 0.0005 + 1e-7
    assert (q.data[0, 0, :4] == 0).all()


# -- packing and reading -----------------------------------------------------------------------


def test_depth_and_points_round_trip(tmp_path: Path) -> None:
    ep = _depth_episode(frames=30)
    d16 = ep.streams["observation.depth.cam0"].data
    _add(ep, "observation.depth.metres", StreamKind.DEPTH, (d16 / 1000.0).astype(np.float32))
    smooth = np.random.default_rng(2).uniform(0.3, 2.0, size=d16.shape).astype(np.float32)
    smooth[:, 0, :3] = [np.nan, -0.0, np.inf]
    _add(ep, "observation.depth.sim", StreamKind.DEPTH, smooth)
    # Kinect-style depth from integer disparity: few distinct floats, none on a mm grid
    disp = np.random.default_rng(4).integers(400, 1000, size=d16.shape)
    kinect = (1.0 / (2.85e-3 * disp + 1.1e-2)).astype(np.float32)
    kinect[:, :, :2] = np.nan
    _add(ep, "observation.depth.kinect", StreamKind.DEPTH, kinect)
    _add(ep, "observation.depth.int32", StreamKind.DEPTH, d16.astype(np.int32))
    wide = d16.astype(np.int32) + 70000  # beyond 16 bits, but few values: a value table
    _add(ep, "observation.depth.wide", StreamKind.DEPTH, wide)
    cloud = np.random.default_rng(3).normal(size=(30, 4096, 6)).astype(np.float32)
    _add(ep, "observation.points.cloud", StreamKind.POINTS, cloud)
    manifest = pack([ep, ep], tmp_path, PackOptions(profile="random_access"))
    assert manifest["version"] == FORMAT_VERSION >= 2
    streams = manifest["streams"]
    assert streams["observation.depth.cam0"]["depth_unit"] == 0.001
    assert streams["observation.depth.cam0"]["intrinsics"]["fx"] == 32.0
    assert streams["observation.depth.metres"]["depth_unit"] == 1.0
    ds = GsxDataset(tmp_path)
    footer = read_footer(tmp_path / "shards" / "shard-00000.gsx")
    assert footer["version"] == FORMAT_VERSION
    meta = footer["episodes"][0]["streams"]
    assert meta["observation.depth.cam0"]["codec"] == "ffv1"
    assert meta["observation.depth.cam0"]["intra"] is True
    for name in ("wide", "kinect", "sim"):
        m = meta[f"observation.depth.{name}"]
        assert m["codec"] == "ffv1" and m["depth_tables"] == len(m["chunks"]), name
    assert meta["observation.depth.metres"]["depth_max_error"] == 0.0
    assert meta["observation.depth.kinect"]["depth_max_error"] == 0.0
    # a cloud chunk stays under the raw byte cap
    per = 4096 * 6 * 4
    assert all(
        c[3] * per <= MAX_LOWDIM_CHUNK_BYTES for c in meta["observation.points.cloud"]["chunks"]
    )
    for name, arr in [
        ("observation.depth.cam0", d16),
        ("observation.depth.metres", ep.streams["observation.depth.metres"].data),
        ("observation.depth.int32", d16.astype(np.int32)),
        ("observation.depth.wide", wide),
        ("observation.depth.kinect", kinect),
        ("observation.depth.sim", smooth),
        ("observation.points.cloud", cloud),
    ]:
        back = ds.read(1, name)
        assert back.dtype == arr.dtype and np.array_equal(back, arr, equal_nan=True), name
        assert np.array_equal(ds.read(0, name, 17, 18)[0], arr[17], equal_nan=True), name
        idx = np.array([29, 3, 3, 12])
        assert np.array_equal(ds.read_indices(0, name, idx), arr[idx], equal_nan=True), name
    sim = ds.read(0, "observation.depth.sim")
    assert np.signbit(sim[0, 0, 1]) and np.isposinf(sim[0, 0, 2])  # tables keep every bit
    assert ds.episode(0).streams["observation.depth.cam0"].kind is StreamKind.DEPTH


def test_continuous_and_wide_depth(tmp_path: Path) -> None:
    """Too many distinct values for a table: floats get a step, wide integers zstd."""
    ep = _depth_episode(frames=4)
    rng = np.random.default_rng(5)
    cont = rng.uniform(0.3, 2.0, size=(4, 160, 160)).astype(np.float32)
    cont[1, :10] = np.nan
    _add(ep, "observation.depth.cont", StreamKind.DEPTH, cont)
    wide = rng.integers(0, 10**6, size=(4, 160, 160)).astype(np.int32)
    _add(ep, "observation.depth.wide", StreamKind.DEPTH, wide)
    pack([ep], tmp_path)
    meta = read_footer(tmp_path / "shards" / "shard-00000.gsx")["episodes"][0]["streams"]
    c = meta["observation.depth.cont"]
    assert c["codec"] == "ffv1" and c["depth_tables"] == 0 and c["depth_invalid"] == "nan"
    assert 0 < c["depth_max_error"] <= 0.0005 + 1e-7
    assert meta["observation.depth.wide"]["codec"] == "zstd-shuffle"
    ds = GsxDataset(tmp_path)
    back = ds.read(0, "observation.depth.cont")
    assert np.isnan(back[1, :10]).all()
    ok = np.isfinite(cont)
    assert np.abs(back[ok] - cont[ok]).max() <= 0.0005 + 1e-6
    assert np.array_equal(ds.read(0, "observation.depth.wide"), wide)


def test_value_table_helpers() -> None:
    from gripstream.depth import distinct_count, from_table, value_table

    a = np.array([[3.0, np.nan, -0.0], [0.0, 3.0, -1.5]], dtype=np.float32)
    made = value_table(a)
    assert made is not None
    table, idx = made
    assert table.tolist() == [-1.5, 0.0, -0.0, 3.0] or table.tolist() == [-1.5, -0.0, 0.0, 3.0]
    assert idx[0, 1] == 0 and idx[0, 0] == idx[1, 1] == 4
    back = from_table(idx, table)
    assert np.array_equal(back.view(np.uint32)[~np.isnan(a)], a.view(np.uint32)[~np.isnan(a)])
    ints = np.array([5, 70000, 5, 9], dtype=np.int64)
    t, i = value_table(ints)  # type: ignore[misc]
    assert t.tolist() == [5, 9, 70000] and i.tolist() == [1, 3, 1, 2]
    assert np.array_equal(from_table(i, t), ints)
    assert distinct_count(np.array([1, 1, 2], np.uint16)) == 2
    assert distinct_count(np.array([np.nan, 1.0, 1.0])) == 1
    assert value_table(np.arange(70000, dtype=np.int32)) is None


def test_depth_resolution_and_zstd_options(tmp_path: Path) -> None:
    ep = _depth_episode(frames=12)
    metres = ep.streams["observation.depth.cam0"].data / 1000.0
    _add(ep, "observation.depth.m", StreamKind.DEPTH, metres.astype(np.float32))
    pack([ep], tmp_path / "coarse", PackOptions(depth_resolution=0.01))
    m = json.loads((tmp_path / "coarse" / "manifest.json").read_text())
    assert m["streams"]["observation.depth.m"]["depth_step"] == pytest.approx(0.01)
    err = np.abs(GsxDataset(tmp_path / "coarse").read(0, "observation.depth.m") - metres)
    assert err.max() <= 0.005 + 1e-6
    pack([ep], tmp_path / "z", PackOptions(depth_codec="zstd"))
    ds = GsxDataset(tmp_path / "z")
    assert ds._stream(0, "observation.depth.m").codec == "zstd-shuffle"
    assert np.array_equal(ds.read(0, "observation.depth.m"), metres.astype(np.float32))


def test_append_keeps_float_depth_step(tmp_path: Path) -> None:
    from gripstream.format.writer import DatasetWriter

    eps = [_depth_episode(i, frames=10) for i in range(2)]
    for ep in eps:
        d = ep.streams["observation.depth.cam0"].data
        smooth = d.astype(np.float32) / 1000.0 + np.float32(0.00037)
        _add(ep, "observation.depth.f", StreamKind.DEPTH, smooth)
    pack([eps[0]], tmp_path, PackOptions(depth_resolution=0.0002))
    w = DatasetWriter.resume(tmp_path)
    w.add(eps[1])
    w.close()
    ds = GsxDataset(tmp_path)
    steps = [ds._stream(e, "observation.depth.f").depth_step for e in range(2)]
    assert steps == [pytest.approx(0.0002)] * 2


# -- loader ------------------------------------------------------------------------------------


def test_loader_depth_in_metres_and_points(tmp_path: Path) -> None:
    from gripstream.loader import GsxFrameDataset

    ep = _depth_episode(frames=20)
    _add(ep, "observation.points.cloud", StreamKind.POINTS, np.zeros((20, 64, 3), np.float32))
    pack([ep], tmp_path)
    ds = GsxFrameDataset(tmp_path)
    item = ds[5]
    depth = item["observation.depth.cam0"]
    assert depth.shape == (1, 24, 32) and depth.dtype == np.float32
    src = ep.streams["observation.depth.cam0"].data[5] / 1000.0
    assert np.allclose(depth[0], src, atol=1e-6)
    assert (depth[0][:, :2] == 0).all()  # invalid band stays 0
    assert item["observation.points.cloud"].shape == (64, 3)
    hwc = GsxFrameDataset(
        tmp_path, image_layout="hwc", delta_timestamps={"observation.depth.cam0": [-0.1, 0.0]}
    )
    it = hwc[0]
    assert it["observation.depth.cam0"].shape == (2, 24, 32, 1)
    assert it["observation.depth.cam0_is_pad"].tolist() == [True, False]


def test_point_cloud_matches_back_projection(tmp_path: Path) -> None:
    from gripstream.loader import GsxFrameDataset

    ep = _depth_episode(frames=10)
    pack([ep], tmp_path)
    big = PointCloudSpec("observation.depth.cam0", num_points=2000, sampling="uniform")
    ds = GsxFrameDataset(
        tmp_path,
        point_clouds={
            "pc": big,
            "pc_rgb": {
                "depth": "observation.depth.cam0",
                "num_points": 128,
                "rgb": "observation.images.cam0",
            },
        },
    )
    item = ds[3]
    cloud, valid = item["pc"], item["pc_valid"]
    d = ep.streams["observation.depth.cam0"].data[3].astype(np.float64) / 1000.0
    fx = fy = 32.0
    cx, cy = 15.5, 11.5
    rows, cols = np.nonzero(d > 0)  # row-major order, as the loader back-projects
    z = d[rows, cols]
    ref = np.stack([(cols - cx) * z / fx, (rows - cy) * z / fy, z], axis=1)
    n = ref.shape[0]
    assert valid[:n].all() and not valid[n:].any()
    assert np.allclose(cloud[:n], ref, atol=1e-6)
    assert item["pc_rgb"].shape == (128, 6) and item["pc_rgb_valid"].all()
    rgb = item["pc_rgb"][:, 3:]
    assert rgb.min() >= 0 and rgb.max() <= 1
    again = ds[3]
    assert np.array_equal(again["pc_rgb"], item["pc_rgb"])  # seeded per sample


def test_point_cloud_options() -> None:
    d = np.full((10, 10), 1.0)
    d[0, 0] = 0
    intr = Intrinsics(10.0, 10.0, 4.5, 4.5, 10, 10)
    pts, pix = backproject(d, intr)
    assert pts.shape == (99, 3) and pix[0] == 1
    lift = np.eye(4)
    lift[2, 3] = 0.5
    spec = PointCloudSpec("d", num_points=16, transform=lift, bounds=((-1, -1, 1.4), (0, 1, 1.6)))
    cloud, pad = depth_to_cloud(d, spec, intr)
    assert np.allclose(cloud[~pad][:, 2], 1.5) and (cloud[~pad][:, 0] <= 0).all()
    far = PointCloudSpec("d", num_points=4, max_depth=0.5)
    cloud, pad = depth_to_cloud(d, far, intr)
    assert pad.all() and not cloud.any()
    # scaled intrinsics follow a resized image
    half = intr.scaled(5, 5)
    assert half.fx == 5.0 and half.cx == pytest.approx(2.0)
    fps = farthest_point_sample(np.array([[0, 0, 0], [0.1, 0, 0], [5, 0, 0], [5.1, 0, 0]]), 2)
    assert sorted(fps.tolist()) in ([0, 2], [0, 3])
    with pytest.raises(ValueError):
        PointCloudSpec("d", sampling="bogus")


def test_point_cloud_needs_intrinsics(tmp_path: Path) -> None:
    from gripstream.loader import GsxFrameDataset

    ep = _depth_episode(frames=5)
    ep.metadata.pop("intrinsics")
    pack([ep], tmp_path)
    with pytest.raises(ValueError, match="intrinsics"):
        GsxFrameDataset(tmp_path, point_clouds={"pc": PointCloudSpec("observation.depth.cam0")})
    ok = GsxFrameDataset(
        tmp_path,
        point_clouds={
            "pc": PointCloudSpec("observation.depth.cam0", 32, intrinsics=(32, 32, 15.5, 11.5))
        },
    )
    assert ok[0]["pc"].shape == (32, 3)


def test_depth_helpers() -> None:
    m = depth_in_metres(np.array([[0, 1500]], dtype=np.uint16), 0.001)
    assert m.tolist() == [[0.0, 1.5]]
    m = depth_in_metres(np.array([[np.nan, 812.0]], dtype=np.float32), 0.001)
    assert m[0, 0] == 0 and m[0, 1] == pytest.approx(0.812)
    rgb = colorize(np.array([[0.0, 1.1, 1.9]]), 1.0, 2.0)
    assert rgb.shape == (1, 3, 3) and (rgb[0, 0] == 0).all()
    assert rgb[0, 1, 2] > rgb[0, 1, 0] and rgb[0, 2, 0] > rgb[0, 2, 2]


# -- readers -----------------------------------------------------------------------------------


@pytest.mark.parametrize("flavor", ["mcap", "ros1"])
def test_ros_depth_points_and_camera_info(tmp_path: Path, flavor: str) -> None:
    pytest.importorskip("rosbags")
    from gripstream.ingest.ros import ROSReader
    from gripstream.testing.ros_fake import write_fake_rosbag

    path = write_fake_rosbag(tmp_path / "rec", flavor=flavor, depth=True)
    ep = ROSReader(path).read_episode(0)
    depth = ep.streams["observation.depth.camera"]
    src = make_episode(
        0,
        num_frames=20,
        fps=10,
        image_size=(24, 32),
        num_cameras=2,
        state_dim=6,
        action_dim=6,
        depth_cameras=1,
    )
    assert depth.kind is StreamKind.DEPTH and depth.data.dtype == np.uint16
    assert np.array_equal(depth.data, src.streams["observation.depth.cam0"].data)
    assert ep.metadata["intrinsics"]["observation.depth.camera"]["fx"] == 32.0
    assert ep.metadata["depth_units"]["observation.depth.camera"] == 0.001
    cloud = ep.streams["observation.points.camera_depth"]
    assert cloud.kind is StreamKind.POINTS and cloud.data.shape == (20, 24 * 32, 6)
    pack([ep], tmp_path / "packed")
    m = json.loads((tmp_path / "packed" / "manifest.json").read_text())
    assert m["streams"]["observation.depth.camera"]["intrinsics"]["cx"] == 15.5
    assert m["streams"]["observation.depth.camera"]["depth_unit"] == 0.001


def test_ros_variable_clouds_need_num_points() -> None:
    from gripstream.ingest.ros import resample_points

    pts = np.arange(30, dtype=np.float32).reshape(10, 3)
    assert resample_points(pts, 4).shape == (4, 3)
    padded = resample_points(pts, 12)
    assert np.isnan(padded[10:]).all() and np.array_equal(padded[:10], pts)


def test_rlds_depth_features(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    from gripstream.ingest.rlds import RLDSReader
    from gripstream.testing.rlds_fake import write_fake_rlds

    write_fake_rlds(tmp_path, num_episodes=2, depth=True, image_size=(16, 20))
    ep = RLDSReader(tmp_path).read_episode(0)
    src = (
        make_episode(
            0, num_frames=10, image_size=(16, 20), state_dim=7, action_dim=7, depth_cameras=1
        )
        .streams["observation.depth.cam0"]
        .data
    )
    png = ep.streams["observation.depth.depth"]
    assert png.kind is StreamKind.DEPTH and png.data.dtype == np.uint16
    assert np.array_equal(png.data, src)
    tensor = ep.streams["observation.depth.wrist_depth"]
    assert tensor.kind is StreamKind.DEPTH and tensor.data.shape == (10, 16, 20)
    assert "observation.images.depth" not in ep.streams


def test_hdf5_and_zarr_depth(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    zarr = pytest.importorskip("zarr")
    from gripstream.ingest import open_dataset

    d = np.random.default_rng(0).uniform(0.5, 2, size=(8, 16, 16, 1)).astype(np.float32)
    pc = np.random.default_rng(1).normal(size=(8, 128, 6)).astype(np.float32)
    with h5py.File(tmp_path / "rm.hdf5", "w") as f:
        g = f.create_group("data/demo_0")
        g["actions"] = np.zeros((8, 7), np.float32)
        g["obs/agentview_depth"] = d
        g["obs/point_cloud"] = pc
        g["obs/eef_pos"] = np.zeros((8, 3), np.float32)
    ep = open_dataset(tmp_path / "rm.hdf5").read_episode(0)
    assert ep.streams["observation.depth.agentview_depth"].data.shape == (8, 16, 16)
    assert ep.streams["observation.points.point_cloud"].kind is StreamKind.POINTS
    root = zarr.open_group(str(tmp_path / "dp3.zarr"), mode="w")
    root.create_group("meta")["episode_ends"] = np.array([4, 8])
    data = root.create_group("data")
    data["depth"] = d[..., 0]
    data["point_cloud"] = pc
    data["action"] = np.zeros((8, 4), np.float32)
    ep = open_dataset(tmp_path / "dp3.zarr").read_episode(1)
    assert ep.streams["observation.depth.depth"].data.shape == (4, 16, 16)
    assert ep.streams["observation.points.point_cloud"].data.shape == (4, 128, 6)


# -- tools, quality, dashboard, export ---------------------------------------------------------


def test_subset_copies_depth(tmp_path: Path) -> None:
    from gripstream.tools import subset

    eps = [_depth_episode(i, frames=10) for i in range(3)]
    pack(eps, tmp_path / "src")
    subset(tmp_path / "src", tmp_path / "sub", positions=[2])
    back = GsxDataset(tmp_path / "sub").read(0, "observation.depth.cam0")
    assert np.array_equal(back, eps[2].streams["observation.depth.cam0"].data)


def test_quality_flags_depth_dropout(tmp_path: Path) -> None:
    from gripstream.quality import QualityConfig, check_dataset

    ep = _depth_episode(frames=30)
    ep.streams["observation.depth.cam0"].data[10:16] = 0
    metres = ep.streams["observation.depth.cam0"].data / 1000.0
    _add(ep, "observation.depth.m", StreamKind.DEPTH, np.where(metres > 0, metres, np.nan))
    pack([ep], tmp_path)
    (result,) = check_dataset(tmp_path, QualityConfig())
    assert not [f for f in result.flags if f.check == "non_finite"]  # NaN depth is normal
    drop = [f for f in result.flags if f.check == "depth_dropout" and f.stream.endswith("cam0")]
    assert len(drop) == 1 and drop[0].start == 10 and drop[0].end == 16
    assert "depth_valid_frac.observation.depth.cam0" in result.metrics


def test_review_shows_depth(tmp_path: Path) -> None:
    from gripstream.review.server import ReviewApp

    ep = _depth_episode(frames=12)
    _add(ep, "observation.points.cloud", StreamKind.POINTS, np.zeros((12, 16, 3), np.float32))
    pack([ep], tmp_path / "ds")
    app = ReviewApp([tmp_path / "ds"], cache_dir=tmp_path / "cache")
    ds_id = next(iter(app.datasets))
    data = app.datasets[ds_id].episode(0)
    cam = data["cameras"]["observation.depth.cam0"]
    assert cam["kind"] == "depth" and 0.8 < cam["range"][0] < cam["range"][1] < 1.5
    assert "observation.points.cloud" not in data["lowdim"]
    mp4 = app.video_path(ds_id, 0, "observation.depth.cam0")
    import av

    with av.open(str(mp4)) as c:
        frames = list(c.decode(video=0))
    assert len(frames) == 12


def test_lerobot_export_and_adapter_skip_depth(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    from gripstream.export import export_lerobot
    from gripstream.integrations.lerobot import feature_specs

    ep = _depth_episode(frames=10)
    skipped: list[str] = []
    info = export_lerobot([ep], tmp_path / "lr", skipped=skipped)
    assert skipped == ["observation.depth.cam0"]
    assert "observation.depth.cam0" not in info["features"]
    pack([ep], tmp_path / "gsx")
    m = json.loads((tmp_path / "gsx" / "manifest.json").read_text())
    assert "observation.depth.cam0" not in feature_specs(m)


# -- one unit per stream -------------------------------------------------------------------------

DEPTH = "observation.depth.cam0"


def _depth_in(unit: float, index: int = 0) -> Episode:
    """An episode whose depth camera sees a wall 1 m away, in values of `unit` metres."""
    ep = _depth_episode(index, frames=6)
    s = ep.streams[DEPTH]
    wall = np.full(s.data.shape, round(1 / unit), np.uint16)
    ep.streams[DEPTH] = Stream(DEPTH, StreamKind.DEPTH, wall, s.timestamps)
    ep.metadata["depth_units"] = {DEPTH: unit}
    return ep


def test_datasets_with_other_depth_units_are_not_merged(tmp_path: Path) -> None:
    from gripstream.loader import GsxFrameDataset, MixtureDataset
    from gripstream.tools import merge

    roots = [tmp_path / "mm", tmp_path / "tenth", tmp_path / "also_mm"]
    for root, unit in zip(roots, (0.001, 0.0001, 0.001 * (1 + 5e-8)), strict=True):
        pack([_depth_in(unit)], root, name=root.name)
    with pytest.raises(ValueError, match="0.001 m per value in mm but 0.0001 in tenth"):
        merge(roots[:2], tmp_path / "x")
    assert not (tmp_path / "x").exists()
    lowdim = ["action", "observation.state"]
    assert merge(roots[:2], tmp_path / "y", streams=lowdim)["num_episodes"] == 2
    assert merge([roots[0], roots[2]], tmp_path / "z")["num_episodes"] == 2  # rounding aside
    mix = MixtureDataset([GsxFrameDataset(r) for r in roots[:2]])  # what the error suggests
    np.testing.assert_allclose(mix[0][DEPTH], 1.0)
    np.testing.assert_allclose(mix[6][DEPTH], 1.0)


def test_an_episode_in_another_unit_is_not_appended(tmp_path: Path) -> None:
    from gripstream.format.writer import DatasetWriter

    for first, others in (([], [0.001, 0.0001]), ([0.001], [0.0001])):
        root = tmp_path / str(len(first))
        if first:
            pack([_depth_in(u) for u in first], root)
            w = DatasetWriter.resume(root)
        else:
            w = DatasetWriter(root)
        with pytest.raises(ValueError, match="0.0001 m per value, the dataset 0.001"):
            for i, unit in enumerate(others):
                w.add(_depth_in(unit, i + 1))
        w.abort()
        assert GsxDataset(root).num_episodes == 1


def test_mixed_units_of_older_datasets_load_in_metres(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """0.5.1 merged datasets with other units and kept the first one's in the manifest."""
    from gripstream import tools
    from gripstream.export import export
    from gripstream.loader import GsxFrameDataset
    from gripstream.review.media import depth_display_range

    for name, unit in (("mm", 0.001), ("tenth", 0.0001)):
        pack([_depth_in(unit)], tmp_path / name, name=name)
    monkeypatch.setattr(tools, "same_unit", lambda a, b: True)
    root = tmp_path / "merged"
    m = tools.merge([tmp_path / "mm", tmp_path / "tenth"], root)
    assert m["streams"][DEPTH]["depth_unit"] == 0.001
    cloud = {"cloud": PointCloudSpec(DEPTH, num_points=32, intrinsics=(30.0, 30.0, 16.0, 12.0))}
    single = GsxFrameDataset(root, point_clouds=cloud)
    stacked = GsxFrameDataset(root, delta_timestamps={DEPTH: [-0.1, 0.0]})
    for i in (0, 5, 6, 11):
        np.testing.assert_allclose(single[i][DEPTH], 1.0, rtol=1e-6)
        np.testing.assert_allclose(stacked[i][DEPTH], 1.0, rtol=1e-6)
        np.testing.assert_allclose(single[i]["cloud"][:, 2], 1.0, rtol=1e-6)
    ds = GsxDataset(root)
    assert [ds.depth_unit(e, DEPTH) for e in (0, 1)] == [0.001, 0.0001]
    assert [ds.episode(e).metadata["depth_units"] for e in (0, 1)] == [
        {DEPTH: 0.001},
        {DEPTH: 0.0001},
    ]
    pytest.importorskip("zarr")
    with pytest.raises(ValueError, match="0.0001 m per value, 0.001 in episode 0"):
        export(ds, tmp_path / "out.zarr", "zarr")  # an export has one unit too
    assert depth_display_range(ds, 0, DEPTH) == depth_display_range(ds, 1, DEPTH)


# -- a camera per episode ------------------------------------------------------------------------


def _intrinsics(f: float) -> dict[str, float]:
    return {"fx": f, "fy": f, "cx": 15.5, "cy": 11.5, "width": 32, "height": 24}


def _camera(f: float | None, index: int = 0) -> Episode:
    """An episode whose depth camera, of focal length `f`, sees a wall 1 m away: its 32 pixels
    span 31 / f metres. None: its source does not say."""
    ep = _depth_in(0.001, index)
    del ep.metadata["intrinsics"]
    if f is not None:
        ep.metadata["intrinsics"] = {DEPTH: _intrinsics(f)}
    return ep


def _widths(root: Path, **kwargs: Any) -> list[float]:
    """How wide the wall is in a point cloud of each episode."""
    from gripstream.loader import GsxFrameDataset

    spec = PointCloudSpec(DEPTH, num_points=24 * 32, sampling="uniform")
    ds = GsxFrameDataset(root, point_clouds={"cloud": spec}, **kwargs)
    starts = [r.start for r in map(ds.index.episode_range, range(len(ds.index.episodes)))]
    return [round(float(np.ptp(ds[i]["cloud"][:, 0])), 3) for i in starts]


@pytest.mark.parametrize("how", ["pack", "append", "merge"])
def test_every_episode_keeps_the_intrinsics_of_its_camera(how: str, tmp_path: Path) -> None:
    from gripstream.edits import Edits, EpisodeEdits
    from gripstream.format.writer import DatasetWriter
    from gripstream.tools import apply_edits, merge, subset

    cams = [31.0, 62.0, 31.0]
    eps = [_camera(f, i) for i, f in enumerate(cams)]
    root = tmp_path / "all"
    if how == "pack":
        pack(eps, root)
    elif how == "append":
        pack(eps[:1], root)
        with DatasetWriter.resume(root) as w:
            for ep in eps[1:]:
                w.add(ep)
    else:
        singles = [tmp_path / str(i) for i in range(3)]
        for ep, single in zip(eps, singles, strict=True):
            pack([ep], single)
        assert [_widths(s) for s in singles] == [[1.0], [0.5], [1.0]]
        merge(singles, root)
    assert _widths(root) == [1.0, 0.5, 1.0]
    ds = GsxDataset(root)
    want = [{DEPTH: _intrinsics(f)} for f in cams]
    assert [{DEPTH: ds.intrinsics(e, DEPTH)} for e in range(3)] == want
    assert [ds.episode(e).metadata["intrinsics"] for e in range(3)] == want
    # the stream table has those of the first episode, and only one that differs has its own
    assert ds.manifest["streams"][DEPTH]["intrinsics"] == _intrinsics(31.0)
    assert [e.get("intrinsics") for e in ds.manifest["episodes"]] == [None, want[1], None]

    # copies keep them: the first episode copied decides what the new stream table says
    second = subset(root, tmp_path / "second", [1])
    assert second["streams"][DEPTH]["intrinsics"] == _intrinsics(62.0)
    assert "intrinsics" not in second["episodes"][0]
    merge([tmp_path / "second", root], tmp_path / "four")
    assert _widths(tmp_path / "four") == [0.5, 1.0, 0.5, 1.0]
    Edits.load(root).set(1, EpisodeEdits(splits=[0.25]))
    assert _widths(root) == [1.0, 0.5, 0.5, 1.0]
    apply_edits(root, tmp_path / "edited")
    assert _widths(tmp_path / "edited") == [1.0, 0.5, 0.5, 1.0]


def test_intrinsics_nobody_stated_are_not_made_up(tmp_path: Path) -> None:
    from gripstream.tools import merge, subset

    known, unknown = tmp_path / "known", tmp_path / "unknown"
    pack([_camera(31.0)], known)
    pack([_camera(None, 1)], unknown)
    root = tmp_path / "merged"
    m = merge([known, unknown], root)
    assert [e.get("intrinsics") for e in m["episodes"]] == [None, {DEPTH: None}]
    for path in (root, tmp_path / "copy", tmp_path / "packed"):
        if path.name == "copy":
            subset(root, path, [0, 1])
        elif path.name == "packed":
            pack([GsxDataset(root).episode(i) for i in range(2)], path)
        assert GsxDataset(path).intrinsics(1, DEPTH) is None
        with pytest.raises(ValueError, match=r"1 of 2 episodes .* no intrinsics .*\[1\]"):
            _widths(path)
        assert _widths(path, episodes=[0]) == [1.0]
    # the other way round, the stream table has none, and the episode that says has its own
    m = merge([unknown, known], tmp_path / "turned")
    assert "intrinsics" not in m["streams"][DEPTH]
    assert _widths(tmp_path / "turned", episodes=[1]) == [1.0]
    # within a pack, an episode whose source does not say has the dataset's, as with the unit:
    # one of many bags without a CameraInfo is most likely from the same camera
    pack([_camera(31.0), _camera(None, 1)], tmp_path / "bags")
    assert _widths(tmp_path / "bags") == [1.0, 1.0]
