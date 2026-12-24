"""HDF5 (robomimic and ALOHA), Zarr and RLDS exports read back through gripstream's readers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gripstream.export import export, export_hdf5, export_rlds, export_zarr
from gripstream.export.common import resample_hold
from gripstream.ingest import open_dataset
from gripstream.schema import Episode, Stream, StreamKind
from gripstream.testing import make_episode

h5py = pytest.importorskip("h5py")
pytest.importorskip("zarr")
pytest.importorskip("PIL")

TARGETS = {
    "robomimic": ("hdf5", {"layout": "robomimic"}),
    "aloha": ("hdf5", {"layout": "aloha"}),
    "zarr": ("zarr", {}),
    "rlds_png": ("rlds", {"image_format": "png"}),
    "rlds_jpeg": ("rlds", {"image_format": "jpeg"}),
}


def _episodes(num: int = 3) -> list[Episode]:
    """Synthetic episodes with every stream kind and a mix of dtypes and shapes."""
    eps = []
    for i in range(num):
        ep = make_episode(
            i, num_frames=16 + i, image_size=(24, 32), depth_cameras=1, point_cloud=32
        )
        t = ep.streams["action"].timestamps
        n = t.shape[0]
        state = ep.streams["observation.state"]
        state.data = state.data.astype(np.float64) + 1e-12  # float64 must survive as is
        done = np.zeros((n, 1), dtype=np.float32)
        done[-1] = 1
        extra = {
            "next.reward": (StreamKind.OTHER, np.linspace(0, 1, n, dtype=np.float32)[:, None]),
            "next.done": (StreamKind.OTHER, done),
            "observation.step": (StreamKind.STATE, np.arange(n, dtype=np.int64) - 3),
            "observation.contact": (StreamKind.STATE, (np.arange(n) % 3 == 0)),
            "language.embedding": (StreamKind.OTHER, np.full((n, 4), i, dtype=np.float16)),
        }
        for name, (kind, data) in extra.items():
            ep.streams[name] = Stream(name, kind, data, t.copy())
        ep.metadata["names"] = {"action": [f"j{k}" for k in range(7)]}
        if i == 1:
            ep.task = "second task"
        eps.append(ep)
    return eps


def _read(target: str, res: dict[str, Any], out: Path) -> Any:
    return open_dataset(res["path"] if target == "robomimic" else out)


def _psnr(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> float:
    from gripstream.video import psnr

    return float(psnr(a, b))


@pytest.mark.parametrize("target", sorted(TARGETS))
def test_roundtrip(target: str, tmp_path: Path) -> None:
    eps = _episodes()
    to, opts = TARGETS[target]
    out = tmp_path / target
    res = export(eps, out, to, **opts)
    assert res["episodes"] == 3 and res["steps"] == sum(
        e.streams["action"].num_samples for e in eps
    )
    assert res["fps"] == 30.0 and not res["skipped"]
    reader = _read(target, res, out)
    assert reader.num_episodes == 3
    for i, src in enumerate(eps):
        got = reader.read_episode(i)
        assert set(got.streams) == set(src.streams)
        assert got.task == src.task
        for name, s in src.streams.items():
            g = got.streams[name]
            assert g.kind is s.kind, name
            assert g.data.dtype == s.data.dtype and g.data.shape == s.data.shape, name
            np.testing.assert_allclose(g.timestamps, s.timestamps, atol=1e-9)
            if s.kind is StreamKind.CAMERA and target == "rlds_jpeg":
                assert _psnr(g.data, s.data) > 30, name
            else:
                np.testing.assert_array_equal(g.data, s.data, err_msg=name)
        assert got.metadata["intrinsics"] == src.metadata["intrinsics"]
        assert got.metadata["depth_units"] == src.metadata["depth_units"]
        assert got.metadata["names"] == {"action": [f"j{k}" for k in range(7)]}


def test_from_packed_dataset_matches(tmp_path: Path) -> None:
    pytest.importorskip("av")
    pytest.importorskip("zstandard")
    from gripstream.format import GsxDataset, PackOptions, pack

    eps = [make_episode(i, num_frames=12, image_size=(16, 16), depth_cameras=1) for i in range(2)]
    packed = tmp_path / "packed"
    pack(eps, packed, PackOptions(codec="ffv1"))
    ds = GsxDataset(packed)
    for target, (to, opts) in TARGETS.items():
        out = tmp_path / target
        res = export(ds, out, to, **opts)
        reader = _read(target, res, out)
        for i in range(2):
            a, b = ds.episode(i), reader.read_episode(i)
            assert set(a.streams) == set(b.streams)
            for name, s in a.streams.items():
                if s.kind is StreamKind.CAMERA and target == "rlds_jpeg":
                    continue
                np.testing.assert_array_equal(b.streams[name].data, s.data, err_msg=name)
            assert b.metadata["depth_units"] == {"observation.depth.cam0": 0.001}


def test_multirate_streams_go_on_one_grid(tmp_path: Path) -> None:
    ep = make_episode(0, num_frames=30, fps=30.0, image_size=(16, 16))
    t_fast = np.arange(90) / 90.0
    ep.streams["observation.imu"] = Stream(
        "observation.imu", StreamKind.STATE, np.arange(90, dtype=np.float32)[:, None], t_fast
    )
    res = export_zarr([ep], tmp_path / "z", fps=15.0)
    assert res["fps"] == 15.0 and res["steps"] == 15
    got = open_dataset(tmp_path / "z").read_episode(0)
    grid = np.arange(15) / 15.0
    np.testing.assert_array_equal(
        got.streams["observation.imu"].data,
        resample_hold(t_fast, ep.streams["observation.imu"].data, grid),
    )
    np.testing.assert_allclose(got.streams["action"].timestamps, grid)


def test_robomimic_layout(tmp_path: Path) -> None:
    eps = [make_episode(i, num_frames=10, image_size=(16, 16), depth_cameras=1) for i in range(2)]
    res = export_hdf5(eps, tmp_path / "rm.hdf5")
    with h5py.File(res["path"], "r") as f:
        assert json.loads(f["data"].attrs["env_args"])["env_name"] == "move the red blob"
        assert f["data"].attrs["total"] == 20
        demo = f["data/demo_1"]
        assert demo.attrs["num_samples"] == 10
        assert sorted(demo["obs"].keys()) == ["cam0_depth", "cam0_image", "state"]
        assert demo["obs/cam0_depth"].shape == (10, 16, 16, 1)
        # rewards and dones are filled in for robomimic but are not streams of the source
        np.testing.assert_array_equal(demo["dones"][()], [0] * 9 + [1])
        assert not demo["rewards"][()].any()
        nxt, obs = demo["next_obs/state"], demo["obs/state"][()]
        assert nxt.is_virtual
        np.testing.assert_array_equal(nxt[()], np.concatenate([obs[1:], obs[-1:]]))
        assert demo["obs/cam0_image"].compression == "gzip"
        assert demo["obs/cam0_image"].chunks == (1, 16, 16, 3)
    got = open_dataset(res["path"]).read_episode(1)
    assert "next.reward" not in got.streams and "next.done" not in got.streams


@pytest.mark.parametrize("compression", ["gzip", "lzf", "none"])
def test_hdf5_compressions(compression: str, tmp_path: Path) -> None:
    eps = [make_episode(0, num_frames=8, image_size=(16, 16))]
    res = export_hdf5(eps, tmp_path / "a", layout="aloha", compression=compression)
    assert (tmp_path / "a" / "episode_0.hdf5").exists()
    got = open_dataset(res["path"]).read_episode(0)
    np.testing.assert_array_equal(
        got.streams["observation.images.cam0"].data, eps[0].streams["observation.images.cam0"].data
    )
    with h5py.File(tmp_path / "a" / "episode_0.hdf5", "r") as f:
        assert f.attrs["compress"] == np.False_ and "qpos" in f["observations"]


def test_readers_without_the_stream_map(tmp_path: Path) -> None:
    """Other tools see plain robomimic, Zarr and RLDS data with the usual names."""
    import zarr

    eps = [make_episode(i, num_frames=10, image_size=(16, 16)) for i in range(2)]
    res = export_hdf5(eps, tmp_path / "rm.hdf5")
    with h5py.File(res["path"], "a") as f:
        del f.attrs["gripstream"]
    got = open_dataset(res["path"]).read_episode(0)
    assert {"action", "observation.state", "observation.images.cam0_image"} <= set(got.streams)

    export_zarr(eps, tmp_path / "z")
    root = zarr.open_group(str(tmp_path / "z"), mode="a")
    del root.attrs["gripstream"]
    got = open_dataset(tmp_path / "z").read_episode(1)
    assert set(got.streams) == {"action", "observation.state", "observation.images.cam0"}
    np.testing.assert_array_equal(got.streams["action"].data, eps[1].streams["action"].data)

    export_rlds(eps, tmp_path / "r", image_format="png")
    (tmp_path / "r" / "gripstream.json").unlink()
    got = open_dataset(tmp_path / "r").read_episode(1)
    assert {"action", "observation.state", "observation.images.cam0", "next.done"} == set(
        got.streams
    )
    assert got.task == "move the red blob"
    np.testing.assert_array_equal(got.streams["action"].data, eps[1].streams["action"].data)


def test_rlds_layout_and_shards(tmp_path: Path) -> None:
    eps = _episodes(4)
    res = export_rlds(eps, tmp_path / "out" / "1.0.0", shard_bytes=1, image_format="png")
    root = tmp_path / "out" / "1.0.0"
    assert res["name"] == "out" and res["shards"] == 4
    info = json.loads((root / "dataset_info.json").read_text())
    assert info["splits"][0]["shardLengths"] == ["1", "1", "1", "1"]
    assert (
        sorted(p.name for p in root.glob("*.tfrecord*"))[0] == "out-train.tfrecord-00000-of-00004"
    )
    feats = json.loads((root / "features.json").read_text())
    steps = feats["featuresDict"]["features"]["steps"]["sequence"]["feature"]["featuresDict"]
    keys = set(steps["features"])
    assert {"is_first", "is_last", "is_terminal", "reward", "action", "observation"} <= keys
    assert {"language_instruction", "language_embedding"} <= keys
    obs = steps["features"]["observation"]["featuresDict"]["features"]
    assert obs["cam0_depth"]["image"]["dtype"] == "uint16"
    assert obs["cloud"]["tensor"]["encoding"] == "zlib"
    assert obs["state"]["tensor"]["encoding"] == "bytes"  # float64 kept exact
    reader = open_dataset(root)
    assert [reader.read_episode(i).streams["action"].num_samples for i in range(4)] == [
        16,
        17,
        18,
        19,
    ]
    assert reader.read_episode(2).metadata["episode_index"] == 2


def test_rlds_done_must_be_binary(tmp_path: Path) -> None:
    eps = _episodes(2)
    eps[1].streams["next.done"].data[3] = 0.5
    with pytest.raises(ValueError, match="other than 0/1"):
        export_rlds(eps, tmp_path / "r")


def test_errors(tmp_path: Path) -> None:
    eps = _episodes(2)
    export_hdf5(eps, tmp_path / "x.hdf5")
    with pytest.raises(FileExistsError):
        export_hdf5(eps, tmp_path / "x.hdf5")
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "keep.txt").write_text("mine")
    with pytest.raises(FileExistsError):
        export_zarr(eps, tmp_path / "full")
    with pytest.raises(FileExistsError):
        export_rlds(eps, tmp_path / "full")
    assert (tmp_path / "full" / "keep.txt").read_text() == "mine"
    bad = _episodes(2)
    del bad[1].streams["observation.state"]
    with pytest.raises(ValueError, match="missing streams"):
        export_zarr(bad, tmp_path / "z")
    no_action = make_episode(0, num_frames=5, image_size=(8, 8))
    del no_action.streams["action"]
    with pytest.raises(ValueError, match="action"):
        export_hdf5([no_action], tmp_path / "al", layout="aloha")
    with pytest.raises(ValueError, match="no episodes"):
        export_rlds([], tmp_path / "empty")
    with pytest.raises(ValueError, match="unknown export target"):
        export(eps, tmp_path / "q", "csv")


def test_tfrecord_encoding(tmp_path: Path) -> None:
    from gripstream.export.tfrecord import (
        TFRecordWriter,
        _crc32c_py,
        _varint,
        _varints,
        crc32c,
        encode_example,
        example_parts,
        masked_crc,
    )
    from gripstream.ingest.rlds import index_tfrecord, parse_example

    vals = np.array([0, 1, 127, 128, 300, 2**31, -1, -300, 2**62], dtype=np.int64)
    assert _varints(vals) == b"".join(_varint(int(v)) for v in vals)
    assert _varints(np.array([1, 0, 1])) == b"\x01\x00\x01"
    assert crc32c(b"123456789") == 0xE3069283 == _crc32c_py(b"123456789")
    assert (
        crc32c(b"6789", crc32c(b"12345")) == 0xE3069283 == _crc32c_py(b"6789", _crc32c_py(b"12345"))
    )
    assert masked_crc(b"") == ((((0 >> 15) | (0 << 17)) + 0xA282EAD8) & 0xFFFFFFFF)

    ex = {"a": [b"x" * 300, b"y"], "b": np.arange(5, dtype=np.float32), "c": np.array([-2, 7])}
    parts, size = example_parts(ex)
    assert b"".join(parts) == encode_example(ex) and size == len(encode_example(ex))
    path = tmp_path / "r.tfrecord"
    with TFRecordWriter(path) as w:
        w.write((parts, size))
        w.write(encode_example({"d": [b"z"]}))
    (off, ln), _ = index_tfrecord(path)
    got = parse_example(path.read_bytes()[off : off + ln])
    assert got["a"] == [b"x" * 300, b"y"] and got["c"].tolist() == [-2, 7]
    np.testing.assert_array_equal(got["b"], np.arange(5, dtype=np.float32))


def test_cli_export_targets(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from gripstream.cli import app
    from gripstream.testing.zarr_fake import write_fake_zarr

    runner = CliRunner()
    src = write_fake_zarr(tmp_path / "buf.zarr", image_size=(16, 16))
    for args in (
        ["--to", "hdf5"],
        ["--to", "hdf5", "--hdf5-layout", "aloha", "--compression", "lzf"],
        ["--to", "zarr", "--out-fps", "5"],
        ["--to", "rlds", "--image-format", "png", "--name", "My Data"],
    ):
        out = tmp_path / "_".join(a.strip("-") for a in args)
        r = runner.invoke(app, ["export", str(src), "-o", str(out), "--fps", "10", *args])
        assert r.exit_code == 0, r.output
        assert "exported 3 episodes" in r.output
    assert (tmp_path / "to_hdf5" / "data.hdf5").exists()
    assert (
        tmp_path / "to_rlds_image-format_png_name_My Data" / "my_data-train.tfrecord-00000-of-00001"
    ).exists()
    got = open_dataset(tmp_path / "to_zarr_out-fps_5").read_episode(0)
    assert got.streams["action"].rate_hz == pytest.approx(5.0)
    r = runner.invoke(
        app, ["export", str(src), "-o", str(tmp_path / "to_zarr_out-fps_5"), "--to", "zarr"]
    )
    assert r.exit_code != 0 and "not an empty folder" in r.output
    r = runner.invoke(app, ["export", str(src), "-o", str(tmp_path / "q"), "--to", "csv"])
    assert r.exit_code != 0


def test_grid_helpers() -> None:
    from gripstream.export.common import source_fps

    ep = make_episode(0, num_frames=50, fps=50.0, image_size=(8, 8))
    jitter = (np.arange(50, dtype=np.float32) * np.float32(0.02)).astype(np.float64)
    cam = ep.streams["observation.images.cam0"]
    ep.streams["observation.images.cam0"] = Stream(cam.name, cam.kind, cam.data, jitter)
    assert source_fps(ep) == 50.0  # 50.00005 from float32 timestamps snaps to 50
    grid = np.arange(50) / 50.0
    assert resample_hold(jitter, cam.data, grid) is cam.data  # no copy when nothing moves
    ep2 = make_episode(0, num_frames=30, fps=29.97, image_size=(8, 8))
    assert source_fps(ep2) == pytest.approx(29.97, abs=1e-6)


@pytest.mark.parametrize("target", sorted(TARGETS))
def test_every_episode_keeps_the_intrinsics_of_its_camera(target: str, tmp_path: Path) -> None:
    """Episodes of several cameras come from merged datasets. None: not known for this one."""
    name = "observation.depth.cam0"
    eps = _episodes(4)
    first = eps[0].metadata["intrinsics"][name]
    for ep, own in zip(eps, (first, {**first, "fx": 99.0}, None, first), strict=True):
        ep.metadata["intrinsics"] = {name: own}
    to, opts = TARGETS[target]
    out = tmp_path / target
    reader = _read(target, export(eps, out, to, **opts), out)
    got = [reader.read_episode(i).metadata["intrinsics"] for i in range(4)]
    assert got == [ep.metadata["intrinsics"] for ep in eps]
