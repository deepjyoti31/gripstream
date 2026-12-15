"""Training-resolution renditions: resizing, packing, reading, loaders, tools and the CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from gripstream.format import GsxDataset, PackOptions
from gripstream.format.shard import read_footer
from gripstream.format.writer import DatasetWriter, pack
from gripstream.renditions import (
    add_rendition,
    drop_rendition,
    geometry,
    list_renditions,
    parse_size,
    rendition_shape,
    resize_frames,
    size_key,
)
from gripstream.schema import Episode, Stream, StreamKind
from gripstream.testing import make_episode
from gripstream.versioning import verify_hashes

pytest.importorskip("av")
pytest.importorskip("zstandard")

CAM = "observation.images.cam0"
DEPTH = "observation.depth.cam0"


def _episodes(n: int = 2, frames: int = 24) -> list[Episode]:
    eps = []
    for i in range(n):
        ep = make_episode(i, num_frames=frames, fps=10, image_size=(30, 40), depth_cameras=1)
        metres = ep.streams[DEPTH].data / 1000.0
        ep.streams["observation.depth.m"] = Stream(
            "observation.depth.m",
            StreamKind.DEPTH,
            np.where(metres > 0, metres, np.nan).astype(np.float32),
            ep.streams[DEPTH].timestamps.copy(),
        )
        eps.append(ep)
    return eps


LOSSLESS = {"codec": "ffv1", "profile": "random_access"}


# -- sizes and resizing ----------------------------------------------------------------------


def test_sizes_and_geometry() -> None:
    assert parse_size("224x224") == (224, 224) == parse_size(224) == parse_size((224, 224))
    assert parse_size("96X128") == (96, 128) and size_key((96, 128)) == "96x128"
    with pytest.raises(ValueError):
        parse_size("0x3")
    assert rendition_shape([480, 640, 3], "224x224") == [224, 224, 3]
    assert rendition_shape([480, 640], "96x96") == [96, 96]
    g = geometry((480, 640), "224x224", "pad")
    assert g.scaled == (168, 224) and g.offset == (28, 0) and g.crop == (0, 480, 0, 640)
    g = geometry((480, 640), "224x224", "crop")
    assert g.crop == (0, 480, 80, 560) and g.scaled == (224, 224)
    g = geometry((480, 640), "224x224", "stretch")
    assert g.scaled == (224, 224) and g.offset == (0, 0)
    with pytest.raises(ValueError):
        geometry((4, 4), 2, "zoom")


def test_resize_frames() -> None:
    flat = np.full((2, 48, 64, 3), 100, dtype=np.uint8)
    out = resize_frames(flat, "24x24", "stretch")
    assert out.shape == (2, 24, 24, 3) and (out == 100).all()  # the area filter averages
    pad = resize_frames(flat, "24x24", "pad")
    assert (pad[:, :3] == 0).all() and (pad[:, -3:] == 0).all() and (pad[:, 3:21] == 100).all()
    img = np.zeros((1, 40, 80, 3), dtype=np.uint8)
    img[:, :, 20:60] = 200  # the centre square
    crop = resize_frames(img, "20x20", "crop")
    assert crop.shape == (1, 20, 20, 3) and (crop == 200).all()
    d = np.arange(48 * 64, dtype=np.uint16).reshape(1, 48, 64)
    near = resize_frames(d, "24x32", "stretch", StreamKind.DEPTH)
    assert near.dtype == np.uint16 and set(near.ravel()) <= set(d.ravel())  # no blending
    f = resize_frames(d.astype(np.float32), "24x24", "pad", StreamKind.DEPTH)
    assert np.isnan(f[0, :3]).all() and not np.isnan(f[0, 3:21]).any()
    assert resize_frames(d, "48x64", "stretch", "depth") is d


def _area(n_in: int, n_out: int) -> np.ndarray:
    """(n_out, n_in) exact area-average weights."""
    s = n_in / n_out
    lo, hi = np.arange(n_out)[:, None] * s, (np.arange(n_out)[:, None] + 1) * s
    j = np.arange(n_in)[None]
    return np.clip(np.minimum(hi, j + 1) - np.maximum(lo, j), 0, None) / s


def test_resize_keeps_full_colour_resolution() -> None:
    # swscale averages RGB chroma over pixel pairs unless told not to, which blurs colour
    # edges of even-width frames; the area filter must see every pixel's colour
    img = np.random.default_rng(0).integers(0, 256, (1, 47, 56, 3), dtype=np.uint8)
    out = resize_frames(img, "20x24", "stretch")[0].astype(np.float64)
    ref = np.einsum("oh,hwc,pw->opc", _area(47, 20), img[0].astype(np.float64), _area(56, 24))
    assert np.abs(out - ref).max() <= 1.5


# -- packing and reading ---------------------------------------------------------------------


def test_pack_with_renditions_and_read(tmp_path: Path) -> None:
    eps = _episodes()
    m = pack(
        eps, tmp_path, PackOptions(renditions=("12x16", "8x8"), rendition_mode="pad", **LOSSLESS)
    )
    assert m["version"] >= 3
    assert m["streams"][CAM]["renditions"] == {
        "12x16": {"shape": [12, 16, 3], "mode": "pad"},
        "8x8": {"shape": [8, 8, 3], "mode": "pad"},
    }
    assert "renditions" not in m["streams"]["observation.state"]
    assert m["pack"]["renditions"] == ["12x16", "8x8"]
    assert set(m["episodes"][0]["rendition_hashes"]) == {
        f"{s}@{k}" for s in (CAM, DEPTH, "observation.depth.m") for k in ("12x16", "8x8")
    }
    ds = GsxDataset(tmp_path)
    assert ds.renditions(CAM)["8x8"]["mode"] == "pad"
    for name in (CAM, DEPTH, "observation.depth.m"):
        kind = StreamKind(m["streams"][name]["kind"])
        for key in ("12x16", "8x8"):
            want = resize_frames(eps[1].streams[name].data, key, "pad", kind)
            got = ds.read(1, f"{name}@{key}")
            assert got.dtype == want.dtype and np.array_equal(got, want, equal_nan=True), name
            idx = np.array([23, 2, 2])
            assert np.array_equal(
                ds.read_indices(1, f"{name}@{key}", idx), want[idx], equal_nan=True
            )
            assert np.array_equal(ds.timestamps(1, f"{name}@{key}"), ds.timestamps(1, name))
    footer = read_footer(tmp_path / "shards" / "shard-00000.gsx")
    r = footer["episodes"][0]["streams"][DEPTH]["renditions"]["8x8"]
    assert r["codec"] == "ffv1" and r["intra"] is True and len(r["chunks"]) > 1
    with pytest.raises(KeyError):
        ds.read(0, f"{CAM}@4x4")


def test_renditions_leave_the_fingerprint_alone(tmp_path: Path) -> None:
    eps = _episodes(1)
    a = pack(eps, tmp_path / "a", PackOptions(**LOSSLESS))
    b = pack(eps, tmp_path / "b", PackOptions(renditions=("8x8",), **LOSSLESS))
    assert a["fingerprint"] == b["fingerprint"]
    assert a["episodes"][0]["stream_hashes"] == b["episodes"][0]["stream_hashes"]
    assert b["total_bytes"] > a["total_bytes"]
    assert verify_hashes(tmp_path / "b") == ([], 1)


def test_zstd_depth_and_h264_renditions(tmp_path: Path) -> None:
    eps = _episodes(1)
    pack(eps, tmp_path, PackOptions(depth_codec="zstd", renditions=("16x20",)))
    ds = GsxDataset(tmp_path)
    got = ds.read(0, f"{DEPTH}@16x20")
    assert np.array_equal(got, resize_frames(eps[0].streams[DEPTH].data, "16x20", kind="depth"))
    cam = ds.read(0, f"{CAM}@16x20")
    assert cam.shape == (24, 16, 20, 3)
    from gripstream.video import psnr

    assert psnr(cam, resize_frames(eps[0].streams[CAM].data, "16x20")) > 25


# -- loaders ---------------------------------------------------------------------------------


def test_loader_reads_renditions_or_resizes(tmp_path: Path) -> None:
    from gripstream.loader import GsxFrameDataset

    pack(_episodes(), tmp_path, PackOptions(renditions=("12x16",), **LOSSLESS))
    kw = {"image_size": (12, 16), "image_dtype": "uint8", "delta_timestamps": {CAM: [-0.1, 0]}}
    stored = GsxFrameDataset(tmp_path, **kw)
    fly = GsxFrameDataset(tmp_path, use_renditions=False, **kw)
    assert stored._src[CAM] == f"{CAM}@12x16" and CAM in fly._resize
    for i in (0, 7, 30):
        a, b = stored[i], fly[i]
        assert a[CAM].shape == (2, 3, 12, 16) and a[DEPTH].shape == (1, 12, 16)
        for k in (CAM, DEPTH, "observation.depth.m"):
            assert np.array_equal(a[k], b[k]), k  # FFV1: the same pixels either way
    other = GsxFrameDataset(tmp_path, image_size="10x10", image_layout="hwc")
    assert other._resize and other[3][CAM].shape == (10, 10, 3)
    padded = GsxFrameDataset(tmp_path, image_size=(12, 16), resize_mode="pad")
    assert not padded._src  # stored copies are "stretch"
    with pytest.raises(ValueError):
        GsxFrameDataset(tmp_path, image_size=8, resize_mode="zoom")


def test_lerobot_adapter_image_size(tmp_path: Path) -> None:
    from gripstream.integrations.lerobot import LeRobotAdapter, feature_specs

    pack(_episodes(1), tmp_path, PackOptions(renditions=("12x16",), **LOSSLESS))
    m = json.loads((tmp_path / "manifest.json").read_text())
    assert feature_specs(m)[CAM] == ("VISUAL", (3, 30, 40))
    assert feature_specs(m, "12x16")[CAM] == ("VISUAL", (3, 12, 16))
    assert LeRobotAdapter(tmp_path, image_size=(12, 16)).specs[CAM][1] == (3, 12, 16)


# -- adding, dropping and copying ------------------------------------------------------------


def test_add_and_drop_on_a_packed_dataset(tmp_path: Path) -> None:
    eps = _episodes(3)
    opts = PackOptions(shard_bytes=1, **LOSSLESS)  # one shard per episode
    base = pack(eps, tmp_path / "ds", opts)
    ref = pack(eps, tmp_path / "ref", PackOptions(renditions=("8x8",), shard_bytes=1, **LOSSLESS))
    m = add_rendition(tmp_path / "ds", "8x8", workers=2)
    assert m["fingerprint"] == base["fingerprint"]
    assert [e["rendition_hashes"] for e in m["episodes"]] == [
        e["rendition_hashes"] for e in ref["episodes"]
    ]  # the same bytes as encoding at pack time
    assert m["lineage"][-1]["op"] == "rendition" and m["lineage"][-1]["action"] == "add"
    assert list_renditions(tmp_path / "ds")[CAM] == {"8x8": {"shape": [8, 8, 3], "mode": "stretch"}}
    assert verify_hashes(tmp_path / "ds") == ([], 3)
    ds = GsxDataset(tmp_path / "ds")
    assert np.array_equal(
        ds.read(2, f"{CAM}@8x8"), GsxDataset(tmp_path / "ref").read(2, f"{CAM}@8x8")
    )
    assert np.array_equal(ds.read(1, CAM), eps[1].streams[CAM].data)
    add_rendition(tmp_path / "ds", "4x6", streams=[DEPTH])
    assert set(list_renditions(tmp_path / "ds")[DEPTH]) == {"8x8", "4x6"}
    assert set(list_renditions(tmp_path / "ds")[CAM]) == {"8x8"}
    with pytest.raises(ValueError):
        add_rendition(tmp_path / "ds", "8x8", mode="crop")
    dropped = drop_rendition(tmp_path / "ds", "8x8")
    assert set(list_renditions(tmp_path / "ds")) == {DEPTH}
    assert "observation.images.cam0@8x8" not in dropped["episodes"][0]["rendition_hashes"]
    drop_rendition(tmp_path / "ds", "4x6")
    final = json.loads((tmp_path / "ds" / "manifest.json").read_text())
    assert (
        final["total_bytes"] == base["total_bytes"] and final["fingerprint"] == base["fingerprint"]
    )
    assert "rendition_hashes" not in final["episodes"][0]
    assert verify_hashes(tmp_path / "ds") == ([], 3)


def test_verify_catches_a_bad_rendition(tmp_path: Path) -> None:
    m = pack(_episodes(1), tmp_path, PackOptions(renditions=("8x8",), **LOSSLESS))
    m["episodes"][0]["rendition_hashes"][f"{CAM}@8x8"] = "0" * 64
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    problems, _ = verify_hashes(tmp_path)
    assert problems == [f"episode 0 rendition {CAM}@8x8: hash mismatch"]


def test_tools_copy_renditions(tmp_path: Path) -> None:
    from gripstream.tools import merge, subset

    eps = _episodes(3)
    pack(eps, tmp_path / "a", PackOptions(renditions=("8x8", "6x6"), **LOSSLESS))
    pack(eps, tmp_path / "b", PackOptions(renditions=("8x8",), **LOSSLESS))
    sub = subset(tmp_path / "a", tmp_path / "sub", positions=[2])
    assert set(sub["streams"][CAM]["renditions"]) == {"8x8", "6x6"}
    assert verify_hashes(tmp_path / "sub") == ([], 1)
    got = GsxDataset(tmp_path / "sub").read(0, f"{CAM}@6x6")
    assert np.array_equal(got, GsxDataset(tmp_path / "a").read(2, f"{CAM}@6x6"))
    merged = merge([tmp_path / "a", tmp_path / "b"], tmp_path / "m")
    assert set(merged["streams"][CAM]["renditions"]) == {"8x8"}  # what every source has
    assert set(merged["episodes"][0]["rendition_hashes"]) == {
        f"{s}@8x8" for s in (CAM, DEPTH, "observation.depth.m")
    }
    assert verify_hashes(tmp_path / "m") == ([], 6)
    GsxDataset(tmp_path / "m").read(5, f"{DEPTH}@8x8")


def test_append_keeps_renditions(tmp_path: Path) -> None:
    eps = _episodes(2)
    pack([eps[0]], tmp_path, PackOptions(**LOSSLESS))
    add_rendition(tmp_path, "8x8")
    w = DatasetWriter.resume(tmp_path)
    w.add(eps[1])
    m = w.close()
    assert f"{CAM}@8x8" in m["episodes"][1]["rendition_hashes"]
    want = resize_frames(eps[1].streams[CAM].data, "8x8")
    assert np.array_equal(GsxDataset(tmp_path).read(1, f"{CAM}@8x8"), want)


def test_rendition_cli(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from gripstream.cli import app

    pack(_episodes(1), tmp_path, PackOptions(**LOSSLESS))
    runner = CliRunner()
    r = runner.invoke(app, ["rendition", "add", str(tmp_path), "8x8", "--mode", "crop"])
    assert r.exit_code == 0, r.output
    r = runner.invoke(app, ["rendition", "list", str(tmp_path)])
    assert "8x8 (crop)" in r.output
    r = runner.invoke(app, ["info", str(tmp_path)])
    assert "renditions: 8x8 (crop)" in r.output
    r = runner.invoke(app, ["rendition", "drop", str(tmp_path), "8x8"])
    assert r.exit_code == 0, r.output
    assert "no renditions" in runner.invoke(app, ["rendition", "list", str(tmp_path)]).output
