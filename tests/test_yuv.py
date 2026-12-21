"""Raw I420 camera output (`image_format="yuv420"`, M52): workers send 4:2:0 planes and the
loader converts them to RGB later; samples must match the RGB path to within rounding."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("av")

from gripstream.format import GsxDataset, PackOptions, pack  # noqa: E402
from gripstream.loader import (  # noqa: E402
    DeviceLoader,
    GsxFrameDataset,
    GsxTorchDataset,
    convert_yuv,
    make_dataloader,
    yuv_frames_to_rgb,
)
from gripstream.testing import make_episode  # noqa: E402
from gripstream.video import psnr  # noqa: E402

CAMS = ("observation.images.cam0", "observation.images.cam1")


@pytest.fixture(scope="module", params=["h264", "av1"])
def packed(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp(f"yuv_{request.param}") / "gsx"
    eps = [
        make_episode(i, num_frames=n, fps=10.0, image_size=(47, 63), num_cameras=2)
        for i, n in enumerate([30, 17, 25])
    ]
    pack(eps, root, PackOptions(profile="random_access", codec=request.param))
    return root


def test_read_yuv_planes_match_rgb(packed: Path) -> None:
    ds = GsxDataset(packed)
    coded = ds.stream_yuv_shape(CAMS[0])
    assert coded == (48, 64)  # odd sizes are padded to even
    rgb = ds.read(1, CAMS[0], 3, 9)
    yuv = ds.read(1, CAMS[0], 3, 9, yuv=True)
    assert yuv.shape == (6, 48 * 64 * 3 // 2) and yuv.dtype == np.uint8
    back = yuv_frames_to_rgb(torch.from_numpy(yuv), (48, 64, 47, 63), "hwc").numpy()
    assert back.shape == rgb.shape
    assert psnr(back, rgb) > 45
    idx = np.array([0, 5, 5, 2])
    got = ds.read_indices(1, CAMS[0], idx, yuv=True)
    assert np.array_equal(got[1], got[2]) and got.shape[0] == 4
    assert np.array_equal(got[0], ds.read(1, CAMS[0], 0, 1, yuv=True)[0])
    # low-dim streams ignore the flag
    a = ds.read(1, "observation.state", 0, 5, yuv=True)
    assert np.array_equal(a, ds.read(1, "observation.state", 0, 5))


def test_cursor_reads_give_the_same_planes(packed: Path) -> None:
    ds = GsxDataset(packed)
    want = ds.read(0, CAMS[1], 0, 12, yuv=True)
    ds.set_video_access("cursor")
    got = np.stack([ds.read(0, CAMS[1], i, i + 1, yuv=True)[0] for i in range(12)])
    assert np.array_equal(got, want)


@pytest.mark.parametrize("layout", ["chw", "hwc"])
def test_dataset_yuv_items_convert_to_rgb_items(packed: Path, layout: str) -> None:
    delta = {CAMS[0]: [-0.1, 0.0]}
    rgb = GsxFrameDataset(packed, delta_timestamps=delta, image_layout=layout)
    yuv = GsxFrameDataset(
        packed, delta_timestamps=delta, image_layout=layout, image_format="yuv420"
    )
    assert set(yuv.yuv_streams) == set(CAMS)
    assert yuv.yuv_streams[CAMS[0]] == (48, 64, 47, 63)
    for i in (0, 7, 40):
        a, b = rgb[i], yuv[i]
        assert b[CAMS[0]].shape == (2, 48 * 64 * 3 // 2)
        batch = convert_yuv(
            {k: torch.from_numpy(np.asarray(b[k])[None]) for k in CAMS}, yuv.yuv_streams, layout
        )
        for k in CAMS:
            assert batch[k].shape[1:] == a[k].shape
            assert psnr(batch[k][0].numpy(), a[k]) > 45


def test_yuv_needs_stored_size_and_no_camera_norm(packed: Path) -> None:
    ds = GsxFrameDataset(packed, image_size=(32, 32), image_format="yuv420")
    assert ds.yuv_streams == {}  # resized in the workers: stays RGB
    ds = GsxFrameDataset(packed, image_dtype="float", image_format="yuv420")
    assert ds.yuv_streams == {}
    with pytest.raises(ValueError):
        GsxFrameDataset(packed, image_format="nv12")


def test_ffv1_cameras_stay_rgb(tmp_path: Path) -> None:
    eps = [make_episode(0, num_frames=8, image_size=(16, 20), num_cameras=1)]
    pack(eps, tmp_path / "g", PackOptions(codec="ffv1"))
    ds = GsxFrameDataset(tmp_path / "g", image_format="yuv420")
    assert ds.yuv_streams == {}
    assert ds[0][CAMS[0]].shape == (3, 16, 20)


def test_loader_without_device_converts_in_workers(packed: Path) -> None:
    ref = make_dataloader(GsxTorchDataset(packed), batch_size=4, shuffle=None, num_workers=0)
    got = make_dataloader(
        GsxTorchDataset(packed), batch_size=4, shuffle=None, num_workers=0, image_format="yuv420"
    )
    for a, b in zip(ref, got, strict=True):
        for k in CAMS:
            assert b[k].dtype == torch.float32 and b[k].shape == a[k].shape
            assert (
                psnr((b[k] * 255).round().byte().numpy(), (a[k] * 255).round().byte().numpy()) > 45
            )
        assert torch.equal(a["observation.state"], b["observation.state"])


def test_device_loader_converts_on_device(packed: Path) -> None:
    ds = GsxTorchDataset(packed)
    loader = make_dataloader(
        ds,
        batch_size=4,
        shuffle=None,
        num_workers=0,
        device="cpu",
        image_format="yuv420",
        device_prefetch=0,
    )
    assert isinstance(loader, DeviceLoader) and set(loader.yuv_streams) == set(CAMS)
    ref = make_dataloader(GsxTorchDataset(packed), batch_size=4, shuffle=None, num_workers=0)
    for a, b in zip(ref, loader, strict=True):
        for k in CAMS:
            assert b[k].dtype == torch.float32 and b[k].shape == a[k].shape
            assert float((b[k] - a[k]).abs().mean()) < 2 / 255


def test_cpu_device_keeps_rgb_by_default(packed: Path) -> None:
    ds = GsxTorchDataset(packed)
    make_dataloader(ds, batch_size=4, shuffle=None, num_workers=0, device="cpu")
    assert ds.image_format == "rgb" and ds.yuv_streams == {}
