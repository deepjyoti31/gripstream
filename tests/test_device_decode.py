"""Camera decoding in the training process (`video_decode="device"`): the CPU stand-in for the
NVDEC path must give the same samples as decoding in loader workers.

Runs everywhere on CPU; the tests marked `cuda` also run the NVDEC path when a GPU is present.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("av")

from torch.utils.data import default_collate  # noqa: E402

from gripstream.format import PackOptions, pack  # noqa: E402
from gripstream.loader import (  # noqa: E402
    DeviceFrameDecoder,
    DeviceLoader,
    GsxFrameDataset,
    GsxTorchDataset,
    MixtureDataset,
    NumpyLoader,
    make_dataloader,
    yuv420_to_rgb,
)
from gripstream.testing import make_episode  # noqa: E402
from gripstream.video import PacketDecoder, encode_packets, psnr  # noqa: E402

CAMS = ("observation.images.cam0", "observation.images.cam1")
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")


def _pack(root: Path, codec: str = "h264", size: tuple[int, int] = (47, 63)) -> Path:
    eps = [
        make_episode(i, num_frames=n, fps=10.0, image_size=size, num_cameras=2)
        for i, n in enumerate([30, 17, 41, 25])
    ]
    pack(eps, root, PackOptions(profile="random_access", codec=codec))
    return root


@pytest.fixture(scope="module")
def packed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _pack(tmp_path_factory.mktemp("dev") / "gsx")  # odd sizes: coded size is padded


def _images(a: torch.Tensor) -> np.ndarray:
    if a.dtype == torch.float32:
        a = (a * 255).round().to(torch.uint8)
    return a.cpu().numpy()


def _compare(worker: dict, device: dict, exact: bool = False) -> None:
    assert set(worker) == set(device)
    for k, a in worker.items():
        b = device[k]
        if isinstance(a, torch.Tensor):
            assert b.shape == a.shape and b.dtype == a.dtype, (k, a.shape, b.shape)
            if k in CAMS:
                x, y = _images(a), _images(b)
                if exact:
                    assert np.array_equal(x, y), k
                else:
                    assert psnr(x, y) > 45, (k, psnr(x, y))
                    assert np.abs(x.astype(int) - y.astype(int)).max() <= 3
            else:
                assert torch.equal(a, b.cpu()), k
        else:
            assert a == b, k


def test_yuv420_to_rgb_matches_ffmpeg() -> None:
    rng = np.random.default_rng(0)
    t, h, w = 6, 48, 64
    yy, xx = np.mgrid[0:h, 0:w]
    frames = np.stack(
        [
            np.stack([(xx * 3 + i) % 256, (yy * 5 + 2 * i) % 256, (xx + yy) % 256], -1)
            for i in range(t)
        ]
    ).astype(np.uint8)
    frames[:, 10:30, 20:50] = rng.integers(0, 256, (t, 20, 30, 3))
    chunk = encode_packets(frames, 10.0, "h264", crf=18, gop=t)
    decoded = PacketDecoder().decode(chunk, "h264", (h, w))
    ref = np.stack([f.to_ndarray(format="rgb24") for f in decoded])
    planes = [
        torch.from_numpy(
            np.stack(
                [
                    np.frombuffer(f.planes[i], np.uint8).reshape(-1, f.planes[i].line_size)[
                        : f.planes[i].height, : f.planes[i].width
                    ]
                    for f in decoded
                ]
            )
        )
        for i in range(3)
    ]
    out = yuv420_to_rgb(*planes).permute(0, 2, 3, 1).numpy()
    assert out.shape == ref.shape
    assert psnr(out, ref) > 45
    assert np.abs(out.astype(int) - ref.astype(int)).max() <= 3
    # full range: mid grey stays mid grey, black and white stay at the ends
    y = torch.tensor([[[0, 128], [255, 128]]], dtype=torch.uint8)
    c = torch.full((1, 1, 1), 128, dtype=torch.uint8)
    rgb = yuv420_to_rgb(y, c, c, full_range=True)
    assert rgb[0, :, 0, 0].tolist() == [0, 0, 0] and rgb[0, :, 1, 0].tolist() == [255, 255, 255]


@pytest.mark.parametrize(("layout", "dtype"), [("chw", "uint8"), ("hwc", "float")])
def test_device_decode_matches_worker_decode(packed: Path, layout: str, dtype: str) -> None:
    kw = dict(
        delta_timestamps={CAMS[0]: [-0.2, -0.1, 0.0], "observation.state": [0.0]},
        chunk_len=5,
        image_layout=layout,
        image_dtype=dtype,
    )
    worker = GsxTorchDataset(packed, **kw)
    device = GsxTorchDataset(packed, video_decode="device", **kw)
    idx = np.random.default_rng(1).permutation(len(worker))[:48]
    item = device[int(idx[0])]
    assert item[CAMS[0]].shape == (3, 2) and item[CAMS[1]].shape == (2,)  # frame references
    bw = default_collate([worker[int(i)] for i in idx])
    bd = default_collate([device[int(i)] for i in idx])
    dec = DeviceFrameDecoder(device, "cpu", threads=2)
    _compare(bw, dec(bd))
    assert dec.stats["frames_served"] == 48 * 4


def test_lossless_streams_decode_identically(tmp_path: Path) -> None:
    root = _pack(tmp_path / "ffv1", codec="ffv1", size=(24, 32))
    worker = GsxTorchDataset(root, image_dtype="uint8")
    device = GsxTorchDataset(root, image_dtype="uint8", video_decode="device")
    idx = list(range(0, len(worker), 5))
    bw = default_collate([worker[i] for i in idx])
    bd = default_collate([device[i] for i in idx])
    _compare(bw, DeviceFrameDecoder(device, "cpu")(bd), exact=True)


def _batches(packed: Path, n: int = 24, **kw: object) -> tuple[dict, dict, GsxTorchDataset]:
    worker = GsxTorchDataset(packed, image_dtype="uint8", **kw)
    device = GsxTorchDataset(packed, image_dtype="uint8", video_decode="device", **kw)
    idx = np.random.default_rng(3).permutation(len(worker))[:n]
    bw = default_collate([worker[int(i)] for i in idx])
    bd = default_collate([device[int(i)] for i in idx])
    return bw, bd, device


@pytest.mark.parametrize(
    ("size", "mode"),
    [((20, 24), "stretch"), ((20, 24), "pad"), ((20, 24), "crop"), ((64, 80), "stretch")],
)
def test_device_decode_resizes_like_the_workers(
    packed: Path, size: tuple[int, int], mode: str
) -> None:
    kw = dict(image_size=size, resize_mode=mode, delta_timestamps={CAMS[0]: [-0.1, 0.0]})
    bw, bd, device = _batches(packed, **kw)
    dec = DeviceFrameDecoder(device, "cpu")
    assert dec.resized == set(CAMS) and dec.decoded[CAMS[0]] == (47, 63)
    out = dec(bd)
    assert out[CAMS[0]].shape == (24, 2, 3, *size)
    _compare(bw, out)


def test_device_decode_reads_stored_renditions(tmp_path: Path) -> None:
    eps = [
        make_episode(i, num_frames=n, fps=10.0, image_size=(48, 64), num_cameras=2)
        for i, n in enumerate([22, 31])
    ]
    root = tmp_path / "gsx"
    pack(eps, root, PackOptions(profile="random_access", renditions=("24x32",)))
    bw, bd, device = _batches(root, image_size=(24, 32))
    dec = DeviceFrameDecoder(device, "cpu")
    assert dec.source[CAMS[0]] == f"{CAMS[0]}@24x32" and not dec.resized
    assert dec.ds.camera_chunks(0, dec.source[CAMS[0]]).shape[:2] == (24, 32)
    _compare(bw, dec(bd))  # the same rendition chunks, decoded in another place
    bw, bd, device = _batches(root, image_size=(24, 32), use_renditions=False)
    dec = DeviceFrameDecoder(device, "cpu")
    assert dec.resized == set(CAMS) and dec.source[CAMS[0]] == CAMS[0]
    _compare(bw, dec(bd))


def test_decoder_decodes_a_prefix_then_the_whole_chunk(packed: Path) -> None:
    ds = GsxFrameDataset(packed, video_decode="device")
    dec = DeviceFrameDecoder(ds, "cpu", threads=1)
    lay = ds.ds.camera_chunks(0, CAMS[0])
    assert lay.coded_size == (48, 64) and lay.shape[:2] == (47, 63)
    first, count = int(lay.starts[1]), int(lay.counts[1])
    dec.decode(CAMS[0], np.array([[0, first]]))
    assert dec.stats["frames_decoded"] == 1  # a random read decodes only what it needs
    dec.decode(CAMS[0], np.array([[0, first + count - 1]]))
    assert dec.stats["frames_decoded"] == 1 + count  # second miss: the whole chunk
    dec.decode(CAMS[0], np.array([[0, first + 1], [0, first + 2]]))
    assert dec.stats["chunks_decoded"] == 2  # served from the cache


def test_device_loader_epochs_and_early_exit(packed: Path) -> None:
    ds = GsxTorchDataset(packed, chunk_len=4, image_dtype="uint8", video_decode="device")
    loader = make_dataloader(ds, batch_size=8, shuffle="chunk", num_workers=0, device="cpu")
    assert isinstance(loader, DeviceLoader)
    assert loader.batch_sampler.lanes == 1  # decoding happens in one place
    n = len(loader)
    for epoch in range(2):
        loader.set_epoch(epoch)
        batches = list(loader)
        assert len(batches) == n
        assert batches[0][CAMS[0]].shape == (8, 3, 47, 63)
        assert batches[0][CAMS[0]].dtype == torch.uint8
    for i, _ in enumerate(loader):  # leave an epoch early, then start the next one
        if i == 1:
            break
    assert len(list(loader)) == n
    loader.close()


def test_device_loader_reports_worker_errors(packed: Path) -> None:
    ds = GsxTorchDataset(packed, video_decode="device")

    def bad():  # type: ignore[no-untyped-def]
        yield default_collate([ds[0]])
        raise RuntimeError("boom")

    class Loader:
        dataset = ds

        def __iter__(self):  # type: ignore[no-untyped-def]
            return bad()

        def __len__(self) -> int:
            return 2

    with pytest.raises(RuntimeError, match="boom"):
        list(DeviceLoader(Loader(), device="cpu"))


def test_device_loader_takes_numpy_batches(packed: Path) -> None:
    ds = GsxFrameDataset(packed, image_dtype="uint8", video_decode="device", language=True)
    loader = DeviceLoader(NumpyLoader(ds, batch_size=4, num_workers=0), device="cpu", prefetch=0)
    batch = next(iter(loader))
    assert isinstance(batch["observation.state"], torch.Tensor)
    assert len(batch["language"]) == 4 and all(isinstance(t, str) for t in batch["language"])
    assert batch[CAMS[1]].shape == (4, 3, 47, 63)


def test_device_loader_only_moves_worker_decoded_batches(packed: Path) -> None:
    ds = GsxTorchDataset(packed)
    loader = make_dataloader(ds, batch_size=4, shuffle=None, num_workers=0, device="cpu")
    assert loader.decoder is None
    batch = next(iter(loader))
    assert batch[CAMS[0]].dtype == torch.float32


def test_device_mode_errors(packed: Path) -> None:
    with pytest.raises(ValueError, match="video_decode"):
        DeviceFrameDecoder(GsxFrameDataset(packed), "cpu")
    with pytest.raises(ValueError, match="video_decode"):
        GsxFrameDataset(packed, video_decode="gpu")
    with pytest.raises(ValueError, match="workers"):
        MixtureDataset([GsxFrameDataset(packed, video_decode="device")])


@pytest.mark.skipif(torch.cuda.is_available(), reason="checks the no-GPU fallback")
def test_hw_decoder_falls_back_to_software_without_a_gpu() -> None:
    frames = np.zeros((4, 32, 32, 3), np.uint8)
    chunk = encode_packets(frames, 10.0, "h264", gop=4)
    dec = PacketDecoder(hw_device="cuda:0")
    out = dec.decode(chunk, "h264", (32, 32))
    assert len(out) == 4 and out[0].format.name == "yuv420p"
    assert "h264 32x32" in dec.hw_fallbacks


@cuda
def test_nvdec_matches_worker_decode(tmp_path: Path) -> None:
    root = _pack(tmp_path / "big", size=(240, 320))  # above NVDEC's minimum frame size
    kw = dict(delta_timestamps={CAMS[0]: [-0.1, 0.0]}, chunk_len=4, image_dtype="uint8")
    worker = GsxTorchDataset(root, **kw)
    device = GsxTorchDataset(root, video_decode="device", **kw)
    idx = np.random.default_rng(2).permutation(len(worker))[:32]
    bw = default_collate([worker[int(i)] for i in idx])
    bd = default_collate([device[int(i)] for i in idx])
    dec = DeviceFrameDecoder(device, "cuda")
    out = dec(bd)
    assert dec.hw_fallbacks == {}, dec.hw_fallbacks
    assert out[CAMS[0]].is_cuda
    _compare(bw, out)
    loader = make_dataloader(device, batch_size=8, shuffle="chunk", num_workers=2, device="cuda")
    for batch in loader:
        assert batch[CAMS[1]].is_cuda and batch["action"].is_cuda
    loader.close()
