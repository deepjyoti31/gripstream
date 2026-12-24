"""Shared-memory batch ring (M54): batches through the ring equal ordinary batches, held
batches stay intact, and slots go back to the workers once freed."""

from __future__ import annotations

import gc
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("av")

from gripstream.format import PackOptions, pack  # noqa: E402
from gripstream.loader import DeviceLoader, GsxTorchDataset, make_dataloader  # noqa: E402
from gripstream.loader.ring import BatchRing, RingLoader  # noqa: E402
from gripstream.testing import make_episode  # noqa: E402

CAM = "observation.images.cam0"


@pytest.fixture(scope="module")
def packed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("ring") / "gsx"
    eps = [make_episode(i, num_frames=n, image_size=(160, 192)) for i, n in enumerate([20, 13])]
    pack(eps, root, PackOptions(codec="h264", profile="random_access"))
    return root


def _loader(root: Path, ring: bool | None, **kw: object) -> object:
    ds = GsxTorchDataset(root, image_dtype="uint8")
    return make_dataloader(
        ds, batch_size=4, shuffle=None, num_workers=2, prefetch_factor=2, shm_ring=ring, **kw
    )


def _until(condition: Callable[[], bool]) -> None:
    """Wait for it to come true, for 30 s at most."""
    deadline = time.monotonic() + 30
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.02)


def test_ring_batches_equal_ordinary_batches(packed: Path) -> None:
    ring = _loader(packed, None)
    plain = _loader(packed, False)
    assert isinstance(ring, RingLoader) and not isinstance(plain, RingLoader)
    assert CAM in ring.ring.layout and "observation.state" not in ring.ring.layout
    got = list(ring)
    want = list(plain)
    assert len(got) == len(want) == len(ring)
    for a, b in zip(got, want, strict=True):
        assert set(a) == set(b)
        for k in a:
            if isinstance(a[k], torch.Tensor):
                assert torch.equal(a[k], b[k]), k
            else:
                assert a[k] == b[k]


def test_held_batches_stay_intact_and_slots_come_back(packed: Path) -> None:
    loader = _loader(packed, True)
    assert isinstance(loader, RingLoader)
    ring = loader.ring
    ring.wait = 0.2
    epoch = iter(loader)
    held = [next(epoch), next(epoch)]
    _until(lambda: ring.free.qsize() < ring.num_slots - 2)
    assert ring.free.qsize() < ring.num_slots - 2  # a third batch is in its slot
    del epoch  # the epoch is left unfinished, and that batch is never read
    first = [b[CAM].clone() for b in held]
    full = list(loader)  # more batches than free slots while two are held
    for b, ref in zip(held, first, strict=True):
        assert torch.equal(b[CAM], ref)
    plain = list(_loader(packed, False))
    for a, b in zip(full, plain, strict=True):
        assert torch.equal(a[CAM], b[CAM])
    # `a` too: the last batch has a slot if an earlier one waited too long for its own
    del held, full, first, a, b
    gc.collect()
    # every slot is free again, those of the batches that were never read included
    _until(lambda: ring.free.qsize() == ring.num_slots)
    assert ring.free.qsize() == ring.num_slots


def test_ring_is_skipped_when_workers_scale_or_without_workers(packed: Path) -> None:
    ds = GsxTorchDataset(packed, image_dtype="float")  # scaled in every item, in the workers
    assert not isinstance(make_dataloader(ds, batch_size=4, num_workers=2), RingLoader)
    ds = GsxTorchDataset(packed, image_dtype="uint8")
    assert not isinstance(make_dataloader(ds, batch_size=4, num_workers=0), RingLoader)


@pytest.mark.parametrize("shm_ring", [None, False])
def test_default_float_batches_leave_the_workers_as_uint8(
    packed: Path, shm_ring: bool | None
) -> None:
    """Scaling in the workers made the default loader slower than LeRobot's."""
    ds = GsxTorchDataset(packed)
    kw = {"batch_size": 4, "shuffle": None, "drop_last": False}
    loader = make_dataloader(ds, num_workers=2, prefetch_factor=2, shm_ring=shm_ring, **kw)
    assert isinstance(loader, DeviceLoader) and loader.device.type == "cpu"
    assert isinstance(loader.loader, RingLoader) == (shm_ring is None)
    sent = next(iter(loader.loader))
    assert sent[CAM].dtype == torch.uint8
    want = list(make_dataloader(ds, num_workers=0, **kw))
    for _ in range(2):  # epochs: the second one gets its slots back from the first
        got = list(loader)
        assert len(got) == len(want) == len(loader)
        for a, b in zip(got, want, strict=True):
            assert a[CAM].dtype == torch.float32 and torch.equal(a[CAM], b[CAM])
            assert torch.equal(a["action"], b["action"]) and a["task"] == b["task"]


def test_default_float_batches_are_pinned_for_a_gpu(
    packed: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A training loop that moves batches to its GPU by itself gets them in pinned memory."""
    pinned: list[torch.dtype] = []

    def pin(t: torch.Tensor) -> torch.Tensor:
        pinned.append(t.dtype)
        return t

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.Tensor, "pin_memory", pin)
    ds = GsxTorchDataset(packed)
    kw = {"batch_size": 4, "shuffle": None, "num_workers": 1, "device_prefetch": 0}
    next(iter(make_dataloader(ds, **kw)))
    assert torch.float32 in pinned and torch.uint8 not in pinned
    pinned.clear()
    next(iter(make_dataloader(ds, pin_memory=False, **kw)))
    assert not pinned


def test_frame_references_are_not_decoded_without_a_device(packed: Path) -> None:
    ds = GsxTorchDataset(packed, video_decode="device")
    batch = next(iter(make_dataloader(ds, batch_size=4, shuffle=None, num_workers=1)))
    assert batch[CAM].shape == (4, 2) and batch[CAM].dtype == torch.int64


DROP = """
import sys
from gripstream.loader import GsxTorchDataset, make_dataloader

if __name__ == "__main__":
    ds = GsxTorchDataset(sys.argv[1])
    for _ in range(4):  # a validation loader made every epoch, say
        batches = iter(make_dataloader(ds, batch_size=32, num_workers=2, prefetch_factor=2))
        next(batches)  # the last one is still open when the script ends
"""


def test_leaving_a_loader_early_aborts_nothing(tmp_path: Path) -> None:
    """Neither its workers, which floats of their own making did when they ended while still
    sending them, nor a script that ends while the background thread is at work."""
    root = tmp_path / "gsx"
    ep = make_episode(0, num_frames=400, image_size=(240, 320), num_cameras=1)
    pack([ep], root, PackOptions(codec="h264", profile="compact"))
    script = tmp_path / "drop.py"
    script.write_text(DROP)
    run = subprocess.run(
        [sys.executable, str(script), str(root)], capture_output=True, text=True, timeout=240
    )
    assert run.returncode == 0, run.stderr
    assert "terminate called" not in run.stderr and "killed by signal" not in run.stderr


def test_ring_layout_from_first_sample(packed: Path) -> None:
    ds = GsxTorchDataset(packed, image_dtype="uint8")
    ring = BatchRing.for_dataset(ds, 4, 2, 2)
    assert ring is not None
    off, shape, dt = ring.layout[CAM]
    assert shape == (4, 3, 160, 192) and dt == torch.uint8 and off == 0
    assert ring.num_slots == 2 * 2 + 4 and ring.slot_bytes >= 4 * 3 * 160 * 192
    assert BatchRing.for_dataset(ds, 4, 2, 2, max_bytes=1000) is None
    # a batch that does not fit the layout (last, shorter batch) goes the ordinary way
    items = [ds[i] for i in range(3)]
    out = ring.unpack(ring.collate(items))
    assert out[CAM].shape == (3, 3, 160, 192) and ring.fallbacks == 1
    out = ring.unpack(ring.collate([ds[i] for i in range(4)]))
    assert np.array_equal(out[CAM][2].numpy(), ds[2][CAM].numpy())


def test_mismatched_samples_skip_the_ring() -> None:
    layout = {"img": (0, (2, 3, 4), torch.uint8)}
    ring = BatchRing(layout, 64, 2, wait=0.01)
    good = {"img": torch.ones(3, 4, dtype=torch.uint8), "x": torch.zeros(2)}
    odd = {"img": torch.ones(1, 4, dtype=torch.uint8), "x": torch.zeros(2)}  # broadcastable
    with pytest.raises(RuntimeError):  # collated the ordinary way, which refuses the shapes
        ring.collate([good, odd])
    assert ring.fallbacks == 1
    batch = ring.unpack(ring.collate([good, good]))
    assert torch.equal(batch["img"], torch.ones(2, 3, 4, dtype=torch.uint8))
