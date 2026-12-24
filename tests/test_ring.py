"""Shared-memory batch ring (M54): batches through the ring equal ordinary batches, held
batches stay intact, and slots go back to the workers once freed."""

from __future__ import annotations

import gc
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("av")

from gripstream.format import PackOptions, pack  # noqa: E402
from gripstream.loader import GsxTorchDataset, make_dataloader  # noqa: E402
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
    ds = GsxTorchDataset(packed)  # float batches: scaled in the workers
    assert not isinstance(make_dataloader(ds, batch_size=4, num_workers=2), RingLoader)
    ds = GsxTorchDataset(packed, image_dtype="uint8")
    assert not isinstance(make_dataloader(ds, batch_size=4, num_workers=0), RingLoader)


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
