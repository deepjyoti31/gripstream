"""A ring of shared-memory batch buffers between DataLoader workers and the training process.

PyTorch's DataLoader moves every batch from a worker by allocating fresh shared memory for each
large tensor, passing its file descriptor, and mapping it in the training process: for camera
batches that is tens of MB of new pages to fault in per batch, which caps a loader at a few
GB/s however many workers it has. `BatchRing` allocates a fixed set of batch-sized slots once.
Workers stack the large tensors of each batch straight into a free slot and send only its
number and layout; the training process hands out tensors that view the slot, and the slot
goes back to the workers when the last of those tensors is freed. Small tensors (state,
actions, indices) and anything else go through the ordinary collate.

A worker that finds no free slot within `wait` seconds (the training loop is holding on to
many batches) collates the ordinary way instead, so holding batches never blocks loading.
"""

from __future__ import annotations

import queue
import uuid
import warnings
import weakref
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import torch
from torch.utils.data import default_collate

from gripstream.loader.distributed import set_epoch as _set_epoch
from gripstream.loader.resume import ResumableLoader

# tensors smaller than this per sample go through the ordinary collate
MIN_RING_BYTES = 64 * 1024
# the ring is skipped when its slots would need more shared memory than this
MAX_RING_BYTES = 2 * 1024**3


# rings of this process by id, so a batch the training process drops without unpacking it
# (an epoch abandoned with batches still in flight) can hand its slot back
_RINGS: weakref.WeakValueDictionary[str, BatchRing] = weakref.WeakValueDictionary()


class _RingBatch:
    """What a worker returns for a batch written into a ring slot. In the training process it
    owns its slot until `BatchRing.unpack` takes it over; dropped unpacked, it frees it."""

    __slots__ = ("ring_id", "slot", "layout", "small", "owned")

    def __init__(
        self,
        ring_id: str,
        slot: int,
        layout: dict[str, tuple[int, tuple[int, ...], torch.dtype]],
        small: dict[str, Any],
    ) -> None:
        self.ring_id = ring_id
        self.slot = slot
        self.layout = layout
        self.small = small
        self.owned = False  # the worker that made it never frees the slot

    def __getstate__(self) -> tuple[Any, ...]:
        return (self.ring_id, self.slot, self.layout, self.small)

    def __setstate__(self, state: tuple[Any, ...]) -> None:
        self.ring_id, self.slot, self.layout, self.small = state
        self.owned = True  # arrived in the training process

    def __del__(self) -> None:
        if getattr(self, "owned", False):
            ring = _RINGS.get(self.ring_id)
            if ring is not None:
                ring.release(self.slot)


class BatchRing:
    """Shared-memory batch slots for one loader (see the module docs).

    layout: per large key, its byte offset in a slot, per-batch shape and dtype; any key not
        listed goes through `default_collate`.
    slots: number of slots, at least the batches in flight (workers times prefetch) plus a
        few the training loop may hold.
    wait: seconds a worker waits for a free slot before collating the ordinary way.
    """

    def __init__(
        self,
        layout: dict[str, tuple[int, tuple[int, ...], torch.dtype]],
        slot_bytes: int,
        slots: int,
        mp_context: str | None = "spawn",
        wait: float = 1.0,
    ) -> None:
        import multiprocessing as mp

        self.layout = dict(layout)
        self.slot_bytes = int(slot_bytes)
        self.num_slots = int(slots)
        self.wait = float(wait)
        self.buffers = [
            torch.empty(self.slot_bytes, dtype=torch.uint8).share_memory_()  # type: ignore[no-untyped-call]
            for _ in range(slots)
        ]
        self.free: Any = mp.get_context(mp_context).Queue()
        for i in range(slots):
            self.free.put(i)
        self.fallbacks = 0  # batches in this process that did not get a slot (for tests)
        self.id = uuid.uuid4().hex
        _RINGS[self.id] = self

    def release(self, slot: int) -> None:
        """Hand a slot back to the workers."""
        try:
            self.free.put(slot)
        except (ValueError, OSError):  # pragma: no cover - queue closed at shutdown
            pass

    @classmethod
    def for_dataset(
        cls,
        dataset: Any,
        batch_size: int,
        num_workers: int,
        prefetch_factor: int,
        mp_context: str | None = "spawn",
        extra_slots: int = 4,
        max_bytes: int = MAX_RING_BYTES,
    ) -> BatchRing | None:
        """A ring sized from the first sample of `dataset`, or None when it would not help
        (no large fixed-size tensors, no workers, or more than `max_bytes` of slots)."""
        if num_workers <= 0 or len(dataset) == 0:
            return None
        with warnings.catch_warnings():  # a read-only array's tensor warns once per process
            warnings.simplefilter("ignore", UserWarning)
            item = dataset[0]
        if not isinstance(item, dict):
            return None
        layout: dict[str, tuple[int, tuple[int, ...], torch.dtype]] = {}
        off = 0
        for k, v in item.items():
            if not isinstance(v, torch.Tensor) or v.nbytes < MIN_RING_BYTES:
                continue
            layout[k] = (off, (batch_size, *v.shape), v.dtype)
            off += -(-batch_size * v.nbytes // 64) * 64  # 64-byte aligned
        if not layout:
            return None
        slots = num_workers * max(1, prefetch_factor) + extra_slots
        if off * slots > max_bytes:
            return None
        return cls(layout, off, slots, mp_context)

    # -- worker side ---------------------------------------------------------------------------

    def collate(self, items: Sequence[dict[str, Any]]) -> Any:
        """Collate in a worker: large keys into a free slot, the rest the ordinary way."""
        # every sample must match the slot exactly: copy_ would broadcast or cast silently
        fits = len(items) == next(iter(self.layout.values()))[1][0] and all(
            isinstance(it.get(k), torch.Tensor)
            and tuple(it[k].shape) == shape[1:]
            and it[k].dtype == dt
            for it in items
            for k, (_, shape, dt) in self.layout.items()
        )
        slot = None
        if fits:
            try:
                slot = self.free.get(timeout=self.wait)
            except queue.Empty:
                slot = None
        if slot is None:
            self.fallbacks += 1
            return default_collate(list(items))
        try:
            buf = self.buffers[slot]
            for k, (off, shape, dt) in self.layout.items():
                n = int(np.prod(shape)) * torch.empty((), dtype=dt).element_size()
                out = buf[off : off + n].view(dt).view(shape)
                for i, it in enumerate(items):
                    out[i].copy_(it[k])
            small = default_collate(
                [{k: v for k, v in it.items() if k not in self.layout} for it in items]
            )
        except BaseException:
            self.release(slot)  # the batch never leaves this worker: its slot is free again
            raise
        return _RingBatch(self.id, slot, self.layout, small)

    # -- training process side -------------------------------------------------------------------

    def unpack(self, batch: Any) -> Any:
        """A worker's batch as a dict of tensors; ring tensors view their slot, which is
        handed back to the workers once every one of them is gone."""
        if not isinstance(batch, _RingBatch):
            return batch
        # a fresh array object per batch: every key's array below is a view of it, so it
        # lives until the last of them (and of the tensors made from them) is freed
        owner = self.buffers[batch.slot].numpy()
        out = dict(batch.small)
        for k, (off, shape, dt) in batch.layout.items():
            np_dt = torch.empty((), dtype=dt).numpy().dtype
            n = int(np.prod(shape)) * np_dt.itemsize
            out[k] = torch.from_numpy(owner[off : off + n].view(np_dt).reshape(shape))
        weakref.finalize(owner, self.release, batch.slot)
        batch.owned = False  # the arrays own the slot now
        return out


class RingCollate:
    """Picklable collate function that writes into a `BatchRing` (runs in workers)."""

    def __init__(self, ring: BatchRing) -> None:
        self.ring = ring

    def __call__(self, items: Sequence[dict[str, Any]]) -> Any:
        return self.ring.collate(items)


class RingLoader(ResumableLoader):
    """Iterates a DataLoader whose collate is `RingCollate`, turning each batch into tensors.

    The DataLoader's workers must persist (`persistent_workers=True`, as in `make_dataloader`).
    When an epoch is left early, the batches still on their way then arrive as the next one
    starts, and are dropped and free their slots. Workers that end with the epoch lose them.

    Tensors that came through the ring are valid as long as you hold them; the loader reuses
    a slot only after every tensor viewing it is freed. `len`, `set_epoch`, `sampler`,
    `batch_sampler` and `dataset` are forwarded; `state_dict` and `load_state_dict` save and
    restore the place in an epoch (see `gripstream.loader.resume`).
    """

    def __init__(self, loader: Any, ring: BatchRing) -> None:
        self.loader = loader
        self.ring = ring

    def _inner(self) -> Any:
        return self.loader

    def __iter__(self) -> Iterator[Any]:
        start = self._begin()
        return self._counted(map(self.ring.unpack, self.loader), start)

    def __len__(self) -> int:
        return len(self.loader)

    def set_epoch(self, epoch: int) -> None:
        _set_epoch(self.loader, epoch)

    @property
    def sampler(self) -> Any:
        return getattr(self.loader, "sampler", None)

    @property
    def batch_sampler(self) -> Any:
        return getattr(self.loader, "batch_sampler", None)

    @property
    def dataset(self) -> Any:
        return self.loader.dataset
