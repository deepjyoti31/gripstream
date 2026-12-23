"""JAX helpers: put `NumpyLoader` batches on device, with a small device-side prefetch queue.

    from gripstream.loader import GsxFrameDataset, NumpyLoader
    from gripstream.loader.jax import prefetch_to_device

    ds = GsxFrameDataset("data/pusht_gsx", chunk_len=16, image_layout="hwc")
    loader = NumpyLoader(ds, batch_size=64, image_dtype="uint8")
    for batch in prefetch_to_device(loader, size=2, image_keys=loader.image_keys):
        state, loss = train_step(state, batch)

Needs `pip install 'gripstream[jax]'`.
"""

from __future__ import annotations

import collections
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

import jax
import numpy as np

from gripstream.loader.frames import scale_images
from gripstream.loader.resume import ResumableLoader

Batch = dict[str, Any]


def device_put_batch(batch: Batch, sharding: Any = None, image_keys: Sequence[str] = ()) -> Batch:
    """Copy every numpy array of a batch to device; other values (task strings) are kept.

    sharding: a `jax.sharding.Sharding` or device (default: the first default device). For
    data parallelism pass e.g. `NamedSharding(mesh, PartitionSpec("data"))`.
    image_keys: uint8 camera keys to turn into float32 in [0, 1] on the device after the copy
        (`NumpyLoader(..., image_dtype="uint8").image_keys`).
    """
    out: Batch = {}
    for k, v in batch.items():
        if isinstance(v, np.ndarray | np.generic):
            out[k] = jax.device_put(v, sharding)
        else:
            out[k] = v
    return scale_images(out, image_keys) if image_keys else out


class DevicePrefetcher(Iterator[Batch]):
    """What `prefetch_to_device` returns: an iterator of batches on device. `state_dict()` is the
    loader's, without counting the batches still waiting here; load it into the loader."""

    def __init__(
        self, batches: Iterable[Batch], size: int, sharding: Any, image_keys: Sequence[str]
    ) -> None:
        self.loader = batches
        self.size = max(1, size)
        self.sharding = sharding
        self.image_keys = image_keys
        self._it: Iterator[Batch] | None = None
        self._ready: collections.deque[Batch] = collections.deque()

    def __next__(self) -> Batch:
        if self._it is None:
            self._it = iter(self.loader)
        while len(self._ready) < self.size:
            batch = next(self._it, None)
            if batch is None:
                break
            self._ready.append(device_put_batch(batch, self.sharding, self.image_keys))
        if not self._ready:
            raise StopIteration
        return self._ready.popleft()

    def state_dict(self) -> dict[str, Any]:
        """Where the training loop is in the loader's epoch (see `gripstream.loader.resume`)."""
        if not isinstance(self.loader, ResumableLoader):
            raise TypeError(f"{type(self.loader).__name__} has no state to save")
        state = self.loader.state_dict()
        return state | {"batches": state["batches"] - len(self._ready)}


def prefetch_to_device(
    batches: Iterable[Batch], size: int = 2, sharding: Any = None, image_keys: Sequence[str] = ()
) -> DevicePrefetcher:
    """Yield batches already on device, keeping `size` transfers in flight.

    `jax.device_put` is asynchronous, so the next batches copy while the current step runs. To
    resume inside an epoch save the `state_dict()` of the iterator this returns, not the
    loader's, which counts the batches in flight too; load it with `loader.load_state_dict`.
    """
    return DevicePrefetcher(batches, size, sharding, image_keys)
