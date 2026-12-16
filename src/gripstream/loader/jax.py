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


def prefetch_to_device(
    batches: Iterable[Batch], size: int = 2, sharding: Any = None, image_keys: Sequence[str] = ()
) -> Iterator[Batch]:
    """Yield batches already on device, keeping `size` transfers in flight.

    `jax.device_put` is asynchronous, so the next batches copy while the current step runs.
    """
    q: collections.deque[Batch] = collections.deque()
    it = iter(batches)
    for b in it:
        q.append(device_put_batch(b, sharding, image_keys))
        if len(q) >= size:
            break
    while q:
        yield q.popleft()
        nxt = next(it, None)
        if nxt is not None:
            q.append(device_put_batch(nxt, sharding, image_keys))
