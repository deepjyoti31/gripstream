"""JAX helpers: put `NumpyLoader` batches on device, with a small device-side prefetch queue.

    from gripstream.loader import GsxFrameDataset, NumpyLoader
    from gripstream.loader.jax import prefetch_to_device

    ds = GsxFrameDataset("data/pusht_gsx", chunk_len=16, image_dtype="uint8", image_layout="hwc")
    for batch in prefetch_to_device(NumpyLoader(ds, batch_size=64), size=2):
        state, loss = train_step(state, batch)

Needs `pip install 'gripstream[jax]'`.
"""

from __future__ import annotations

import collections
from collections.abc import Iterable, Iterator
from typing import Any

import jax
import numpy as np

Batch = dict[str, Any]


def device_put_batch(batch: Batch, sharding: Any = None) -> Batch:
    """Copy every numpy array of a batch to device; other values (task strings) are kept.

    sharding: a `jax.sharding.Sharding` or device (default: the first default device). For
    data parallelism pass e.g. `NamedSharding(mesh, PartitionSpec("data"))`.
    """
    out: Batch = {}
    for k, v in batch.items():
        if isinstance(v, np.ndarray | np.generic):
            out[k] = jax.device_put(v, sharding)
        else:
            out[k] = v
    return out


def prefetch_to_device(
    batches: Iterable[Batch], size: int = 2, sharding: Any = None
) -> Iterator[Batch]:
    """Yield batches already on device, keeping `size` transfers in flight.

    `jax.device_put` is asynchronous, so the next batches copy while the current step runs.
    """
    q: collections.deque[Batch] = collections.deque()
    it = iter(batches)
    for b in it:
        q.append(device_put_batch(b, sharding))
        if len(q) >= size:
            break
    while q:
        yield q.popleft()
        nxt = next(it, None)
        if nxt is not None:
            q.append(device_put_batch(nxt, sharding))
