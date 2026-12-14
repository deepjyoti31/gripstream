"""Training dataloaders over packed .gsx datasets.

`GsxTorchDataset`, the samplers and `make_dataloader` need PyTorch and are imported
lazily, so `import gripstream.loader` works without it.
"""

from __future__ import annotations

from typing import Any

from gripstream.loader.sampling import FrameIndex, block_shuffle, nearest_indices

__all__ = [
    "BlockShuffleSampler",
    "ChunkShuffleBatchSampler",
    "FrameIndex",
    "GsxTorchDataset",
    "block_shuffle",
    "make_dataloader",
    "nearest_indices",
]


def __getattr__(name: str) -> Any:
    if name in (
        "GsxTorchDataset",
        "BlockShuffleSampler",
        "ChunkShuffleBatchSampler",
        "make_dataloader",
    ):
        from gripstream.loader import torch as _torch

        return getattr(_torch, name)
    raise AttributeError(name)
