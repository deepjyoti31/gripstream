"""Training dataloaders over packed .gsx datasets.

- `GsxFrameDataset` builds samples as numpy arrays; `NumpyLoader` batches them with worker
  processes and prefetch (no framework needed); `gripstream.loader.jax` puts batches on device.
- `GsxTorchDataset`, the torch samplers and `make_dataloader` need PyTorch.
- `LanguageConfig` adds a text instruction per sample (task, `labels.json` caption or step)
  through the loaders' `language=` argument, for VLA training.

Everything is imported lazily, so `import gripstream.loader` stays light.
"""

from __future__ import annotations

from typing import Any

from gripstream.loader.sampling import (
    BlockSampler,
    ChunkBatchSampler,
    FrameIndex,
    RandomSampler,
    block_shuffle,
    nearest_indices,
)

__all__ = [
    "BlockSampler",
    "BlockShuffleSampler",
    "ChunkBatchSampler",
    "ChunkShuffleBatchSampler",
    "FrameIndex",
    "GsxFrameDataset",
    "GsxTorchDataset",
    "LanguageConfig",
    "LanguageTable",
    "MixtureDataset",
    "MixtureSampler",
    "NumpyLoader",
    "RandomSampler",
    "TorchMixtureDataset",
    "block_shuffle",
    "collate",
    "make_dataloader",
    "nearest_indices",
]

_LAZY = {
    "GsxFrameDataset": "frames",
    "collate": "frames",
    "NumpyLoader": "numpy",
    "LanguageConfig": "language",
    "LanguageTable": "language",
    "MixtureDataset": "mixture",
    "MixtureSampler": "mixture",
    "TorchMixtureDataset": "torch",
    "GsxTorchDataset": "torch",
    "BlockShuffleSampler": "torch",
    "ChunkShuffleBatchSampler": "torch",
    "make_dataloader": "torch",
}


def __getattr__(name: str) -> Any:
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(name)
    import importlib

    return getattr(importlib.import_module(f"gripstream.loader.{mod}"), name)
