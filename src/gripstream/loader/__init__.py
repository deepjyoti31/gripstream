"""Training dataloaders over packed .gsx datasets.

- `GsxFrameDataset` builds samples as numpy arrays; `NumpyLoader` batches them with worker
  processes and prefetch (no framework needed); `gripstream.loader.jax` puts batches on device.
- `GsxTorchDataset`, the torch samplers and `make_dataloader` need PyTorch.
- `LanguageConfig` adds a text instruction per sample (task, `labels.json` caption or step)
  through the loaders' `language=` argument, for VLA training.
- Every loader can stop inside an epoch and carry on from the next batch: `state_dict()` and
  `load_state_dict()`, see `gripstream.loader.resume`.
- `gripstream.loader.distributed` splits data across ranks for multi-GPU training
  (`torchrun`); `DeviceLoader` decodes camera frames on the GPU (NVDEC) and prefetches
  batches there.

Everything is imported lazily, so `import gripstream.loader` stays light.
"""

from __future__ import annotations

from typing import Any

from gripstream.loader.distributed import (
    DistInfo,
    destroy_distributed,
    dist_info,
    init_distributed,
    resolve_replicas,
    set_epoch,
)
from gripstream.loader.sampling import (
    BlockSampler,
    ChunkBatchSampler,
    FrameIndex,
    InterleaveBatchSampler,
    RandomSampler,
    SequentialSampler,
    block_shuffle,
    interleave_batches,
    nearest_indices,
)

__all__ = [
    "BlockSampler",
    "BlockShuffleSampler",
    "ChunkBatchSampler",
    "ChunkShuffleBatchSampler",
    "DeviceFrameDecoder",
    "DeviceLoader",
    "DistInfo",
    "DistributedRandomSampler",
    "DistributedSequentialSampler",
    "FrameIndex",
    "InterleaveBatchSampler",
    "InterleaveShuffleBatchSampler",
    "GsxDataLoader",
    "GsxFrameDataset",
    "GsxTorchDataset",
    "LanguageConfig",
    "LanguageTable",
    "MixtureDataset",
    "MixtureInterleaveSampler",
    "MixtureSampler",
    "NumpyLoader",
    "RandomSampler",
    "SequentialSampler",
    "TorchMixtureDataset",
    "block_shuffle",
    "interleave_batches",
    "collate",
    "destroy_distributed",
    "dist_info",
    "init_distributed",
    "make_dataloader",
    "nearest_indices",
    "resolve_replicas",
    "scale_images",
    "set_epoch",
    "yuv420_to_rgb",
    "yuv_frames_to_rgb",
    "convert_yuv",
    "BatchRing",
    "RingLoader",
]

_LAZY = {
    "GsxFrameDataset": "frames",
    "collate": "frames",
    "scale_images": "frames",
    "NumpyLoader": "numpy",
    "LanguageConfig": "language",
    "LanguageTable": "language",
    "MixtureDataset": "mixture",
    "MixtureInterleaveSampler": "mixture",
    "MixtureSampler": "mixture",
    "TorchMixtureDataset": "torch",
    "GsxTorchDataset": "torch",
    "GsxDataLoader": "torch",
    "BlockShuffleSampler": "torch",
    "ChunkShuffleBatchSampler": "torch",
    "InterleaveShuffleBatchSampler": "torch",
    "DistributedRandomSampler": "torch",
    "DistributedSequentialSampler": "torch",
    "make_dataloader": "torch",
    "DeviceFrameDecoder": "device",
    "DeviceLoader": "device",
    "yuv420_to_rgb": "device",
    "yuv_frames_to_rgb": "device",
    "convert_yuv": "device",
    "BatchRing": "ring",
    "RingLoader": "ring",
}


def __getattr__(name: str) -> Any:
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(name)
    import importlib

    return getattr(importlib.import_module(f"gripstream.loader.{mod}"), name)
