"""PyTorch dataset and dataloader over a packed .gsx dataset."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from gripstream.loader.frames import GsxFrameDataset
from gripstream.loader.mixture import MixtureDataset
from gripstream.loader.sampling import BlockSampler, ChunkBatchSampler


def to_torch(item: dict[str, Any]) -> dict[str, Any]:
    """Numpy arrays and numpy scalars to tensors; other values (task strings) unchanged."""
    out: dict[str, Any] = {}
    for k, v in item.items():
        if isinstance(v, np.ndarray):
            out[k] = torch.from_numpy(v)
        elif isinstance(v, np.generic):
            out[k] = torch.from_numpy(np.asarray(v))
        else:
            out[k] = v
    return out


class GsxTorchDataset(GsxFrameDataset, Dataset[dict[str, Any]]):
    """`GsxFrameDataset` whose items are torch tensors (CHW images by default).

    Takes the same arguments as `GsxFrameDataset`; see there for `delta_timestamps`,
    `chunk_len`, `streams`, `image_dtype`, `normalize` and `episodes`.
    """

    def __getitem__(self, i: int) -> dict[str, Any]:
        return to_torch(super().__getitem__(i))


class TorchMixtureDataset(MixtureDataset, Dataset[dict[str, Any]]):
    """`MixtureDataset` whose items are torch tensors. Sources must be numpy datasets
    (`GsxFrameDataset`), not `GsxTorchDataset`."""

    def __getitem__(self, i: int) -> dict[str, Any]:
        return to_torch(super().__getitem__(i))


class BlockShuffleSampler(BlockSampler, Sampler[int]):
    """`BlockSampler` as a torch Sampler: block-shuffled frame indices, split across ranks."""


class ChunkShuffleBatchSampler(ChunkBatchSampler, Sampler[list[int]]):
    """`ChunkBatchSampler` as a torch batch Sampler: one GOP pool per DataLoader worker."""


def make_dataloader(
    dataset: GsxTorchDataset | TorchMixtureDataset,
    batch_size: int = 64,
    shuffle: str | None = "block",
    num_workers: int = 4,
    prefetch_factor: int = 4,
    pin_memory: bool = True,
    drop_last: bool = True,
    seed: int = 0,
    block_episodes: int = 8,
    num_replicas: int = 1,
    rank: int = 0,
    mp_context: str | None = "spawn",
) -> DataLoader[dict[str, Any]]:
    """A DataLoader with sensible defaults for decode-heavy data.

    shuffle: "block" (default, cache-friendly), "chunk" (one GOP pool per worker: fastest for
        large or many cameras, see `ChunkShuffleBatchSampler`), "global" (uniform random), or
        None.
    mp_context: worker start method. "spawn" is the safe default: FFmpeg's decoder threads in
        the parent can deadlock workers started with "fork". Workers persist across epochs, so
        the slower start is paid once.
    """
    sampler: Any
    if isinstance(dataset, MixtureDataset):
        sampler = dataset.default_sampler(shuffle, seed, block_episodes, num_replicas, rank)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor if num_workers > 0 else None,
            persistent_workers=num_workers > 0,
            pin_memory=pin_memory and torch.cuda.is_available(),
            drop_last=drop_last,
            multiprocessing_context=mp_context if num_workers > 0 else None,
        )
    if shuffle == "chunk":
        batch_sampler = ChunkShuffleBatchSampler(
            dataset,
            batch_size,
            num_workers,
            seed=seed,
            drop_last=drop_last,
            num_replicas=num_replicas,
            rank=rank,
        )
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor if num_workers > 0 else None,
            persistent_workers=num_workers > 0,
            pin_memory=pin_memory and torch.cuda.is_available(),
            multiprocessing_context=mp_context if num_workers > 0 else None,
        )
    if shuffle == "block":
        sampler = BlockShuffleSampler(dataset, block_episodes, seed, num_replicas, rank)
    elif shuffle == "global":
        gen = torch.Generator().manual_seed(seed)
        sampler = torch.utils.data.RandomSampler(dataset, generator=gen)
    elif shuffle is None:
        sampler = None
    else:
        raise ValueError("shuffle must be 'block', 'chunk', 'global' or None")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
        pin_memory=pin_memory and torch.cuda.is_available(),
        drop_last=drop_last,
        multiprocessing_context=mp_context if num_workers > 0 else None,
    )
