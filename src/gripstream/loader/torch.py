"""PyTorch dataset and dataloader over a packed .gsx dataset."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, overload

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler, default_collate

from gripstream.loader.distributed import resolve_replicas
from gripstream.loader.frames import GsxFrameDataset, ScaledCollate
from gripstream.loader.mixture import MixtureDataset
from gripstream.loader.sampling import (
    BlockSampler,
    ChunkBatchSampler,
    InterleaveBatchSampler,
    RandomSampler,
    SequentialSampler,
)

if TYPE_CHECKING:
    from gripstream.loader.device import DeviceLoader
    from gripstream.loader.ring import RingLoader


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


def image_keys(dataset: Any) -> tuple[str, ...]:
    """Camera keys of a dataset's samples (empty when it has none or does not say)."""
    return tuple(getattr(dataset, "image_keys", ()) or ())


class BlockShuffleSampler(BlockSampler, Sampler[int]):
    """`BlockSampler` as a torch Sampler: block-shuffled frame indices, split across ranks."""


class ChunkShuffleBatchSampler(ChunkBatchSampler, Sampler[list[int]]):
    """`ChunkBatchSampler` as a torch batch Sampler: one GOP pool per DataLoader worker."""


class InterleaveShuffleBatchSampler(InterleaveBatchSampler, Sampler[list[int]]):
    """`InterleaveBatchSampler` as a torch batch Sampler: many chunks read side by side per
    DataLoader worker."""


class DistributedRandomSampler(RandomSampler, Sampler[int]):
    """`RandomSampler` as a torch Sampler: a uniform shuffle, split across ranks."""


class DistributedSequentialSampler(SequentialSampler, Sampler[int]):
    """`SequentialSampler` as a torch Sampler: in order, one contiguous slice per rank."""


class _GlobalShuffle(torch.utils.data.RandomSampler):
    """torch's RandomSampler (a new order every epoch, `set_epoch` or not) without making a
    Python int of every index of the epoch up front."""

    def __iter__(self) -> Iterator[int]:
        n = len(self.data_source)
        dtype = torch.int32 if n < 2**31 else torch.int64
        order = torch.randperm(n, generator=self.generator, dtype=dtype)
        for a in range(0, n, 4096):
            yield from order[a : a + 4096].tolist()


Batch = dict[str, Any]
TorchDataset = GsxTorchDataset | TorchMixtureDataset


@overload
def make_dataloader(
    dataset: TorchDataset,
    batch_size: int = ...,
    shuffle: str | None = ...,
    num_workers: int = ...,
    prefetch_factor: int = ...,
    pin_memory: bool = ...,
    drop_last: bool = ...,
    seed: int = ...,
    block_episodes: int = ...,
    num_replicas: int | None = ...,
    rank: int | None = ...,
    mp_context: str | None = ...,
    device: None = ...,
    decode_threads: int = ...,
    device_prefetch: int = ...,
    image_dtype: str | None = ...,
    open_segments: int | None = ...,
    image_format: str | None = ...,
    shm_ring: bool | None = ...,
    run_chunks: int | None = ...,
) -> DataLoader[Batch] | RingLoader: ...


@overload
def make_dataloader(
    dataset: TorchDataset,
    batch_size: int = ...,
    shuffle: str | None = ...,
    num_workers: int = ...,
    prefetch_factor: int = ...,
    pin_memory: bool = ...,
    drop_last: bool = ...,
    seed: int = ...,
    block_episodes: int = ...,
    num_replicas: int | None = ...,
    rank: int | None = ...,
    mp_context: str | None = ...,
    *,
    device: str | torch.device,
    decode_threads: int = ...,
    device_prefetch: int = ...,
    image_dtype: str | None = ...,
    open_segments: int | None = ...,
    image_format: str | None = ...,
    shm_ring: bool | None = ...,
    run_chunks: int | None = ...,
) -> DeviceLoader: ...


def make_dataloader(
    dataset: TorchDataset,
    batch_size: int = 64,
    shuffle: str | None = "interleave",
    num_workers: int = 4,
    prefetch_factor: int = 4,
    pin_memory: bool = True,
    drop_last: bool = True,
    seed: int = 0,
    block_episodes: int = 8,
    num_replicas: int | None = None,
    rank: int | None = None,
    mp_context: str | None = "spawn",
    device: str | torch.device | None = None,
    decode_threads: int = 2,
    device_prefetch: int = 2,
    image_dtype: str | None = None,
    open_segments: int | None = None,
    image_format: str | None = None,
    shm_ring: bool | None = None,
    run_chunks: int | None = None,
) -> DataLoader[Batch] | DeviceLoader | RingLoader:
    """A DataLoader with sensible defaults for decode-heavy data.

    shuffle: "interleave" (default: every worker reads `open_segments` video chunks side by
        side and draws each sample from a random one, so a batch spans many episodes while
        every decoded frame is used; see `InterleaveBatchSampler`), "block" (shuffled blocks
        of episodes), "chunk" (one GOP pool per worker, see `ChunkShuffleBatchSampler`),
        "global" (uniform random: every sample pays a seek into its GOP), or None (in order;
        with several ranks each takes a contiguous slice). For mixtures see
        `MixtureInterleaveSampler` ("interleave") and `MixtureSampler` ("block", "global").
    open_segments: chunks each worker keeps open under "interleave". None (default) opens as
        many as fit in about 512 MB of decoder state per worker (between 16 and 1024), so
        small frames get many more than large ones; more open chunks mean batches that
        repeat fewer chunks from step to step.
    run_chunks: consecutive video chunks a segment covers under "interleave". None (default):
        one, or more when `delta_timestamps` make samples need camera frames of neighbouring
        chunks (see `GsxFrameDataset.chunks_per_run`). Longer runs decode fewer frames twice
        but keep an episode in the shuffle for longer.
    num_replicas, rank: split the samples across processes for distributed training. Left
        unset, they come from `torch.distributed` or torchrun's environment (see
        `gripstream.loader.distributed`), so under `torchrun` each rank gets its own share and
        a single process gets everything. Every rank yields the same number of batches, and
        no sample goes to two ranks. With `drop_last=False` every sample is used exactly once
        per epoch; with `drop_last` (the default) fewer than `num_replicas * batch_size` are
        skipped, a different few each epoch. Call `set_epoch(loader, epoch)` (from
        `gripstream.loader.distributed`) each epoch.
    mp_context: worker start method. "spawn" is the safe default: FFmpeg's decoder threads in
        the parent can deadlock workers started with "fork". Workers persist across epochs, so
        the slower start is paid once.
    device: return a `DeviceLoader` that puts every batch on this device (for example
        "cuda" or "cuda:1") from a background thread. If the dataset was made with
        `video_decode="device"`, camera frames are decoded there too (NVDEC on NVIDIA GPUs);
        `decode_threads` chunks are decoded at once and `device_prefetch` batches are kept
        ready.
    image_dtype: "float" hands the model camera frames as float32 in [0, 1]; "uint8" leaves
        them as uint8. None (default) follows the dataset: "float" unless it was made with
        `image_dtype="uint8"`. With `device` set, workers send uint8 (a quarter of the bytes,
        no conversion work in the workers) and whole batches are scaled on the device: the
        fast path. Without it, batches are scaled in the workers, which costs what scaling
        every sample did; for speed pass `device`, or take "uint8" and scale in the model.
    image_format: "yuv420" has the workers send 4:2:0 camera streams as raw I420 planes
        (half the bytes of RGB, no colour conversion in the workers; see `GsxFrameDataset`)
        and converts them to RGB on `device`, or in the workers' collate step without one.
        "rgb" decodes to RGB in the workers. None (default): "yuv420" when `device` is not
        the CPU, else whatever the dataset was made with. Sets the dataset's format.
    shm_ring: move batches from the workers through a ring of preallocated shared-memory
        slots (`gripstream.loader.ring`) instead of fresh shared memory per tensor. None
        (default) uses it whenever workers send uint8 or other batches as collated (not
        scaled or converted in the workers) and the slots fit in 2 GiB. Ring tensors stay
        valid while you hold them; `pin_memory` is skipped for them.
    """
    set_format = getattr(dataset, "set_image_format", None)
    if set_format is not None:
        if image_format is None and device is not None and torch.device(device).type != "cpu":
            image_format = "yuv420"
        if image_format is not None:
            set_format(image_format)
    elif image_format not in (None, "rgb"):
        raise ValueError(f"image_format={image_format!r} needs a GsxFrameDataset or a mixture")
    yuv = dict(getattr(dataset, "yuv_streams", None) or {})
    if image_dtype is None:
        image_dtype = getattr(dataset, "batch_image_dtype", "float")
    if image_dtype not in ("float", "uint8"):
        raise ValueError("image_dtype must be None, 'float' or 'uint8'")
    keys = image_keys(dataset) if image_dtype == "float" else ()
    collate_fn: Any = ScaledCollate(default_collate, keys) if keys and device is None else None
    if yuv and device is None:
        from gripstream.loader.device import YuvCollate

        layout = getattr(dataset, "image_layout", "chw")
        collate_fn = YuvCollate(default_collate, yuv, layout, keys)
    num_replicas, rank = resolve_replicas(num_replicas, rank)
    ring = None
    if collate_fn is None and shm_ring is not False and num_workers > 0:
        from gripstream.loader.ring import BatchRing, RingCollate

        ring = BatchRing.for_dataset(dataset, batch_size, num_workers, prefetch_factor, mp_context)
        if ring is not None:
            collate_fn = RingCollate(ring)
            pin_memory = False
    loader: Any = _make_dataloader(
        dataset,
        batch_size,
        shuffle,
        num_workers,
        prefetch_factor,
        pin_memory,
        drop_last,
        seed,
        block_episodes,
        num_replicas,
        rank,
        mp_context,
        collate_fn,
        open_segments,
        run_chunks,
    )
    if ring is not None:
        from gripstream.loader.ring import RingLoader

        loader = RingLoader(loader, ring)
    if device is None:
        return loader  # type: ignore[no-any-return]
    from gripstream.loader.device import DeviceLoader
    from gripstream.loader.ring import RingLoader

    return DeviceLoader(
        loader,
        dataset,
        device,
        prefetch=device_prefetch,
        decode_threads=decode_threads,
        scale_keys=keys,
    )


def _make_dataloader(
    dataset: TorchDataset,
    batch_size: int,
    shuffle: str | None,
    num_workers: int,
    prefetch_factor: int,
    pin_memory: bool,
    drop_last: bool,
    seed: int,
    block_episodes: int,
    num_replicas: int,
    rank: int,
    mp_context: str | None,
    collate_fn: Any = None,
    open_segments: int | None = None,
    run_chunks: int | None = None,
) -> DataLoader[Batch]:
    sampler: Any
    if isinstance(dataset, MixtureDataset) and shuffle == "interleave":
        mixed: Any = dataset.interleave_sampler(
            batch_size,
            num_workers,
            open_segments=open_segments,
            run_chunks=run_chunks,
            seed=seed,
            drop_last=drop_last,
            num_replicas=num_replicas,
            rank=rank,
        )
        return DataLoader(
            dataset,
            batch_sampler=mixed,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor if num_workers > 0 else None,
            persistent_workers=num_workers > 0,
            pin_memory=pin_memory and torch.cuda.is_available(),
            multiprocessing_context=mp_context if num_workers > 0 else None,
            collate_fn=collate_fn,
        )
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
            collate_fn=collate_fn,
        )
    set_access = getattr(getattr(dataset, "ds", None), "set_video_access", None)
    if shuffle != "interleave" and set_access is not None:
        set_access("cache")  # a dataset an earlier interleave loader switched to cursors
    if shuffle in ("chunk", "interleave"):
        batch_sampler: ChunkBatchSampler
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
        else:
            batch_sampler = InterleaveShuffleBatchSampler(
                dataset,
                batch_size,
                num_workers,
                open_segments=open_segments,
                run_chunks=run_chunks,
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
            collate_fn=collate_fn,
        )
    if shuffle == "block":
        sampler = BlockShuffleSampler(
            dataset, block_episodes, seed, num_replicas, rank, batch_size, drop_last
        )
    elif shuffle == "global":
        if num_replicas > 1:
            sampler = DistributedRandomSampler(
                dataset, seed, num_replicas, rank, batch_size, drop_last
            )
        else:
            gen = torch.Generator().manual_seed(seed)
            sampler = _GlobalShuffle(dataset, generator=gen)
    elif shuffle is None:
        sampler = None
        if num_replicas > 1:
            sampler = DistributedSequentialSampler(
                dataset, num_replicas, rank, batch_size, drop_last
            )
    else:
        raise ValueError("shuffle must be 'interleave', 'block', 'chunk', 'global' or None")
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
        collate_fn=collate_fn,
    )
