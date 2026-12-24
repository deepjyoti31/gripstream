"""PyTorch dataset and dataloader over a packed .gsx dataset."""

from __future__ import annotations

import atexit
import base64
import threading
import time
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, overload

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler, default_collate

from gripstream.loader.distributed import resolve_replicas
from gripstream.loader.frames import GsxFrameDataset, ScaledCollate
from gripstream.loader.mixture import MixtureDataset
from gripstream.loader.resume import ResumableLoader
from gripstream.loader.sampling import (
    BlockSampler,
    ChunkBatchSampler,
    InterleaveBatchSampler,
    RandomSampler,
    Resumable,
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


class _GlobalShuffle(Resumable, torch.utils.data.RandomSampler):
    """torch's RandomSampler (a new order every epoch, `set_epoch` or not) without making a
    Python int of every index of the epoch up front. Its orders follow from each other, so
    resuming needs the state of its generator as the epoch began."""

    generator: torch.Generator

    def __init__(self, dataset: Any, seed: int) -> None:
        super().__init__(dataset, generator=torch.Generator().manual_seed(seed))
        self.seed = seed
        self._restored = False  # the generator stands where epoch `self.epoch` begins

    def settings(self) -> dict[str, Any]:
        return {"shuffle": "global, one process", "seed": self.seed}

    def set_epoch(self, epoch: int) -> None:
        if self._restored:  # epochs passed over since the saved one had an order of their own
            for _ in range(self.epoch, epoch):
                self._order()
        super().set_epoch(epoch)

    def random_state(self) -> str:
        return base64.b64encode(self.generator.get_state().numpy().tobytes()).decode()

    def set_random_state(self, state: str) -> None:
        raw = np.frombuffer(base64.b64decode(state), dtype=np.uint8)
        self.generator.set_state(torch.from_numpy(raw.copy()))
        self._restored = True

    def _order(self) -> torch.Tensor:
        n = len(self.data_source)
        dtype = torch.int32 if n < 2**31 else torch.int64
        return torch.randperm(n, generator=self.generator, dtype=dtype)

    def __iter__(self) -> Iterator[int]:
        skip = self._skip
        self._restored = False
        order = self._order()
        for a in range(skip, len(order), 4096):
            yield from order[a : a + 4096].tolist()


Batch = dict[str, Any]


def _finish_sending() -> None:
    """Wait up to 2 s for the threads that send this worker's batches."""
    deadline = time.monotonic() + 2.0
    for t in threading.enumerate():
        if t.name == "QueueFeederThread":
            t.join(max(0.0, deadline - time.monotonic()))


def _init_worker(worker_id: int) -> None:
    """torch has workers exit without waiting for the thread that sends their batches. Python (up
    to 3.13) then kills it, which aborts the worker if the thread is just freeing a tensor: a
    loader dropped inside an epoch printed "terminate called without an active exception"."""
    atexit.register(_finish_sending)


class GsxDataLoader(ResumableLoader, DataLoader[Batch]):
    """The DataLoader of `make_dataloader`: torch's, with `set_epoch`, and with `state_dict` and
    `load_state_dict` to save the place in an epoch and go back to it (see
    `gripstream.loader.resume`)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **{"worker_init_fn": _init_worker, **kwargs})

    def _planner(self) -> tuple[Any, int, dict[str, Any]]:
        if isinstance(self.batch_sampler, Resumable):
            return self.batch_sampler, 1, {}
        if not isinstance(self.sampler, Resumable) or self.batch_size is None:
            raise TypeError("GsxDataLoader needs one of gripstream's samplers")
        extra = {"batch_size": self.batch_size, "drop_last": self.drop_last}
        return self.sampler, self.batch_size, extra

    def set_epoch(self, epoch: int) -> None:
        """Reshuffle for a new epoch. Every rank must pass the same one."""
        self._planner()[0].set_epoch(epoch)

    def __iter__(self) -> Iterator[Batch]:  # type: ignore[override]
        start = self._begin()
        return self._counted(super().__iter__(), start)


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
) -> GsxDataLoader | RingLoader | DeviceLoader: ...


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
) -> GsxDataLoader | DeviceLoader | RingLoader:
    """A DataLoader with sensible defaults for decode-heavy data.

    Whatever it returns has `state_dict()` and `load_state_dict()`: save the state with your
    checkpoint, and a loader made the same way carries on after the last batch the training loop
    was given (see `gripstream.loader.resume`). The loader draws no numbers from torch's global
    generator, so it does not disturb the noise of the training step.

    shuffle: "interleave" (default: every worker reads `open_segments` video chunks side by
        side and draws each sample from a random one, so a batch spans many episodes while
        every decoded frame is used; see `InterleaveBatchSampler`), "block" (shuffled blocks
        of episodes), "chunk" (one GOP pool per worker, see `ChunkShuffleBatchSampler`),
        "global" (uniform random: every sample pays a seek into its GOP), or None (in order;
        with several ranks each takes a contiguous slice). For mixtures see
        `MixtureInterleaveSampler` ("interleave") and `MixtureSampler` ("block", "global").
    open_segments: chunks each worker keeps open under "interleave". None (default) opens as
        many as fit in about 512 MB of decoder state per worker (between 8 and 1024), so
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
        `image_dtype="uint8"`. Workers send uint8 (a quarter of the bytes, no conversion work
        in the workers) and whole batches are scaled after them: on `device`, or without one on
        the CPU, by the background thread of a `DeviceLoader`. For a GPU pass `device`, or take
        "uint8" and scale in the model: either way the floats are not made on the CPU.
    image_format: "yuv420" has the workers send 4:2:0 camera streams as raw I420 planes
        (half the bytes of RGB, no colour conversion in the workers; see `GsxFrameDataset`)
        and converts them to RGB on `device`, or without one on the CPU after the workers.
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
    # Without a device, a background thread of this process scales the workers' uint8 batches.
    # Not the workers: they would send four times the bytes, and spend decoding time on it.
    on_cpu = (
        bool(keys or yuv)
        and device is None
        and num_workers > 0
        and getattr(dataset, "image_dtype", None) != "float"  # scaled in every item already
        and getattr(dataset, "video_decode", "worker") != "device"  # references, not frames
    )
    scale_in_collate = bool(keys) and device is None and not on_cpu
    collate_fn: Any = ScaledCollate(default_collate, keys) if scale_in_collate else None
    if yuv and device is None and not on_cpu:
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
    loader: Any = _make_dataloader(
        dataset,
        batch_size,
        shuffle,
        num_workers,
        prefetch_factor,
        pin_memory and ring is None and not on_cpu,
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
    if device is None and not on_cpu:
        return loader  # type: ignore[no-any-return]
    from gripstream.loader.device import DeviceLoader

    return DeviceLoader(
        loader,
        dataset,
        "cpu" if device is None else device,
        prefetch=device_prefetch,
        decode_threads=decode_threads,
        scale_keys=keys,
        pin_memory=on_cpu and pin_memory and torch.cuda.is_available(),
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
) -> GsxDataLoader:
    sampler: Any
    # worker seeds: from a generator of the loader's own, not from torch's global one, whose
    # numbers a resumed run would otherwise take at another point than an unbroken one
    seeds = torch.Generator().manual_seed(seed)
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
        return GsxDataLoader(
            dataset,
            batch_sampler=mixed,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor if num_workers > 0 else None,
            persistent_workers=num_workers > 0,
            pin_memory=pin_memory and torch.cuda.is_available(),
            multiprocessing_context=mp_context if num_workers > 0 else None,
            collate_fn=collate_fn,
            generator=seeds,
        )
    if isinstance(dataset, MixtureDataset):
        sampler = dataset.default_sampler(shuffle, seed, block_episodes, num_replicas, rank)
        return GsxDataLoader(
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
            generator=seeds,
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
        return GsxDataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor if num_workers > 0 else None,
            persistent_workers=num_workers > 0,
            pin_memory=pin_memory and torch.cuda.is_available(),
            multiprocessing_context=mp_context if num_workers > 0 else None,
            collate_fn=collate_fn,
            generator=seeds,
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
            sampler = _GlobalShuffle(dataset, seed)
    elif shuffle is None:
        sampler = DistributedSequentialSampler(dataset, num_replicas, rank, batch_size, drop_last)
    else:
        raise ValueError("shuffle must be 'interleave', 'block', 'chunk', 'global' or None")
    return GsxDataLoader(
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
        generator=seeds,
    )
