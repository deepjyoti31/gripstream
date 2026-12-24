"""Framework-free batch loader: worker processes, samplers and prefetch, numpy batches out.

`NumpyLoader` gives the same batches as `make_dataloader` (same samplers, same sample code)
without PyTorch, for JAX, TensorFlow or plain numpy training loops. See `gripstream.loader.jax`
for putting batches on device.
"""

from __future__ import annotations

import functools
import itertools
import multiprocessing as mp
import queue
import traceback
import weakref
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any

from gripstream.loader.distributed import resolve_replicas
from gripstream.loader.frames import collate, scale_images
from gripstream.loader.resume import ResumableLoader
from gripstream.loader.sampling import (
    BlockSampler,
    ChunkBatchSampler,
    InterleaveBatchSampler,
    RandomSampler,
    Resumable,
    SequentialSampler,
    batched,
)

Batch = dict[str, Any]
_POLL_S = 1.0


def _worker_loop(
    dataset: Any,
    collate_fn: Callable[[Sequence[Any]], Any],
    tasks: Any,
    results: Any,
) -> None:
    while True:
        task = tasks.get()
        if task is None:
            return
        tag, ids = task
        try:
            results.put((tag, True, collate_fn([dataset[i] for i in ids])))
        except Exception:  # noqa: BLE001
            results.put((tag, False, traceback.format_exc()))


class _Pool:
    """Persistent worker processes. Batch k of an epoch goes to worker k % n, like PyTorch's
    DataLoader, so `ChunkBatchSampler` lanes land on the worker that caches their chunks."""

    def __init__(
        self, dataset: Any, collate_fn: Callable[..., Any], num_workers: int, context: str
    ) -> None:
        ctx: Any = mp.get_context(context)
        self.tasks = [ctx.Queue() for _ in range(num_workers)]
        self.results = ctx.Queue()
        self.procs = [
            ctx.Process(
                target=_worker_loop,
                args=(dataset, collate_fn, q, self.results),
                daemon=True,
            )
            for q in self.tasks
        ]
        for p in self.procs:
            p.start()
        self._finalizer = weakref.finalize(self, _shutdown, self.procs, self.tasks)

    def close(self) -> None:
        self._finalizer()


def _shutdown(procs: list[Any], tasks: list[Any]) -> None:
    for q in tasks:
        try:
            q.put(None)
        except Exception:  # noqa: BLE001
            pass
    for p in procs:
        p.join(timeout=5)
        if p.is_alive():
            p.terminate()


class NumpyLoader(ResumableLoader):
    """Iterate batches of numpy arrays from a frame dataset.

    dataset: a `GsxFrameDataset`, `MixtureDataset` or any map-style dataset of numpy samples.
    shuffle: "interleave" (default: many video chunks read side by side per worker, see
        `InterleaveBatchSampler`), "block" (shuffled blocks of episodes), "chunk" (one GOP
        pool per worker), "global" (uniform random), or None (in order). For mixtures see
        `MixtureInterleaveSampler` and `MixtureSampler`.
    open_segments: chunks each worker keeps open under "interleave". None (default) opens as
        many as fit in about 512 MB of decoder state per worker (between 8 and 1024), so
        small frames get many more than large ones; more open chunks mean batches that
        repeat fewer chunks from step to step.
    run_chunks: consecutive video chunks a segment covers under "interleave". None (default):
        one, or more when `delta_timestamps` make samples need camera frames of neighbouring
        chunks (see `GsxFrameDataset.chunks_per_run`). Longer runs decode fewer frames twice
        but keep an episode in the shuffle for longer.
    num_workers: worker processes; 0 loads in the calling thread.
    prefetch_factor: batches in flight per worker.
    mp_context: worker start method. Keep "spawn": FFmpeg decoder threads in the parent can
        deadlock workers started with "fork".
    image_dtype: "float" gives camera frames as float32 in [0, 1], scaled per batch in the
        calling thread after the workers have sent them as uint8; "uint8" leaves them as uint8,
        with no scaling work on the CPU (the fast path: scale on the accelerator). None
        (default) follows the dataset: "float" unless it was made with `image_dtype="uint8"`.
        For JAX take "uint8" and let `prefetch_to_device(..., image_keys=loader.image_keys)`
        scale on the device.
    sampler / batch_sampler: override the sampler made from `shuffle`. Anything with
        `set_epoch` gets it called by `set_epoch`. To resume inside an epoch it has to give the
        same order again for the same epoch.
    num_replicas / rank: split samples across processes (multi-GPU or multi-host training).
        Left unset, they come from `torch.distributed` or torchrun's environment variables
        (see `gripstream.loader.distributed`); with JAX pass `jax.process_count()` and
        `jax.process_index()`.

    Workers start on the first iteration and persist across epochs; call `close()` (or use
    the loader as a context manager) to stop them early. `state_dict()` and `load_state_dict()`
    save the place in an epoch and go back to it (see `gripstream.loader.resume`).
    """

    def __init__(
        self,
        dataset: Any,
        batch_size: int = 64,
        shuffle: str | None = "interleave",
        num_workers: int = 4,
        prefetch_factor: int = 4,
        drop_last: bool = True,
        seed: int = 0,
        block_episodes: int = 8,
        num_replicas: int | None = None,
        rank: int | None = None,
        mp_context: str = "spawn",
        collate_fn: Callable[[Sequence[Any]], Any] = collate,
        sampler: Iterable[int] | None = None,
        batch_sampler: Iterable[list[int]] | None = None,
        image_dtype: str | None = None,
        open_segments: int | None = None,
        run_chunks: int | None = None,
    ) -> None:
        if image_dtype is None:
            image_dtype = getattr(dataset, "batch_image_dtype", "float")
        if image_dtype not in ("float", "uint8"):
            raise ValueError("image_dtype must be None, 'float' or 'uint8'")
        self.dataset = dataset
        self.image_dtype = image_dtype
        self.image_keys: tuple[str, ...] = tuple(getattr(dataset, "image_keys", ()) or ())
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.num_workers = num_workers
        self.prefetch_factor = max(1, prefetch_factor)
        self.mp_context = mp_context
        self.collate_fn = collate_fn
        self.sampler: Iterable[int] | None = None
        self.batch_sampler: Iterable[list[int]] | None = batch_sampler
        num_replicas, rank = resolve_replicas(num_replicas, rank)
        set_access = getattr(getattr(dataset, "ds", None), "set_video_access", None)
        if shuffle != "interleave" and set_access is not None:
            set_access("cache")  # a dataset an earlier interleave loader switched to cursors
        if batch_sampler is None:
            if sampler is not None:
                self.sampler = sampler
            elif shuffle == "interleave" and hasattr(dataset, "interleave_sampler"):
                self.batch_sampler = dataset.interleave_sampler(
                    batch_size,
                    num_workers,
                    open_segments=open_segments,
                    run_chunks=run_chunks,
                    seed=seed,
                    drop_last=drop_last,
                    num_replicas=num_replicas,
                    rank=rank,
                )
            elif hasattr(dataset, "default_sampler"):  # e.g. MixtureDataset
                self.sampler = dataset.default_sampler(
                    shuffle, seed, block_episodes, num_replicas, rank
                )
            elif shuffle == "interleave":
                self.batch_sampler = InterleaveBatchSampler(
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
            elif shuffle == "chunk":
                self.batch_sampler = ChunkBatchSampler(
                    dataset,
                    batch_size,
                    num_workers,
                    seed=seed,
                    drop_last=drop_last,
                    num_replicas=num_replicas,
                    rank=rank,
                )
            elif shuffle == "block":
                self.sampler = BlockSampler(
                    dataset, block_episodes, seed, num_replicas, rank, batch_size, drop_last
                )
            elif shuffle == "global":
                self.sampler = RandomSampler(
                    dataset, seed, num_replicas, rank, batch_size, drop_last
                )
            elif shuffle is None:
                self.sampler = SequentialSampler(dataset, num_replicas, rank, batch_size, drop_last)
            else:
                raise ValueError("shuffle must be 'interleave', 'block', 'chunk', 'global' or None")
        self._pool: _Pool | None = None
        self._generation = 0

    # -- epochs ------------------------------------------------------------------------------

    def set_epoch(self, epoch: int) -> None:
        for s in (self.sampler, self.batch_sampler):
            if s is not None and hasattr(s, "set_epoch"):
                s.set_epoch(epoch)

    def batch_indices(self) -> Iterator[list[int]]:
        """The index lists of this epoch's batches, in order."""
        if self.batch_sampler is not None:
            return (list(b) for b in self.batch_sampler)
        assert self.sampler is not None
        return batched(iter(self.sampler), self.batch_size, self.drop_last)

    def _planner(self) -> tuple[Any, int, dict[str, Any]]:
        if self.batch_sampler is not None:
            return self.batch_sampler, 1, {}
        extra = {"batch_size": self.batch_size, "drop_last": self.drop_last}
        return self.sampler, self.batch_size, extra

    def __len__(self) -> int:
        if self.batch_sampler is not None:
            return len(self.batch_sampler)  # type: ignore[arg-type]
        n = len(self.sampler)  # type: ignore[arg-type]
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    # -- iteration ---------------------------------------------------------------------------

    def __iter__(self) -> Iterator[Batch]:
        it: Iterator[Batch]
        start = self._begin()
        ids_iter = self.batch_indices()
        sampler = self._planner()[0]
        if isinstance(sampler, Resumable):
            sampler.skip(0)  # `batch_indices` is the whole epoch again
        else:  # a sampler that cannot skip by itself
            ids_iter = itertools.islice(ids_iter, start, None)
        if self.num_workers <= 0:
            it = (self.collate_fn([self.dataset[i] for i in ids]) for ids in ids_iter)
        else:
            if self._pool is None:
                self._pool = _Pool(self.dataset, self.collate_fn, self.num_workers, self.mp_context)
            self._generation += 1
            it = self._iter_workers(self._pool, self._generation, ids_iter)
        if self.image_dtype == "float" and self.image_keys:  # here, as workers send fewer bytes
            it = map(functools.partial(scale_images, keys=self.image_keys), it)
        return self._counted(it, start)

    def _iter_workers(self, pool: _Pool, gen: int, batches: Iterator[list[int]]) -> Iterator[Batch]:
        n = len(pool.tasks)
        limit = self.prefetch_factor * n
        sent = 0
        done = 0
        exhausted = False
        ready: dict[int, Batch] = {}
        while True:
            while not exhausted and sent - done < limit:
                ids = next(batches, None)
                if ids is None:
                    exhausted = True
                    break
                pool.tasks[sent % n].put(((gen, sent), ids))
                sent += 1
            if exhausted and done == sent:
                return
            while done not in ready:
                try:
                    (g, k), ok, payload = pool.results.get(timeout=_POLL_S)
                except queue.Empty:
                    dead = [p.exitcode for p in pool.procs if not p.is_alive()]
                    if dead:
                        self.close()
                        raise RuntimeError(f"loader worker exited unexpectedly: {dead}") from None
                    continue
                if g != gen:  # left over from an epoch that was abandoned part-way
                    continue
                if not ok:
                    self.close()
                    raise RuntimeError(f"loader worker failed on batch {k}:\n{payload}")
                ready[k] = payload
            yield ready.pop(done)
            done += 1

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def __enter__(self) -> NumpyLoader:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __getstate__(self) -> dict[str, Any]:
        raise TypeError("NumpyLoader cannot be pickled; pickle its dataset instead")
