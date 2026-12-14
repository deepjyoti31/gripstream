"""PyTorch dataset and dataloader over a packed .gsx dataset."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from gripstream.format.reader import GsxDataset
from gripstream.loader.sampling import FrameIndex, block_shuffle, nearest_indices, segment_batches
from gripstream.schema import StreamKind


class GsxTorchDataset(Dataset[dict[str, Any]]):
    """Map-style dataset: one item per frame of the anchor stream.

    delta_timestamps: LeRobot-style `{stream: [seconds offsets]}`. Each listed stream returns
        `len(offsets)` samples stacked on a new first axis, plus `<stream>_is_pad`.
    chunk_len: shortcut for action chunking: `action` returns the next `chunk_len` samples
        (`action_is_pad` marks samples past the episode end). Ignored for streams already in
        `delta_timestamps`.
    streams: which streams to load (default: all).
    image_dtype: "float" gives float32 CHW in [0, 1] (LeRobot's convention); "uint8" gives uint8
        CHW, four times less memory traffic, normalise on the GPU.
    normalize: subtract mean and divide by std from norm_stats.json for state and action.
    episodes: restrict to these episode positions (for train/val splits).
    """

    def __init__(
        self,
        root: str | Path,
        delta_timestamps: dict[str, Sequence[float]] | None = None,
        chunk_len: int | None = None,
        streams: Sequence[str] | None = None,
        image_dtype: str = "float",
        normalize: bool = False,
        episodes: Sequence[int] | None = None,
        anchor: str | None = None,
        cache_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        self.ds = GsxDataset(root, cache_bytes=cache_bytes)
        self.cache_bytes = cache_bytes
        self.streams = list(streams) if streams is not None else self.ds.stream_names
        meta = self.ds.manifest["streams"]
        missing = [s for s in self.streams if s not in meta]
        if missing:
            raise KeyError(f"unknown streams {missing}; available: {list(meta)}")
        self.kinds = {s: StreamKind(meta[s]["kind"]) for s in self.streams}
        self.delta = {
            k: np.asarray(v, dtype=np.float64) for k, v in (delta_timestamps or {}).items()
        }
        if chunk_len is not None and "action" in self.streams and "action" not in self.delta:
            self.chunk_len: int | None = int(chunk_len)
        else:
            self.chunk_len = None
        if image_dtype not in ("float", "uint8"):
            raise ValueError("image_dtype must be 'float' or 'uint8'")
        self.image_dtype = image_dtype
        self.normalize = normalize
        self.anchor = anchor or next(
            (s for s in ("action", "observation.state") if s in meta),
            next(s for s in meta if StreamKind(meta[s]["kind"]) is not StreamKind.CAMERA),
        )
        lengths = [e["length"] for e in self.ds.episodes]
        self.index = FrameIndex(lengths, episodes)
        rates = [float(meta[s]["rate_hz"]) for s in meta if float(meta[s]["rate_hz"]) > 0]
        self.tolerance = 0.5 / max(rates) if rates else 1e-4
        self._aligned: dict[tuple[int, str], bool] = {}
        self._norm = {
            k: (
                np.asarray(v["mean"], dtype=np.float32),
                np.maximum(np.asarray(v["std"], dtype=np.float32), 1e-8),
            )
            for k, v in self.ds.norm_stats.items()
        }

    def __len__(self) -> int:
        return len(self.index)

    def video_segment(self) -> tuple[int, int]:
        """(anchor frames per camera GOP, decoded bytes of one GOP over the loaded cameras)."""
        m = self.ds.manifest
        pack = m.get("pack", {})
        gop_s = pack.get("gop_seconds") or {"compact": 4.0, "random_access": 0.5}.get(
            pack.get("profile"), 1.0
        )
        meta = m["streams"]
        anchor_rate = float(meta[self.anchor]["rate_hz"]) or 1.0
        seg_bytes = 0
        for s in self.streams:
            if self.kinds[s] is StreamKind.CAMERA:
                h, w = meta[s]["shape"][:2]
                frames = max(1, round(gop_s * (float(meta[s]["rate_hz"]) or anchor_rate)))
                seg_bytes += int(h) * int(w) * 3 // 2 * frames
        return max(1, round(gop_s * anchor_rate)), seg_bytes

    def _to_tensor(self, name: str, arr: np.ndarray[Any, Any]) -> torch.Tensor:
        if self.kinds[name] is StreamKind.CAMERA:
            t = torch.from_numpy(np.ascontiguousarray(np.moveaxis(arr, -1, -3)))
            return t.float().div_(255.0) if self.image_dtype == "float" else t
        if self.normalize and name in self._norm:
            mean, std = self._norm[name]
            arr = ((arr - mean) / std).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(arr))

    def _is_aligned(self, ep: int, name: str, anchor_ts: np.ndarray[Any, Any]) -> bool:
        """True when a stream shares the anchor's timestamps, so sample j is frame j."""
        key = (ep, name)
        hit = self._aligned.get(key)
        if hit is None:
            ts = self.ds.timestamps(ep, name)
            hit = ts.shape == anchor_ts.shape and bool(np.array_equal(ts, anchor_ts))
            self._aligned[key] = hit
        return hit

    def __getitem__(self, i: int) -> dict[str, Any]:
        ep, frame = self.index.locate(i)
        anchor_ts = self.ds.timestamps(ep, self.anchor)
        t0 = float(anchor_ts[min(frame, anchor_ts.shape[0] - 1)])
        info = self.ds.episodes[ep]
        item: dict[str, Any] = {
            "episode_index": torch.tensor(int(info["index"])),
            "frame_index": torch.tensor(frame),
            "timestamp": torch.tensor(t0, dtype=torch.float32),
            "task": info.get("task") or "",
        }
        for name in self.streams:
            ts = self.ds.timestamps(ep, name)
            if name in self.delta:
                idx, pad = nearest_indices(ts, t0 + self.delta[name], self.tolerance)
                item[name] = self._to_tensor(name, self.ds.read_indices(ep, name, idx))
                item[f"{name}_is_pad"] = torch.from_numpy(pad)
            else:
                if self._is_aligned(ep, name, anchor_ts):
                    j = frame
                else:
                    (j,), _ = nearest_indices(ts, np.array([t0]), self.tolerance)
                    j = int(j)
                if name == "action" and self.chunk_len is not None:
                    n = ts.shape[0]
                    block = self.ds.read(ep, name, j, j + self.chunk_len)
                    pad = np.arange(j, j + self.chunk_len) >= n
                    if block.shape[0] < self.chunk_len:  # repeat the last action past the end
                        fill = np.repeat(block[-1:], self.chunk_len - block.shape[0], axis=0)
                        block = np.concatenate([block, fill])
                    item[name] = self._to_tensor(name, block)
                    item[f"{name}_is_pad"] = torch.from_numpy(pad)
                else:
                    item[name] = self._to_tensor(name, self.ds.read(ep, name, j, j + 1)[0])
        return item


class BlockShuffleSampler(Sampler[int]):
    """Shuffles episodes, then frames within blocks of episodes (see `block_shuffle`).

    Call `set_epoch(n)` each epoch for a new order; with the same seed and epoch every rank
    gets the same order, and `num_replicas`/`rank` split it for multi-GPU training.
    """

    def __init__(
        self,
        dataset: GsxTorchDataset,
        block_episodes: int = 8,
        seed: int = 0,
        num_replicas: int = 1,
        rank: int = 0,
    ) -> None:
        self.index = dataset.index
        self.block_episodes = block_episodes
        self.seed = seed
        self.epoch = 0
        self.num_replicas = num_replicas
        self.rank = rank

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.index) // self.num_replicas

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng((self.seed, self.epoch))
        order = list(block_shuffle(self.index, self.block_episodes, rng))
        per_rank = len(order) // self.num_replicas
        return iter(order[self.rank * per_rank : (self.rank + 1) * per_rank])


class ChunkShuffleBatchSampler(Sampler[list[int]]):
    """Batch sampler for camera-heavy data with long GOPs (see `segment_batches`).

    Each DataLoader worker gets its own pool of `pool_segments` GOP-long segments and samples
    batches from their shuffled frames, so each video chunk is decoded about once per epoch.
    By default the pool is as many segments as fit in the dataset's decoded-frame cache.
    Batches mix fewer distinct moments than a global shuffle; raise `cache_bytes` (and with it
    the pool) for more mixing.
    """

    def __init__(
        self,
        dataset: GsxTorchDataset,
        batch_size: int,
        num_workers: int,
        pool_segments: int | None = None,
        seed: int = 0,
        drop_last: bool = True,
        num_replicas: int = 1,
        rank: int = 0,
    ) -> None:
        self.index = dataset.index
        self.segment_len, seg_bytes = dataset.video_segment()
        if pool_segments is None:
            budget = int(dataset.cache_bytes * 0.8)
            pool_segments = min(64, max(1, budget // seg_bytes)) if seg_bytes else 64
        self.pool_segments = pool_segments
        self.batch_size = batch_size
        self.lanes = max(1, num_workers)
        self.seed = seed
        self.epoch = 0
        self.drop_last = drop_last
        self.num_replicas = num_replicas
        self.rank = rank

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _batches(self) -> list[list[int]]:
        rng = np.random.default_rng((self.seed, self.epoch))
        episodes = None
        if self.num_replicas > 1:  # same permutation on every rank, each takes a slice
            perm = rng.permutation(len(self.index.episodes))
            episodes = sorted(int(k) for k in perm[self.rank :: self.num_replicas])
        return segment_batches(
            self.index,
            episodes,
            self.segment_len,
            self.pool_segments,
            self.lanes,
            self.batch_size,
            rng,
            self.drop_last,
        )

    def __len__(self) -> int:
        return len(self._batches())

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._batches())


def make_dataloader(
    dataset: GsxTorchDataset,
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
    sampler: Sampler[int] | None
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
