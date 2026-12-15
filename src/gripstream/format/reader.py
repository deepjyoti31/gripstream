"""Read .gsx datasets: random access to any stream range of any episode."""

from __future__ import annotations

import json
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.format.codecs import decode_array
from gripstream.format.shard import read_footer_ranged
from gripstream.format.storage import DEFAULT_BLOCK, open_store
from gripstream.schema import Episode, Stream, StreamKind


class _Frames:
    """A decoded prefix of one video chunk, kept as av.VideoFrame (YUV, converted on read)."""

    def __init__(self, frames: list[Any], complete: bool) -> None:
        self.frames = frames
        self.complete = complete
        self.nbytes = sum(int(f.width) * int(f.height) * 3 // 2 for f in frames)


class _LRU:
    """Least-recently-used cache of numpy arrays or `_Frames`, bounded by `nbytes`."""

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = max_bytes
        self._d: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def get(self, key: tuple[Any, ...]) -> Any:
        with self._lock:
            v = self._d.get(key)
            if v is not None:
                self._d.move_to_end(key)
            return v

    def put(self, key: tuple[Any, ...], value: Any) -> None:
        if self.max_bytes <= 0 or value.nbytes > self.max_bytes:
            return
        with self._lock:
            old = self._d.pop(key, None)
            if old is not None:
                self._bytes -= old.nbytes
            self._d[key] = value
            self._bytes += value.nbytes
            while self._bytes > self.max_bytes:
                _, old = self._d.popitem(last=False)
                self._bytes -= old.nbytes


@dataclass
class _StreamIndex:
    kind: StreamKind
    dtype: str
    shape: tuple[int, ...]
    length: int
    codec: str
    container: str  # "packets" (v1) or "file" (v0: one MP4/MKV per chunk)
    chunks: list[tuple[int, int, int, int]]  # offset, length, start, count
    timestamps: tuple[int, int]


@dataclass(frozen=True)
class CameraChunks:
    """Layout of one camera stream of one episode: where each encoded chunk starts.

    codec: "h264", "av1" or "ffv1". container: "packets" (format v1) or "file" (v0).
    shape: (H, W, 3) of the frames. coded_size: (H, W) as encoded; 4:2:0 codecs pad odd sizes
    by one pixel, which readers crop off. starts / counts: first frame and frame count of
    each chunk (one GOP, starting with a keyframe).
    """

    codec: str
    container: str
    shape: tuple[int, ...]
    coded_size: tuple[int, int]
    starts: npt.NDArray[np.int64]
    counts: npt.NDArray[np.int64]

    def locate(self, frames: npt.NDArray[np.int64]) -> npt.NDArray[np.int64]:
        """Chunk index of each frame index."""
        return np.searchsorted(self.starts, frames, side="right").astype(np.int64) - 1


class GsxDataset:
    """A packed dataset: a local folder or a remote URL. Thread-safe for reads; open one per
    worker process.

    `cache_bytes` bounds the decoded-chunk cache (default 512 MB).

    `root` may be `s3://`, `gs://`, `https://` (or any fsspec URL): shards are then read with
    ranged requests through an on-disk block cache with read-ahead (see
    `gripstream.format.storage.RemoteStore`). `cache_dir`, `block_size`, `readahead` and
    `storage_options` tune it; they are ignored for local folders. For remote datasets
    `root` is the local cache folder (sidecar files written there stay on this machine) and
    `url` is the remote location.
    """

    def __init__(
        self,
        root: str | Path,
        cache_bytes: int = 512 * 1024 * 1024,
        *,
        cache_dir: str | Path | None = None,
        block_size: int = DEFAULT_BLOCK,
        readahead: int = 2,
        storage_options: dict[str, Any] | None = None,
    ) -> None:
        self.store = open_store(root, cache_dir, block_size, readahead, storage_options)
        self.root = self.store.root
        self.url = self.store.url
        self.manifest: dict[str, Any] = json.loads(self.store.read_bytes("manifest.json"))
        if self.manifest.get("format") != "gsx":
            raise ValueError(f"{root}: not a gripstream dataset")
        self.norm_stats: dict[str, Any] = (
            json.loads(self.store.read_bytes("norm_stats.json"))
            if self.store.exists("norm_stats.json")
            else {}
        )
        self._footers: dict[int, list[dict[str, Any]]] = {}
        self._index: dict[tuple[int, str], _StreamIndex] = {}
        self._pid = os.getpid()
        self._cache = _LRU(cache_bytes)
        self._lock = threading.Lock()
        self._decoder: Any = None

    @property
    def remote(self) -> bool:
        return self.store.remote

    # -- metadata ----------------------------------------------------------------------------

    @property
    def num_episodes(self) -> int:
        return int(self.manifest["num_episodes"])

    @property
    def episodes(self) -> list[dict[str, Any]]:
        return list(self.manifest["episodes"])

    @property
    def stream_names(self) -> list[str]:
        return list(self.manifest["streams"])

    def episode_length(self, ep: int) -> int:
        return int(self.manifest["episodes"][ep]["length"])

    def __len__(self) -> int:
        return self.num_episodes

    # -- low level ---------------------------------------------------------------------------

    def _pread(self, shard: int, offset: int, length: int) -> bytes:
        if os.getpid() != self._pid:  # forked into a worker: fresh caches and decoder
            self._pid = os.getpid()
            self._cache = _LRU(self._cache.max_bytes)
            self._decoder = None
        return self.store.pread(self.manifest["shards"][shard]["file"], offset, length)

    def _episode_footer(self, ep: int) -> dict[str, Any]:
        info = self.manifest["episodes"][ep]
        shard = int(info["shard"])
        with self._lock:
            footer = self._footers.get(shard)
            if footer is None:
                rel = self.manifest["shards"][shard]["file"]
                size = self.store.size(rel)
                footer = read_footer_ranged(
                    lambda off, n: self.store.pread(rel, off, n), size, f"{self.url}/{rel}"
                )["episodes"]
                self._footers[shard] = footer
        return footer[int(info["local"])]

    def _stream(self, ep: int, name: str) -> _StreamIndex:
        key = (ep, name)
        idx = self._index.get(key)
        if idx is not None:
            return idx
        m = self._episode_footer(ep)["streams"].get(name)
        if m is None:
            raise KeyError(f"episode {ep} has no stream {name!r}")
        idx = _StreamIndex(
            kind=StreamKind(m["kind"]),
            dtype=m["dtype"],
            shape=tuple(m["shape"]),
            length=int(m["length"]),
            codec=m["codec"] if "codec" in m else "zstd-shuffle",
            container=m.get("container", "file"),
            chunks=[(int(c[0]), int(c[1]), int(c[2]), int(c[3])) for c in m.get("chunks", [])],
            timestamps=(int(m["timestamps"][0]), int(m["timestamps"][1])),
        )
        self._index[key] = idx
        return idx

    def _chunk(self, ep: int, name: str, ci: int) -> npt.NDArray[Any]:
        key = (ep, name, ci)
        cached: npt.NDArray[Any] | None = self._cache.get(key)
        if cached is not None:
            return cached
        idx = self._stream(ep, name)
        off, ln, _, count = idx.chunks[ci]
        shard = int(self.manifest["episodes"][ep]["shard"])
        raw = self._pread(shard, off, ln)
        if idx.kind is StreamKind.CAMERA:
            from gripstream.video import decode_frames

            arr: npt.NDArray[Any] = decode_frames(raw)
            h, w = idx.shape[0], idx.shape[1]
            arr = arr[:count, :h, :w]
        else:
            arr = decode_array(raw, idx.dtype, (count, *idx.shape))
        self._cache.put(key, arr)
        return arr

    def _video(self, ep: int, name: str, ci: int, need: int) -> list[Any]:
        """At least the first `need` decoded frames of a packet chunk.

        The first read of a chunk decodes only up to `need`, which is all a random read pays.
        If a later read needs more of the same chunk, the whole chunk is decoded, so a chunk is
        decoded at most about twice however its frames are visited.
        """
        key = (ep, name, ci, "v")
        cached = self._cache.get(key)
        if cached is not None and (cached.complete or len(cached.frames) >= need):
            return list(cached.frames)
        if self._decoder is None:
            from gripstream.video import PacketDecoder

            self._decoder = PacketDecoder()
        idx = self._stream(ep, name)
        off, ln, _, count = idx.chunks[ci]
        shard = int(self.manifest["episodes"][ep]["shard"])
        h, w = idx.shape[0], idx.shape[1]
        if idx.codec != "ffv1":  # 4:2:0 codecs were edge-padded to even sizes
            h, w = h + h % 2, w + w % 2
        if cached is not None:  # second miss on this chunk: decode all of it this time
            need = count
        frames = self._decoder.decode(self._pread(shard, off, ln), idx.codec, (h, w), need)
        self._cache.put(key, _Frames(frames, complete=need >= count))
        return list(frames)

    def _read_camera(
        self, ep: int, idx: _StreamIndex, name: str, start: int, stop: int
    ) -> npt.NDArray[np.uint8]:
        h, w = idx.shape[0], idx.shape[1]
        out = np.empty((stop - start, *idx.shape), dtype=np.uint8)
        for ci, (_, _, cstart, count) in enumerate(idx.chunks):
            cend = cstart + count
            if cend <= start or cstart >= stop:
                continue
            lo, hi = max(start, cstart), min(stop, cend)
            frames = self._video(ep, name, ci, hi - cstart)
            for k in range(lo, hi):
                out[k - start] = frames[k - cstart].to_ndarray(format="rgb24")[:h, :w]
        return out

    # -- public reads ------------------------------------------------------------------------

    def camera_chunks(self, ep: int, name: str) -> CameraChunks:
        """Chunk layout of a camera stream, for decoding its chunks elsewhere (on a GPU)."""
        idx = self._stream(ep, name)
        if idx.kind is not StreamKind.CAMERA:
            raise ValueError(f"{name!r} is not a camera stream")
        h, w = int(idx.shape[0]), int(idx.shape[1])
        if idx.codec != "ffv1":
            h, w = h + h % 2, w + w % 2
        return CameraChunks(
            codec=idx.codec,
            container=idx.container,
            shape=idx.shape,
            coded_size=(h, w),
            starts=np.asarray([c[2] for c in idx.chunks], dtype=np.int64),
            counts=np.asarray([c[3] for c in idx.chunks], dtype=np.int64),
        )

    def read_chunk(self, ep: int, name: str, ci: int) -> bytes:
        """The stored bytes of chunk `ci` of a stream, not decoded."""
        idx = self._stream(ep, name)
        off, ln, _, _ = idx.chunks[ci]
        return self._pread(int(self.manifest["episodes"][ep]["shard"]), off, ln)

    def timestamps(self, ep: int, name: str) -> npt.NDArray[np.float64]:
        key = (ep, name, "ts")
        cached: npt.NDArray[np.float64] | None = self._cache.get(key)
        if cached is not None:
            return cached
        idx = self._stream(ep, name)
        shard = int(self.manifest["episodes"][ep]["shard"])
        raw = self._pread(shard, *idx.timestamps)
        ts = decode_array(raw, "float64", (idx.length,))
        self._cache.put(key, ts)
        return ts

    def read(self, ep: int, name: str, start: int = 0, stop: int | None = None) -> npt.NDArray[Any]:
        """Samples [start, stop) of one stream; decodes only the chunks that overlap."""
        idx = self._stream(ep, name)
        stop = idx.length if stop is None else min(stop, idx.length)
        start = max(0, start)
        if stop <= start:
            return np.zeros((0, *idx.shape), dtype=idx.dtype)
        if idx.kind is StreamKind.CAMERA and idx.container == "packets":
            return self._read_camera(ep, idx, name, start, stop)
        parts = []
        for ci, (_, _, cstart, count) in enumerate(idx.chunks):
            cend = cstart + count
            if cend <= start or cstart >= stop:
                continue
            arr = self._chunk(ep, name, ci)
            parts.append(arr[max(start - cstart, 0) : min(stop, cend) - cstart])
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def read_indices(self, ep: int, name: str, indices: npt.NDArray[np.int64]) -> npt.NDArray[Any]:
        """Gather arbitrary sample indices (already clipped to range) from one stream."""
        if indices.size == 0:
            idx = self._stream(ep, name)
            return np.zeros((0, *idx.shape), dtype=idx.dtype)
        idx = self._stream(ep, name)
        if idx.kind is StreamKind.CAMERA and idx.container == "packets":
            uniq, inverse = np.unique(indices, return_inverse=True)
            frames = [self.read(ep, name, int(i), int(i) + 1)[0] for i in uniq]
            return np.stack(frames)[inverse.reshape(-1)]
        lo, hi = int(np.min(indices)), int(np.max(indices)) + 1
        block = self.read(ep, name, lo, hi)
        return block[indices - lo]

    def episode(self, ep: int) -> Episode:
        """Decode a whole episode back into the in-memory schema."""
        info = self.manifest["episodes"][ep]
        footer = self._episode_footer(ep)
        streams = {}
        for name in footer["streams"]:
            idx = self._stream(ep, name)
            streams[name] = Stream(name, idx.kind, self.read(ep, name), self.timestamps(ep, name))
        names = {
            n: list(s["names"])
            for n, s in self.manifest.get("streams", {}).items()
            if s.get("names") is not None
        }
        meta: dict[str, object] = {"names": names} if names else {}
        return Episode(
            index=int(info["index"]), streams=streams, task=info.get("task"), metadata=meta
        )

    def close(self) -> None:
        self.store.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:  # noqa: BLE001
            pass

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.update({"_lock": None, "_cache": self._cache.max_bytes, "_decoder": None})
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        cache_bytes = int(state.pop("_cache"))
        self.__dict__.update(state)
        self._cache = _LRU(cache_bytes)
        self._lock = threading.Lock()
        self._pid = os.getpid()
