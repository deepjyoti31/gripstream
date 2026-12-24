"""Read .gsx datasets: random access to any stream range of any episode."""

from __future__ import annotations

import json
import os
import struct
import threading
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.format.codecs import decode_array
from gripstream.format.shard import (
    BlockSums,
    CorruptShardError,
    EpisodeTable,
    read_episode_table,
)
from gripstream.format.storage import DEFAULT_BLOCK, RemoteStore, open_store
from gripstream.schema import Episode, Stream, StreamKind

_U32 = struct.Struct("<I")

# Footer entries and stream indexes kept unpacked. A reader that has walked through 100,000
# episodes would otherwise hold over a GB of them; an entry takes some 50 us to unpack again.
_MAX_EPISODES = 1024
_MAX_STREAMS = 16384


class _Frames:
    """A decoded prefix of one video chunk, kept as av.VideoFrame (YUV, converted on read)."""

    def __init__(self, frames: list[Any], complete: bool) -> None:
        self.frames = frames
        self.complete = complete
        self.nbytes = sum(sum(int(pl.buffer_size) for pl in f.planes) for f in frames)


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
    intra: bool = False  # every packet a keyframe: frames decode on their own
    depth_step: float = 1.0  # float depth: source units per stored step
    depth_invalid: str = "zero"  # float depth: what stored 0 reads back as
    depth_unit: float | None = None  # metres per depth value
    pix_fmt: str | None = None  # tactile FFV1 chunks: gray, gray16le or bgr0
    sample_rate: float = 0.0  # audio
    timestamp_runs: int = 0  # timestamps stored as runs of evenly spaced samples (audio)

    @property
    def framed(self) -> bool:
        """Chunks of video-coded frames (cameras, FFV1 depth and tactile)."""
        return self.container == "packets" and self.kind is not StreamKind.AUDIO

    @property
    def coded_size(self) -> tuple[int, int]:
        """(height, width) of the coded frames: 4:2:0 codecs were edge-padded to even sizes."""
        h, w = self.shape[0], self.shape[1]
        if self.kind is StreamKind.CAMERA and self.codec != "ffv1":
            h, w = h + h % 2, w + w % 2
        return h, w

    @property
    def yuv_capable(self) -> bool:
        """A camera stream coded as 4:2:0 video, which `read(..., yuv=True)` can hand out as
        raw I420 planes."""
        return self.framed and self.kind is StreamKind.CAMERA and self.codec in YUV_CODECS


# Camera codecs stored as 8-bit 4:2:0, readable as raw planes (`GsxDataset.read(yuv=True)`).
YUV_CODECS = ("h264", "h265", "av1")


def yuv_frame_size(coded_size: tuple[int, int]) -> int:
    """Bytes of one I420 frame of `coded_size` (even height and width): Y, then U, then V."""
    h, w = coded_size
    return h * w * 3 // 2


def _yuv_into(frame: Any, dst: npt.NDArray[np.uint8], h: int, w: int) -> None:
    """Copy a decoded 4:2:0 frame's planes into `dst` (flat, `yuv_frame_size` bytes)."""
    if frame.format.name != "yuv420p":
        from gripstream.video import BITEXACT_SWS

        frame = frame.reformat(format="yuv420p", interpolation=BITEXACT_SWS)
    pos = 0
    sizes = ((h, w), (h // 2, w // 2), (h // 2, w // 2))
    for plane, (ph, pw) in zip(frame.planes, sizes, strict=True):
        src = np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)[:ph, :pw]
        dst[pos : pos + ph * pw].reshape(ph, pw)[:] = src
        pos += ph * pw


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

    Every read of a shard packed with format v7 or later is checked against the stored
    checksums; damaged bytes raise `CorruptShardError` instead of returning wrong samples.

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
        self._footers: dict[int, EpisodeTable] = {}
        self._entries: dict[int, dict[str, Any]] = {}  # episode -> its unpacked footer entry
        self._sums: dict[int, BlockSums | None] = {}  # None: a shard from before v7
        self._index: dict[tuple[int, str], _StreamIndex] = {}
        self._pid = os.getpid()
        self._cache = _LRU(cache_bytes)
        self._lock = threading.Lock()
        self._decoder: Any = None
        self.video_access = "cache"
        self.cursor_keep = 2
        self.max_cursors = 256
        self._cursors: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._rates: dict[tuple[int, str], float] = {}  # audio rates measured from timestamps

    def set_video_access(self, mode: str, keep: int = 2, max_cursors: int = 256) -> None:
        """How video chunks are decoded for reads.

        "cache" (default): a chunk is decoded up to the frame asked for and its frames kept in
        the decoded-frame cache, so later reads anywhere in the chunk are cheap; best for
        random and block-shuffled reads.
        "cursor": every chunk in use gets its own forward-only decoder (`ChunkCursor`) that
        keeps only its last `keep` frames; reads that move forward through a chunk cost one
        decode per frame and almost no memory, so up to `max_cursors` chunks can be read side
        by side. This is what `shuffle="interleave"` needs. A read behind a cursor's window
        starts a new cursor.
        """
        if mode not in ("cache", "cursor"):
            raise ValueError("video access must be 'cache' or 'cursor'")
        self.video_access = mode
        self.cursor_keep = max(1, int(keep))
        self.max_cursors = max(1, int(max_cursors))
        self._cursors.clear()

    def _cursor_frame(self, ep: int, idx: _StreamIndex, name: str, ci: int, k: int) -> Any:
        """Frame `k` of chunk `ci` through its forward-only cursor."""
        from gripstream.video import ChunkCursor

        key = (ep, name, ci)
        cur = self._cursors.get(key)
        if cur is not None and cur.can_serve(k):
            self._cursors.move_to_end(key)
        else:
            if cur is not None:
                cur.close()
            off, ln, _, _ = idx.chunks[ci]
            shard = int(self.manifest["episodes"][ep]["shard"])
            raw = self._pread(shard, off, ln)
            cur = ChunkCursor(raw, idx.codec, idx.coded_size, self.cursor_keep)
            self._cursors[key] = cur
            while len(self._cursors) > self.max_cursors:
                _, old = self._cursors.popitem(last=False)
                old.close()
        frame = cur.frame(k)
        if frame is None:
            raise RuntimeError(f"episode {ep} {name}: chunk {ci} has no frame {k}")
        return frame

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

    def renditions(self, name: str) -> dict[str, dict[str, Any]]:
        """Stored renditions of a stream: `{"224x224": {"shape": [...], "mode": ...}}`. Read
        one as the stream `"<name>@224x224"`."""
        return dict(self.manifest["streams"][name].get("renditions") or {})

    def episode_length(self, ep: int) -> int:
        return int(self.manifest["episodes"][ep]["length"])

    def stream_lengths(self, name: str) -> list[int]:
        """Samples of stream `name` in every episode.

        The manifest's episode length is that of the longest stream (audio aside), and others
        can have fewer samples: 10 Hz actions next to 500 Hz force-torque, or a camera that
        recorded a few frames more than there are actions. Each stream's own length is in the
        shard footers, which are read only if the two can differ: not when the stream's sample
        count in norm_stats.json adds up to the episode lengths, nor when it is alone.
        """
        meta = self.manifest["streams"]
        lengths = [int(e["length"]) for e in self.manifest["episodes"]]
        framed = [s for s in meta if meta[s]["kind"] != StreamKind.AUDIO.value] or list(meta)
        if framed == [name] or (self.norm_stats.get(name) or {}).get("count") == sum(lengths):
            return lengths
        return [self._stream(ep, name).length for ep in range(len(lengths))]

    def depth_unit(self, ep: int, name: str) -> float | None:
        """Metres per value of depth stream `name` in episode `ep`, or None if nothing says.

        A dataset has one unit per stream, but 0.5.1 and older merged and appended to datasets
        with another one, which only the footers of those episodes tell."""
        unit = self._stream(ep, name).depth_unit
        if unit is None:
            unit = self.manifest["streams"].get(name, {}).get("depth_unit")
        return None if unit is None else float(unit)

    def sample_rate(self, ep: int, name: str) -> float:
        """Samples per second of audio stream `name` in episode `ep` (0.0 if nothing tells).

        The stream table has the rate of the first episode, and the footer of each episode its
        own. 0.5.1 and older wrote the first one's there too: then the timestamps tell."""
        from gripstream.sensors import audio_rate, same_rate

        idx = self._stream(ep, name)
        if idx.timestamp_runs:  # which are samples spaced at exactly this rate
            return idx.sample_rate
        rate = self._rates.get((ep, name))
        if rate is None:
            said = idx.sample_rate or self.manifest["streams"][name].get("sample_rate") or 0.0
            rate = audio_rate(self.timestamps(ep, name))
            if said and same_rate(said, rate):
                rate = float(said)
            self._rates[ep, name] = rate
        return rate

    def intrinsics(self, ep: int, name: str) -> dict[str, Any] | None:
        """Pinhole intrinsics of camera or depth stream `name` in episode `ep` (fx, fy, cx and cy,
        and the width and height of the image they are for), or None if they are not known.

        The stream table has those of the first episode. An episode of another camera, as in
        merged datasets, has its own in its manifest entry."""
        own = self.manifest["episodes"][ep].get("intrinsics") or {}
        got = own[name] if name in own else self.manifest["streams"][name].get("intrinsics")
        return None if got is None else dict(got)

    @cached_property
    def _with_intrinsics(self) -> list[str]:
        """Streams whose intrinsics are known for an episode at least."""
        from gripstream.depth import streams_with_intrinsics

        return sorted(streams_with_intrinsics(self.manifest))

    def __len__(self) -> int:
        return self.num_episodes

    # -- low level ---------------------------------------------------------------------------

    def _pread(self, shard: int, offset: int, length: int, check: bool = True) -> bytes:
        """Stored bytes of a shard, checked against its checksums unless `check` is False.
        A checked range must be made of whole blocks (see `BlockSums`)."""
        if os.getpid() != self._pid:  # forked into a worker: fresh caches and decoder
            self._pid = os.getpid()
            self._cache = _LRU(self._cache.max_bytes)
            self._decoder = None
            self._cursors = OrderedDict()
        rel = self.manifest["shards"][shard]["file"]
        data = self.store.pread(rel, offset, length)
        sums = self._block_sums(shard) if check else None
        if sums is None or sums.matches(offset, length, data):
            return data
        if isinstance(self.store, RemoteStore):  # the local cache may be what is damaged
            self.store.forget(rel, offset, length)
            data = self.store.pread(rel, offset, length)
            if sums.matches(offset, length, data):
                return data
        raise CorruptShardError(
            f"{self.url}/{rel}: checksum mismatch in {self._describe(shard, offset)}; "
            "the stored bytes are damaged, restore the shard from a good copy"
        )

    def _describe(self, shard: int, offset: int) -> str:
        """What is stored at `offset` of a shard, for error messages."""
        for local, ep in enumerate(self._shard_footer(shard)):
            for name, m in ep["streams"].items():
                chunks = {name: m.get("chunks", [])}
                chunks |= {
                    f"{name}@{k}": r["chunks"] for k, r in (m.get("renditions") or {}).items()
                }
                where = None
                if m["timestamps"][0] == offset:
                    where = f"stream {name!r}, timestamps"
                for full, listed in chunks.items():
                    for ci, c in enumerate(listed):
                        if c[0] <= offset < c[0] + c[1]:
                            where = f"stream {full!r}, chunk {ci}"
                if where is not None:
                    key = (shard, local)
                    pos = next(
                        i
                        for i, e in enumerate(self.manifest["episodes"])
                        if (int(e["shard"]), int(e["local"])) == key
                    )
                    return f"episode {pos}, {where}"
        return f"bytes from offset {offset}"

    def _shard_footer(self, shard: int) -> EpisodeTable:
        """The footer's episodes; loads the shard's checksums on the way."""
        with self._lock:
            episodes = self._footers.get(shard)
            if episodes is None:
                rel = self.manifest["shards"][shard]["file"]
                name, size = f"{self.url}/{rel}", self.store.size(rel)

                def read(offset: int, length: int) -> bytes:
                    return self.store.pread(rel, offset, length)

                try:
                    episodes, sums = read_episode_table(read, size, name)
                except CorruptShardError:
                    if not isinstance(self.store, RemoteStore):
                        raise
                    self.store.forget(rel, 0, size)  # the local cache may be what is damaged
                    episodes, sums = read_episode_table(read, size, name)
                self._sums[shard] = sums
                self._footers[shard] = episodes
        return episodes

    def _block_sums(self, shard: int) -> BlockSums | None:
        if shard not in self._sums:
            self._shard_footer(shard)
        return self._sums[shard]

    def _drop_footer(self, shard: int) -> None:
        """Forget a shard's footer after the file was replaced."""
        with self._lock:
            self._footers.pop(shard, None)
            self._sums.pop(shard, None)
            self._entries.clear()
            self._index.clear()

    def _episode_footer(self, ep: int) -> dict[str, Any]:
        entry = self._entries.get(ep)
        if entry is None:
            info = self.manifest["episodes"][ep]
            entry = self._shard_footer(int(info["shard"]))[int(info["local"])]
            if len(self._entries) >= _MAX_EPISODES:
                self._entries.clear()
            self._entries[ep] = entry
        return entry

    def _stream(self, ep: int, name: str) -> _StreamIndex:
        key = (ep, name)
        idx = self._index.get(key)
        if idx is not None:
            return idx
        base, _, rkey = name.partition("@")
        m = self._episode_footer(ep)["streams"].get(base)
        if m is None:
            raise KeyError(f"episode {ep} has no stream {base!r}")
        if rkey:  # a rendition: its own shape, codec and chunks; the stream's timestamps
            r = (m.get("renditions") or {}).get(rkey)
            if r is None:
                raise KeyError(f"episode {ep}: stream {base!r} has no {rkey} rendition")
            m = {k: v for k, v in m.items() if k not in ("container", "renditions")} | r
        idx = _StreamIndex(
            kind=StreamKind(m["kind"]),
            dtype=m["dtype"],
            shape=tuple(m["shape"]),
            length=int(m["length"]),
            codec=m["codec"] if "codec" in m else "zstd-shuffle",
            container=m.get("container", "file"),
            chunks=[(int(c[0]), int(c[1]), int(c[2]), int(c[3])) for c in m.get("chunks", [])],
            timestamps=(int(m["timestamps"][0]), int(m["timestamps"][1])),
            intra=bool(m.get("intra", False)),
            depth_step=float(m.get("depth_step", 1.0)),
            depth_invalid=str(m.get("depth_invalid", "zero")),
            depth_unit=None if m.get("depth_unit") is None else float(m["depth_unit"]),
            pix_fmt=m.get("pix_fmt") if m["kind"] == StreamKind.TACTILE.value else None,
            sample_rate=float(m.get("sample_rate", 0.0)),
            timestamp_runs=int(m.get("timestamp_runs", 0)),
        )
        if len(self._index) >= _MAX_STREAMS:
            self._index.clear()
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
        elif idx.kind is StreamKind.AUDIO and idx.codec in ("flac", "opus"):
            from gripstream.sensors import decode_audio

            arr = decode_audio(raw, idx.codec, idx.dtype, idx.shape[0], count, idx.sample_rate)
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
        if cached is not None:  # second miss on this chunk: decode all of it this time
            need = count
        frames = self._decoder.decode(self._pread(shard, off, ln), idx.codec, idx.coded_size, need)
        self._cache.put(key, _Frames(frames, complete=need >= count))
        return list(frames)

    def _intra_frames(
        self, ep: int, idx: _StreamIndex, name: str, ci: int, lo: int, hi: int, yuv: bool = False
    ) -> list[npt.NDArray[Any]]:
        """Frames lo..hi-1 (chunk-relative) of an all-keyframe chunk as numpy arrays.

        Reads the chunk's packet table, then only the bytes of the packets asked for, so a
        random read of one depth frame costs one frame of I/O and decode. Both have checksums
        of their own (format v7), so the rest of the chunk need not be read to check them.
        """
        tag = "fy" if yuv else "f"
        keys = [(ep, name, ci, tag, k) for k in range(lo, hi)]
        got = [self._cache.get(key) for key in keys]
        missing = [k for k, g in zip(range(lo, hi), got, strict=True) if g is None]
        if missing:
            if self._decoder is None:
                from gripstream.video import PacketDecoder

                self._decoder = PacketDecoder()
            off, ln, _, count = idx.chunks[ci]
            shard = int(self.manifest["episodes"][ep]["shard"])
            sums = self._block_sums(shard)
            # the header is a block of its own; older shards do not say how long it is
            head = self._pread(shard, off, min(ln, 4096) if sums is None else sums.length_at(off))

            def need(n: int) -> None:
                nonlocal head
                if n > len(head):
                    head = self._pread(shard, off, max(n, min(ln, 2 * len(head))))

            values = None
            base = 0
            if idx.kind is StreamKind.DEPTH:  # u32 table bytes | value table | packets
                (n_table,) = _U32.unpack_from(head, 0)
                base = 4 + n_table
                need(base + 4)
                if n_table:
                    values = decode_array(bytes(head[4:base]), idx.dtype, (-1,))
            (n_extra,) = _U32.unpack_from(head, base)
            table = base + 8 + n_extra + 4 * count
            need(table)
            extradata = bytes(head[base + 4 : base + 4 + n_extra])
            sizes = struct.unpack_from(f"<{count}I", head, base + 8 + n_extra)
            starts = np.concatenate([[0], np.cumsum(sizes, dtype=np.int64)]) + table
            a, b = missing[0], missing[-1] + 1
            if len(head) == ln:  # the whole chunk is here already
                span = head[int(starts[a]) : int(starts[b])]
            else:
                span = self._pread(shard, off + int(starts[a]), int(starts[b] - starts[a]))
            packets = [
                span[int(starts[k] - starts[a]) : int(starts[k + 1] - starts[a])] for k in missing
            ]
            frames = self._decoder.decode_keyframes(idx.codec, extradata, idx.coded_size, packets)
            for k, fr in zip(missing, frames, strict=True):
                arr = self._frame_array(idx, fr, values, yuv)
                self._cache.put((ep, name, ci, tag, k), arr)
                got[k - lo] = arr
        return [g for g in got if g is not None]

    @staticmethod
    def _frame_array(
        idx: _StreamIndex, frame: Any, values: npt.NDArray[Any] | None = None, yuv: bool = False
    ) -> npt.NDArray[Any]:
        """One decoded frame as stored samples: RGB uint8 for cameras (flat I420 planes with
        `yuv`), the source dtype for depth (through the chunk's value table if it has one)."""
        h, w = idx.shape[0], idx.shape[1]
        if yuv:
            y = np.empty(yuv_frame_size(idx.coded_size), np.uint8)
            _yuv_into(frame, y, *idx.coded_size)
            return y
        if idx.pix_fmt is not None:
            from gripstream.sensors import tactile_frame

            return tactile_frame(frame, idx.pix_fmt, idx.shape)
        if idx.kind is StreamKind.DEPTH:
            from gripstream.depth import dequantize, from_table

            q = frame.to_ndarray()[:h, :w]
            if values is not None:
                return from_table(q, values)
            return dequantize(q, idx.depth_step, idx.dtype, idx.depth_invalid)
        out: npt.NDArray[Any] = frame.to_ndarray(format="rgb24")[:h, :w]
        return out

    @staticmethod
    def _empty_frames(idx: _StreamIndex, count: int, yuv: bool) -> npt.NDArray[Any]:
        """Room for `count` frames of a video-coded stream."""
        if yuv:
            return np.empty((count, yuv_frame_size(idx.coded_size)), np.uint8)
        return np.empty((count, *idx.shape), np.dtype(idx.dtype))

    def _read_camera(
        self,
        ep: int,
        idx: _StreamIndex,
        name: str,
        start: int,
        stop: int,
        yuv: bool = False,
        out: npt.NDArray[Any] | None = None,
    ) -> npt.NDArray[Any]:
        """Frames [start, stop) of a video-coded stream, written into `out` if given."""
        if out is None:
            out = self._empty_frames(idx, stop - start, yuv)
        if yuv:
            ch, cw = idx.coded_size

            def put(i: int, frame: Any) -> None:
                _yuv_into(frame, out[i], ch, cw)
        else:

            def put(i: int, frame: Any) -> None:
                out[i] = self._frame_array(idx, frame)

        for ci, (_, _, cstart, count) in enumerate(idx.chunks):
            cend = cstart + count
            if cend <= start or cstart >= stop:
                continue
            lo, hi = max(start, cstart), min(stop, cend)
            if idx.intra:
                arrays = self._intra_frames(ep, idx, name, ci, lo - cstart, hi - cstart, yuv)
                for k, arr in zip(range(lo, hi), arrays, strict=True):
                    out[k - start] = arr
                continue
            if self.video_access == "cursor":
                for k in range(lo, hi):
                    put(k - start, self._cursor_frame(ep, idx, name, ci, k - cstart))
                continue
            frames = self._video(ep, name, ci, hi - cstart)
            for k in range(lo, hi):
                put(k - start, frames[k - cstart])
        return out

    # -- public reads ------------------------------------------------------------------------

    def stream_yuv_shape(self, name: str) -> tuple[int, int] | None:
        """Coded (height, width) of a camera stream (or rendition) that `read(..., yuv=True)`
        returns as I420 planes, or None if it is not stored as 4:2:0 video."""
        if self.num_episodes == 0:
            return None
        idx = self._stream(0, name)
        return idx.coded_size if idx.yuv_capable else None

    def camera_chunks(self, ep: int, name: str) -> CameraChunks:
        """Chunk layout of a camera stream (or of a rendition, `"<name>@224x224"`), for
        decoding its chunks elsewhere (on a GPU)."""
        idx = self._stream(ep, name)
        if idx.kind is not StreamKind.CAMERA:
            raise ValueError(f"{name!r} is not a camera stream")
        return CameraChunks(
            codec=idx.codec,
            container=idx.container,
            shape=idx.shape,
            coded_size=idx.coded_size,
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
        if idx.timestamp_runs:
            from gripstream.sensors import run_times

            runs = decode_array(raw, "float64", (idx.timestamp_runs, 2))
            ts = run_times(runs, idx.sample_rate, idx.length)
        else:
            ts = decode_array(raw, "float64", (idx.length,))
        self._cache.put(key, ts)
        return ts

    def read(
        self, ep: int, name: str, start: int = 0, stop: int | None = None, *, yuv: bool = False
    ) -> npt.NDArray[Any]:
        """Samples [start, stop) of one stream; decodes only the chunks that overlap.

        yuv: for a 4:2:0 camera stream (`stream_yuv_shape`), return each frame as its raw
        I420 planes instead of RGB: a flat uint8 array of the coded size's Y plane, then U,
        then V (half the bytes of RGB and no colour conversion; convert later with
        `gripstream.loader.device.yuv_frames_to_rgb`). Ignored for other streams.
        """
        idx = self._stream(ep, name)
        yuv = yuv and idx.yuv_capable
        stop = idx.length if stop is None else min(stop, idx.length)
        start = max(0, start)
        if stop <= start:
            shape = (yuv_frame_size(idx.coded_size),) if yuv else idx.shape
            return np.zeros((0, *shape), dtype=np.uint8 if yuv else idx.dtype)
        if idx.framed:
            return self._read_camera(ep, idx, name, start, stop, yuv)
        parts = []
        for ci, (_, _, cstart, count) in enumerate(idx.chunks):
            cend = cstart + count
            if cend <= start or cstart >= stop:
                continue
            arr = self._chunk(ep, name, ci)
            parts.append(arr[max(start - cstart, 0) : min(stop, cend) - cstart])
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def read_indices(
        self, ep: int, name: str, indices: npt.NDArray[np.int64], *, yuv: bool = False
    ) -> npt.NDArray[Any]:
        """Gather arbitrary sample indices (already clipped to range) from one stream (`yuv`:
        as in `read`)."""
        if indices.size == 0:
            return self.read(ep, name, 0, 0, yuv=yuv)
        idx = self._stream(ep, name)
        if idx.framed:
            # each frame goes straight to its place in the result: camera frames are large, and
            # stacking and reordering them took as long as decoding them
            if int(np.min(indices)) < 0 or int(np.max(indices)) >= idx.length:
                raise IndexError(f"episode {ep} {name}: frames {indices} of {idx.length}")
            yuv = yuv and idx.yuv_capable
            out = self._empty_frames(idx, indices.size, yuv)
            uniq, first, inverse = np.unique(indices, return_index=True, return_inverse=True)
            for i, at in zip(uniq.tolist(), first.tolist(), strict=True):  # in decoding order
                self._read_camera(ep, idx, name, i, i + 1, yuv, out[at : at + 1])
            for j, at in enumerate(first[inverse.reshape(-1)].tolist()):
                if at != j:
                    out[j] = out[at]
            return out
        lo, hi = int(np.min(indices)), int(np.max(indices)) + 1
        block = self.read(ep, name, lo, hi)
        return block[indices - lo]

    def windows(self, ep: int, name: str) -> Iterator[npt.NDArray[Any]]:
        """All samples of a stream in order, one stored chunk at a time."""
        for _, _, start, count in self._stream(ep, name).chunks:
            yield self.read(ep, name, start, start + count)

    def episode(self, ep: int) -> Episode:
        """Decode a whole episode back into the in-memory schema."""
        info = self.manifest["episodes"][ep]
        footer = self._episode_footer(ep)
        streams = {}
        for name in footer["streams"]:
            idx = self._stream(ep, name)
            streams[name] = Stream(name, idx.kind, self.read(ep, name), self.timestamps(ep, name))
        specs = self.manifest.get("streams", {})
        meta: dict[str, object] = {}
        for key, field_name in (
            ("names", "names"),
            ("intrinsics", "intrinsics"),
            ("depth_units", "depth_unit"),
            ("sample_rates", "sample_rate"),
        ):
            got = {n: s[field_name] for n, s in specs.items() if s.get(field_name) is not None}
            if key == "depth_units":
                got = {n: self.depth_unit(ep, n) for n in got if n in streams}
            elif key == "sample_rates":
                got = {n: self.sample_rate(ep, n) for n in got if n in streams}
            elif key == "intrinsics":  # None: known for other episodes, but not for this one
                got = {n: self.intrinsics(ep, n) for n in self._with_intrinsics}
            if got:
                meta[key] = {n: list(v) if key == "names" else v for n, v in got.items()}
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
        state.update(
            {"_lock": None, "_cache": self._cache.max_bytes, "_decoder": None, "_cursors": None}
        )
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        cache_bytes = int(state.pop("_cache"))
        self.__dict__.update(state)
        self._cache = _LRU(cache_bytes)
        self._lock = threading.Lock()
        self._cursors = OrderedDict()
        self._pid = os.getpid()
