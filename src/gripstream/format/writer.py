"""Pack episodes into a .gsx dataset folder: shards, manifest.json and norm_stats.json."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.format.codecs import encode_array
from gripstream.format.shard import FORMAT_VERSION, ShardFileWriter
from gripstream.schema import DatasetSpec, Episode, StreamKind
from gripstream.stats import StatsAccumulator
from gripstream.versioning import (
    HASH_ALGO,
    StreamHasher,
    episode_hash,
    fingerprint,
    lineage_entry,
)


@dataclass
class PackOptions:
    """Pack settings.

    profile: "compact" (long GOP, smallest files) or "random_access" (short GOP, faster seeks).
    codec:   "h264" (default), "av1", or "ffv1" (lossless).
    """

    profile: str = "compact"
    codec: str = "h264"
    crf: int = 23
    gop_seconds: float | None = None  # overrides the profile default
    lowdim_chunk: int = 1024  # samples per low-dim chunk
    shard_bytes: int = 256 * 1024 * 1024
    zstd_level: int = 9
    workers: int | None = None  # encoder threads (default: CPU count)

    def gop_frames(self, fps: float) -> int:
        seconds = self.gop_seconds
        if seconds is None:
            seconds = {"compact": 4.0, "random_access": 0.5}.get(self.profile)
            if seconds is None:
                raise ValueError(f"unknown profile {self.profile!r}")
        return max(1, int(round(seconds * fps)))


def _encode_camera(
    frames: np.ndarray[Any, Any], fps: float, opts: PackOptions, pool: ThreadPoolExecutor
) -> list[tuple[Future[bytes], int, int]]:
    """Split frames into GOP-sized chunks, each encoded on its own from a keyframe.

    Chunks are encoded in parallel on `pool`, one single-threaded encoder each: FFmpeg
    releases the GIL, and chunk-level parallelism scales better than x264's own threads on
    short GOPs.
    """
    from gripstream.video import encode_packets

    t, h, w, _ = frames.shape
    if opts.codec != "ffv1" and (h % 2 or w % 2):
        frames = np.pad(frames, ((0, 0), (0, h % 2), (0, w % 2), (0, 0)), mode="edge")
    gop = opts.gop_frames(fps)
    out = []
    for start in range(0, t, gop):
        chunk = frames[start : start + gop]
        fut = pool.submit(encode_packets, chunk, fps, opts.codec, opts.crf, gop, 1)
        out.append((fut, start, len(chunk)))
    return out


class DatasetWriter:
    """Writes episodes into rolling shards. Use as a context manager or call `close()`."""

    def __init__(
        self, out_dir: str | Path, options: PackOptions | None = None, name: str = "dataset"
    ) -> None:
        self.out = Path(out_dir)
        self.opts = options or PackOptions()
        self.name = name
        (self.out / "shards").mkdir(parents=True, exist_ok=True)
        self._shard: ShardFileWriter | None = None
        self._shard_eps: list[dict[str, Any]] = []
        self._shards: list[dict[str, Any]] = []
        self._episodes: list[dict[str, Any]] = []
        self._stats = StatsAccumulator()
        self._spec: DatasetSpec | None = None
        self._names: dict[str, list[str]] = {}
        self.source_format: str | None = None
        self.source: str | None = None  # recorded in the manifest lineage
        self._pool: ThreadPoolExecutor | None = None

    def __enter__(self) -> DatasetWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _open_shard(self) -> ShardFileWriter:
        if self._shard is None:
            path = self.out / "shards" / f"shard-{len(self._shards):05d}.gsx"
            self._shard = ShardFileWriter(path)
            self._shard_eps = []
        return self._shard

    def _close_shard(self) -> None:
        if self._shard is None:
            return
        footer = {"version": FORMAT_VERSION, "episodes": self._shard_eps}
        size = self._shard.close(footer)
        self._shards.append(
            {
                "file": f"shards/{self._shard.path.name}",
                "num_episodes": len(self._shard_eps),
                "bytes": size,
            }
        )
        self._shard = None

    def add(self, episode: Episode) -> None:
        if self._spec is None:
            self._spec = DatasetSpec.from_episode(self.name, episode, self.source_format)
            names = episode.metadata.get("names")
            if isinstance(names, dict):
                self._names = {str(k): [str(x) for x in v] for k, v in names.items()}
        shard = self._open_shard()
        if self._pool is None:
            self._pool = ThreadPoolExecutor(self.opts.workers or os.cpu_count() or 1)
        encoded = {  # start every camera at once so all cores stay busy
            name: _encode_camera(np.asarray(s.data), s.rate_hz or 30.0, self.opts, self._pool)
            for name, s in episode.streams.items()
            if s.kind is StreamKind.CAMERA and s.num_samples
        }
        streams_meta: dict[str, Any] = {}
        hashes: dict[str, str] = {}
        for name, s in episode.streams.items():
            hasher = StreamHasher()

            def put(data: bytes, hasher: StreamHasher = hasher) -> tuple[int, int]:
                hasher.update(data)
                return shard.append(data)

            ts_off, ts_len = put(
                encode_array(s.timestamps.astype(np.float64), self.opts.zstd_level)
            )
            meta: dict[str, Any] = {
                "kind": s.kind.value,
                "dtype": str(s.data.dtype),
                "shape": [int(d) for d in s.data.shape[1:]],
                "length": s.num_samples,
                "timestamps": [ts_off, ts_len],
            }
            if name in encoded:
                chunks = []
                for fut, start, count in encoded[name]:
                    off, ln = put(fut.result())
                    chunks.append([off, ln, start, count])
                meta.update({"codec": self.opts.codec, "container": "packets", "chunks": chunks})
            else:
                chunks = []
                step = self.opts.lowdim_chunk
                for start in range(0, s.num_samples, step):
                    part = np.asarray(s.data[start : start + step])
                    off, ln = put(encode_array(part, self.opts.zstd_level))
                    chunks.append([off, ln, start, int(part.shape[0])])
                meta.update({"codec": "zstd-shuffle", "chunks": chunks})
            streams_meta[name] = meta
            hashes[name] = hasher.hexdigest()
        length = max((s.num_samples for s in episode.streams.values()), default=0)
        self._shard_eps.append(
            {
                "index": episode.index,
                "task": episode.task,
                "length": length,
                "streams": streams_meta,
            }
        )
        self._episodes.append(
            {
                "index": episode.index,
                "shard": len(self._shards),
                "local": len(self._shard_eps) - 1,
                "length": length,
                "duration_s": episode.duration_s,
                "task": episode.task,
                "hash": episode_hash(hashes),
                "stream_hashes": hashes,
            }
        )
        self._stats.add(episode)
        if shard.size >= self.opts.shard_bytes:
            self._close_shard()

    def close(self) -> dict[str, Any]:
        self._close_shard()
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None
        spec = self._spec
        manifest: dict[str, Any] = {
            "format": "gsx",
            "version": FORMAT_VERSION,
            "name": self.name,
            "source_format": self.source_format,
            "pack": {
                "profile": self.opts.profile,
                "codec": self.opts.codec,
                "crf": self.opts.crf,
                "gop_seconds": self.opts.gop_frames(1000.0) / 1000.0,
                "lowdim_chunk": self.opts.lowdim_chunk,
            },
            "streams": {
                n: {
                    "kind": sp.kind.value,
                    "shape": list(sp.shape),
                    "dtype": sp.dtype,
                    "rate_hz": sp.rate_hz,
                    **({"names": self._names[n]} if n in self._names else {}),
                }
                for n, sp in (spec.streams.items() if spec else [])
            },
            "num_episodes": len(self._episodes),
            "num_frames": int(sum(e["length"] for e in self._episodes)),
            "total_bytes": int(sum(s["bytes"] for s in self._shards)),
            "tasks": sorted({e["task"] for e in self._episodes if e["task"]}),
            "episodes": self._episodes,
            "shards": self._shards,
            "hash_algo": HASH_ALGO,
        }
        manifest["fingerprint"] = fingerprint(manifest)
        manifest["lineage"] = [
            lineage_entry(
                "pack",
                source=self.source,
                source_format=self.source_format,
                episodes=len(self._episodes),
                options={
                    "profile": self.opts.profile,
                    "codec": self.opts.codec,
                    "crf": self.opts.crf,
                    "gop_seconds": self.opts.gop_seconds,
                    "lowdim_chunk": self.opts.lowdim_chunk,
                    "zstd_level": self.opts.zstd_level,
                },
            )
        ]
        (self.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
        (self.out / "norm_stats.json").write_text(json.dumps(self._stats.compute(), indent=1))
        return manifest


def pack(
    episodes: Iterable[Episode],
    out_dir: str | Path,
    options: PackOptions | None = None,
    name: str = "dataset",
    source_format: str | None = None,
    progress: Callable[[int], None] | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    """Pack an iterable of episodes (for example a Reader) into `out_dir`. Returns the manifest."""
    writer = DatasetWriter(out_dir, options, name)
    writer.source_format = source_format
    writer.source = source
    for i, ep in enumerate(episodes):
        writer.add(ep)
        if progress:
            progress(i + 1)
    return writer.close()


def human_bytes(n: float) -> str:
    if n <= 0:
        return "0 B"
    units = ["B", "KB", "MB", "GB", "TB"]
    k = min(int(math.log(n, 1024)), len(units) - 1)
    return f"{n / 1024**k:.1f} {units[k]}"
