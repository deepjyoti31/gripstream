"""Pack episodes into a .gsx dataset folder: shards, manifest.json and norm_stats.json."""

from __future__ import annotations

import json
import math
import os
import struct
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.format.codecs import encode_array
from gripstream.format.floor import (
    DEFAULT_MIN_PSNR,
    Encoded,
    choose_crf,
    encode_above,
    probe_starts,
)
from gripstream.format.shard import FORMAT_VERSION, ShardFileWriter, read_parts
from gripstream.renditions import rendition_meta, rendition_shape
from gripstream.schema import IMAGE_KINDS, DatasetSpec, Episode, StreamKind
from gripstream.stats import StatsAccumulator
from gripstream.versioning import (
    HASH_ALGO,
    StreamHasher,
    episode_hash,
    fingerprint,
    lineage_entry,
)

# Default quality per camera codec. AV1 48 at SVT preset 8 matches or beats H.264 23's PSNR on
# ALOHA cameras (38.4 vs 37.9 dB static, 39.0 vs 38.8 dB wrist) at about half the bytes; see
# benchmarks/core_speed.py --check m51.
# GOP length per profile. With AV1, 1 s is about 2.5x smaller than H.264's 4 s at the same
# quality while a random read decodes 4x fewer frames.
PROFILE_GOP_SECONDS = {"compact": 4.0, "balanced": 1.0, "random_access": 0.5}

DEFAULT_CRF = {"h264": 23, "h265": 28, "av1": 48, "ffv1": 0}


@dataclass
class PackOptions:
    """Pack settings.

    profile: GOP length (`PROFILE_GOP_SECONDS`): "balanced" (1 s, the default for AV1),
             "random_access" (0.5 s, cheapest seeks for a global shuffle) or "compact" (4 s,
             smallest files, the default for other codecs).
    codec:   "av1" (default: SVT-AV1, about 2x smaller than H.264 at the same quality and as
             fast to decode), "h264", "h265", or "ffv1" (lossless).
    crf:     video quality, lower is better. Default per codec (`DEFAULT_CRF`): AV1 48,
             H.264 23, H.265 28; the scales differ between codecs.
    min_psnr: quality floor for cameras in dB: stored frames are at least this close to their
             source (see `gripstream.format.floor`). Each camera starts at the highest CRF up to
             `crf` that suits it, and chunks that miss the floor are encoded again. Default: 35
             for AV1 unless `crf` is given, else 0 (no floor). Encoded on the CPU.
    depth_codec: "ffv1" (default: 16-bit lossless video) or "zstd" (byte-shuffle zstd, keeps
             any dtype bit-exact, larger). Integer depth outside 0..65535 uses FFV1 through
             value tables when it can, else zstd.
    depth_resolution: metres per stored step for float depth. None finds a step that stores
             the first episode without loss, else uses 1 mm (see `gripstream.depth`).
    depth_unit: metres per depth value, for depth streams whose reader does not give a unit
             (None: 1 mm for integers, guessed from the values for floats).
    renditions: sizes ("224x224", height x width) to also store every camera and depth stream
             at, for loaders that train at that size (see `gripstream.renditions`).
    rendition_mode: how frames fit a rendition size: "stretch", "pad" or "crop".
    audio_codec: "flac" (default: FLAC for int16 audio, bit-exact; zstd for other dtypes),
             "opus" (lossy, smaller; Opus sample rates only) or "zstd".
    encoder: "cpu" (FFmpeg's encoders), "jetson" (the board's NVENC through GStreamer, see
             `gripstream.hwvideo`) or "auto" (the Jetson encoder when it can encode `codec`
             here). A chunk the hardware encoder fails on is encoded on the CPU instead. Not
             stored with the dataset: it only says which machine part does the work.
    """

    profile: str = ""  # "" picks the codec's default (see above)
    codec: str = ""  # "": av1, or h264 when the Jetson encoder is chosen (or found, for auto)
    crf: int = -1  # -1 picks DEFAULT_CRF for the codec
    min_psnr: float | None = None  # None: see above
    gop_seconds: float | None = None  # overrides the profile default
    lowdim_chunk: int = 1024  # samples per low-dim chunk
    shard_bytes: int = 256 * 1024 * 1024
    zstd_level: int = 9
    workers: int | None = None  # encoder threads (default: CPU count)
    depth_codec: str = "ffv1"
    depth_resolution: float | None = None
    depth_unit: float | None = None
    renditions: tuple[str, ...] = ()
    rendition_mode: str = "stretch"
    encoder: str = "cpu"  # auto, jetson or cpu: where H.264/H.265 cameras are encoded
    audio_codec: str = "flac"

    def __post_init__(self) -> None:
        from gripstream.renditions import MODES, size_key

        if not self.codec:
            self.codec = "h264" if self._hw_encoder_likely() else "av1"
        by_default = self.crf is None or self.crf < 0
        if by_default:
            self.crf = DEFAULT_CRF.get(self.codec, 23)
        if self.min_psnr is None:
            self.min_psnr = DEFAULT_MIN_PSNR if by_default and self.codec == "av1" else 0.0
        if self.min_psnr < 0:
            raise ValueError("min_psnr must be 0 (no floor) or a PSNR in dB")
        if self.codec == "ffv1":
            self.min_psnr = 0.0  # lossless
        if not self.profile:
            self.profile = "balanced" if self.codec == "av1" else "compact"
        self.renditions = tuple(dict.fromkeys(size_key(r) for r in self.renditions))
        if self.rendition_mode not in MODES:
            raise ValueError(f"rendition_mode must be one of {MODES}")

    def _hw_encoder_likely(self) -> bool:
        """The Jetson encoder does H.264 and H.265 only, so an unset codec follows it."""
        if self.encoder == "jetson":
            return True
        if self.encoder == "auto":
            from gripstream.hwvideo import hw_support

            return hw_support("h264") is None
        return False

    def gop_frames(self, fps: float) -> int:
        seconds = self.gop_seconds
        if seconds is None:
            seconds = PROFILE_GOP_SECONDS.get(self.profile)
            if seconds is None:
                raise ValueError(f"unknown profile {self.profile!r}")
        return max(1, int(round(seconds * fps)))


# Low-dim chunks hold at most this many raw bytes, so big samples (point clouds) stay
# cheap to read one at a time. Typical state and action streams never reach it.
MAX_LOWDIM_CHUNK_BYTES = 1 << 20


def lowdim_step(sample_shape: tuple[int, ...], dtype: Any, lowdim_chunk: int) -> int:
    """Samples per chunk for a zstd stream: `lowdim_chunk`, fewer for large samples."""
    per = int(np.prod(sample_shape, dtype=np.int64)) * int(np.dtype(dtype).itemsize)
    return int(max(1, min(lowdim_chunk, MAX_LOWDIM_CHUNK_BYTES // max(1, per))))


def _metadata_map(episode: Episode, key: str) -> dict[str, Any]:
    raw = episode.metadata.get(key)
    return {str(k): v for k, v in raw.items()} if isinstance(raw, dict) else {}


def _eval_link(episode: Episode) -> dict[str, Any]:
    """The manifest `"eval"` entry of a policy rollout (`gripstream.evals`), if it is one."""
    link = episode.metadata.get("eval")
    return {"eval": dict(link)} if isinstance(link, dict) else {}


_U32 = struct.Struct("<I")


@dataclass
class _DepthPlan:
    """How one episode's depth stream is stored (see `gripstream.depth`)."""

    mode: str  # "int" (uint16 range), "table" (wide ints), "auto" or "step" (floats)
    step: float = 1.0  # float depth: source units per stored step
    invalid: str = "zero"  # float depth: what a stored 0 reads back as


def _depth_chunk(
    chunk: np.ndarray[Any, Any], plan: _DepthPlan, fps: float
) -> tuple[bytes, float, int]:
    """One chunk of depth: `u32 table bytes | table (zstd-shuffle) | FFV1 packets`.

    Returns the bytes, the largest error in source units and 1 if a value table was used.
    """
    from gripstream.depth import MAX_STEP, distinct_count, quantize, value_table
    from gripstream.video import encode_gray16_packets

    table = None
    err = 0.0
    if plan.mode == "int":
        q = chunk.astype(np.uint16)
        if q.size and 2 * distinct_count(q) <= int(np.max(q)) - int(np.min(q)) + 1:
            table, q = value_table(q)  # type: ignore[misc]
    elif plan.mode == "step":
        qd = quantize(chunk, plan.step)
        q, err = qd.data, qd.max_error
    else:
        made = value_table(chunk)
        if made is not None:
            table, q = made
        elif plan.mode == "table":
            raise ValueError(f"more than {MAX_STEP} distinct depth values in a chunk")
        else:
            qd = quantize(chunk, plan.step)
            q, err = qd.data, qd.max_error
    head = b"" if table is None else encode_array(np.asarray(table).astype(chunk.dtype))
    packets = encode_gray16_packets(np.ascontiguousarray(q), fps, 1)
    return _U32.pack(len(head)) + head + packets, err, int(table is not None)


def _encode_depth(
    data: np.ndarray[Any, Any],
    plan: _DepthPlan,
    fps: float,
    opts: PackOptions,
    pool: ThreadPoolExecutor,
) -> list[tuple[Future[Any], int, int]]:
    """Split depth into GOP-sized chunks of keyframes, encoded in parallel on `pool`."""
    gop = opts.gop_frames(fps)
    out: list[tuple[Future[Any], int, int]] = []
    for start in range(0, data.shape[0], gop):
        chunk = data[start : start + gop]
        out.append((pool.submit(_depth_chunk, chunk, plan, fps), start, len(chunk)))
    return out


def _even(frames: np.ndarray[Any, Any], codec: str) -> np.ndarray[Any, Any]:
    """Frames as they are coded: 4:2:0 codecs need even sizes, so odd ones repeat their edge."""
    h, w = frames.shape[1:3]
    if codec != "ffv1" and (h % 2 or w % 2):
        return np.pad(frames, ((0, 0), (0, h % 2), (0, w % 2), (0, 0)), mode="edge")
    return frames


def _encode_camera(
    frames: np.ndarray[Any, Any],
    fps: float,
    opts: PackOptions,
    pool: ThreadPoolExecutor,
    crf: int | None = None,
    done: dict[int, Encoded] | None = None,
) -> list[tuple[Future[Any], int, int]]:
    """Split frames into GOP-sized chunks, each encoded on its own from a keyframe.

    Chunks are encoded in parallel on `pool`, one single-threaded encoder each: FFmpeg
    releases the GIL, and chunk-level parallelism scales better than x264's own threads on
    short GOPs. With the Jetson encoder one hardware session encodes the whole stream (an
    IDR every GOP) on a pool thread and hands out its chunks; if it fails, those chunks are
    encoded on the CPU. `crf` replaces `opts.crf` for this stream; `done` holds chunks encoded
    at it already, by first frame. The futures give a chunk's bytes, or an `Encoded`.
    """
    t, h, w, _ = frames.shape
    frames = _even(frames, opts.codec)
    gop = opts.gop_frames(fps)
    if _use_hw(opts):
        return _encode_camera_hw(frames, fps, opts, gop, pool)
    crf = opts.crf if crf is None else crf
    out: list[tuple[Future[Any], int, int]] = []
    for start in range(0, t, gop):
        chunk = frames[start : start + gop]
        if done and start in done:
            fut: Future[Any] = Future()
            fut.set_result(done[start])
        else:
            floor = opts.min_psnr or 0.0
            fut = pool.submit(encode_above, chunk, fps, opts.codec, crf, gop, floor, (h, w))
        out.append((fut, start, len(chunk)))
    return out


def _use_hw(opts: PackOptions) -> bool:
    if opts.encoder == "cpu" or opts.codec not in ("h264", "h265"):
        if opts.encoder == "jetson" and opts.codec not in ("h264", "h265"):
            raise ValueError(f"the Jetson encoder does H.264 and H.265, not {opts.codec}")
        return False
    if opts.min_psnr:  # its rate control has no CRF to lower for a chunk
        if opts.encoder == "jetson":
            raise ValueError("a quality floor (min_psnr) needs the CPU encoder")
        return False
    from gripstream.hwvideo import resolve_encoder

    return resolve_encoder(opts.encoder, opts.codec) == "jetson"


# Why the hardware encoder last failed (for reports); the stream was then encoded on the CPU.
hw_fallbacks: list[str] = []


def _encode_camera_hw(
    frames: np.ndarray[Any, Any], fps: float, opts: PackOptions, gop: int, pool: ThreadPoolExecutor
) -> list[tuple[Future[bytes], int, int]]:
    from gripstream.hwvideo import HwVideoError, encode_chunks
    from gripstream.video import encode_packets

    t = frames.shape[0]
    spans = [(start, min(gop, t - start)) for start in range(0, t, gop)]
    futs: list[Future[bytes]] = [Future() for _ in spans]

    def run() -> None:
        try:
            chunks = encode_chunks(frames, fps, opts.codec, opts.crf, gop)
            if len(chunks) != len(spans):
                raise HwVideoError(f"{len(chunks)} chunks for {len(spans)} GOPs")
        except Exception as e:  # noqa: BLE001  any failure: encode on the CPU instead
            hw_fallbacks.append(f"{type(e).__name__}: {e}")
            chunks = []
            for start, n in spans:
                chunk = frames[start : start + n]
                try:
                    chunks.append(encode_packets(chunk, fps, opts.codec, opts.crf, gop, 1))
                except Exception as e2:  # noqa: BLE001
                    for f in futs:
                        if not f.done():
                            f.set_exception(e2)
                    return
        for f, c in zip(futs, chunks, strict=True):
            f.set_result(c)

    pool.submit(run)
    return [(f, start, n) for f, (start, n) in zip(futs, spans, strict=True)]


def _encoded_camera(
    data: Any, fps: float, opts: PackOptions
) -> list[tuple[Future[bytes], int, int]] | None:
    """Chunks of live-encoded frames (`hwvideo.EncodedFrames`) to store as they are, or None
    if they have to be encoded again (another codec, or a raw tail)."""
    from gripstream.hwvideo import EncodedFrames

    if not isinstance(data, EncodedFrames) or not data.passthrough or data.codec != opts.codec:
        return None
    out: list[tuple[Future[bytes], int, int]] = []
    start = 0
    for chunk, n in zip(data.chunks, data.counts, strict=True):
        f: Future[bytes] = Future()
        f.set_result(chunk)
        out.append((f, start, n))
        start += n
    return out


class DatasetWriter:
    """Writes episodes into rolling shards. Use as a context manager or call `close()`.

    After every closed shard the manifest is checkpointed with `"in_progress": true`, so an
    interrupted pack leaves a readable dataset of the episodes in closed shards, and
    `DatasetWriter.resume` (or `pack --resume`) carries on from there.
    """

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
        self._streams: dict[str, dict[str, Any]] | None = None
        self._lineage: list[dict[str, Any]] = []
        self._pack_info: dict[str, Any] | None = None  # set when adding to an existing dataset
        self._op: dict[str, Any] | None = None
        self.source_format: str | None = None
        self.source: str | None = None  # recorded in the manifest lineage
        self.first_source_position = 0  # recorded in the lineage, used by --resume
        self._pool: ThreadPoolExecutor | None = None
        self._closed = False
        self.read_ahead: int | None = None  # set by pack_reader, for reporting
        self._depth_steps: dict[str, float] = {}  # float depth: step fixed by the first episode
        self._probed: dict[str, dict[int, Encoded]] = {}  # chunks of the next episode done early
        self._preset = False  # stream table given by `preset` rather than the first episode

    @classmethod
    def resume(
        cls,
        out_dir: str | Path,
        options: PackOptions | None = None,
        *,
        continue_last: bool = False,
        shard_bytes: int | None = None,
    ) -> DatasetWriter:
        """Open an existing (finished or interrupted) dataset to add episodes after its last one.

        Shard files a crash left behind are removed; closed shards are never rewritten. With
        `continue_last`, the last lineage step (an interrupted pack) is continued instead of
        starting an "append" step. Norm stats are recomputed over old and new episodes.
        """
        from gripstream.format.reader import GsxDataset

        out = Path(out_dir)
        m = json.loads((out / "manifest.json").read_text())
        if m.get("format") != "gsx":
            raise ValueError(f"{out}: not a gripstream dataset")
        opts = options or options_from_manifest(m, shard_bytes)
        w = cls(out, opts, m["name"])
        w._shards = list(m["shards"])
        w._episodes = list(m["episodes"])
        w._streams = dict(m["streams"]) or None
        w._lineage = list(m.get("lineage", []))
        w.source_format = m.get("source_format")
        if continue_last and w._lineage and w._lineage[-1].get("op") in ("pack", "append"):
            w._op = w._lineage.pop()
            w.source = w._op.get("source")
        w._pack_info = dict(m["pack"])
        if _pack_dict(opts) != {k: v for k, v in m["pack"].items() if k != "mixed"}:
            w._pack_info["mixed"] = True
        for n, sp in m["streams"].items():
            if sp["kind"] == StreamKind.DEPTH.value and sp.get("depth_step") is not None:
                if opts.depth_resolution is None:
                    w._depth_steps[n] = float(sp["depth_step"])
        known = {sh["file"] for sh in m["shards"]}
        for f in (out / "shards").glob("shard-*.gsx"):
            if f"shards/{f.name}" not in known:
                f.unlink()
        if w._episodes:
            ds = GsxDataset(out, cache_bytes=0)
            stat_names = [
                n for n, sp in m["streams"].items() if sp["kind"] in ("state", "action", "wrench")
            ]
            for ep in range(len(w._episodes)):
                for n in stat_names:
                    w._stats.add_array(n, ds.read(ep, n))
            ds.close()
        return w

    @property
    def num_episodes(self) -> int:
        return len(self._episodes)

    def __enter__(self) -> DatasetWriter:
        return self

    def __exit__(self, exc_type: object, *exc: object) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()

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

    def _check_streams(self, episode: Episode) -> None:
        assert self._streams is not None
        got = {
            n: (s.kind.value, [int(d) for d in s.data.shape[1:]], str(s.data.dtype))
            for n, s in episode.streams.items()
        }
        want = {n: (sp["kind"], list(sp["shape"]), sp["dtype"]) for n, sp in self._streams.items()}
        if got != want:
            diff = sorted(n for n in set(got) | set(want) if got.get(n) != want.get(n))
            raise ValueError(
                f"episode {episode.index} does not match the dataset's streams: {diff}"
            )

    def _init_streams(self, episode: Episode) -> None:
        spec = DatasetSpec.from_episode(self.name, episode, self.source_format)
        names = {k: [str(x) for x in v] for k, v in _metadata_map(episode, "names").items()}
        intrinsics = _metadata_map(episode, "intrinsics")
        ros = _metadata_map(episode, "ros")
        self._streams = {
            n: {
                "kind": sp.kind.value,
                "shape": list(sp.shape),
                "dtype": sp.dtype,
                "rate_hz": sp.rate_hz,
                **({"names": names[n]} if n in names else {}),
                **({"intrinsics": dict(intrinsics[n])} if n in intrinsics else {}),
                **({"ros": dict(ros[n])} if isinstance(ros.get(n), dict) else {}),
            }
            for n, sp in spec.streams.items()
        }
        for n, sp in self._streams.items():
            if sp["kind"] == StreamKind.WRENCH.value and "names" not in sp:
                from gripstream.sensors import WRENCH_NAMES

                if sp["shape"] == [6]:
                    sp["names"] = list(WRENCH_NAMES)
            if sp["kind"] == StreamKind.AUDIO.value:
                from gripstream.sensors import audio_rate

                rate = _metadata_map(episode, "sample_rates").get(n)
                sp["sample_rate"] = float(
                    rate if rate is not None else audio_rate(episode.streams[n].timestamps)
                )
        for sp in self._streams.values():
            if self.opts.renditions and StreamKind(sp["kind"]) in IMAGE_KINDS:
                sp["renditions"] = {
                    key: {
                        "shape": rendition_shape(sp["shape"], key),
                        "mode": self.opts.rendition_mode,
                    }
                    for key in self.opts.renditions
                }

    def prepare(self, episode: Episode) -> dict[str, Any]:
        """Fix the dataset-wide settings that the first episode decides, without encoding it:
        the stream table (names, intrinsics, renditions, each camera's CRF under a quality
        floor) and each depth stream's unit and step. Returns them as
        `{"streams": ..., "depth_steps": ...}` for `preset`, so that writers packing other parts
        of the same source (distributed packing) store every episode exactly as one writer
        packing the whole source would."""
        import copy

        if self._streams is None:
            self._init_streams(episode)
            self._choose_quality(episode)
            self._probed.clear()  # `add` may be called with another episode
            for name, s in episode.streams.items():
                if s.kind is StreamKind.DEPTH and s.num_samples:
                    data = np.asarray(s.data)
                    if self._plan_depth(episode, name, data, s.rate_hz or 30.0) is None:
                        self._depth_unit(episode, name, data)
        return {
            "streams": copy.deepcopy(self._streams),
            "depth_steps": dict(self._depth_steps),
        }

    def preset(self, prepared: dict[str, Any]) -> None:
        """Use settings from `prepare` (called on another writer) instead of deciding them
        from this writer's first episode; every episode is then checked against them."""
        import copy

        self._streams = copy.deepcopy(prepared["streams"])
        self._depth_steps = {str(k): float(v) for k, v in prepared["depth_steps"].items()}
        self._preset = True

    def _threads(self) -> ThreadPoolExecutor:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(self.opts.workers or os.cpu_count() or 1)
        return self._pool

    def _choose_quality(self, episode: Episode) -> None:
        """With a quality floor, find the CRF each camera and rendition starts at from this
        episode, unless the stream table has it already. Kept in the table as `"crf"`."""
        from gripstream.renditions import resize_frames

        floor, codec = self.opts.min_psnr or 0.0, self.opts.codec
        if floor <= 0:
            return
        assert self._streams is not None
        for name, s in episode.streams.items():
            if s.kind is not StreamKind.CAMERA or not s.num_samples:
                continue
            spec = self._streams[name]
            sizes = [(key, r) for key, r in (spec.get("renditions") or {}).items()]
            todo = [(key, r) for key, r in [(None, spec), *sizes] if "crf" not in r]
            if not todo:
                continue
            fps = s.rate_hz or 30.0
            gop = self.opts.gop_frames(fps)
            data = np.asarray(s.data)
            starts = probe_starts(s.num_samples, gop)
            chunks = [data[a : a + gop] for a in starts]
            for key, r in todo:
                shown = (
                    chunks
                    if key is None
                    else [resize_frames(c, key, r["mode"], s.kind) for c in chunks]
                )
                h, w = shown[0].shape[1:3]
                coded = [np.ascontiguousarray(_even(c, codec)) for c in shown]
                run = self._threads().map
                r["crf"], done = choose_crf(
                    coded, fps, codec, self.opts.crf, gop, floor, (int(h), int(w)), run
                )
                if key is None:
                    self._probed[name] = {starts[i]: e for i, e in done.items()}

    def _crf(self, name: str, rendition: str | None = None) -> int:
        """The CRF a camera (or a rendition of it) is encoded at."""
        assert self._streams is not None
        spec = self._streams[name]
        if rendition is not None:
            spec = spec["renditions"][rendition]
        return int(spec.get("crf", self.opts.crf)) if self.opts.min_psnr else self.opts.crf

    def add(self, episode: Episode) -> None:
        if self._streams is None:
            self._init_streams(episode)
        elif self._episodes or self._shard_eps or self._preset:
            self._check_streams(episode)
        assert self._streams is not None
        self._choose_quality(episode)
        if self._op is None:
            self._op = {
                "op": "append" if self._episodes else "pack",
                "source": self.source,
                "source_format": self.source_format,
                "first": self.first_source_position,
                "episodes": 0,
            }
        shard = self._open_shard()
        pool = self._threads()
        encoded: dict[str, list[tuple[Future[Any], int, int]]] = {}
        for name, s in episode.streams.items():  # every camera at once: all cores stay busy
            if s.kind is StreamKind.CAMERA and s.num_samples:
                rate = s.rate_hz or 30.0
                encoded[name] = _encoded_camera(s.data, rate, self.opts) or _encode_camera(
                    np.asarray(s.data),
                    rate,
                    self.opts,
                    pool,
                    self._crf(name),
                    self._probed.pop(name, None),
                )
        depth_meta: dict[str, dict[str, Any]] = {}
        depth_plans: dict[str, _DepthPlan] = {}
        for name, s in episode.streams.items():
            if s.kind is StreamKind.DEPTH and s.num_samples:
                data = np.asarray(s.data)
                rate = s.rate_hz or 30.0
                planned = self._plan_depth(episode, name, data, rate)
                if planned is not None:
                    plan, depth_meta[name] = planned
                    depth_plans[name] = plan
                    encoded[name] = _encode_depth(data, plan, rate, self.opts, pool)
        sensor_meta: dict[str, dict[str, Any]] = {}
        for name, s in episode.streams.items():
            if s.kind is StreamKind.TACTILE and s.num_samples:
                got = self._encode_tactile(np.asarray(s.data), s.rate_hz or 30.0)
                if got is not None:
                    sensor_meta[name], encoded[name] = got
            elif s.kind is StreamKind.AUDIO and s.num_samples:
                got = self._encode_audio(name, np.asarray(s.data))
                if got is not None:
                    sensor_meta[name], encoded[name] = got
        renditions = {
            name: self._encode_renditions(name, s, depth_plans.get(name))
            for name, s in episode.streams.items()
            if s.num_samples and self._streams[name].get("renditions")
        }
        streams_meta: dict[str, Any] = {}
        hashes: dict[str, str] = {}
        rendition_hashes: dict[str, str] = {}
        ts_written: dict[bytes, tuple[int, int]] = {}  # identical timestamps: one segment
        for name, s in episode.streams.items():
            hasher = StreamHasher()

            def put(
                data: bytes, parts: list[int] | None = None, hasher: StreamHasher = hasher
            ) -> tuple[int, int]:
                hasher.update(data)
                return shard.append(data, parts)

            ts64 = s.timestamps.astype(np.float64)
            runs = None
            if s.kind is StreamKind.AUDIO and s.num_samples:
                from gripstream.sensors import timestamp_runs

                rate = float(self._streams[name].get("sample_rate") or 0.0)
                runs = timestamp_runs(ts64, rate) if rate > 0 else None
            if runs is not None:  # evenly spaced audio: a few numbers instead of every stamp
                ts_off, ts_len = put(encode_array(runs, self.opts.zstd_level))
            else:
                ts_data = encode_array(ts64, self.opts.zstd_level)
                if ts_data in ts_written:  # streams on one clock share their segment
                    hasher.update(ts_data)
                    ts_off, ts_len = ts_written[ts_data]
                else:
                    ts_off, ts_len = ts_written[ts_data] = put(ts_data)
            meta: dict[str, Any] = {
                "kind": s.kind.value,
                "dtype": str(s.data.dtype),
                "shape": [int(d) for d in s.data.shape[1:]],
                "length": s.num_samples,
                "timestamps": [ts_off, ts_len],
            }
            if runs is not None:
                meta["timestamp_runs"] = int(runs.shape[0])
                meta["sample_rate"] = rate
            if name in encoded:
                chunks = []
                err, tables = 0.0, 0
                coded = sensor_meta.get(name) or depth_meta.get(name) or {}
                for fut, start, count in encoded[name]:
                    res = fut.result()
                    if isinstance(res, tuple):  # depth: (bytes, error, table used)
                        res, e, t = res
                        err, tables = max(err, e), tables + t
                    elif isinstance(res, Encoded):
                        if math.isfinite(res.worst):
                            spec = self._streams[name]
                            worst = math.floor(res.worst * 100) / 100
                            spec["worst_psnr"] = min(worst, spec.get("worst_psnr", worst))
                        res = res.data
                    off, ln = put(res, read_parts(s.kind.value, coded, res))
                    chunks.append([off, ln, start, count])
                if name in sensor_meta:
                    meta.update(sensor_meta[name])
                elif name in depth_meta:
                    dm = depth_meta[name]
                    if "depth_step" in dm:
                        dm["depth_max_error"] = err * float(dm["depth_unit"])
                    dm["depth_tables"] = tables
                    meta.update(dm)
                else:
                    meta["codec"] = self.opts.codec
                meta.update({"container": "packets", "chunks": chunks})
            else:
                chunks = []
                per = self.opts.lowdim_chunk
                if s.kind is StreamKind.AUDIO:  # about a second of audio per chunk
                    per = max(per, int(self._streams[name].get("sample_rate") or 0))
                step = lowdim_step(tuple(s.data.shape[1:]), s.data.dtype, per)
                if s.kind is StreamKind.DEPTH:
                    meta["depth_unit"] = self._depth_unit(episode, name, np.asarray(s.data))
                for start in range(0, s.num_samples, step):
                    part = np.asarray(s.data[start : start + step])
                    off, ln = put(encode_array(part, self.opts.zstd_level))
                    chunks.append([off, ln, start, int(part.shape[0])])
                meta.update({"codec": "zstd-shuffle", "chunks": chunks})
            if name in renditions:
                meta["renditions"] = {}
                for key, (mode, futs) in renditions[name].items():
                    rh = StreamHasher()
                    rchunks = []
                    rmeta = rendition_meta(meta, key, mode)
                    for fut, start, count in futs:
                        blob = fut.result()
                        rh.update(blob)
                        off, ln = shard.append(blob, read_parts(s.kind.value, rmeta, blob))
                        rchunks.append([off, ln, start, count])
                    meta["renditions"][key] = {**rmeta, "chunks": rchunks}
                    rendition_hashes[f"{name}@{key}"] = rh.hexdigest()
            streams_meta[name] = meta
            hashes[name] = hasher.hexdigest()
        # audio has a sample per PCM sample: it does not count as frames unless it is alone
        frame_streams = [s for s in episode.streams.values() if s.kind is not StreamKind.AUDIO]
        length = max((s.num_samples for s in frame_streams or episode.streams.values()), default=0)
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
                **({"rendition_hashes": rendition_hashes} if rendition_hashes else {}),
                **_eval_link(episode),
            }
        )
        self._op["episodes"] = int(self._op["episodes"]) + 1
        self._stats.add(episode)
        if shard.size >= self.opts.shard_bytes:
            self._close_shard()
            self._write(in_progress=True)

    def _encode_renditions(
        self, name: str, s: Any, plan: _DepthPlan | None
    ) -> dict[str, tuple[str, list[tuple[Future[Any], int, int]]]]:
        """Start encoding every rendition of one stream, chunk for chunk with the full one."""
        from gripstream.renditions import encode_chunk

        assert self._streams is not None and self._pool is not None
        data = np.asarray(s.data)
        rate = s.rate_hz or 30.0
        if s.kind is StreamKind.CAMERA:
            codec, step = self.opts.codec, self.opts.gop_frames(rate)
        elif plan is not None:
            codec, step = "ffv1", self.opts.gop_frames(rate)
        else:
            codec = "zstd-shuffle"
            step = lowdim_step(tuple(data.shape[1:]), data.dtype, self.opts.lowdim_chunk)
        out = {}
        for key, r in self._streams[name]["renditions"].items():
            futs: list[tuple[Future[Any], int, int]] = []
            for start in range(0, data.shape[0], step):
                chunk = data[start : start + step]
                fut = self._pool.submit(
                    encode_chunk,
                    chunk,
                    s.kind,
                    codec,
                    key,
                    r["mode"],
                    rate,
                    crf=self._crf(name, key) if s.kind is StreamKind.CAMERA else self.opts.crf,
                    min_psnr=self.opts.min_psnr or 0.0,
                    plan=plan,
                    zstd_level=self.opts.zstd_level,
                )
                futs.append((fut, start, len(chunk)))
            out[key] = (str(r["mode"]), futs)
        return out

    def _encode_tactile(
        self, data: np.ndarray[Any, Any], rate: float
    ) -> tuple[dict[str, Any], list[tuple[Future[Any], int, int]]] | None:
        """Start FFV1 keyframe chunks for a tactile stream (None: store it with zstd)."""
        from gripstream.sensors import encode_tactile, tactile_pix_fmt

        assert self._pool is not None
        pix_fmt = tactile_pix_fmt(data.dtype, tuple(data.shape[1:]))
        if pix_fmt is None:
            return None
        step = self.opts.gop_frames(rate)
        futs = [
            (
                self._pool.submit(encode_tactile, data[i : i + step], pix_fmt, rate),
                i,
                int(min(step, data.shape[0] - i)),
            )
            for i in range(0, data.shape[0], step)
        ]
        return {"codec": "ffv1", "pix_fmt": pix_fmt, "intra": True}, futs

    def _encode_audio(
        self, name: str, data: np.ndarray[Any, Any]
    ) -> tuple[dict[str, Any], list[tuple[Future[Any], int, int]]] | None:
        """Encode an audio stream's chunks with FLAC or Opus (None: store it with zstd)."""
        from concurrent.futures import Future as _Future

        from gripstream.sensors import AUDIO_CHUNK_SECONDS, audio_codec_for, encode_audio

        assert self._streams is not None and self._pool is not None
        if data.ndim != 2:
            raise ValueError(f"audio stream {name!r} must be (T, channels), got {data.shape}")
        rate = float(self._streams[name].get("sample_rate") or 0.0)
        if rate <= 0:
            return None
        codec = audio_codec_for(data.dtype, self.opts.audio_codec, rate)
        if codec == "zstd-shuffle":
            return None
        step = max(1, int(round(AUDIO_CHUNK_SECONDS * rate)))
        jobs = [
            (
                self._pool.submit(encode_audio, data[i : i + step], rate, codec),
                i,
                int(min(step, data.shape[0] - i)),
            )
            for i in range(0, data.shape[0], step)
        ]
        if any(f.result() is None for f, _, _ in jobs):  # not exact: keep it bit-exact
            return None
        futs: list[tuple[Future[Any], int, int]] = []
        for f, i, n in jobs:
            done: _Future[Any] = _Future()
            done.set_result(f.result())
            futs.append((done, i, n))
        return {"codec": codec, "sample_rate": rate}, futs

    def _depth_unit(self, episode: Episode, name: str, data: np.ndarray[Any, Any]) -> float:
        """Metres per depth value: from the reader, else the dataset, else the pack option,
        else 1 mm for integers and a guess for floats. Recorded in the manifest stream."""
        from gripstream.depth import guess_unit

        assert self._streams is not None
        unit = _metadata_map(episode, "depth_units").get(name)
        if unit is None:
            unit = self._streams.get(name, {}).get("depth_unit")
        if unit is None:
            unit = self.opts.depth_unit
        if unit is None:
            unit = guess_unit(data)
        self._streams[name].setdefault("depth_unit", float(unit))
        return float(unit)

    def _plan_depth(
        self, episode: Episode, name: str, data: np.ndarray[Any, Any], fps: float
    ) -> tuple[_DepthPlan, dict[str, Any]] | None:
        """How to store a depth stream with FFV1 and its footer fields, or None for zstd."""
        from gripstream.depth import (
            DEFAULT_RESOLUTION,
            MAX_TABLE,
            TABLE_PROBE,
            distinct_count,
            find_exact_step,
            fits_uint16,
        )

        if data.ndim != 3:
            raise ValueError(f"depth stream {name!r} must be (T, H, W), got {data.shape}")
        if self.opts.depth_codec not in ("ffv1", "zstd"):
            raise ValueError(f"unknown depth codec {self.opts.depth_codec!r}")
        if self.opts.depth_codec == "zstd" or data.dtype.kind not in "iuf":
            return None
        gop = self.opts.gop_frames(fps)
        if data.dtype.kind in "iu" and not fits_uint16(data):
            # wide integers fit 16 bits only through value tables; else zstd keeps them exact
            for start in range(0, data.shape[0], gop):
                if distinct_count(data[start : start + gop]) > MAX_TABLE:
                    return None
        unit = self._depth_unit(episode, name, data)
        meta: dict[str, Any] = {
            "codec": "ffv1",
            "pix_fmt": "gray16le",
            "intra": True,
            "depth_unit": unit,
        }
        if data.dtype.kind in "iu":
            return _DepthPlan("int" if fits_uint16(data) else "table"), meta
        nan = any(bool(np.isnan(data[i : i + 32]).any()) for i in range(0, data.shape[0], 32))
        step = self._depth_steps.get(name)
        if self.opts.depth_resolution is not None:
            mode = "step"
            if step is None:
                step = self.opts.depth_resolution / unit
        else:
            mode = "step" if distinct_count(data[0]) > TABLE_PROBE else "auto"
            if step is None:
                step = find_exact_step(data[:64], unit) or DEFAULT_RESOLUTION / unit
        self._depth_steps.setdefault(name, step)
        assert self._streams is not None
        self._streams[name].setdefault("depth_step", step)
        invalid = "nan" if nan else "zero"
        meta.update({"depth_step": step, "depth_invalid": invalid})
        return _DepthPlan(mode, step, invalid), meta

    def _manifest(self, in_progress: bool) -> dict[str, Any]:
        # episodes still in an open shard are not on disk yet: leave them out of a checkpoint
        n_done = sum(int(s["num_episodes"]) for s in self._shards)
        episodes = self._episodes[:n_done] if in_progress else self._episodes
        manifest: dict[str, Any] = {
            "format": "gsx",
            "version": FORMAT_VERSION,
            "name": self.name,
            "source_format": self.source_format,
            "pack": self._pack_info if self._pack_info is not None else _pack_dict(self.opts),
            "streams": self._streams or {},
            "num_episodes": len(episodes),
            "num_frames": int(sum(e["length"] for e in episodes)),
            "total_bytes": int(sum(s["bytes"] for s in self._shards)),
            "tasks": sorted({e["task"] for e in episodes if e["task"]}),
            "episodes": episodes,
            "shards": self._shards,
            "hash_algo": HASH_ALGO,
        }
        manifest["fingerprint"] = fingerprint(manifest)
        lineage = list(self._lineage)
        if self._op is not None:
            op = dict(self._op)
            if in_progress:
                op["episodes"] = n_done - (len(self._episodes) - int(op["episodes"]))
            lineage.append(
                lineage_entry(
                    op.pop("op"),
                    **op,
                    **({} if self._pack_info else {"options": _options_dict(self.opts)}),
                )
            )
        manifest["lineage"] = lineage
        if in_progress:
            manifest["in_progress"] = True
        return manifest

    def _write(self, in_progress: bool) -> dict[str, Any]:
        from gripstream.versioning import write_manifest

        manifest = self._manifest(in_progress)
        write_manifest(self.out, manifest)
        if not in_progress:
            (self.out / "norm_stats.json").write_text(json.dumps(self._stats.compute(), indent=1))
        return manifest

    def checkpoint(self) -> None:
        """Close the open shard and save the manifest now (marked in progress)."""
        self._close_shard()
        self._write(in_progress=True)

    def abort(self) -> None:
        """Stop after an error: keep finished episodes, leave the dataset resumable."""
        if self._closed:
            return
        self._closed = True
        self._close_shard()  # the footer lists only finished episodes
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)
            self._pool = None
        self._write(in_progress=True)

    def close(self) -> dict[str, Any]:
        self._closed = True
        self._close_shard()
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None
        return self._write(in_progress=False)


def _pack_dict(opts: PackOptions) -> dict[str, Any]:
    d: dict[str, Any] = {
        "profile": opts.profile,
        "codec": opts.codec,
        "crf": opts.crf,
        "gop_seconds": opts.gop_frames(1000.0) / 1000.0,
        "lowdim_chunk": opts.lowdim_chunk,
    }
    if opts.min_psnr:
        d["min_psnr"] = opts.min_psnr
    if opts.depth_codec != "ffv1":
        d["depth_codec"] = opts.depth_codec
    if opts.depth_resolution is not None:
        d["depth_resolution"] = opts.depth_resolution
    if opts.depth_unit is not None:
        d["depth_unit"] = opts.depth_unit
    if opts.renditions:
        d["renditions"] = list(opts.renditions)
        d["rendition_mode"] = opts.rendition_mode
    if opts.audio_codec != "flac":
        d["audio_codec"] = opts.audio_codec
    return d


def _options_dict(opts: PackOptions) -> dict[str, Any]:
    d: dict[str, Any] = {
        "profile": opts.profile,
        "codec": opts.codec,
        "crf": opts.crf,
        "gop_seconds": opts.gop_seconds,
        "lowdim_chunk": opts.lowdim_chunk,
        "zstd_level": opts.zstd_level,
    }
    if opts.min_psnr:
        d["min_psnr"] = opts.min_psnr
    if opts.depth_codec != "ffv1":
        d["depth_codec"] = opts.depth_codec
    if opts.depth_resolution is not None:
        d["depth_resolution"] = opts.depth_resolution
    if opts.depth_unit is not None:
        d["depth_unit"] = opts.depth_unit
    if opts.renditions:
        d["renditions"] = list(opts.renditions)
        d["rendition_mode"] = opts.rendition_mode
    if opts.audio_codec != "flac":
        d["audio_codec"] = opts.audio_codec
    return d


def options_from_manifest(manifest: dict[str, Any], shard_bytes: int | None = None) -> PackOptions:
    """The pack options a dataset was written with, to add episodes the same way."""
    p = manifest.get("pack", {})
    opts = PackOptions(
        profile=p.get("profile", "compact"),
        codec=p.get("codec", "h264"),
        crf=int(p.get("crf", 23)),
        min_psnr=float(p.get("min_psnr") or 0.0),
        lowdim_chunk=int(p.get("lowdim_chunk", 1024)),
    )
    if shard_bytes is not None:
        opts.shard_bytes = shard_bytes
    if "gop_seconds" in p:
        opts.gop_seconds = float(p["gop_seconds"])
    opts.depth_codec = str(p.get("depth_codec", "ffv1"))
    if p.get("depth_resolution") is not None:
        opts.depth_resolution = float(p["depth_resolution"])
    if p.get("depth_unit") is not None:
        opts.depth_unit = float(p["depth_unit"])
    opts.renditions = tuple(p.get("renditions", ()))
    opts.rendition_mode = str(p.get("rendition_mode", "stretch"))
    opts.audio_codec = str(p.get("audio_codec", "flac"))
    return opts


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
    try:
        for i, ep in enumerate(episodes):
            writer.add(ep)
            if progress:
                progress(i + 1)
    except BaseException:
        writer.abort()
        raise
    return writer.close()


# Peak resident memory of a pack is about MEMORY_FACTOR times the decoded bytes of the episodes
# held at once, plus BASE_MEMORY. Measured on lerobot/aloha_static_coffee (3.8 GB per decoded
# episode): 4.1 GB peak with no read-ahead, 7.9 GB with one episode read ahead.
MEMORY_FACTOR = 1.1
BASE_MEMORY = 512 * 1024**2  # interpreter, codecs, arrow tables, encoder lookahead


def parse_bytes(text: str) -> int:
    """Parse "6GB", "512 MB", "2.5G" or a plain byte count."""
    t = text.strip().upper().replace(" ", "").removesuffix("B").removesuffix("I")
    mult = {"K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}
    if t and t[-1] in mult:
        return int(float(t[:-1]) * mult[t[-1]])
    return int(float(t))


def plan_read_ahead(episode_bytes: int, memory_budget: int | None, max_workers: int) -> int:
    """How many episodes to read ahead while one is encoded, within `memory_budget`.

    0 means read and encode one at a time (peak about one episode); k means up to k reads in
    flight plus the episode being encoded.
    """
    if memory_budget is None:
        return max_workers
    per = max(1, int(episode_bytes * MEMORY_FACTOR))
    fits = (memory_budget - BASE_MEMORY) // per  # episodes that fit at once
    return int(max(0, min(max_workers, fits - 1)))


def pack_reader(
    reader: Any,
    out_dir: str | Path,
    options: PackOptions | None = None,
    *,
    positions: Sequence[int] | None = None,
    read_workers: int | str = "auto",
    memory_budget: int | None = None,
    append: bool = False,
    resume: bool = False,
    source: str | None = None,
    progress: Callable[[int, int], None] | None = None,
    on_episode: Callable[[Episode], None] | None = None,
    shard_bytes: int | None = None,
    on_plan: Callable[[int, int], None] | None = None,
    encoder: str | None = None,
) -> dict[str, Any]:
    """Pack episodes of a `Reader`, reading ahead on threads while the encoders work.

    read_workers:  episodes read in parallel ahead of the encoder, or "auto" to fit as many as
                   `memory_budget` (bytes) allows, judged from the first episode's size
    append:        add the episodes after the existing ones in `out_dir`
    resume:        continue an interrupted pack of the same source (no-op if it finished)
    shard_bytes:   shard size when `options` is None (append and resume reuse the dataset's
                   own settings)
    on_plan:       called once with (episodes read ahead, decoded bytes of the first episode)
    encoder:       "auto", "jetson" or "cpu" for cameras (overrides `options.encoder`; also
                   applies to append and resume, which otherwise reuse the dataset's options)
    progress:      called with (episodes done, episodes total) for this run
    Returns the manifest. If interrupted, finished shards stay and `resume=True` continues.
    """
    from collections import deque

    out = Path(out_dir)
    todo = list(range(reader.num_episodes)) if positions is None else list(positions)
    existing = out / "manifest.json"
    if append or resume:
        if not existing.exists():
            if append:
                raise FileNotFoundError(f"{existing} not found: nothing to append to")
            resume = False  # nothing to resume: start fresh
    if resume:
        m = json.loads(existing.read_text())
        last = (m.get("lineage") or [{}])[-1]
        same = last.get("op") in ("pack", "append") and last.get("source") == source
        if not same:
            raise ValueError(
                f"{out} was not being packed from {source!r} (last step: "
                f"{last.get('op')} from {last.get('source')!r}); use --append to add to it"
            )
        if not m.get("in_progress"):
            return dict(m)  # already finished
        done = int(last.get("episodes", 0))
        first = int(last.get("first", 0))
        start = todo.index(first) + done if first in todo else done
        todo = todo[start:]
        writer = DatasetWriter.resume(out, options, continue_last=True, shard_bytes=shard_bytes)
    elif append:
        writer = DatasetWriter.resume(out, options, shard_bytes=shard_bytes)
        writer.source = source
    else:
        if existing.exists():  # a fresh pack replaces an old one in the same folder
            existing.unlink()
            for f in (out / "shards").glob("shard-*.gsx"):
                f.unlink()
        writer = DatasetWriter(out, options, reader.name)
        writer.source_format = getattr(reader, "format_name", None)
        writer.source = source
    if encoder is not None:
        writer.opts.encoder = encoder
    if writer._op is None and todo:
        writer.first_source_position = todo[0]
    total = len(todo)
    cpu = os.cpu_count() or 1
    pool: ThreadPoolExecutor | None = None
    try:
        if not todo:
            return writer.close()
        first_ep = reader.read_episode(todo[0])
        ep_bytes = sum(s.data.nbytes for s in first_ep.streams.values())
        if read_workers == "auto":
            ahead = plan_read_ahead(ep_bytes, memory_budget, max_workers=max(1, cpu // 2))
        else:
            ahead = int(read_workers)
        writer.read_ahead = ahead
        if on_plan is not None:
            on_plan(ahead, ep_bytes)
        pending: deque[Future[Episode]] = deque()
        nxt = 1
        if ahead:
            pool = ThreadPoolExecutor(ahead, thread_name_prefix="gs-read")
        ep: Episode | None = first_ep
        del first_ep
        for done in range(total):
            if pool is not None:
                while nxt < total and len(pending) < ahead:
                    pending.append(pool.submit(reader.read_episode, todo[nxt]))
                    nxt += 1
            if ep is None:
                ep = (
                    pending.popleft().result()
                    if pool is not None
                    else reader.read_episode(todo[done])
                )
            writer.add(ep)
            if on_episode is not None:
                on_episode(ep)
            ep = None  # drop the decoded frames before the next one arrives
            if progress:
                progress(done + 1, total)
    except BaseException:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
        writer.abort()
        raise
    if pool is not None:
        pool.shutdown()
    return writer.close()


def human_bytes(n: float) -> str:
    if n <= 0:
        return "0 B"
    units = ["B", "KB", "MB", "GB", "TB"]
    k = min(int(math.log(n, 1024)), len(units) - 1)
    return f"{n / 1024**k:.1f} {units[k]}"
