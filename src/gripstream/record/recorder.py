"""`Recorder`: write live samples straight into a packed dataset, one episode at a time.

    rec = Recorder("data/teleop_gsx", task="pick up the cube")
    rec.start_episode()
    while teleoperating:
        rec.add_frame({"observation.state": q, "observation.images.wrist": rgb, "action": a})
    rec.stop_episode()          # packed in the background while the next episode records
    rec.close()                 # waits for packing, writes the final manifest

How it stays fast and safe:

- Samples are appended to raw spill files under `<out>/.recording/episode-NNNNNN/` (one data
  file and one int64 nanosecond timestamp file per stream), so recording costs a memory copy and
  a buffered write per sample, whatever the codec.
- A closed episode is synced to disk, then packed by a background thread with the same
  `DatasetWriter` that `gripstream pack` uses: video encoding, hashes and norm stats run while
  the next episode records. Encoding leaves one core free for recording by default.
- After every `episodes_per_shard` packed episodes the shard is closed and the manifest is
  checkpointed; only then are those episodes' spill files deleted. A crash therefore loses at
  most the episode that was being recorded: on restart, closed episodes that were not
  checkpointed are packed again from their spill files (`salvage=True` also packs what the open
  episode had recorded).
- Quality checks (`gripstream.quality`) run on each episode as it is packed, and
  `quality.json` is rewritten at every checkpoint.

The first packed episode fixes the dataset's streams (names, kinds, shapes, dtypes). A later
episode in which one of them got no samples is not packed: its spill folder moves to
`.recording/rejected/` with the reason, and the `on_event` callback reports it.
"""

from __future__ import annotations

import functools
import json
import os
import queue
import re
import shutil
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.schema import Episode, Stream, StreamKind

SPILL_DIR = ".recording"
TAKES_DIR = "takes"  # unsaved takes, under SPILL_DIR
FLUSH_SECONDS = 0.5  # spill files of the open episode reach the OS at least this often
_EP_RE = re.compile(r"^episode-(\d{6,})$")


@dataclass
class EpisodeInfo:
    """What happened to one recorded episode (passed to `on_event`)."""

    index: int
    task: str | None
    status: str  # recording, closed, held, saved, evicted, packed, discarded, rejected, failed
    samples: dict[str, int] = field(default_factory=dict)
    duration_s: float = 0.0
    position: int | None = None  # position in the dataset once packed
    quality: str | None = None  # pass, warn or fail once checked
    flags: list[str] = field(default_factory=list)
    error: str | None = None
    pack_seconds: float | None = None


def infer_kind(name: str, value: npt.NDArray[Any]) -> StreamKind:
    """Camera for (H, W, 3) uint8 samples, action for names starting with `action`, else state."""
    if value.ndim == 3 and value.dtype == np.uint8 and value.shape[-1] in (1, 3, 4):
        return StreamKind.CAMERA
    if name.split(".")[0].startswith("action"):
        return StreamKind.ACTION
    return StreamKind.STATE


class _SpillStream:
    def __init__(self, folder: Path, sid: int, kind: StreamKind, sample: npt.NDArray[Any]):
        self.kind = kind
        self.shape = tuple(int(d) for d in sample.shape)
        self.dtype = sample.dtype
        self.nbytes = int(sample.nbytes)
        self.file = f"s{sid:03d}"
        self.count = 0
        self.first_ns: int | None = None
        self.last_ns: int | None = None
        self._flushed = time.monotonic()
        self._data = open(folder / f"{self.file}.bin", "ab", buffering=1 << 20)  # noqa: SIM115
        self._ts = open(folder / f"{self.file}.ts", "ab", buffering=1 << 16)  # noqa: SIM115

    def write(self, value: npt.NDArray[Any], t_ns: int) -> None:
        self._data.write(np.ascontiguousarray(value).data)
        self._ts.write(int(t_ns).to_bytes(8, "little", signed=True))
        self.count += 1
        if self.first_ns is None:
            self.first_ns = t_ns
        self.last_ns = t_ns
        now = time.monotonic()
        if now - self._flushed > FLUSH_SECONDS:  # bounds what a crash can take from `salvage`
            self.flush()
            self._flushed = now

    def flush(self) -> None:
        self._data.flush()
        self._ts.flush()

    def close(self, sync: bool) -> None:
        for f in (self._data, self._ts):
            f.flush()
            if sync:
                os.fsync(f.fileno())
            f.close()

    def meta(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "kind": self.kind.value,
            "shape": list(self.shape),
            "dtype": str(self.dtype),
            "count": self.count,
        }


class _LiveVideoStream:
    """A camera encoded while it records, by the hardware encoder (`gripstream.hwvideo`).

    Spill files: `<file>.ts` (int64 ns per frame, as for raw streams), `<file>.<codec>` (the
    access units, one per frame, in order) and `<file>.aus` (u32 size of each). If the
    encoder fails, the frames it had not returned and every later frame go raw to
    `<file>.bin`, so the stream is the encoded frames followed by the raw ones.
    """

    def __init__(
        self,
        folder: Path,
        sid: int,
        sample: npt.NDArray[Any],
        codec: str,
        crf: int,
        gop: int,
        fps: float,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        from gripstream.hwvideo import HwEncoder, qp_for_crf

        self.kind = StreamKind.CAMERA
        self.shape = tuple(int(d) for d in sample.shape)
        self.dtype = sample.dtype
        self.nbytes = int(sample.nbytes)
        self.file = f"s{sid:03d}"
        self.codec, self.gop = codec, gop
        self.count = 0
        self.encoded = 0
        self.raw = 0
        self.error: str | None = None
        self.first_ns: int | None = None
        self.last_ns: int | None = None
        self._folder = folder
        self._on_error = on_error
        self._flushed = time.monotonic()
        h, w = self.shape[:2]
        self._enc: Any = HwEncoder(w, h, fps, codec, qp_for_crf(crf), gop)
        self._ts = open(folder / f"{self.file}.ts", "ab", buffering=1 << 16)  # noqa: SIM115
        self._aus = open(folder / f"{self.file}.{codec}", "ab", buffering=1 << 20)  # noqa: SIM115
        self._sizes = open(folder / f"{self.file}.aus", "ab", buffering=1 << 12)  # noqa: SIM115
        self._raw: Any = None

    def write(self, value: npt.NDArray[Any], t_ns: int) -> None:
        from gripstream.hwvideo import HwVideoError

        self._ts.write(int(t_ns).to_bytes(8, "little", signed=True))
        self.count += 1
        if self.first_ns is None:
            self.first_ns = t_ns
        self.last_ns = t_ns
        if self._enc is not None:
            try:
                self._enc.put(value)
                self._drain(self._enc.poll())
            except HwVideoError as e:
                self._fail(str(e))
                self._write_raw(value)
        else:
            self._write_raw(value)
        now = time.monotonic()
        if now - self._flushed > FLUSH_SECONDS:
            self.flush()
            self._flushed = now

    def _drain(self, units: list[bytes]) -> None:
        for au in units:
            self._aus.write(au)
            self._sizes.write(len(au).to_bytes(4, "little"))
        self.encoded += len(units)

    def _write_raw(self, value: npt.NDArray[Any]) -> None:
        if self._raw is None:
            self._raw = open(self._folder / f"{self.file}.bin", "ab", buffering=1 << 20)  # noqa: SIM115
        self._raw.write(np.ascontiguousarray(value).data)
        self.raw += 1

    def _fail(self, why: str) -> None:
        """The encoder died: keep what it returned, store the frames it held raw."""
        from gripstream.hwvideo import i420_to_rgb

        enc, self._enc = self._enc, None
        self.error = why
        units, frames = enc.abort()
        self._drain(units)
        h, w = self.shape[:2]
        for data in frames:
            self._write_raw(i420_to_rgb(data, w, h))
        if self._on_error is not None:
            self._on_error(why)

    def flush(self) -> None:
        if self._enc is not None:
            self._drain(self._enc.poll())
        for f in (self._ts, self._aus, self._sizes, self._raw):
            if f is not None:
                f.flush()

    def close(self, sync: bool) -> None:
        from gripstream.hwvideo import HwVideoError

        if self._enc is not None:
            try:
                self._drain(self._enc.close())
            except HwVideoError as e:
                self._fail(str(e))
            self._enc = None
        for f in (self._ts, self._aus, self._sizes, self._raw):
            if f is None:
                continue
            f.flush()
            if sync:
                os.fsync(f.fileno())
            f.close()

    def meta(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "kind": self.kind.value,
            "shape": list(self.shape),
            "dtype": str(self.dtype),
            "count": self.count,
            "codec": self.codec,
            "gop": self.gop,
            "encoded": self.encoded,
            "raw": self.raw,
            **({"encoder_error": self.error} if self.error else {}),
        }


def _load_live(
    folder: Path, s: dict[str, Any], shape: tuple[int, ...], n_ts: int
) -> tuple[Any, int]:
    """A live-encoded camera's spill files as `EncodedFrames`, and how many frames it has."""
    from gripstream.hwvideo import EncodedFrames, chunk_units

    codec, gop = str(s["codec"]), int(s["gop"])
    sizes = np.fromfile(folder / f"{s['file']}.aus", dtype="<u4")
    data_path = folder / f"{s['file']}.{codec}"
    have = data_path.stat().st_size if data_path.exists() else 0
    ends = np.cumsum(sizes.astype(np.int64))
    k = int(np.searchsorted(ends, have, side="right"))  # access units fully on disk
    blob = data_path.read_bytes()[: int(ends[k - 1])] if k else b""
    units = []
    pos = 0
    for size in sizes[:k]:
        units.append(blob[pos : pos + int(size)])
        pos += int(size)
    raw_path = folder / f"{s['file']}.bin"
    per = int(np.prod(shape, dtype=np.int64))
    n_raw = raw_path.stat().st_size // per if raw_path.exists() and per else 0
    if n_raw and k < int(s.get("encoded", k)):
        # Frames between the units on disk and the raw ones are missing: keep only the
        # encoded part, which stays in order with the timestamps.
        n_raw = 0
    total = min(n_ts, k + n_raw)
    k = min(k, total)
    n_raw = total - k
    tail = None
    if n_raw:
        tail = np.memmap(raw_path, dtype=np.uint8, mode="r", shape=(n_raw, *shape))
    units = units[:k]
    chunks = chunk_units(codec, units, gop) if units else []
    counts = [min(gop, k - i) for i in range(0, k, gop)]
    frames = EncodedFrames(
        chunks, counts, (int(shape[0]), int(shape[1]), int(shape[2])), codec, tail
    )
    return frames, total


class _OpenEpisode:
    def __init__(self, folder: Path, index: int, task: str | None, metadata: dict[str, Any]):
        self.folder = folder
        self.index = index
        self.task = task
        self.metadata = metadata
        self.streams: dict[str, Any] = {}  # _SpillStream or _LiveVideoStream
        self.files = 0  # spill files made so far (names stay unique when a stream is dropped)
        self.started = time.time()
        folder.mkdir(parents=True, exist_ok=True)
        self.write_meta("open")

    def write_meta(self, state: str, sync: bool = False) -> None:
        meta = {
            "index": self.index,
            "task": self.task,
            "metadata": self.metadata,
            "state": state,
            "started": self.started,
            "streams": {n: s.meta() for n, s in self.streams.items()},
        }
        _write_json(self.folder / "meta.json", meta, sync)

    def info(self, status: str) -> EpisodeInfo:
        spans = [
            (s.last_ns - s.first_ns) / 1e9
            for s in self.streams.values()
            if s.first_ns is not None and s.last_ns is not None
        ]
        dur = max(spans, default=0.0)
        return EpisodeInfo(
            self.index,
            self.task,
            status,
            {n: s.count for n, s in self.streams.items()},
            dur,
        )


def _write_json(path: Path, data: Any, sync: bool = False) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1, default=str)
        if sync:
            f.flush()
            os.fsync(f.fileno())
    tmp.replace(path)


def _folder_bytes(folder: Path) -> int:
    total = 0
    for p in folder.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            pass
    return total


def _merged(base: Mapping[str, Any], extra: Mapping[str, Any]) -> dict[str, Any]:
    """`base` updated with `extra`; dict values are merged one level deep."""
    out = dict(base)
    for k, v in extra.items():
        old = out.get(k)
        out[k] = {**old, **v} if isinstance(old, dict) and isinstance(v, Mapping) else v
    return out


def load_spilled(folder: str | Path, salvage: bool = False) -> Episode:
    """Read a spill folder back as an `Episode` (camera data stays memory-mapped).

    Timestamps become seconds from the earliest sample of the episode, computed from integer
    nanoseconds like the ROS reader does, and each stream is sorted by time.
    """
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    if meta["state"] == "open" and not salvage:
        raise ValueError(f"{folder}: episode was not closed")
    raw: dict[str, tuple[StreamKind, npt.NDArray[Any], npt.NDArray[np.int64]]] = {}
    for name, s in meta["streams"].items():
        dtype = np.dtype(s["dtype"])
        shape = tuple(int(d) for d in s["shape"])
        per = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        data_path = folder / f"{s['file']}.bin"
        ts = np.fromfile(folder / f"{s['file']}.ts", dtype="<i8")
        if "codec" in s:  # encoded live by the hardware encoder
            n_ts = min(int(s["count"]) if meta["state"] == "closed" else len(ts), len(ts))
            live, n = _load_live(folder, s, shape, n_ts)
            raw[name] = (StreamKind(s["kind"]), live, ts[:n].astype(np.int64))
            continue
        n = min(int(s["count"]) if meta["state"] == "closed" else len(ts), len(ts))
        n = min(n, data_path.stat().st_size // per if per else n)
        ts = ts[:n]
        if n == 0:
            data: npt.NDArray[Any] = np.empty((0, *shape), dtype=dtype)
        else:
            data = np.memmap(data_path, dtype=dtype, mode="r", shape=(n, *shape))
        raw[name] = (StreamKind(s["kind"]), data, ts.astype(np.int64))
    firsts = [int(np.min(ts)) for _, _, ts in raw.values() if ts.size]
    t0 = min(firsts) if firsts else 0
    streams: dict[str, Stream] = {}
    for name, (kind, data, ts) in raw.items():
        if ts.size > 1 and np.any(np.diff(ts) < 0):  # arrived out of order: sort (copies)
            order = np.argsort(ts, kind="stable")
            ts, data = ts[order], np.asarray(data)[order]
        streams[name] = Stream(name, kind, data, (ts - t0).astype(np.float64) / 1e9)
    metadata = dict(meta.get("metadata") or {})
    metadata.setdefault("start_time_ns", int(t0))
    if meta["state"] != "closed":
        metadata["salvaged"] = True
    return Episode(int(meta["index"]), streams, meta.get("task"), metadata)


class Recorder:
    """Record episodes from a live source into a packed `.gsx` dataset.

    out: dataset folder. If it already holds a dataset, new episodes are appended to it with
        its pack settings (unless `options` are given), and episodes a crash left in
        `.recording/` are packed first.
    options: `PackOptions` for new datasets. Encoder threads default to CPU count minus one.
    task: default task text for episodes (`start_episode(task=...)` overrides it).
    names: column names per low-dim stream (stored in the manifest, used by quality checks).
    kinds: stream kinds by name; others are guessed with `infer_kind`.
    quality: quality profile name (`standard`, ...), a `QualityConfig`, or None to skip checks.
    quality_video: also run the camera checks (frozen, dark frames); costs some CPU per episode.
    episodes_per_shard: episodes per shard; each closed shard checkpoints the manifest. The
        default 1 makes every packed episode durable at once. Larger values make fewer, bigger
        shards but keep raw spill files on disk until their shard closes.
    salvage: on restart, also pack the episode that was open when the process died.
    on_event: called with an `EpisodeInfo` whenever an episode starts, stops, is discarded,
        packed, rejected or fails (from the recording thread or the packing thread).
    clock: time source for samples added without a timestamp (nanoseconds).
    encoder: "cpu", "jetson" or "auto" (default: `options.encoder`, else "cpu"). With the
        Jetson's hardware encoder, H.264/H.265 cameras are encoded while they record (the
        spill files hold the encoded stream, not raw frames, which saves disk bandwidth and
        space) and packing stores those chunks as they are. If the encoder fails mid-episode,
        the rest of that camera is spilled raw and encoded on the CPU when it packs.
    camera_fps: nominal camera rate for live encoding (sets the GOP length in frames).
    blur: `gripstream.blur.BlurOptions` to blur faces (and people) in camera frames before they
        are packed: only blurred frames reach the dataset, the raw spill files are deleted once
        their episode is checkpointed, and the live hardware encoder is not used. The boxes
        go to `blur.json` and a `blur` step (with `"at": "record"`) to the lineage.
    hold_takes: keep stopped episodes as unsaved takes in `.recording/takes/` instead of
        packing them; `save_take()` packs one, and the oldest unsaved takes are deleted once
        the takes pass `take_budget_bytes` (a ring buffer: record all day, keep what the
        operator saves).
    """

    def __init__(
        self,
        out: str | Path,
        *,
        name: str | None = None,
        options: Any = None,
        task: str | None = None,
        names: Mapping[str, list[str]] | None = None,
        kinds: Mapping[str, StreamKind | str] | None = None,
        quality: Any = "standard",
        quality_video: bool = True,
        episodes_per_shard: int = 1,
        salvage: bool = False,
        source: str | None = None,
        on_event: Callable[[EpisodeInfo], None] | None = None,
        clock: Callable[[], int] = time.monotonic_ns,
        encoder: str | None = None,
        camera_fps: float = 30.0,
        hold_takes: bool = False,
        take_budget_bytes: int | None = None,
        blur: Any = None,
    ) -> None:
        from gripstream.format.writer import DatasetWriter, PackOptions

        if episodes_per_shard < 1:
            raise ValueError("episodes_per_shard must be at least 1")
        self.out = Path(out)
        self.spill = self.out / SPILL_DIR
        self.task = task
        self.names = {str(k): [str(x) for x in v] for k, v in (names or {}).items()}
        self.kinds = {str(k): StreamKind(v) for k, v in (kinds or {}).items()}
        self.metadata: dict[str, Any] = {}  # merged into every episode (`update_metadata`)
        self.episodes_per_shard = int(episodes_per_shard)
        self.on_event = on_event
        self.clock = clock
        self.events: list[EpisodeInfo] = []  # every finished episode, in order
        if options is not None and options.workers is None:
            options = replace(options, workers=max(1, (os.cpu_count() or 2) - 1))
        if (self.out / "manifest.json").exists():
            unfinished = bool(
                json.loads((self.out / "manifest.json").read_text()).get("in_progress")
            )
            self.writer = DatasetWriter.resume(self.out, options, continue_last=unfinished)
        else:
            opts = options or PackOptions(codec="h264", workers=max(1, (os.cpu_count() or 2) - 1))
            self.writer = DatasetWriter(self.out, opts, name or self.out.name)
            self.writer.source_format = "live"
        self.writer.source = source or "live recording"
        if encoder is not None:
            self.writer.opts.encoder = encoder
        self._blur = self._make_blur(blur)
        self.camera_fps = float(camera_fps)
        self.hold_takes = bool(hold_takes)
        self.take_budget_bytes = take_budget_bytes
        self.takes_dir = self.spill / TAKES_DIR
        self.live_encoder = self._live_encoder()
        self.encoder_errors: list[str] = []
        # live checks and previews (`gripstream.record.live.LiveMonitor`); sees every sample
        self.monitor: Any = None
        self._quality = self._make_quality(quality, quality_video)
        self.spill.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._ep: _OpenEpisode | None = None
        self._specs: dict[str, tuple[StreamKind, tuple[int, ...], str]] = {
            n: (StreamKind(s["kind"]), tuple(s["shape"]), s["dtype"])
            for n, s in (self.writer._streams or {}).items()
        }
        self._unchecked: list[Path] = []  # packed, waiting for the next checkpoint
        self._jobs: queue.Queue[Path | None] = queue.Queue()
        self._pending = 0
        self._idle = threading.Condition()
        known = [int(e["index"]) for e in self.writer._episodes]
        self._packed_indices = set(known)
        self._next = max(known, default=-1) + 1
        self._recover(salvage)
        self._closed = False
        self._thread = threading.Thread(target=self._pack_loop, name="gsx-packer", daemon=True)
        self._thread.start()

    # -- setup --------------------------------------------------------------------------------

    def _make_blur(self, options: Any) -> Any:
        if options is None:
            return None
        from gripstream.blur.core import Blurrer, load_blur, new_blur_file
        from gripstream.versioning import lineage_entry

        blurrer = Blurrer(options)
        self._blur_file = load_blur(self.out) or new_blur_file(
            self.writer.name, options, blurrer.models
        )
        self._blur_step = lineage_entry(
            "blur",
            at="record",
            faces=options.faces,
            people=options.people,
            models=blurrer.models,
            options=options.to_json(),
            episodes=0,
            frames=0,
            chunks_blurred=0,
            chunks_copied=0,
            detections=0,
        )
        self.writer._lineage.append(self._blur_step)
        return blurrer

    def _blur_episode(self, ep: Episode, position: int) -> Episode:
        """`ep` with its camera streams blurred as they are read; record the boxes for
        `blur.json`."""
        from gripstream.blur.core import stream_record

        streams = dict(ep.streams)
        found: dict[str, Any] = {}
        step = self._blur_step
        cams = self._blur.options.streams
        for name, s in ep.streams.items():
            if s.kind is not StreamKind.CAMERA or (cams is not None and name not in cams):
                continue
            fps = s.rate_hz or self.camera_fps
            data, boxes = self._blur.blur_frames(s.data, fps)
            rec = stream_record(boxes, [], 0)
            step["frames"] += rec["frames"]
            step["detections"] += int(sum(len(b) for b in boxes))
            if rec["frames"]:
                rec.pop("chunks")
                rec.pop("total_chunks")
                found[name] = rec
                streams[name] = Stream(name, s.kind, data, s.timestamps)
        if found:
            step["episodes"] += 1
            self._blur_file["episodes"][str(position)] = {"index": ep.index, "streams": found}
        return replace(ep, streams=streams)

    def _live_encoder(self) -> str | None:
        """The codec cameras are encoded with while recording, or None (raw spill)."""
        opts = self.writer.opts
        if self._blur is not None:
            return None  # frames are blurred before they are encoded
        if opts.encoder == "cpu" or opts.codec not in ("h264", "h265"):
            if opts.encoder == "jetson":
                raise ValueError(f"the Jetson encoder does H.264 and H.265, not {opts.codec}")
            return None
        from gripstream.hwvideo import resolve_encoder

        return opts.codec if resolve_encoder(opts.encoder, opts.codec) == "jetson" else None

    def _make_quality(self, quality: Any, video: bool) -> Any:
        if quality is None or quality is False:
            return None
        from gripstream.quality import QualityCollector, QualityConfig

        cfg = QualityConfig.for_profile(quality) if isinstance(quality, str) else quality
        collector = QualityCollector(cfg, video=video)
        if self.writer._episodes:  # signals of the episodes already in the dataset
            from gripstream.format import GsxDataset
            from gripstream.quality.signals import from_gsx

            ds = GsxDataset(self.out, cache_bytes=0)
            for i in range(ds.num_episodes):
                collector.add_signals(from_gsx(ds, i, video=video))
            ds.close()
        return collector

    def _recover(self, salvage: bool) -> None:
        folders = sorted(
            (p for p in self.spill.iterdir() if p.is_dir() and _EP_RE.match(p.name)),
            key=lambda p: int(_EP_RE.match(p.name).group(1)),  # type: ignore[union-attr]
        )
        for kept in (TAKES_DIR, "rejected", "failed"):  # what they hold keeps its number
            for f in (self.spill / kept).glob("episode-*"):
                m = _EP_RE.match(f.name)
                if m:
                    self._next = max(self._next, int(m.group(1)) + 1)
        for f in folders:
            idx = int(_EP_RE.match(f.name).group(1))  # type: ignore[union-attr]
            self._next = max(self._next, idx + 1)
            try:
                state = json.loads((f / "meta.json").read_text())["state"]
            except (OSError, ValueError, KeyError):
                state = "open"
            if idx in self._packed_indices:  # checkpointed before the crash: already safe
                shutil.rmtree(f, ignore_errors=True)
            elif state == "closed" or (state == "open" and salvage):
                if state == "open":
                    meta = json.loads((f / "meta.json").read_text())
                    meta["state"] = "salvaged"
                    _write_json(f / "meta.json", meta)
                self._enqueue(f)
            else:
                shutil.rmtree(f, ignore_errors=True)  # the open episode of a crashed run

    # -- recording ----------------------------------------------------------------------------

    @property
    def recording(self) -> bool:
        return self._ep is not None

    @property
    def episode_index(self) -> int | None:
        ep = self._ep
        return ep.index if ep is not None else None

    @property
    def pending(self) -> int:
        """Closed episodes not packed yet."""
        return self._pending

    def start_episode(
        self, task: str | None = None, metadata: Mapping[str, Any] | None = None
    ) -> int:
        """Start a new episode and return its index. Stops the current one first."""
        with self._lock:
            self._check_open()
            if self._ep is not None:
                self.stop_episode()
            idx = self._next
            self._next += 1
            meta = _merged(self.metadata, metadata or {})
            if self.names:
                meta.setdefault("names", self.names)
            self._ep = _OpenEpisode(
                self.spill / f"episode-{idx:06d}",
                idx,
                task if task is not None else self.task,
                meta,
            )
            if self.monitor is not None:
                self.monitor.episode_started()
            self._emit(self._ep.info("recording"))
            return idx

    def update_metadata(self, values: Mapping[str, Any]) -> None:
        """Merge `values` into the metadata of the open episode and of every later one.

        Dict values merge key by key, so a source can add per-stream entries as it learns
        them, e.g. `{"intrinsics": {"observation.images.front": {...}}}` once a camera's
        calibration arrives. The open episode's metadata is written when it closes.
        """
        with self._lock:
            self.metadata = _merged(self.metadata, values)
            if self._ep is not None:
                self._ep.metadata = _merged(self._ep.metadata, values)

    def drop_stream(self, stream: str) -> None:
        """Remove a stream from the open episode (its samples so far are deleted)."""
        with self._lock:
            ep = self._ep
            s = ep.streams.pop(stream, None) if ep is not None else None
            if ep is None or s is None:
                return
            s.close(sync=False)
            for f in ep.folder.glob(f"{s.file}.*"):
                f.unlink(missing_ok=True)
            ep.write_meta("open")

    def add(
        self, stream: str, value: Any, t: float | None = None, *, t_ns: int | None = None
    ) -> None:
        """Add one sample of `stream` at time `t` (seconds) or `t_ns` (integer nanoseconds).

        Without a time, `clock()` is used. Samples outside an episode are ignored. Times only
        need to be consistent within an episode; they are stored relative to its first sample.
        """
        if t_ns is None:
            t_ns = self.clock() if t is None else int(round(t * 1e9))
        mon = self.monitor
        if mon is not None:
            mon.sample(stream, value, self._ep is not None)
        with self._lock:
            ep = self._ep
            if ep is None:
                return
            arr = np.asarray(value)
            if arr.dtype == object:
                raise TypeError(f"stream {stream!r}: value is not numeric")
            s = ep.streams.get(stream)
            if s is None:
                s = self._new_stream(ep, stream, arr)
            if arr.ndim == 0 and s.kind is not StreamKind.CAMERA:
                arr = arr.reshape(1)
            if arr.shape != s.shape:
                raise ValueError(f"stream {stream!r}: sample shape {arr.shape}, expected {s.shape}")
            if arr.dtype != s.dtype:
                arr = arr.astype(s.dtype)
            s.write(arr, t_ns)

    def add_frame(
        self, values: Mapping[str, Any], t: float | None = None, *, t_ns: int | None = None
    ) -> None:
        """Add one sample of several streams at the same time (e.g. a teleop loop step)."""
        if t_ns is None:
            t_ns = self.clock() if t is None else int(round(t * 1e9))
        with self._lock:
            for name, value in values.items():
                self.add(name, value, t_ns=t_ns)

    def observe_frame(self, values: Mapping[str, Any]) -> None:
        """Show samples to the live monitor without recording them (between episodes)."""
        mon = self.monitor
        if mon is not None:
            for name, value in values.items():
                mon.sample(name, value, False)

    def _new_stream(self, ep: _OpenEpisode, name: str, arr: npt.NDArray[Any]) -> Any:
        spec = self._specs.get(name)
        if spec is not None:
            kind, shape, dtype = spec
            if kind is not StreamKind.CAMERA and arr.ndim == 0:
                arr = arr.reshape(1)
            if tuple(arr.shape) != tuple(shape):
                raise ValueError(f"stream {name!r}: sample shape {arr.shape}, dataset has {shape}")
            arr = arr.astype(dtype, copy=False)
        else:
            if self._specs and self.writer.num_episodes:
                raise ValueError(f"stream {name!r} is not in this dataset: {sorted(self._specs)}")
            kind = self.kinds.get(name) or infer_kind(name, arr)
            if kind is not StreamKind.CAMERA and arr.ndim == 0:
                arr = arr.reshape(1)
            if kind in (StreamKind.STATE, StreamKind.ACTION):  # like every reader: float32
                arr = arr.astype(np.float32)
        s = self._spill_stream(ep, name, kind, arr)
        ep.files += 1
        ep.streams[name] = s
        ep.write_meta("open")  # a crash now still knows the stream's layout (for salvage)
        return s

    def _spill_stream(
        self, ep: _OpenEpisode, name: str, kind: StreamKind, arr: npt.NDArray[Any]
    ) -> Any:
        h, w = arr.shape[:2] if arr.ndim == 3 else (1, 1)
        live = (
            self.live_encoder is not None
            and kind is StreamKind.CAMERA
            and arr.ndim == 3
            and arr.shape[-1] == 3
            and h % 2 == 0
            and w % 2 == 0
        )
        if live:
            from gripstream.hwvideo import HwVideoError

            assert self.live_encoder is not None
            opts = self.writer.opts
            try:
                return _LiveVideoStream(
                    ep.folder,
                    ep.files,
                    arr,
                    self.live_encoder,
                    opts.crf,
                    opts.gop_frames(self.camera_fps),
                    self.camera_fps,
                    on_error=functools.partial(self._encoder_failed, name),
                )
            except HwVideoError as e:
                self._encoder_failed(name, str(e))
        return _SpillStream(ep.folder, ep.files, kind, arr)

    def _encoder_failed(self, stream: str, why: str) -> None:
        self.encoder_errors.append(f"{stream}: {why}")

    def stop_episode(self) -> EpisodeInfo | None:
        """Close the current episode and queue it for packing. Returns its info."""
        with self._lock:
            ep = self._ep
            if ep is None:
                return None
            self._ep = None
            for s in ep.streams.values():
                s.close(sync=True)
            info = ep.info("closed")
            if self.monitor is not None:
                self.monitor.episode_stopped(info.duration_s, info.index)
            if not any(info.samples.values()):  # nothing arrived: nothing to keep
                shutil.rmtree(ep.folder, ignore_errors=True)
                info.status = "discarded"
                info.error = "no samples"
                self._emit(info)
                return info
            ep.write_meta("closed", sync=True)
            self._emit(info)
            if self.hold_takes:
                self.takes_dir.mkdir(parents=True, exist_ok=True)
                ep.folder.replace(self.takes_dir / ep.folder.name)
                held = replace(info, status="held")
                self._emit(held)
                self._evict_takes()
                return held
            self._enqueue(ep.folder)
            return info

    # -- unsaved takes (hold_takes) ------------------------------------------------------------

    def takes(self) -> list[dict[str, Any]]:
        """Unsaved takes, oldest first: index, task, duration, bytes on disk."""
        out: list[dict[str, Any]] = []
        if not self.takes_dir.is_dir():
            return out
        for f in sorted(self.takes_dir.iterdir(), key=lambda p: p.name):
            m = _EP_RE.match(f.name)
            if not m or not f.is_dir():
                continue
            try:
                meta = json.loads((f / "meta.json").read_text())
            except (OSError, ValueError):
                meta = {}
            out.append(
                {
                    "index": int(m.group(1)),
                    "task": meta.get("task"),
                    "started": meta.get("started"),
                    "bytes": _folder_bytes(f),
                    "samples": {n: s.get("count") for n, s in meta.get("streams", {}).items()},
                }
            )
        return out

    def save_take(self, index: int | None = None) -> EpisodeInfo | None:
        """Pack an unsaved take (default: the newest). Returns its info, None if there is none."""
        with self._lock:
            takes = self.takes()
            if not takes:
                return None
            pick = (
                takes[-1]
                if index is None
                else next((t for t in takes if t["index"] == index), None)
            )
            if pick is None:
                return None
            src = self.takes_dir / f"episode-{pick['index']:06d}"
            dest = self.spill / src.name
            src.replace(dest)
            info = EpisodeInfo(int(pick["index"]), pick["task"], "saved", dict(pick["samples"]))
            self._emit(info)
            self._enqueue(dest)
            return info

    def drop_take(self, index: int | None = None) -> bool:
        """Delete an unsaved take (default: the newest)."""
        with self._lock:
            takes = self.takes()
            if not takes:
                return False
            pick = (
                takes[-1]
                if index is None
                else next((t for t in takes if t["index"] == index), None)
            )
            if pick is None:
                return False
            shutil.rmtree(self.takes_dir / f"episode-{pick['index']:06d}", ignore_errors=True)
            self._emit(EpisodeInfo(int(pick["index"]), pick["task"], "discarded"))
            return True

    def _evict_takes(self) -> None:
        if self.take_budget_bytes is None:
            return
        takes = self.takes()
        total = sum(t["bytes"] for t in takes)
        while takes and total > self.take_budget_bytes and len(takes) > 1:
            old = takes.pop(0)  # the newest take always stays, whatever its size
            shutil.rmtree(self.takes_dir / f"episode-{old['index']:06d}", ignore_errors=True)
            total -= old["bytes"]
            self._emit(EpisodeInfo(int(old["index"]), old["task"], "evicted"))

    def discard_episode(self) -> EpisodeInfo | None:
        """Drop the current episode without packing it."""
        with self._lock:
            ep = self._ep
            if ep is None:
                return None
            self._ep = None
            for s in ep.streams.values():
                s.close(sync=False)
            shutil.rmtree(ep.folder, ignore_errors=True)
            info = ep.info("discarded")
            if self.monitor is not None:
                self.monitor.episode_stopped(float("inf"), info.index)  # no "too short" warning
            self._emit(info)
            return info

    def flush(self) -> None:
        """Hand the open episode's buffered samples to the OS now (spill files flush on their
        own every `FLUSH_SECONDS`; closed episodes are always synced to disk)."""
        with self._lock:
            if self._ep is not None:
                for s in self._ep.streams.values():
                    s.flush()

    def status(self) -> dict[str, Any]:
        """Snapshot for status lines: current episode, samples so far, packing queue."""
        with self._lock:
            ep = self._ep
            cur = ep.info("recording") if ep is not None else None
        return {
            "recording": cur is not None,
            "episode": cur.index if cur else None,
            "samples": cur.samples if cur else {},
            "duration_s": cur.duration_s if cur else 0.0,
            "pending": self._pending,
            "packed": self.writer.num_episodes,
            "takes": len(self.takes()) if self.hold_takes else 0,
        }

    # -- packing ------------------------------------------------------------------------------

    def _enqueue(self, folder: Path) -> None:
        with self._idle:
            self._pending += 1
        self._jobs.put(folder)

    def _pack_loop(self) -> None:
        while True:
            folder = self._jobs.get()
            if folder is None:
                return
            try:
                self._pack_one(folder)
            finally:
                with self._idle:
                    self._pending -= 1
                    self._idle.notify_all()

    def _pack_one(self, folder: Path) -> None:
        t = time.perf_counter()
        try:
            meta = json.loads((folder / "meta.json").read_text())
            ep = load_spilled(folder, salvage=meta.get("state") == "salvaged")
        except Exception as e:  # noqa: BLE001
            self._set_aside(folder, "failed", f"cannot read: {e}", None)
            return
        info = EpisodeInfo(
            ep.index,
            ep.task,
            "packed",
            {n: s.num_samples for n, s in ep.streams.items()},
            ep.duration_s,
        )
        reason = self._reject_reason(ep)
        if reason:
            self._set_aside(folder, "rejected", reason, info)
            return
        try:
            if self._blur is not None:
                ep = self._blur_episode(ep, self.writer.num_episodes)
            tap = self._quality.tap(ep) if self._quality is not None else None
            self.writer.add(ep, None if tap is None else tap.watch)
        except Exception as e:  # noqa: BLE001
            self._set_aside(folder, "failed", f"{type(e).__name__}: {e}", info)
            return
        if not self._specs:
            self._specs = {
                n: (StreamKind(s["kind"]), tuple(s["shape"]), s["dtype"])
                for n, s in (self.writer._streams or {}).items()
            }
        self._packed_indices.add(ep.index)
        info.position = self.writer.num_episodes - 1
        if tap is not None:
            self._quality.add_tap(tap)
            res = self._quality.results()[-1]
            info.quality = res.status
            info.flags = sorted({f.check for f in res.flags})
        del ep  # release the memory maps before the spill files go
        self._unchecked.append(folder)
        if len(self._unchecked) >= self.episodes_per_shard:
            self._checkpoint()
        info.pack_seconds = round(time.perf_counter() - t, 3)
        self._emit(info)

    def _reject_reason(self, ep: Episode) -> str | None:
        if not self._specs:
            return None
        got = set(ep.streams)
        missing = sorted(n for n in self._specs if n not in got or ep.streams[n].num_samples == 0)
        extra = sorted(got - set(self._specs))
        if missing:
            return f"no samples for {missing}"
        if extra:
            return f"streams not in the dataset: {extra}"
        return None

    def _set_aside(self, folder: Path, status: str, reason: str, info: EpisodeInfo | None) -> None:
        dest = self.spill / status / folder.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        copies = 1
        while dest.exists():  # another recording with this number: it stays
            copies += 1
            dest = dest.with_name(f"{folder.name}-{copies}")
        shutil.move(str(folder), str(dest))
        (dest / "reason.txt").write_text(reason + "\n")
        if info is None:
            m = _EP_RE.match(folder.name)
            info = EpisodeInfo(int(m.group(1)) if m else -1, None, status)
        info.status = status
        info.error = reason
        self._emit(info)

    def _checkpoint(self) -> None:
        self.writer.checkpoint()
        self._write_quality()
        if self._blur is not None:
            from gripstream.blur.core import write_blur

            write_blur(self.out, self._blur_file)
        for f in self._unchecked:
            shutil.rmtree(f, ignore_errors=True)
        self._unchecked = []

    def _write_quality(self) -> None:
        if self._quality is None or not self._quality.signals:
            return
        from gripstream.quality import write_report

        write_report(self._quality.report(self.writer.name, self.writer.source), self.out)

    def wait(self, timeout: float | None = None) -> bool:
        """Block until every closed episode is packed. False on timeout."""
        end = None if timeout is None else time.monotonic() + timeout
        with self._idle:
            while self._pending:
                left = None if end is None else end - time.monotonic()
                if left is not None and left <= 0:
                    return False
                self._idle.wait(left)
        return True

    # -- lifecycle ----------------------------------------------------------------------------

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("recorder is closed")

    def _emit(self, info: EpisodeInfo) -> None:
        if info.status not in ("recording", "closed"):
            self.events.append(info)
        if self.on_event is not None:
            try:
                self.on_event(info)
            except Exception:  # noqa: BLE001, S110
                pass  # a broken callback must not stop recording

    def close(self, discard_open: bool = False) -> dict[str, Any]:
        """Stop (or discard) the open episode, pack everything, write the final manifest."""
        with self._lock:
            if self._closed:
                raise RuntimeError("recorder is closed")
            if discard_open:
                self.discard_episode()
            else:
                self.stop_episode()
            self._closed = True
        self.wait()
        self._jobs.put(None)
        self._thread.join()
        manifest = self.writer.close()
        self._write_quality()
        if self._blur is not None:
            from gripstream.blur.core import write_blur

            write_blur(self.out, self._blur_file)
        for f in self._unchecked:
            shutil.rmtree(f, ignore_errors=True)
        self._unchecked = []
        try:
            self.spill.rmdir()  # only if empty: rejected or failed episodes stay
        except OSError:
            pass
        return manifest

    def __enter__(self) -> Recorder:
        return self

    def __exit__(self, exc_type: object, *exc: object) -> None:
        if not self._closed:
            self.close(discard_open=exc_type is not None)
