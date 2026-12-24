"""Blur faces (and optionally whole people) in camera streams.

`blur_dataset` writes a derived dataset. It detects on every frame of every camera stream,
holds each detection for a short time before and after it (a face the detector loses for a
frame or two stays blurred), and then:

- copies every chunk with no blurred frame byte for byte, and every non-camera stream as is;
- decodes the chunks that have one, blurs the boxes and encodes them again with the stream's
  own codec and chunk boundaries;
- re-encodes the renditions of those chunks from the blurred frames, so no stored copy of a
  frame keeps a face.

The output's lineage gets a `blur` step (models, options and counts, plus the source's
fingerprint), and `blur.json` records the boxes blurred in each frame. `Blurrer` is the same
blur for frames in memory; the recorder uses it to blur at record time.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.schema import StreamKind

__all__ = [
    "BLUR_FILE",
    "BlurOptions",
    "Blurrer",
    "blur_boxes",
    "blur_dataset",
    "head_boxes",
    "hold_boxes",
    "load_blur",
]

BLUR_FILE = "blur.json"
BLUR_VERSION = 1
METHODS = ("gaussian", "pixelate", "fill")

Boxes = npt.NDArray[np.float32]


@dataclass
class BlurOptions:
    """What to blur and how.

    faces / people: detect faces (YuNet) and/or whole people (YOLOX-S)
    face_score / person_score: detection thresholds; lower finds more, with more false boxes
    face_sure: faces scored below this are kept only if they sit on a person (YOLOX-S at
               `gate_score`, run only on frames with such a face); robot arms and appliances
               make YuNet fire at 0.5 to 0.8 in upscaled low-resolution frames. 1.0 keeps
               only faces on people, 0 turns the check off
    gate_score: person threshold of that check (low: a partly hidden person still counts)
    heads: also blur the head end (top) of every person box scored at least `head_score`
           that holds no detected face: catches faces seen in profile or looking down,
           which YuNet misses. Runs YOLOX-S on every frame (about 1.3x the time)
    head_score: person threshold for `heads` (robot arms reach about 0.6 in DROID)
    margin: grow each box by this fraction of its size on every side
    hold_s: also blur a box this many seconds before and after the frame it was found in
    min_side: frames are scaled up to this shorter side before face detection (1080 finds
              faces of about 6 pixels in a 180x320 frame)
    tile: also detect faces on 2x2 overlapping tiles: finds faces under about 10 pixels
          (background people in low-resolution cameras) at about 2x the cost of min_side
          1080
    method: gaussian (default), pixelate or fill (solid black)
    streams: camera streams to blur (default: every camera stream)
    face_model / person_model: local model files (default: download and cache)
    """

    faces: bool = True
    people: bool = False
    face_score: float = 0.4
    person_score: float = 0.35
    face_sure: float = 0.85
    gate_score: float = 0.2
    heads: bool = True
    head_score: float = 0.6
    margin: float = 0.25
    hold_s: float = 0.25
    min_side: int = 1080
    tile: bool = False
    method: str = "gaussian"
    streams: list[str] | None = None
    face_model: str | None = None
    person_model: str | None = None

    def __post_init__(self) -> None:
        if not (self.faces or self.people):
            raise ValueError("nothing to blur: enable faces, people or both")
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")
        if self.margin < 0 or self.hold_s < 0:
            raise ValueError("margin and hold_s must not be negative")

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("face_model")
        d.pop("person_model")
        return d


def _grow(boxes: Boxes, margin: float, h: int, w: int) -> Boxes:
    if not len(boxes):
        return boxes
    b: Boxes = boxes.copy()
    bw = b[:, 2] - b[:, 0]
    bh = b[:, 3] - b[:, 1]
    b[:, 0] = (b[:, 0] - bw * margin).clip(0, w)
    b[:, 2] = (b[:, 2] + bw * margin).clip(0, w)
    b[:, 1] = (b[:, 1] - bh * margin).clip(0, h)
    b[:, 3] = (b[:, 3] + bh * margin).clip(0, h)
    return b


def _on_person(faces: Boxes, people: Boxes) -> npt.NDArray[np.bool_]:
    """Which faces have their centre inside a person box (grown by 10 percent)."""
    if not len(people):
        return np.zeros(len(faces), bool)
    cx = (faces[:, 0] + faces[:, 2])[:, None] / 2
    cy = (faces[:, 1] + faces[:, 3])[:, None] / 2
    p = _grow(people, 0.1, 1 << 30, 1 << 30)
    inside = (cx >= p[:, 0]) & (cx <= p[:, 2]) & (cy >= p[:, 1]) & (cy <= p[:, 3])
    return np.asarray(inside.any(axis=1))


def head_boxes(people: Boxes, faces: Boxes) -> Boxes:
    """The top of each person box that has no face centre in its upper half: full box
    width, and a height of 0.35 of the box (at most its width)."""
    if not len(people):
        return people
    out: Boxes = people.copy()
    bw = out[:, 2] - out[:, 0]
    bh = out[:, 3] - out[:, 1]
    out[:, 3] = out[:, 1] + np.minimum(0.35 * bh, bw)
    if len(faces):
        upper = people.copy()
        upper[:, 3] = people[:, 1] + 0.5 * bh
        cx = (faces[:, 0] + faces[:, 2])[None, :] / 2
        cy = (faces[:, 1] + faces[:, 3])[None, :] / 2
        inside_x = (cx >= upper[:, :1]) & (cx <= upper[:, 2:3])
        has = (inside_x & (cy >= upper[:, 1:2]) & (cy <= upper[:, 3:4])).any(axis=1)
        out = out[~has]
    return out


def hold_boxes(per_frame: Sequence[Boxes], hold: int) -> list[Boxes]:
    """Each frame's boxes plus the boxes found up to `hold` frames before or after it."""
    n = len(per_frame)
    out: list[Boxes] = []
    for i in range(n):
        parts = [per_frame[j] for j in range(max(0, i - hold), min(n, i + hold + 1))]
        parts = [p for p in parts if len(p)]
        out.append(np.concatenate(parts) if parts else np.zeros((0, 5), np.float32))
    return out


def blur_boxes(
    frame: npt.NDArray[np.uint8], boxes: Boxes, method: str = "gaussian"
) -> npt.NDArray[np.uint8]:
    """A copy of `frame` (H, W, C) with every box blurred.

    gaussian: a Gaussian with sigma of a quarter of the box's larger side, applied twice, so
    nothing finer than the box itself survives; pixelate: at most 6 blocks across the larger
    side; fill: black.
    """
    from gripstream.blur.detect import _cv2

    out = np.array(frame, copy=True)
    if not len(boxes):
        return out
    cv2 = _cv2()
    h, w = out.shape[:2]
    for x0, y0, x1, y1 in np.asarray(boxes)[:, :4]:
        a, b = int(np.floor(max(0.0, x0))), int(np.ceil(min(float(w), x1)))
        c, d = int(np.floor(max(0.0, y0))), int(np.ceil(min(float(h), y1)))
        if b - a < 1 or d - c < 1:
            continue
        region = out[c:d, a:b]
        if method == "fill":
            region[...] = 0
            continue
        side = max(b - a, d - c)
        if method == "pixelate":
            sw_ = max(1, -(-(b - a) * 6 // side))
            sh_ = max(1, -(-(d - c) * 6 // side))
            small = cv2.resize(region, (sw_, sh_), interpolation=cv2.INTER_AREA)
            region[...] = cv2.resize(
                small, (b - a, d - c), interpolation=cv2.INTER_NEAREST
            ).reshape(region.shape)
            continue
        # blur a padded window so the box edge blends, then copy the box back
        pad = max(2, side // 2)
        pa, pb = max(0, a - pad), min(w, b + pad)
        pc, pd = max(0, c - pad), min(h, d + pad)
        sigma = max(1.0, side / 4)
        win = cv2.GaussianBlur(out[pc:pd, pa:pb], (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
        win = cv2.GaussianBlur(win, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
        region[...] = win.reshape(out[pc:pd, pa:pb].shape)[c - pc : d - pc, a - pa : b - pa]
    return out


class Blurrer:
    """Detectors plus the blur: `detect(frame)` gives the boxes to blur in one frame."""

    def __init__(self, options: BlurOptions | None = None) -> None:
        from gripstream.blur.detect import MODELS, FaceDetector, PersonDetector

        self.options = o = options or BlurOptions()
        self.face = (
            FaceDetector(o.face_model, score=o.face_score, min_side=o.min_side, tile=o.tile)
            if o.faces
            else None
        )
        self.person = PersonDetector(o.person_model, score=o.person_score) if o.people else None
        self.gate = (
            PersonDetector(o.person_model, score=min(o.gate_score, o.head_score))
            if o.faces and (o.face_sure > 0 or o.heads)
            else None
        )
        self.models: dict[str, dict[str, str]] = {}
        if self.face is not None:
            m = MODELS["yunet"]
            self.models["faces"] = {
                "name": FaceDetector.name,
                "sha256": m.sha256,
                "licence": m.licence,
            }
        if self.person is not None or self.gate is not None:
            m = MODELS["yolox-s"]
            self.models["people"] = {
                "name": PersonDetector.name,
                "sha256": m.sha256,
                "licence": m.licence,
            }

    def detect(self, frame: npt.NDArray[np.uint8]) -> Boxes:
        """Boxes to blur in one RGB frame, grown by the margin: `[x0, y0, x1, y1, score]`."""
        h, w = frame.shape[:2]
        found = []
        people = None
        if self.person is not None:
            people = self.person(frame)
            found.append(people)
        if self.face is not None:
            o = self.options
            faces = self.face(frame)
            unsure = faces[:, 4] < o.face_sure
            low = min(o.gate_score, o.head_score)
            if self.gate is not None and (o.heads or unsure.any()):
                if people is None or low < o.person_score:
                    people = self.gate(frame)
            if unsure.any() and o.face_sure > 0 and people is not None:
                gate = people[people[:, 4] >= o.gate_score]
                faces = faces[~unsure | _on_person(faces, gate)]
            found.append(faces)
            if o.heads and people is not None:
                found.append(head_boxes(people[people[:, 4] >= o.head_score], faces))
        boxes = np.concatenate(found) if found else np.zeros((0, 5), np.float32)
        return _grow(boxes, self.options.margin, h, w)

    def hold_frames(self, fps: float) -> int:
        return int(round(self.options.hold_s * fps))

    def blur_frames(self, frames: Any, fps: float) -> tuple[Any, list[Boxes]]:
        """Blur a clip (record time): an array, or `Frames`. Goes through all of it, a window at a
        time, to find what to blur. Returns `Frames` that are blurred as they are read (the
        input itself if nothing was found) and the boxes blurred in each frame."""
        from gripstream.frames import MappedFrames, iter_windows, window_frames

        size = window_frames(frames)
        found = [self.detect(f) for window in iter_windows(frames, size) for f in window]
        boxes = hold_boxes(found, self.hold_frames(fps))
        if not any(len(b) for b in boxes):
            return frames, boxes

        def blurred(window: npt.NDArray[Any], start: int) -> npt.NDArray[Any]:
            here = boxes[start : start + len(window)]
            if not any(len(b) for b in here):
                return window
            out = np.empty_like(window)
            for i, (f, b) in enumerate(zip(window, here, strict=True)):
                out[i] = blur_boxes(f, b, self.options.method) if len(b) else f
            return out

        return MappedFrames(frames, blurred), boxes


# -- blur.json ---------------------------------------------------------------------------------


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _box_json(boxes: Boxes) -> list[list[float]]:
    return [[round(float(v), 1) for v in b[:4]] + [round(float(b[4]), 3)] for b in boxes]


def stream_record(
    boxes: Sequence[Boxes], chunks: Sequence[int], total_chunks: int
) -> dict[str, Any]:
    """The `blur.json` entry of one stream of one episode."""
    return {
        "frames": int(sum(1 for b in boxes if len(b))),
        "chunks": [int(c) for c in chunks],
        "total_chunks": int(total_chunks),
        "boxes": {str(i): _box_json(b) for i, b in enumerate(boxes) if len(b)},
    }


def load_blur(root: str | Path) -> dict[str, Any] | None:
    """The dataset's `blur.json`, or None."""
    p = Path(root) / BLUR_FILE
    if not p.exists():
        return None
    data: dict[str, Any] = json.loads(p.read_text())
    if data.get("format") != "gsx-blur":
        raise ValueError(f"{p} is not a gripstream blur file")
    return data


def write_blur(root: str | Path, data: dict[str, Any]) -> None:
    root = Path(root)
    fd, tmp = tempfile.mkstemp(prefix=".blur-", suffix=".json", dir=root)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, separators=(",", ":"))
        os.replace(tmp, root / BLUR_FILE)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def new_blur_file(dataset: str, options: BlurOptions, models: dict[str, Any]) -> dict[str, Any]:
    return {
        "format": "gsx-blur",
        "version": BLUR_VERSION,
        "created": _now(),
        "dataset": dataset,
        "models": models,
        "options": options.to_json(),
        "episodes": {},
    }


# -- the dataset tool ---------------------------------------------------------------------------


@dataclass
class _EpisodePlan:
    chunks: dict[tuple[str, str | None, int], bytes] = field(default_factory=dict)
    record: dict[str, Any] = field(default_factory=dict)


def _fps(ds: Any, pos: int, name: str) -> float:
    ts = ds.timestamps(pos, name)
    if ts.size > 1:
        gap = float(np.median(np.diff(ts)))
        if gap > 0:
            return 1.0 / gap
    return float(ds.manifest["streams"][name].get("rate_hz") or 0.0) or 30.0


def _plan_episode(
    ds: Any, pos: int, names: Sequence[str], blurrer: Blurrer, stats: dict[str, int]
) -> _EpisodePlan:
    """Detect, then encode the blurred chunks (and their renditions) of one episode."""
    from gripstream.format.floor import stream_quality
    from gripstream.renditions import encode_chunk
    from gripstream.tools import _encode_like

    plan = _EpisodePlan()
    footer = ds._episode_footer(pos)
    pack = ds.manifest.get("pack", {})
    method = blurrer.options.method
    for name in names:
        meta = footer["streams"][name]
        fps = _fps(ds, pos, name)
        chunks = meta.get("chunks", [])
        found: list[Boxes] = []
        for _, _, start, count in chunks:
            for f in ds.read(pos, name, start, start + count):
                found.append(blurrer.detect(f))
        boxes = hold_boxes(found, blurrer.hold_frames(fps))
        dirty = [
            ci
            for ci, (_, _, start, count) in enumerate(chunks)
            if any(len(boxes[i]) for i in range(start, start + count))
        ]
        for ci in dirty:
            _, _, start, count = chunks[ci]
            frames = ds.read(pos, name, start, start + count)
            blurred = np.stack(
                [
                    blur_boxes(f, boxes[start + i], method) if len(boxes[start + i]) else f
                    for i, f in enumerate(frames)
                ]
            )
            quality = stream_quality(ds.manifest, name, meta.get("codec"))
            plan.chunks[(name, None, ci)] = _encode_like(blurred, meta, pack, fps, quality)
            for key, r in (meta.get("renditions") or {}).items():
                small = str(r.get("codec", meta.get("codec")))
                crf, min_psnr = stream_quality(ds.manifest, f"{name}@{key}", small)
                plan.chunks[(name, key, ci)] = encode_chunk(
                    blurred,
                    meta["kind"],
                    small,
                    key,
                    str(r.get("mode", "stretch")),
                    fps,
                    crf=crf,
                    min_psnr=min_psnr,
                    zstd_level=int(pack.get("zstd_level", 9)),
                )
        rec = stream_record(boxes, dirty, len(chunks))
        stats["frames"] += rec["frames"]
        stats["chunks_blurred"] += len(dirty)
        stats["chunks_copied"] += len(chunks) - len(dirty)
        stats["detections"] += int(sum(len(b) for b in found))
        if dirty:
            plan.record[name] = rec
    if plan.record:
        stats["episodes"] += 1
    return plan


def blur_dataset(
    src: str | Path,
    out_dir: str | Path,
    options: BlurOptions | None = None,
    *,
    name: str | None = None,
    overwrite: bool = False,
    progress: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Write a copy of `src` with faces (and people) blurred to `out_dir`. Returns the manifest.

    Only chunks with a blurred frame are decoded and encoded again; everything else is copied
    byte for byte, so it keeps its hashes.
    """
    from gripstream.embed.store import EMBEDDINGS_FILE, EmbeddingIndex
    from gripstream.format.reader import GsxDataset
    from gripstream.tools import Source, write_episodes
    from gripstream.versioning import write_manifest

    options = options or BlurOptions()
    ds = GsxDataset(src, cache_bytes=64 * 1024 * 1024)
    if ds.remote:
        raise ValueError("blur reads a local dataset")
    cams = [n for n, s in ds.manifest["streams"].items() if s["kind"] == StreamKind.CAMERA.value]
    if options.streams is not None:
        bad = [s for s in options.streams if s not in cams]
        if bad:
            raise ValueError(f"not camera streams of this dataset: {bad} (cameras: {cams})")
        cams = [c for c in cams if c in options.streams]
    if not cams:
        raise ValueError("the dataset has no camera streams to blur")
    blurrer = Blurrer(options)
    stats = {"episodes": 0, "frames": 0, "chunks_blurred": 0, "chunks_copied": 0, "detections": 0}
    out_name = name or Path(out_dir).name
    sidecar = new_blur_file(out_name, options, blurrer.models)
    current: dict[int, _EpisodePlan] = {}

    def hook(pos: int, stream: str, rendition: str | None, ci: int) -> bytes | None:
        if stream not in cams:
            return None
        if pos not in current:
            current.clear()  # episodes are written one at a time, in order
            current[pos] = _plan_episode(ds, pos, cams, blurrer, stats)
            if current[pos].record:
                sidecar["episodes"][str(pos)] = {
                    "index": int(ds.manifest["episodes"][pos]["index"]),
                    "streams": current[pos].record,
                }
        return current[pos].chunks.get((stream, rendition, ci))

    positions = list(range(ds.num_episodes))
    op = {
        "op": "blur",
        "source": str(src),
        "faces": options.faces,
        "people": options.people,
        "models": blurrer.models,
        "options": options.to_json(),
        "streams": cams,
    }
    manifest = write_episodes(
        [Source(ds, positions)],
        out_dir,
        name=name,
        renumber=False,
        overwrite=overwrite,
        operation=op,
        progress=progress,
        chunk_hook=hook,
    )
    out = Path(out_dir)
    manifest["lineage"][-1].update(stats)
    write_manifest(out, manifest)
    write_blur(out, sidecar)
    touched = [int(p) for p in sidecar["episodes"]]
    if touched and (out / EMBEDDINGS_FILE).exists():  # vectors of unblurred frames are stale
        idx = EmbeddingIndex.load(out)
        idx.drop(touched)
        idx.save()
    ds.close()
    return manifest
