"""Training-resolution renditions: smaller stored copies of camera and depth streams.

Most policies train on images far smaller than the camera's (224x224 or 96x96 against
480x640), so a loader that decodes full frames and then shrinks them spends most of its time
on pixels it throws away. A rendition is a second copy of an image stream, encoded at the
training size when the dataset is packed (`pack --rendition 224x224`) or later
(`gripstream rendition add`). The loader reads it when `image_size` matches and falls back to
decoding full frames and resizing them the same way when it does not.

Sizes are `(height, width)`, like the array shape, and written `"224x224"`. Three modes fit a
frame to a size of another aspect ratio:

- `stretch`: resize to the size, changing the aspect ratio (default);
- `pad`: resize to fit inside, then pad the rest with black (invalid for depth);
- `crop`: resize to cover, then cut the centre.

Cameras are resized with an area filter (swscale `AREA` at full colour resolution, the
average of the covered source pixels); depth with nearest-neighbour, so invalid pixels never
blend into valid ones.

A rendition keeps the full stream's chunk boundaries (one chunk per GOP) and codec, so it is
read exactly like a full-resolution stream. It lives in the same shard as its stream, under
the stream's footer entry, and is listed in the manifest. Stream and episode hashes, and the
fingerprint, cover the full-resolution data only: adding or dropping a rendition does not
change them. Each rendition has its own hash in the manifest (`rendition_hashes`).
"""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.schema import IMAGE_KINDS, StreamKind

MODES = ("stretch", "pad", "crop")

__all__ = [
    "MODES",
    "RESIZE_BACKENDS",
    "Geometry",
    "add_rendition",
    "depth_plan",
    "drop_rendition",
    "encode_chunk",
    "geometry",
    "list_renditions",
    "parse_size",
    "rendition_meta",
    "rendition_shape",
    "resize_backend",
    "resize_frames",
    "resize_rgb_numpy",
    "size_key",
]


def parse_size(size: Any) -> tuple[int, int]:
    """`"224x224"`, `(224, 224)` or `224` to `(height, width)`."""
    if isinstance(size, str):
        parts = size.lower().replace(",", "x").split("x")
        if len(parts) == 1:
            parts = parts * 2
        if len(parts) != 2:
            raise ValueError(f"size must look like 224x224 (height x width), got {size!r}")
        h, w = (int(p) for p in parts)
    elif isinstance(size, int | np.integer):
        h = w = int(size)
    else:
        h, w = (int(x) for x in size)
    if h < 1 or w < 1:
        raise ValueError(f"size must be positive, got {size!r}")
    return h, w


def size_key(size: Any) -> str:
    """The manifest key of a size: `"224x224"` (height x width)."""
    h, w = parse_size(size)
    return f"{h}x{w}"


def _check_mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    return mode


@dataclass(frozen=True)
class Geometry:
    """How a `(H, W)` frame maps onto a target size.

    crop:   (top, bottom, left, right) of the source region used
    scaled: (height, width) the region is resized to
    offset: (top, left) where the resized region sits in the target
    size:   (height, width) of the target
    """

    crop: tuple[int, int, int, int]
    scaled: tuple[int, int]
    offset: tuple[int, int]
    size: tuple[int, int]


def geometry(src: tuple[int, int], size: Any, mode: str = "stretch") -> Geometry:
    """Source crop, resized size and placement for fitting `src` (H, W) to `size`."""
    _check_mode(mode)
    sh, sw = int(src[0]), int(src[1])
    th, tw = parse_size(size)
    if mode == "stretch":
        return Geometry((0, sh, 0, sw), (th, tw), (0, 0), (th, tw))
    if mode == "pad":
        scale = min(th / sh, tw / sw)
        h = min(th, max(1, round(sh * scale)))
        w = min(tw, max(1, round(sw * scale)))
        return Geometry((0, sh, 0, sw), (h, w), ((th - h) // 2, (tw - w) // 2), (th, tw))
    scale = max(th / sh, tw / sw)
    ch = min(sh, max(1, round(th / scale)))
    cw = min(sw, max(1, round(tw / scale)))
    top, left = (sh - ch) // 2, (sw - cw) // 2
    return Geometry((top, top + ch, left, left + cw), (th, tw), (0, 0), (th, tw))


def rendition_shape(shape: Sequence[int], size: Any) -> list[int]:
    """Per-sample shape of a rendition of a stream with per-sample `shape`."""
    h, w = parse_size(size)
    return [h, w, *[int(d) for d in shape[2:]]]


# swscale's AREA filter with SWS_FULL_CHR_H_INP: without that flag, swscale converts RGB input
# to YUV with chroma averaged over pixel pairs before scaling (for even widths), which blurs
# colour edges.
_AREA_FULL_CHROMA = 0x20 | 0x4000


def _axis_weights(n_in: int, n_out: int) -> npt.NDArray[np.float32]:
    """(n_out, n_in) resampling matrix: box (area) weights when shrinking, linear when growing."""
    w = np.zeros((n_out, n_in), dtype=np.float64)
    scale = n_in / n_out
    if scale >= 1:
        for i in range(n_out):
            a, b = i * scale, (i + 1) * scale
            for j in range(int(np.floor(a)), min(n_in, int(np.ceil(b)))):
                w[i, j] = min(b, j + 1) - max(a, j)
    else:
        for i in range(n_out):
            x = min(max((i + 0.5) * scale - 0.5, 0.0), n_in - 1.0)
            j = int(np.floor(x))
            f = x - j
            w[i, j] += 1 - f
            if f > 0:
                w[i, min(j + 1, n_in - 1)] += f
    w /= w.sum(axis=1, keepdims=True)
    return w.astype(np.float32)


_TAPS: dict[tuple[int, int], tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]] = {}


def _taps(n_in: int, n_out: int) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]:
    """The resampling matrix as K taps: (K, n_out) source indices and weights."""
    key = (n_in, n_out)
    hit = _TAPS.get(key)
    if hit is None:
        w = _axis_weights(n_in, n_out)
        k = int(np.max((w > 0).sum(axis=1)))
        idx = np.zeros((k, n_out), dtype=np.int64)
        wt = np.zeros((k, n_out), dtype=np.float32)
        for i in range(n_out):
            nz = np.flatnonzero(w[i])
            idx[: nz.size, i], wt[: nz.size, i] = nz, w[i, nz]
            idx[nz.size :, i] = nz[-1]
        hit = _TAPS[key] = (idx, wt)
    return hit


def resize_rgb_numpy(frame: npt.NDArray[np.uint8], h: int, w: int) -> npt.NDArray[np.uint8]:
    """Area resize of one (H, W, C) uint8 frame in NumPy alone, for machines without PyAV.

    Matches the PyAV (swscale) area filter that packing and the loaders use to within a
    rounding step per pixel (PSNR above 55 dB on camera images).
    """
    if frame.shape[0] == h and frame.shape[1] == w:
        return frame
    ri, rw = _taps(frame.shape[0], h)
    x = np.zeros((h, frame.shape[1], frame.shape[2]), dtype=np.float32)
    for k in range(ri.shape[0]):
        x += rw[k][:, None, None] * frame[ri[k]]
    ci, cw = _taps(frame.shape[1], w)
    y = np.zeros((h, w, frame.shape[2]), dtype=np.float32)
    for k in range(ci.shape[0]):
        y += cw[k][None, :, None] * x[:, ci[k]]
    return np.clip(np.rint(y), 0, 255).astype(np.uint8)


RESIZE_BACKENDS = ("auto", "pyav", "opencv", "numpy")


def resize_backend(backend: str = "auto") -> str:
    """The camera resize backend `backend` resolves to on this machine: "auto" is PyAV (the
    filter packing uses) when installed, else OpenCV's INTER_AREA, else NumPy."""
    if backend not in RESIZE_BACKENDS:
        raise ValueError(f"resize backend must be one of {RESIZE_BACKENDS}")
    if backend != "auto":
        return backend
    import importlib.util

    for name, mod in (("pyav", "av"), ("opencv", "cv2")):
        try:
            if importlib.util.find_spec(mod) is not None:
                __import__(mod)
                return name
        except ImportError:
            continue
    return "numpy"


def _resize_rgb(
    frame: npt.NDArray[np.uint8], h: int, w: int, backend: str = "pyav"
) -> npt.NDArray[np.uint8]:
    if frame.shape[0] == h and frame.shape[1] == w:
        return frame
    if backend == "numpy":
        return resize_rgb_numpy(frame, h, w)
    if backend == "opencv":
        import cv2

        out_cv = cv2.resize(np.ascontiguousarray(frame), (w, h), interpolation=cv2.INTER_AREA)
        return np.asarray(out_cv, dtype=np.uint8).reshape(h, w, frame.shape[2])
    try:
        import av
    except ImportError:  # NumPy only (for example a robot computer without FFmpeg)
        return resize_rgb_numpy(frame, h, w)
    fmt = "rgb24" if frame.shape[2] == 3 else "rgba"
    vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame), format=fmt)
    out = vf.reformat(width=w, height=h, interpolation=_AREA_FULL_CHROMA).to_ndarray()
    return np.asarray(out, dtype=np.uint8)


def _resize_nearest(frames: npt.NDArray[Any], h: int, w: int) -> npt.NDArray[Any]:
    sh, sw = frames.shape[-2], frames.shape[-1]
    if (sh, sw) == (h, w):
        return frames
    rows = np.minimum(((np.arange(h) + 0.5) * sh / h).astype(np.int64), sh - 1)
    cols = np.minimum(((np.arange(w) + 0.5) * sw / w).astype(np.int64), sw - 1)
    out: npt.NDArray[Any] = frames[..., rows[:, None], cols[None, :]]
    return out


def resize_frames(
    frames: npt.NDArray[Any],
    size: Any,
    mode: str = "stretch",
    kind: Any = StreamKind.CAMERA,
    backend: str = "pyav",
) -> npt.NDArray[Any]:
    """Resize image samples to `size` (height, width) by `mode`.

    Cameras are `(..., H, W, C)` uint8 and use an area filter; depth is `(..., H, W)` and uses
    nearest-neighbour, padding with 0 (integers) or NaN (floats).

    backend: the camera area filter: "pyav" (swscale, what packing and the loaders use; falls
        back to NumPy without PyAV), "opencv" (INTER_AREA, within about 70 dB PSNR of it),
        "numpy" (pure NumPy, within about 60 dB) or "auto" (see `resize_backend`).
    """
    if backend == "auto":
        backend = resize_backend()
    arr = np.asarray(frames)
    depth = StreamKind(getattr(kind, "value", kind)) is StreamKind.DEPTH
    hw = arr.shape[-2:] if depth else arr.shape[-3:-1]
    g = geometry((int(hw[0]), int(hw[1])), size, mode)
    if g.size == (int(hw[0]), int(hw[1])) and g.crop == (0, g.size[0], 0, g.size[1]):
        return arr
    top, bottom, left, right = g.crop
    lead = arr.shape[:-2] if depth else arr.shape[:-3]
    if depth:
        src = arr[..., top:bottom, left:right]
        scaled = _resize_nearest(src, *g.scaled)
        fill: Any = np.nan if arr.dtype.kind == "f" else 0
        out = np.full((*lead, *g.size), fill, dtype=arr.dtype)
        oy, ox = g.offset
        out[..., oy : oy + g.scaled[0], ox : ox + g.scaled[1]] = scaled
        return out
    src = arr[..., top:bottom, left:right, :]
    flat = src.reshape(-1, *src.shape[-3:])
    out = np.zeros((flat.shape[0], *g.size, arr.shape[-1]), dtype=np.uint8)
    oy, ox = g.offset
    for i, frame in enumerate(flat):
        out[i, oy : oy + g.scaled[0], ox : ox + g.scaled[1]] = _resize_rgb(
            frame, *g.scaled, backend
        )
    return out.reshape(*lead, *g.size, arr.shape[-1])


# -- adding and dropping renditions on a packed dataset ---------------------------------------


def list_renditions(root: str | Path) -> dict[str, dict[str, Any]]:
    """`{stream: {size key: {"shape", "mode"}}}` for a packed dataset."""
    from gripstream.versioning import _load

    m = _load(root)
    return {n: dict(s["renditions"]) for n, s in m["streams"].items() if s.get("renditions")}


def depth_plan(meta: dict[str, Any], pack: dict[str, Any]) -> Any:
    """How a depth rendition of a stream with footer `meta` is stored: like the stream."""
    from gripstream.format.writer import _DepthPlan

    if np.dtype(meta["dtype"]).kind in "iu":
        return _DepthPlan("int")  # "table" is chosen per chunk for values beyond 16 bits
    mode = "step" if pack.get("depth_resolution") is not None else "auto"
    invalid = str(meta.get("depth_invalid", "zero"))
    return _DepthPlan(mode, float(meta.get("depth_step", 1.0)), invalid)


def encode_chunk(
    frames: npt.NDArray[Any],
    kind: Any,
    codec: str,
    size: Any,
    mode: str,
    fps: float,
    *,
    crf: int = 23,
    min_psnr: float = 0.0,
    plan: Any = None,
    zstd_level: int = 9,
) -> bytes:
    """One rendition chunk from the full-resolution frames of one chunk, stored the way the
    full stream is (`codec`): video packets, FFV1 depth, or byte-shuffle zstd. `min_psnr`: see
    `gripstream.format.floor`; it counts against the resized frames."""
    from gripstream.format.codecs import encode_array

    small = resize_frames(frames, size, mode, kind)
    if codec == "zstd-shuffle":
        return encode_array(np.ascontiguousarray(small), zstd_level)
    if StreamKind(getattr(kind, "value", kind)) is StreamKind.DEPTH:
        from gripstream.depth import fits_uint16
        from gripstream.format.writer import _depth_chunk, _DepthPlan

        if plan is None or (plan.mode == "int" and not fits_uint16(small)):
            plan = _DepthPlan("table")
        data, _, _ = _depth_chunk(small, plan, fps)
        return data
    from gripstream.format.floor import encode_above
    from gripstream.format.writer import _even

    t, h, w, _ = small.shape
    coded = np.ascontiguousarray(_even(small, codec))
    return encode_above(coded, fps, codec, crf, t, min_psnr, (h, w)).data


def rendition_meta(
    meta: dict[str, Any], size: Any, mode: str, codec: str | None = None
) -> dict[str, Any]:
    """Footer fields of a rendition of a stream with footer `meta` (without its chunks), stored
    in `codec` (default: that of the stream)."""
    r: dict[str, Any] = {
        "shape": rendition_shape(meta["shape"], size),
        "mode": mode,
        "codec": codec or meta["codec"],
    }
    if meta["codec"] != "zstd-shuffle":
        r["container"] = "packets"
    for k in ("pix_fmt", "intra", "depth_unit", "depth_step", "depth_invalid"):
        if k in meta:
            r[k] = meta[k]
    return r


def _rewrite(
    root: Path,
    edit: Callable[[Any, int, str, dict[str, Any], Any], dict[str, Any] | None],
    progress: Callable[[int], None] | None,
) -> dict[str, Any]:
    """Rewrite every shard, copying each stream's stored segments and its renditions as
    `edit(dataset, position, stream, footer meta, shard writer)` returns them."""
    from gripstream.format.reader import GsxDataset
    from gripstream.format.shard import (
        FORMAT_VERSION,
        ShardFileWriter,
        read_footer,
        read_parts,
    )
    from gripstream.versioning import check_older_episode

    ds = GsxDataset(root, cache_bytes=256 * 1024 * 1024)
    if ds.remote:
        raise ValueError("renditions can only be changed on a local dataset")
    manifest = ds.manifest
    pos_of = {(int(e["shard"]), int(e["local"])): p for p, e in enumerate(manifest["episodes"])}
    done = 0
    for si, sh in enumerate(manifest["shards"]):
        path = root / sh["file"]
        footer = read_footer(path)
        tmp = path.with_name(path.name + ".tmp")
        writer = ShardFileWriter(tmp)
        try:
            new_eps = []
            for local, ep in enumerate(footer["episodes"]):
                pos = pos_of[(si, local)]
                check_older_episode(ds, pos)
                streams = {}
                ts_new: dict[tuple[int, int], list[int]] = {}  # shared segments stay shared
                for name, m in ep["streams"].items():
                    m = dict(m)
                    ts_key = (int(m["timestamps"][0]), int(m["timestamps"][1]))
                    if ts_key not in ts_new:
                        ts_new[ts_key] = list(writer.append(ds._pread(si, *ts_key)))
                    m["timestamps"] = ts_new[ts_key]
                    chunks = []
                    for off, ln, start, count in m.get("chunks", []):
                        data = ds._pread(si, off, ln)
                        new_off, new_len = writer.append(data, read_parts(m["kind"], m, data))
                        chunks.append([new_off, new_len, start, count])
                    if "chunks" in m:
                        m["chunks"] = chunks
                    m["renditions"] = edit(ds, pos, name, m, writer) or {}
                    if not m["renditions"]:
                        del m["renditions"]
                    streams[name] = m
                new_eps.append({**ep, "streams": streams})
                done += 1
                if progress:
                    progress(done)
            size = writer.close({**footer, "version": FORMAT_VERSION, "episodes": new_eps})
        except BaseException:
            if not writer.closed:
                writer.close({"version": FORMAT_VERSION, "episodes": []})
            tmp.unlink(missing_ok=True)
            raise
        os.replace(tmp, path)
        sh["bytes"] = size
        ds._drop_footer(si)
    manifest["total_bytes"] = int(sum(int(s["bytes"]) for s in manifest["shards"]))
    manifest["version"] = FORMAT_VERSION
    ds.close()
    return manifest


def _copy_renditions(
    ds: Any, si: int, m: dict[str, Any], writer: Any, skip: str | None
) -> dict[str, Any]:
    from gripstream.format.shard import read_parts

    out = {}
    for key, r in (m.get("renditions") or {}).items():
        if key == skip:
            continue
        r = dict(r)
        chunks = []
        for off, ln, start, count in r["chunks"]:
            data = ds._pread(si, off, ln)
            new_off, new_len = writer.append(data, read_parts(m["kind"], r, data))
            chunks.append([new_off, new_len, start, count])
        r["chunks"] = chunks
        out[key] = r
    return out


def _rendition_crfs(
    root: Path, names: Sequence[str], size: str, mode: str, run: Callable[..., Any]
) -> dict[str, int]:
    """The CRF a new rendition of each stream is encoded at: the pack's, or with a quality
    floor the one that suits the resized frames of the first episode."""
    from gripstream.format.floor import choose_crf, probe_starts
    from gripstream.format.reader import GsxDataset
    from gripstream.format.writer import _even

    ds = GsxDataset(root)
    pack = ds.manifest.get("pack", {})
    crf, floor = int(pack.get("crf", 23)), float(pack.get("min_psnr") or 0.0)
    codec = str(pack.get("codec", "h264"))
    out = dict.fromkeys(names, crf)
    for name in names if floor > 0 and ds.num_episodes else ():
        idx = ds._stream(0, name)
        if idx.kind is not StreamKind.CAMERA or not idx.chunks:
            continue
        gop = idx.chunks[0][3]
        small = [
            resize_frames(ds.read(0, name, a, a + gop), size, mode, idx.kind)
            for a in probe_starts(idx.length, gop)
        ]
        h, w = small[0].shape[1:3]
        coded = [np.ascontiguousarray(_even(c, codec)) for c in small]
        rate = float(ds.manifest["streams"][name].get("rate_hz") or 0.0) or 30.0
        size_hw = (int(h), int(w))
        out[name], _ = choose_crf(coded, rate, codec, crf, gop, floor, size_hw, run)
    ds.close()
    return out


def add_rendition(
    root: str | Path,
    size: Any,
    mode: str = "stretch",
    *,
    streams: Sequence[str] | None = None,
    workers: int | None = None,
    progress: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Store a `size` copy of every camera and depth stream (or `streams`) of a packed
    dataset. Full-resolution chunks are copied unchanged. Returns the new manifest."""
    from gripstream.format.shard import read_parts
    from gripstream.versioning import StreamHasher, _load, lineage_entry, write_manifest

    root = Path(root)
    key = size_key(size)
    _check_mode(mode)
    manifest0 = _load(root)
    meta = manifest0["streams"]
    names = [n for n in meta if StreamKind(meta[n]["kind"]) in IMAGE_KINDS]
    if streams is not None:
        unknown = [s for s in streams if s not in meta]
        if unknown:
            raise KeyError(f"unknown streams {unknown}")
        names = [n for n in names if n in streams]
    for n in names:
        have = (meta[n].get("renditions") or {}).get(key)
        if have is not None and have.get("mode") != mode:
            raise ValueError(f"{n} already has a {key} rendition in mode {have.get('mode')!r}")
    pack = manifest0.get("pack", {})
    min_psnr = float(pack.get("min_psnr") or 0.0)
    zstd_level = int(pack.get("zstd_level", 9))
    threads = workers or os.cpu_count() or 1
    pool = ThreadPoolExecutor(threads)
    crfs = _rendition_crfs(root, names, key, mode, pool.map)
    hashes: dict[int, dict[str, str]] = {}

    def edit(ds: Any, pos: int, name: str, m: dict[str, Any], writer: Any) -> dict[str, Any]:
        si = int(ds.manifest["episodes"][pos]["shard"])
        out = _copy_renditions(ds, si, m, writer, skip=key if name in names else None)
        if name not in names:
            return out
        ts = ds.timestamps(pos, name)
        fps = 1.0 / float(np.median(np.diff(ts))) if ts.size > 1 else 30.0
        plan = depth_plan(m, pack) if m["kind"] == StreamKind.DEPTH.value else None
        codec = str(m.get("codec", "zstd-shuffle"))
        if m["kind"] == StreamKind.CAMERA.value:  # not that of a copied video (`copy_video`)
            codec = str(pack.get("codec", codec))
        hasher = StreamHasher()
        chunks = []
        rmeta = rendition_meta(m, key, mode, codec)
        futs: deque[tuple[Future[bytes], int, int]] = deque()

        def store() -> None:
            fut, start, count = futs.popleft()
            data = fut.result()
            hasher.update(data)
            off, ln = writer.append(data, read_parts(m["kind"], rmeta, data))
            chunks.append([off, ln, start, count])

        for _, _, start, count in m["chunks"]:
            if len(futs) >= 2 * threads:  # decoded frames wait in memory
                store()
            frames = ds.read(pos, name, start, start + count)
            fut = pool.submit(
                encode_chunk,
                frames,
                m["kind"],
                codec,
                key,
                mode,
                fps,
                crf=crfs[name],
                min_psnr=min_psnr,
                plan=plan,
                zstd_level=zstd_level,
            )
            futs.append((fut, start, count))
        while futs:
            store()
        out[key] = {**rmeta, "chunks": chunks}
        hashes.setdefault(pos, {})[f"{name}@{key}"] = hasher.hexdigest()
        return out

    try:
        manifest = _rewrite(root, edit, progress)
    finally:
        pool.shutdown()
    for n in names:
        meta_n = manifest["streams"][n]
        r = dict(meta_n.get("renditions") or {})
        r[key] = {"shape": rendition_shape(meta_n["shape"], key), "mode": mode}
        if min_psnr and meta_n["kind"] == StreamKind.CAMERA.value:
            r[key]["crf"] = crfs[n]
        meta_n["renditions"] = r
    for pos, h in hashes.items():
        e = manifest["episodes"][pos]
        e["rendition_hashes"] = {**(e.get("rendition_hashes") or {}), **h}
    manifest.setdefault("lineage", []).append(
        lineage_entry("rendition", action="add", size=key, mode=mode, streams=names)
    )
    write_manifest(root, manifest)
    return manifest


def drop_rendition(
    root: str | Path,
    size: Any,
    *,
    streams: Sequence[str] | None = None,
    progress: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Remove the `size` rendition of every stream (or `streams`) from a packed dataset."""
    from gripstream.versioning import lineage_entry, write_manifest

    root = Path(root)
    key = size_key(size)

    def edit(ds: Any, pos: int, name: str, m: dict[str, Any], writer: Any) -> dict[str, Any]:
        si = int(ds.manifest["episodes"][pos]["shard"])
        drop = streams is None or name in streams
        return _copy_renditions(ds, si, m, writer, skip=key if drop else None)

    manifest = _rewrite(root, edit, progress)
    dropped = []
    for n, s in manifest["streams"].items():
        r = dict(s.get("renditions") or {})
        if key in r and (streams is None or n in streams):
            del r[key]
            dropped.append(n)
            if r:
                s["renditions"] = r
            else:
                s.pop("renditions", None)
    for e in manifest["episodes"]:
        rh = {
            k: v
            for k, v in (e.get("rendition_hashes") or {}).items()
            if not (k.endswith(f"@{key}") and k.rsplit("@", 1)[0] in dropped)
        }
        if rh:
            e["rendition_hashes"] = rh
        else:
            e.pop("rendition_hashes", None)
    manifest.setdefault("lineage", []).append(
        lineage_entry("rendition", action="drop", size=key, streams=dropped)
    )
    write_manifest(root, manifest)
    return manifest
