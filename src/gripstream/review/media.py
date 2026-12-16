"""Turn a packed camera or depth stream into an MP4 a browser can play.

H.264 and AV1 packets are remuxed into MP4 without re-encoding (a few ms per episode).
FFV1 (lossless) is not playable in browsers, so it is transcoded to H.264 once. Depth is
colour-mapped (turbo: near is blue, far is red, no depth is black) over a fixed range per
episode and transcoded the same way.
"""

from __future__ import annotations

import os
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.format.reader import GsxDataset
from gripstream.schema import StreamKind

REMUX_CODECS = {"h264": "h264", "av1": "av1"}


def camera_fps(ds: GsxDataset, ep: int, name: str) -> float:
    ts = ds.timestamps(ep, name)
    if ts.size >= 2:
        gap = float(np.median(np.diff(ts)))
        if gap > 0:
            return 1.0 / gap
    return float(ds.manifest["streams"].get(name, {}).get("rate_hz") or 30.0) or 30.0


def depth_display_range(ds: GsxDataset, ep: int, name: str) -> tuple[float, float]:
    """Colour scale of a depth stream in metres: 1st to 99th percentile over 8 frames."""
    from gripstream.depth import depth_in_metres, depth_range

    n = ds._stream(ep, name).length
    if n == 0:
        return 0.0, 1.0
    picks = np.unique(np.linspace(0, n - 1, min(n, 8)).round().astype(np.int64))
    frames = ds.read_indices(ep, name, picks)
    unit = ds.manifest["streams"].get(name, {}).get("depth_unit")
    return depth_range(depth_in_metres(frames, unit))


def tactile_display_range(ds: GsxDataset, ep: int, name: str) -> tuple[float, float]:
    """Value range for showing a tactile stream as 8-bit video (uint8 keeps 0..255)."""

    idx = ds._stream(ep, name)
    if np.dtype(idx.dtype) == np.uint8:
        return 0.0, 255.0
    n = idx.length
    if n == 0:
        return 0.0, 1.0
    picks = np.unique(np.linspace(0, n - 1, min(n, 8)).round().astype(np.int64))
    vals = ds.read_indices(ep, name, picks).astype(np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0, 1.0
    lo, hi = float(np.percentile(vals, 1)), float(np.percentile(vals, 99))
    return (lo, hi) if hi > lo else (lo, lo + 1.0)


def tactile_rgb(frames: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """(n, h, w[, c]) tactile frames of any dtype to (n, h, w, 3) uint8 for display."""

    if frames.ndim == 3:
        frames = frames[..., None]
    if frames.dtype != np.uint8 or (lo, hi) != (0.0, 255.0):
        scaled = (frames.astype(np.float32) - lo) * (255.0 / (hi - lo))
        frames = np.nan_to_num(scaled).clip(0, 255).astype(np.uint8)
    c = frames.shape[-1]
    if c == 1:
        frames = np.repeat(frames, 3, axis=-1)
    elif c == 2:
        frames = np.concatenate([frames, frames[..., :1]], axis=-1)
    elif c > 3:
        frames = frames[..., :3]
    return np.ascontiguousarray(frames)


def export_mp4(ds: GsxDataset, ep: int, name: str, out: Path) -> None:
    """Write episode `ep`, camera `name` to `out` as MP4 (moov first, so it streams).

    Frame i gets presentation time i / fps; the dashboard maps episode time to frame index
    through the stream's own timestamps, so jittery capture times still line up.
    """

    idx = ds._stream(ep, name)
    if idx.kind not in (StreamKind.CAMERA, StreamKind.DEPTH, StreamKind.TACTILE):
        raise ValueError(f"{name!r} is not a camera, depth or tactile stream")
    rate = Fraction(camera_fps(ds, ep, name)).limit_denominator(1000)
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(suffix=".mp4", dir=out.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        if (
            idx.kind is StreamKind.CAMERA
            and idx.container == "packets"
            and idx.codec in REMUX_CODECS
        ):
            _remux(ds, ep, name, tmp, rate)
        else:
            _transcode(ds, ep, name, tmp, rate)
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)


def _remux(ds: GsxDataset, ep: int, name: str, path: Path, rate: Fraction) -> None:
    import av

    from gripstream.video import split_packets

    idx = ds._stream(ep, name)
    h, w = idx.shape[0] + idx.shape[0] % 2, idx.shape[1] + idx.shape[1] % 2
    shard = int(ds.manifest["episodes"][ep]["shard"])
    tb = 1 / rate
    with av.open(str(path), "w", format="mp4", options={"movflags": "+faststart"}) as out:
        stream: Any = out.add_stream(REMUX_CODECS[idx.codec], rate=rate)
        stream.codec_context.width, stream.codec_context.height = w, h
        stream.codec_context.pix_fmt = "yuv420p"
        stream.time_base = tb
        n = 0
        first = True
        for off, ln, _, _ in idx.chunks:
            extradata, packets = split_packets(ds._pread(shard, off, ln))
            if first and extradata:
                stream.codec_context.extradata = extradata
            first = False
            for j, data in enumerate(packets):
                pkt = av.Packet(data)
                pkt.pts = pkt.dts = n
                pkt.time_base = tb
                pkt.stream = stream
                pkt.is_keyframe = j == 0  # every chunk starts on a keyframe, no B-frames
                out.mux(pkt)
                n += 1


def _transcode(ds: GsxDataset, ep: int, name: str, path: Path, rate: Fraction) -> None:
    import av

    idx = ds._stream(ep, name)
    h, w = idx.shape[0], idx.shape[1]
    depth = idx.kind is StreamKind.DEPTH
    tactile = idx.kind is StreamKind.TACTILE
    if tactile:
        t_lo, t_hi = tactile_display_range(ds, ep, name)
    if depth:
        from gripstream.depth import colorize, depth_in_metres

        lo, hi = depth_display_range(ds, ep, name)
        unit = ds.manifest["streams"].get(name, {}).get("depth_unit")
    with av.open(str(path), "w", format="mp4", options={"movflags": "+faststart"}) as out:
        stream: Any = out.add_stream("libx264", rate=rate)
        stream.codec_context.width, stream.codec_context.height = w + w % 2, h + h % 2
        stream.codec_context.pix_fmt = "yuv420p"
        stream.time_base = 1 / rate
        # Short GOP so scrubbing stays snappy; CRF 18 keeps lossless sources close to source.
        g = max(1, int(round(float(rate) / 2)))
        stream.codec_context.options = {"crf": "18", "preset": "veryfast", "g": str(g), "bf": "0"}
        step = 256
        for start in range(0, idx.length, step):
            frames = ds.read(ep, name, start, start + step)
            if depth:
                frames = colorize(depth_in_metres(frames, unit), lo, hi)
            elif tactile:
                frames = tactile_rgb(frames, t_lo, t_hi)
            if h % 2 or w % 2:
                frames = np.pad(frames, ((0, 0), (0, h % 2), (0, w % 2), (0, 0)), mode="edge")
            for i, fr in enumerate(frames):
                vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(fr), format="rgb24")
                vf.pts = start + i
                for pkt in stream.encode(vf):
                    out.mux(pkt)
        for pkt in stream.encode():
            out.mux(pkt)
