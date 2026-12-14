"""Video encode and decode helpers built on PyAV (FFmpeg)."""

from __future__ import annotations

import io
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

# codec name -> (encoder, pixel format, quality option)
CODECS: dict[str, tuple[str, str, str]] = {
    "h264": ("libx264", "yuv420p", "crf"),
    "av1": ("libsvtav1", "yuv420p", "crf"),
    "ffv1": ("ffv1", "bgr0", ""),  # lossless
}


def _av() -> Any:
    try:
        import av
    except ImportError as e:  # pragma: no cover
        raise ImportError("video support needs PyAV: pip install 'gripstream[video]'") from e
    return av


def encode_frames(
    frames: npt.NDArray[np.uint8],
    fps: float,
    codec: str = "h264",
    crf: int = 23,
    gop: int | None = None,
    container: str = "mp4",
) -> bytes:
    """Encode (T, H, W, 3) uint8 RGB frames into an in-memory video file.

    One keyframe every `gop` frames (default: all frames in one GOP). Frame i gets pts i, so
    decoders return frames in order without timestamp guessing.
    """
    av = _av()
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"expected (T, H, W, 3) frames, got {frames.shape}")
    if codec not in CODECS:
        raise ValueError(f"unknown codec {codec!r}; choose from {sorted(CODECS)}")
    encoder, pix_fmt, quality_opt = CODECS[codec]
    t, h, w, _ = frames.shape
    if pix_fmt == "yuv420p" and (h % 2 or w % 2):
        raise ValueError(f"{codec} needs even frame sizes, got {w}x{h}")
    buf = io.BytesIO()
    rate = Fraction(fps).limit_denominator(1000)
    fmt = "matroska" if codec == "ffv1" else container
    with av.open(buf, mode="w", format=fmt) as out:
        stream = out.add_stream(encoder, rate=rate)
        cctx = stream.codec_context
        cctx.width, cctx.height, cctx.pix_fmt = w, h, pix_fmt
        stream.time_base = Fraction(1, 1) / rate
        g = gop or max(t, 1)
        options: dict[str, str] = {}
        if quality_opt:
            options[quality_opt] = str(crf)
        if encoder == "libx264":
            options.update({"g": str(g), "keyint_min": str(g), "sc_threshold": "0", "bf": "0"})
            options["preset"] = "veryfast"
        elif encoder == "libsvtav1":
            options.update({"g": str(g), "preset": "10"})
        else:
            options["g"] = str(g)
        cctx.options = options
        for i in range(t):
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(frames[i]), format="rgb24")
            vf.pts = i
            for packet in stream.encode(vf):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return buf.getvalue()


def decode_frames(
    source: bytes | str | Path,
    start: int = 0,
    count: int | None = None,
    threads: int = 0,
) -> npt.NDArray[np.uint8]:
    """Decode frames [start, start + count) in order from a video file or bytes."""
    av = _av()
    src: Any = io.BytesIO(source) if isinstance(source, bytes) else str(source)
    out: list[npt.NDArray[np.uint8]] = []
    with av.open(src) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        if threads:
            stream.codec_context.thread_count = threads
        for i, frame in enumerate(container.decode(stream)):
            if i < start:
                continue
            if count is not None and len(out) >= count:
                break
            out.append(frame.to_ndarray(format="rgb24"))
    if not out:
        return np.zeros((0, 0, 0, 3), dtype=np.uint8)
    return np.stack(out)


def decode_time_range(
    path: str | Path, start_s: float, end_s: float | None, threads: int = 0
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.float64]]:
    """Decode frames with presentation time in [start_s, end_s) from a file, seeking first.

    Returns frames and their timestamps in seconds.
    """
    av = _av()
    frames: list[npt.NDArray[np.uint8]] = []
    times: list[float] = []
    eps = 1e-4
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        if threads:
            stream.codec_context.thread_count = threads
        tb = stream.time_base
        if start_s > 0:
            container.seek(int(start_s / tb), stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            ts = float(frame.pts * tb)
            if ts < start_s - eps:
                continue
            if end_s is not None and ts >= end_s - eps:
                break
            frames.append(frame.to_ndarray(format="rgb24"))
            times.append(ts)
    if not frames:
        return np.zeros((0, 0, 0, 3), dtype=np.uint8), np.zeros(0)
    return np.stack(frames), np.asarray(times, dtype=np.float64)


def psnr(a: npt.NDArray[np.uint8], b: npt.NDArray[np.uint8]) -> float:
    """Peak signal-to-noise ratio in dB between two uint8 arrays."""
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


def write_video_file(
    path: str | Path,
    frames: Sequence[npt.NDArray[np.uint8]] | npt.NDArray[np.uint8],
    fps: float,
    codec: str = "h264",
    crf: int = 23,
    gop: int | None = None,
) -> None:
    """Encode frames into a video file on disk (used by tests and exporters)."""
    Path(path).write_bytes(encode_frames(np.asarray(frames), fps, codec=codec, crf=crf, gop=gop))
