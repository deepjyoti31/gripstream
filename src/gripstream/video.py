"""Video encode and decode helpers built on PyAV (FFmpeg)."""

from __future__ import annotations

import collections
import io
import os
import struct
import threading
from collections.abc import Iterator, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.frames import FrameCountError, Frames

# codec name -> (encoder, pixel format, quality option)
CODECS: dict[str, tuple[str, str, str]] = {
    "h264": ("libx264", "yuv420p", "crf"),
    "av1": ("libsvtav1", "yuv420p", "crf"),
    "h265": ("libx265", "yuv420p", "crf"),
    "ffv1": ("ffv1", "bgr0", ""),  # lossless
}


# codec name -> decoders to try, in order
DECODERS: dict[str, tuple[str, ...]] = {
    "h264": ("h264",),
    "av1": ("libdav1d", "libaom-av1", "av1"),
    "h265": ("hevc",),
    "ffv1": ("ffv1",),
}

# codec name -> decoders that can use a hardware device (FFmpeg's native decoders own the
# hwaccels; libdav1d has none), tried before the software ones in DECODERS.
HW_DECODERS: dict[str, tuple[str, ...]] = {
    "h264": ("h264",),
    "h265": ("hevc",),
    "av1": ("av1",),
}

# swscale flags for colour conversion that gives the same pixels on every CPU: bilinear
# chroma with SWS_ACCURATE_RND | SWS_BITEXACT. The default flags let swscale pick SIMD code
# paths that round differently on x86 and ARM (YUV to RGB differed by 1 in some pixels on
# aarch64), which made packs of the same source video hash differently across machines.
BITEXACT_SWS = 0x2 | 0x40000 | 0x80000


def to_rgb(frame: Any) -> npt.NDArray[np.uint8]:
    """A decoded frame as (H, W, 3) uint8 RGB, bit-identical on x86 and ARM."""
    if frame.format.name == "rgb24":
        return frame.to_ndarray()  # type: ignore[no-any-return]
    untag_limited_range([frame])
    return frame.reformat(format="rgb24", interpolation=BITEXACT_SWS).to_ndarray()  # type: ignore[no-any-return]


def untag_limited_range(frames: Sequence[Any]) -> None:
    """Mark frames tagged limited range (dav1d tags every AV1 frame) as unspecified, which
    swscale also reads as limited range: the RGB pixels are identical, and the conversion
    takes its fast path (2x faster for 480x640 than with the tag)."""
    for f in frames:
        if getattr(f, "color_range", 0) == 1 and f.format.name != "cuda":
            f.color_range = 0


# The first PyAV release whose decoders can keep frames on a CUDA device (HWAccel
# is_hw_owned) and hand their planes to PyTorch through DLPack.
MIN_AV_FOR_CUDA = (19, 1)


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
        extra = _repeatable_params(encoder, w)
        if extra:
            options[f"{encoder[3:]}-params"] = extra
        cctx.options = options
        for i in range(t):
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(frames[i]), format="rgb24")
            vf.pts = i
            for packet in stream.encode(vf):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return buf.getvalue()


class _FrameBuffer:
    """Collects decoded frames into one preallocated array.

    Stacking a list of frames at the end holds two copies of every frame at the peak; writing
    each frame into its slot keeps one. `expected` sizes the array; it grows if more arrive.
    """

    def __init__(self, expected: int | None) -> None:
        self.expected = max(1, expected or 64)
        self.arr: npt.NDArray[np.uint8] | None = None
        self.n = 0

    def append(self, frame: npt.NDArray[np.uint8]) -> None:
        if self.arr is None:
            self.arr = np.empty((self.expected, *frame.shape), dtype=np.uint8)
        elif self.n == self.arr.shape[0]:
            grown = np.empty((max(self.n + 8, self.n * 5 // 4), *frame.shape), dtype=np.uint8)
            grown[: self.n] = self.arr
            self.arr = grown
        self.arr[self.n] = frame
        self.n += 1

    def __len__(self) -> int:
        return self.n

    def result(self) -> npt.NDArray[np.uint8]:
        if self.arr is None:
            return np.zeros((0, 0, 0, 3), dtype=np.uint8)
        if self.n == self.arr.shape[0]:
            return self.arr
        return self.arr[: self.n].copy() if self.n < self.arr.shape[0] // 2 else self.arr[: self.n]


def decode_frames(
    source: bytes | str | Path,
    start: int = 0,
    count: int | None = None,
    threads: int = 0,
) -> npt.NDArray[np.uint8]:
    """Decode frames [start, start + count) in order from a video file or bytes."""
    av = _av()
    src: Any = io.BytesIO(source) if isinstance(source, bytes) else str(source)
    out = _FrameBuffer(count)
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
            out.append(to_rgb(frame))
    return out.result()


_EPS_S = 1e-4  # tolerance on presentation times in seconds
ONE_THREAD_PIXELS = 256 * 256  # frames up to this size decode fastest on a single thread


def _frames_between(
    path: str | Path, start_s: float, end_s: float | None, threads: int = 0
) -> Iterator[tuple[Any, float]]:
    """(decoded frame, time in seconds) of the frames in [start_s, end_s), seeking first."""
    av = _av()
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
            if ts < start_s - _EPS_S:
                continue
            if end_s is not None and ts >= end_s - _EPS_S:
                break
            yield frame, ts


class VideoFrames(Frames):
    """The frames of a video file in [start_s, end_s), decoded in windows: the frames, in the
    same RGB, that `decode_time_range` gives.

    count: how many there are, if known. A file may then hold up to `slack` frames more, which
        are left out, or fewer, for which the last one is repeated. By default they are counted
        from the file's packets, without decoding.

    Reading raises `FrameCountError` if the file decodes to another number of frames.
    """

    def __init__(
        self,
        path: str | Path,
        start_s: float = 0.0,
        end_s: float | None = None,
        count: int | None = None,
        slack: int = 0,
    ) -> None:
        self.path = Path(path)
        self.start_s = start_s
        self.end_s = end_s
        self.slack = slack
        self._lock = threading.Lock()
        self._times: tuple[npt.NDArray[np.int64], Fraction] | None = None
        with _av().open(str(path)) as container:
            ctx = container.streams.video[0].codec_context
            h, w = int(ctx.height), int(ctx.width)
        super().__init__((len(self._pts()[0]) if count is None else count, h, w, 3), np.uint8)
        self._threads = 1 if h * w <= ONE_THREAD_PIXELS else 0  # 0: FFmpeg decides

    def _pts(self) -> tuple[npt.NDArray[np.int64], Fraction]:
        """Presentation time of every frame, in order, and the unit in seconds."""
        with self._lock:
            if self._times is not None:
                return self._times
            found: list[int] = []
            with _av().open(str(self.path)) as container:
                stream = container.streams.video[0]
                tb = stream.time_base
                if self.start_s > 0:
                    at = int(self.start_s / tb)
                    container.seek(at, stream=stream, backward=True, any_frame=False)
                for packet in container.demux(stream):
                    if packet.pts is None or getattr(packet, "is_discard", False):
                        continue
                    ts = float(packet.pts * tb)
                    if self.end_s is not None and ts >= self.end_s - _EPS_S:
                        # later frames can still come before the end: packets are in decoding order
                        if packet.dts is not None and float(packet.dts * tb) >= self.end_s:
                            break
                        continue
                    if ts >= self.start_s - _EPS_S:
                        found.append(int(packet.pts))
            self._times = (np.sort(np.asarray(found, dtype=np.int64)), Fraction(tb))
            return self._times

    @property
    def times(self) -> npt.NDArray[np.float64]:
        """Presentation time of every frame in seconds."""
        pts, tb = self._pts()
        return np.asarray([float(int(p) * tb) for p in pts], dtype=np.float64)

    def windows(self, size: int) -> Iterator[npt.NDArray[Any]]:
        total, shape = len(self), self.shape[1:]
        # `room` holds the window being filled, and lets go of it when it is handed out
        room: list[npt.NDArray[np.uint8]] = []
        got = 0
        for frame, _ in _frames_between(self.path, self.start_s, self.end_s, self._threads):
            got += 1
            if got > total:
                if got > total + self.slack:
                    raise FrameCountError(f"{self.path}: more than the {total} frames expected")
                continue
            if not room:
                room.append(np.empty((min(size, total - got + 1), *shape), dtype=np.uint8))
            at = (got - 1) % size
            rgb = to_rgb(frame)
            if rgb.shape != shape:
                raise FrameCountError(f"{self.path}: a frame of {rgb.shape}, not {shape}")
            room[0][at] = rgb
            if at + 1 == len(room[0]):
                yield room.pop()
        if got >= total:
            return
        if got == 0 or total - got > self.slack:
            raise FrameCountError(f"{self.path}: decoded {got} frames, expected {total}")
        for k in range(got, total):  # repeat the last frame, `rgb`
            if not room:
                room.append(np.empty((min(size, total - k), *shape), dtype=np.uint8))
            room[0][k % size] = rgb
            if k % size + 1 == len(room[0]):
                yield room.pop()

    def read(self, start: int, stop: int) -> npt.NDArray[Any]:
        out = np.empty((stop - start, *self.shape[1:]), dtype=np.uint8)
        if start == stop:
            return out
        pts, tb = self._pts()
        want = pts[np.minimum(np.arange(start, stop), len(pts) - 1)] if len(pts) else pts
        got = 0
        with _av().open(str(self.path)) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1  # callers read several parts at once
            if len(want) and int(want[0]) > 0:
                container.seek(int(want[0]), stream=stream, backward=True, any_frame=False)
            for frame in container.decode(stream) if len(want) else ():
                if frame.pts is None or frame.pts < want[got]:
                    continue
                if frame.pts != want[got]:
                    break  # not the frames the packets promised
                rgb = to_rgb(frame)
                while got < len(want) and want[got] == frame.pts:
                    out[got] = rgb
                    got += 1
                if got == len(want):
                    return out
        # Seeking did not lead there: go through the frames from the start.
        at = 0
        for window in self.windows(32):
            a, b = max(start, at), min(stop, at + len(window))
            if a < b:
                out[a - start : b - start] = window[a - at : b - at]
            at += len(window)
            if at >= stop:
                break
        return out


def decode_time_range(
    path: str | Path,
    start_s: float,
    end_s: float | None,
    threads: int = 0,
    expected: int | None = None,
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.float64]]:
    """Decode frames with presentation time in [start_s, end_s) from a file, seeking first.

    Returns frames and their timestamps in seconds. `expected` (frame count) lets the output
    array be allocated once, which halves peak memory for long episodes.
    """
    frames = _FrameBuffer(expected)
    times: list[float] = []
    for frame, ts in _frames_between(path, start_s, end_s, threads):
        frames.append(to_rgb(frame))
        times.append(ts)
    if not len(frames):
        return np.zeros((0, 0, 0, 3), dtype=np.uint8), np.zeros(0)
    return frames.result(), np.asarray(times, dtype=np.float64)


def psnr(a: npt.NDArray[np.uint8], b: npt.NDArray[np.uint8]) -> float:
    """Peak signal-to-noise ratio in dB between two uint8 arrays (summed in blocks, so whole
    episodes of frames need little extra memory)."""
    fa = np.asarray(a).reshape(-1)
    fb = np.asarray(b).reshape(-1)
    if fa.shape != fb.shape:
        raise ValueError(f"shapes differ: {np.shape(a)} and {np.shape(b)}")
    if fa.size == 0:
        return float("inf")
    total = 0
    block = 1 << 24
    for i in range(0, fa.size, block):
        d = fa[i : i + block].astype(np.int32) - fb[i : i + block].astype(np.int32)
        total += int(np.square(d, dtype=np.int64).sum())
    mse = total / fa.size
    return float("inf") if mse == 0 else float(10 * np.log10(255.0**2 / mse))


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


# -- raw packet chunks (format v1) ------------------------------------------------------------
#
# A packet chunk is the encoded bitstream of one GOP without any container:
#     u32 extradata length | extradata | u32 packet count | u32 packet sizes[count] | packets
# Opening an MP4 per chunk costs about 1 ms of demuxer and decoder setup, which dominated
# random reads of small frames; packets go straight into a long-lived decoder instead.

_U32 = struct.Struct("<I")


# Decoder options by FFmpeg decoder name. dav1d with one frame in flight decodes 30 to 40
# percent faster single-threaded (no frame-threading bookkeeping), as loader workers run it.
DECODER_OPTIONS: dict[str, dict[str, str]] = {"libdav1d": {"max_frame_delay": "1"}}

# SVT-AV1 speed preset: 8 is about 3x slower per core than x264 veryfast and 2x smaller at
# the same PSNR on ALOHA cameras (lower presets are smaller still but much slower).
SVT_PRESET = 8


def _repeatable_params(encoder: str, width: int) -> str:
    """Extra x264 or x265 parameters with which the same frames encode to the same bytes every
    time, or "" where none are needed.

    x264: with AVX-512, its macroblock tree reads past the end of the last row unless the
    width is a multiple of 128 pixels. "cpu-independent" replaces that code by plain C, at no
    measurable cost, and makes the bytes the same with every x86 instruction set.

    x265: when a frame is one coding tree unit wide (up to 64 pixels), two corners of the
    reference frame's border stay unset, and motion search reads them. Units of 16 pixels
    avoid that; a width of 16 is still one unit and gets intra frames only. At 48 pixels or
    less, its cutree also writes past the end of a buffer, which could crash the process.
    """
    if encoder == "libx264":
        return "cpu-independent=1"
    if encoder == "libx265" and width <= 64:
        if width <= 16:
            return "ctu=16:cutree=0:keyint=1:min-keyint=1"
        return "ctu=16:cutree=0" if width <= 48 else "ctu=16"
    return ""


def _options(encoder: str, crf: int, gop: int, threads: int, width: int) -> dict[str, str]:
    options: dict[str, str] = {"g": str(gop)}
    extra = _repeatable_params(encoder, width)
    if threads:
        options["threads"] = str(threads)
    if encoder == "libx264":
        options.update({"crf": str(crf), "keyint_min": str(gop), "sc_threshold": "0", "bf": "0"})
        options.update({"preset": "veryfast", "x264-params": extra})
    elif encoder == "libsvtav1":
        os.environ.setdefault("SVT_LOG", "1")  # errors only: no banner per encoded chunk
        options.update({"crf": str(crf), "preset": str(SVT_PRESET)})
        if threads:
            options["svtav1-params"] = f"lp={threads}"
    elif encoder == "libx265":
        options.update({"crf": str(crf), "preset": "veryfast"})
        params = f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes=0:log-level=error"
        if threads:
            # No thread pool for one thread: with several encoders in a process, as the shard
            # writer runs them, x265's pools now and then hang or crash (often on ARM). The
            # chunks are encoded in parallel anyway.
            params += f":pools={threads if threads > 1 else 'none'}"
        options["x265-params"] = params + (f":{extra}" if extra else "")
    return options


def encode_packets(
    frames: npt.NDArray[np.uint8],
    fps: float,
    codec: str = "h264",
    crf: int = 23,
    gop: int = 0,
    threads: int = 0,
) -> bytes:
    """Encode (T, H, W, 3) uint8 RGB frames into one packet chunk (see above).

    `threads` = 0 lets the encoder choose; the shard writer passes 1 and runs chunks in
    parallel instead.
    """
    av = _av()
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"expected (T, H, W, 3) frames, got {frames.shape}")
    if codec not in CODECS:
        raise ValueError(f"unknown codec {codec!r}; choose from {sorted(CODECS)}")
    encoder, pix_fmt, _ = CODECS[codec]
    t, h, w, _ = frames.shape
    if pix_fmt == "yuv420p" and (h % 2 or w % 2):
        raise ValueError(f"{codec} needs even frame sizes, got {w}x{h}")
    rate = Fraction(fps).limit_denominator(1000)
    ctx = av.CodecContext.create(encoder, "w")
    ctx.width, ctx.height, ctx.pix_fmt = w, h, pix_fmt
    ctx.time_base = 1 / rate
    ctx.framerate = rate
    ctx.options = _options(encoder, crf, gop or max(t, 1), threads, w)
    packets: list[bytes] = []
    for i in range(t):
        # wrapped, not copied: the conversion below makes the encoder's own frame
        vf = av.VideoFrame.from_numpy_buffer(np.ascontiguousarray(frames[i]), format="rgb24")
        vf = vf.reformat(format=pix_fmt, interpolation=BITEXACT_SWS)
        vf.pts = i
        packets.extend(bytes(p) for p in ctx.encode(vf))
    packets.extend(bytes(p) for p in ctx.encode(None))
    return pack_packets(bytes(ctx.extradata or b""), packets)


def pack_packets(extradata: bytes, packets: Sequence[bytes]) -> bytes:
    """Lay out one packet chunk (see above) from extradata and encoded packets."""
    parts = [_U32.pack(len(extradata)), extradata, _U32.pack(len(packets))]
    parts.append(struct.pack(f"<{len(packets)}I", *(len(p) for p in packets)))
    parts.extend(packets)
    return b"".join(parts)


def encode_gray16_packets(frames: npt.NDArray[np.uint16], fps: float, threads: int = 0) -> bytes:
    """Encode (T, H, W) uint16 images (depth) losslessly into one packet chunk.

    FFV1 level 3 with 16-bit grayscale; every frame is a keyframe, so any frame decodes from
    its own packet. Round trips are bit-exact.
    """
    av = _av()
    if frames.ndim != 3 or frames.dtype != np.uint16:
        raise ValueError(f"expected (T, H, W) uint16 frames, got {frames.shape} {frames.dtype}")
    t, h, w = frames.shape
    rate = Fraction(fps).limit_denominator(1000)
    ctx = av.CodecContext.create("ffv1", "w")
    ctx.width, ctx.height, ctx.pix_fmt = w, h, "gray16le"
    ctx.time_base = 1 / rate
    ctx.framerate = rate
    options = {"g": "1", "level": "3"}
    if threads:
        options["threads"] = str(threads)
    ctx.options = options
    packets: list[bytes] = []
    for i in range(t):
        vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(frames[i]), format="gray16le")
        vf.pts = i
        packets.extend(bytes(p) for p in ctx.encode(vf))
    packets.extend(bytes(p) for p in ctx.encode(None))
    extradata = bytes(ctx.extradata or b"")
    parts = [_U32.pack(len(extradata)), extradata, _U32.pack(len(packets))]
    parts.append(struct.pack(f"<{len(packets)}I", *(len(p) for p in packets)))
    parts.extend(packets)
    return b"".join(parts)


def split_packets(chunk: bytes) -> tuple[bytes, list[bytes]]:
    """Inverse of the packet chunk layout: (extradata, packets)."""
    (n_extra,) = _U32.unpack_from(chunk, 0)
    pos = 4
    extradata = chunk[pos : pos + n_extra]
    pos += n_extra
    (count,) = _U32.unpack_from(chunk, pos)
    pos += 4
    sizes = struct.unpack_from(f"<{count}I", chunk, pos)
    pos += 4 * count
    packets = []
    for s in sizes:
        packets.append(chunk[pos : pos + s])
        pos += s
    return extradata, packets


def cuda_decode_support() -> str | None:
    """None if PyAV can decode into CUDA memory here, else the reason it cannot.

    Needs PyAV >= 19.1 (its binary wheels bundle FFmpeg with NVDEC support) and an FFmpeg
    with the "cuda" hardware device type. Whether a GPU and driver are present is only known
    once a decoder opens; `PacketDecoder` falls back to software decoding then.
    """
    try:
        av = _av()
    except ImportError as e:
        return str(e)
    parts = []
    for p in str(av.__version__).split(".")[:2]:
        digits = "".join(c for c in p if c.isdigit())
        parts.append(int(digits or 0))
    if tuple(parts) < MIN_AV_FOR_CUDA:
        need = ".".join(map(str, MIN_AV_FOR_CUDA))
        return f"PyAV {av.__version__} is too old for CUDA decoding; pip install 'av>={need}'"
    from av.codec.hwaccel import hwdevices_available

    if "cuda" not in hwdevices_available():
        return "this FFmpeg build has no CUDA hardware decoding"
    return None


class PacketDecoder:
    """Decodes packet chunks with one long-lived decoder per codec, per thread.

    Decoding is single-threaded by default: loader workers already run in parallel, and frame
    threads would add latency to every random read.

    hw_device: "cuda" or "cuda:N" decodes with NVDEC and leaves frames in GPU memory (format
    "cuda", NV12 planes exported with DLPack). If the GPU cannot decode a stream (FFV1, AV1
    on GPUs older than Ampere, frames below NVDEC's minimum size) or no GPU is usable, that
    codec and size fall back to the software decoder and frames come back in system memory;
    `hw_fallbacks` says which fell back and why.
    """

    def __init__(self, threads: int = 1, hw_device: str | None = None) -> None:
        self.threads = threads
        self.hw_device = hw_device
        self.hw_fallbacks: dict[str, str] = {}
        self._local = threading.local()

    def _hwaccel(self) -> Any:
        from av.codec.hwaccel import HWAccel

        assert self.hw_device is not None
        kind, _, index = self.hw_device.partition(":")
        if kind != "cuda":
            raise ValueError(f"only CUDA hardware decoding is supported, got {self.hw_device!r}")
        return HWAccel(
            "cuda",
            device=index or "0",
            allow_software_fallback=False,
            is_hw_owned=True,  # frames stay on the GPU; PyAV uses the primary CUDA context
        )

    def _open(self, name: str, extradata: bytes, size: tuple[int, int], hw: bool) -> Any:
        av = _av()
        ctx = av.CodecContext.create(name, "r", hwaccel=self._hwaccel()) if hw else None
        if ctx is not None and not getattr(ctx, "is_hwaccel", False):
            raise RuntimeError(f"decoder {name} has no CUDA support")
        if ctx is None:
            ctx = av.CodecContext.create(name, "r")
            ctx.options = dict(DECODER_OPTIONS.get(name, {}))
        if extradata:
            ctx.extradata = extradata
        ctx.height, ctx.width = size  # FFV1 needs these to open
        ctx.thread_count = self.threads
        ctx.open()
        return ctx

    def _context(self, codec: str, extradata: bytes, size: tuple[int, int]) -> Any:
        cache: dict[tuple[Any, ...], Any] = self._local.__dict__.setdefault("ctx", {})
        key = (codec, extradata, size)
        ctx = cache.get(key)
        if ctx is None:
            err: Exception | None = None
            attempts: list[tuple[str, bool]] = []
            label = _hw_label(codec, size)
            if self.hw_device is not None and label not in self.hw_fallbacks:
                why = cuda_decode_support()
                if why is None:
                    attempts += [(name, True) for name in HW_DECODERS.get(codec, ())]
                if why is not None or not attempts:
                    self.hw_fallbacks[label] = why or f"no CUDA decoder for {codec}"
            attempts += [(name, False) for name in DECODERS.get(codec, (codec,))]
            for name, hw in attempts:
                try:
                    ctx = self._open(name, extradata, size, hw)
                    break
                except Exception as e:  # noqa: BLE001  decoder or device missing here
                    ctx, err = None, e
                    if hw:
                        self.hw_fallbacks.setdefault(label, f"{type(e).__name__}: {e}")
            if ctx is None:
                raise RuntimeError(f"no working {codec} decoder in this FFmpeg build") from err
            cache[key] = ctx
        return ctx

    def decode(
        self, chunk: bytes, codec: str, size: tuple[int, int], count: int | None = None
    ) -> list[Any]:
        """Decode the first `count` frames (default all) of a chunk; returns av.VideoFrame.

        `size` is the coded (height, width), padded to even sizes for 4:2:0 codecs.
        """
        av = _av()
        extradata, packets = split_packets(chunk)
        ctx = self._context(codec, extradata, size)
        frames: list[Any] = []
        try:
            for p in packets:
                frames.extend(ctx.decode(av.Packet(p)))
                if count is not None and len(frames) >= count:
                    break
            else:
                frames.extend(ctx.decode(None))
        except Exception as e:
            if not getattr(ctx, "is_hwaccel", False):
                raise
            # The device refused this stream (size or profile it cannot decode): decode it in
            # software from now on.
            self.hw_fallbacks[_hw_label(codec, size)] = f"{type(e).__name__}: {e}"
            self._local.__dict__["ctx"].pop((codec, extradata, size), None)
            return self.decode(chunk, codec, size, count)
        finally:
            ctx.flush_buffers()
        untag_limited_range(frames)
        return frames if count is None else frames[:count]

    def decode_keyframes(
        self, codec: str, extradata: bytes, size: tuple[int, int], packets: list[bytes]
    ) -> list[Any]:
        """Decode packets that are each a keyframe (all-intra chunks), one frame per packet."""
        av = _av()
        ctx = self._context(codec, extradata, size)
        frames: list[Any] = []
        try:
            for i, data in enumerate(packets):
                got = list(ctx.decode(av.Packet(data)))
                if not got:
                    got = list(ctx.decode(None))
                    ctx.flush_buffers()
                if len(got) != 1:
                    raise RuntimeError(f"packet {i} decoded to {len(got)} frames, expected 1")
                frames.append(got[0])
        finally:
            ctx.flush_buffers()
        untag_limited_range(frames)
        return frames


class ChunkCursor:
    """Decodes one packet chunk forward only, on its own decoder, keeping the last `keep`
    frames.

    Reading frames of a chunk in increasing order costs one decode per frame, and the
    decoder state is all the memory a chunk in progress holds (no decoded GOP in a cache), so
    many chunks can be open at once: that is what `shuffle="interleave"` reads with. `frame(k)`
    returns None when frame `k` is behind the kept window (the caller decodes it another way).
    """

    def __init__(
        self, chunk: bytes, codec: str, size: tuple[int, int], keep: int = 2, threads: int = 1
    ) -> None:
        av = _av()
        extradata, self._packets = split_packets(chunk)
        err: Exception | None = None
        self._ctx: Any = None
        for name in DECODERS.get(codec, (codec,)):
            try:
                ctx = av.CodecContext.create(name, "r")
                ctx.options = dict(DECODER_OPTIONS.get(name, {}))
                if extradata:
                    ctx.extradata = extradata
                ctx.height, ctx.width = size
                ctx.thread_count = threads
                ctx.open()
                self._ctx = ctx
                break
            except Exception as e:  # noqa: BLE001  decoder missing in this FFmpeg build
                err = e
        if self._ctx is None:
            raise RuntimeError(f"no working {codec} decoder in this FFmpeg build") from err
        self.count = len(self._packets)
        self.keep = max(1, keep)
        self._next_packet = 0
        self._frames: collections.deque[Any] = collections.deque()
        self._decoded = 0  # frames decoded so far; the kept ones end at this index
        self.nbytes = 0

    @property
    def first_kept(self) -> int:
        return self._decoded - len(self._frames)

    def can_serve(self, k: int) -> bool:
        return k >= self.first_kept

    def frame(self, k: int) -> Any:
        """Frame `k` (0-based within the chunk) as an av.VideoFrame, or None if it is behind
        the kept window."""
        if k < self.first_kept or k >= self.count:
            return None
        av = _av()
        while self._decoded <= k:
            if self._next_packet < self.count:
                got = self._ctx.decode(av.Packet(self._packets[self._next_packet]))
                self._next_packet += 1
            else:
                got = self._ctx.decode(None)
                if not got:
                    return None
            untag_limited_range(got)
            for f in got:
                self._frames.append(f)
                self._decoded += 1
            while len(self._frames) > self.keep and self.first_kept < k:
                self._frames.popleft()
        return self._frames[k - self.first_kept]

    def close(self) -> None:
        self._frames.clear()
        self._ctx = None
        self._packets = []


def _hw_label(codec: str, size: tuple[int, int]) -> str:
    return f"{codec} {size[1]}x{size[0]}"
