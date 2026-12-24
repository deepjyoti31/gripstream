"""Wrench, tactile and audio streams (format v5): codecs, timestamps and helpers.

- `wrench`: 6-axis force-torque, (T, 6) float, stored like state (byte-shuffle + zstd,
  bit-exact). Column names default to `WRENCH_NAMES`.
- `tactile`: image-like tactile sensors (GelSight, DIGIT, taxel grids), (T, H, W) or
  (T, H, W, C). Stored losslessly: FFV1 intra frames for uint8 with 1 or 3 channels and uint16
  with 1 channel (`tactile_pix_fmt`), byte-shuffle + zstd for anything else.
- `audio`: PCM samples, (T, channels), one timestamp per sample. int16 audio is stored as
  FLAC, bit-exact; `audio_codec="opus"` stores Opus instead (lossy, for sample rates Opus
  takes); other dtypes use byte-shuffle + zstd. A chunk holds about
  `AUDIO_CHUNK_SECONDS` of audio. Timestamps are stored as runs of evenly spaced samples
  (`timestamp_runs`): for audio at a steady rate that is a few numbers per episode instead of
  8 bytes per sample.

Everything here imports PyAV lazily.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import numpy as np
import numpy.typing as npt

__all__ = [
    "WRENCH_NAMES",
    "AUDIO_CHUNK_SECONDS",
    "OPUS_RATES",
    "OPUS_BITRATE",
    "STANDARD_AUDIO_RATES",
    "guess_sensor",
    "sensor_stream_name",
    "per_step_sensor",
    "stitch_windows",
    "unroll",
    "timestamp_runs",
    "run_times",
    "even_times",
    "tactile_pix_fmt",
    "encode_tactile",
    "tactile_frame",
    "audio_codec_for",
    "encode_audio",
    "decode_audio",
    "audio_rate",
    "pcm_from_bytes",
    "pcm_to_float",
]

WRENCH_NAMES = ["force.x", "force.y", "force.z", "torque.x", "torque.y", "torque.z"]
AUDIO_CHUNK_SECONDS = 1.0
OPUS_RATES = (8000, 12000, 16000, 24000, 48000)
OPUS_BITRATE = 96000  # bits per second per channel


# -- timestamps as runs ------------------------------------------------------------------------


def run_times(runs: npt.NDArray[np.float64], rate: float, n: int) -> npt.NDArray[np.float64]:
    """Expand runs `[[first sample, time of it], ...]` at `rate` Hz into n timestamps.

    Sample i of the run starting at sample s with time t0 is at `t0 + (i - s) / rate`; this
    exact expression is what `timestamp_runs` checks, so a round trip is bit-exact.
    """
    out = np.empty(n, dtype=np.float64)
    starts = [int(r[0]) for r in runs] + [n]
    for k in range(len(runs)):
        s, e = starts[k], starts[k + 1]
        out[s:e] = float(runs[k][1]) + np.arange(e - s, dtype=np.float64) / rate
    return out


def timestamp_runs(
    ts: npt.NDArray[np.float64], rate: float, max_runs: int | None = None
) -> npt.NDArray[np.float64] | None:
    """Split timestamps into runs of samples spaced exactly 1/rate apart (see `run_times`).

    Returns a (runs, 2) array, or None if that would take more than `max_runs` runs
    (default: one per 64 samples), in which case the timestamps are stored as they are.
    """
    n = ts.shape[0]
    if n == 0 or rate <= 0:
        return None
    limit = max_runs if max_runs is not None else max(1, n // 64)
    runs: list[tuple[float, float]] = []
    s = 0
    while s < n:
        # look ahead in growing windows: many short runs must not each read the whole rest
        e, width = s, 256
        while e < n:
            stop = min(n, e + width)
            guess = float(ts[s]) + np.arange(e - s, stop - s, dtype=np.float64) / rate
            bad = np.flatnonzero(guess != ts[e:stop])
            if bad.size:
                e += int(bad[0])
                break
            e, width = stop, width * 2
        runs.append((float(s), float(ts[s])))
        if len(runs) > limit:
            return None
        s = e
    return np.asarray(runs, dtype=np.float64)


def even_times(n: int, rate: float, t0: float = 0.0) -> npt.NDArray[np.float64]:
    """n timestamps from t0 at `rate` Hz, built exactly as `run_times` builds them."""
    return t0 + np.arange(n, dtype=np.float64) / rate


def unroll(
    data: npt.NDArray[Any], step_times: npt.NDArray[np.float64], step_period: float
) -> tuple[npt.NDArray[Any], npt.NDArray[np.float64]]:
    """(T, K, ...) readings, K per step, into (T * K, ...) samples spread over each step.

    Reading k of step i gets time `step_times[i] + k * step_period / K`. Used for sources that
    log a burst of fast readings per step (force-torque at 1 kHz in a 20 Hz RLDS step).
    """
    t, k = data.shape[0], data.shape[1]
    flat = data.reshape((t * k, *data.shape[2:]))
    offs = np.arange(k, dtype=np.float64) * (step_period / k)
    times = (step_times[:, None] + offs[None, :]).reshape(-1)
    return flat, times


# -- tactile --------------------------------------------------------------------------------


def tactile_pix_fmt(dtype: Any, shape: tuple[int, ...]) -> str | None:
    """FFV1 pixel format that stores tactile frames of this dtype and per-sample shape
    losslessly, or None (zstd)."""
    dt = np.dtype(dtype)
    if len(shape) == 2 or (len(shape) == 3 and shape[2] == 1):
        if dt == np.uint8:
            return "gray"
        if dt == np.uint16:
            return "gray16le"
        return None
    if len(shape) == 3 and shape[2] == 3 and dt == np.uint8:
        return "bgr0"
    return None


def encode_tactile(frames: npt.NDArray[Any], pix_fmt: str, fps: float) -> bytes:
    """(T, H, W[, C]) frames into one packet chunk of FFV1 keyframes (bit-exact)."""
    from gripstream.video import _av, pack_packets

    av = _av()
    t, h, w = frames.shape[:3]
    rate = Fraction(fps or 30.0).limit_denominator(1000)
    ctx = av.CodecContext.create("ffv1", "w")
    ctx.width, ctx.height, ctx.pix_fmt = w, h, pix_fmt
    ctx.time_base = 1 / rate
    ctx.framerate = rate
    ctx.options = {"g": "1", "level": "3"}
    packets: list[bytes] = []
    for i in range(t):
        img = np.ascontiguousarray(frames[i])
        if pix_fmt == "bgr0":
            vf = av.VideoFrame.from_ndarray(img, format="rgb24").reformat(format="bgr0")
        else:
            vf = av.VideoFrame.from_ndarray(img.reshape(h, w), format=pix_fmt)
        vf.pts = i
        packets.extend(bytes(p) for p in ctx.encode(vf))
    packets.extend(bytes(p) for p in ctx.encode(None))
    return pack_packets(bytes(ctx.extradata or b""), packets)


def tactile_frame(frame: Any, pix_fmt: str, shape: tuple[int, ...]) -> npt.NDArray[Any]:
    """One decoded tactile frame back in its stored shape."""
    h, w = shape[0], shape[1]
    if pix_fmt == "bgr0":
        rgb: npt.NDArray[Any] = frame.to_ndarray(format="rgb24")[:h, :w]
        return rgb
    arr: npt.NDArray[Any] = frame.to_ndarray()[:h, :w]
    return arr.reshape(shape)


# -- audio ----------------------------------------------------------------------------------


def _layout(channels: int) -> str:
    return {1: "mono", 2: "stereo"}.get(channels, f"{channels}c")


def audio_codec_for(dtype: Any, wanted: str, sample_rate: float) -> str:
    """The codec an audio stream gets: "flac", "opus" or "zstd-shuffle".

    wanted: "flac" (default: FLAC when the dtype allows it, else zstd), "opus" (lossy; needs an
    Opus sample rate) or "zstd".
    """
    dt = np.dtype(dtype)
    if wanted == "zstd":
        return "zstd-shuffle"
    if wanted == "opus":
        if int(round(sample_rate)) not in OPUS_RATES or dt.kind not in "fi":
            raise ValueError(
                f"Opus takes int16 or float audio at {OPUS_RATES} Hz, not {dt} at {sample_rate}"
            )
        return "opus"
    if wanted != "flac":
        raise ValueError(f"unknown audio codec {wanted!r}: use flac, opus or zstd")
    return "flac" if dt == np.dtype(np.int16) else "zstd-shuffle"


def encode_audio(samples: npt.NDArray[Any], sample_rate: float, codec: str) -> bytes | None:
    """(N, C) samples into one packet chunk; None when FLAC cannot store them exactly, so the
    caller falls back to zstd."""
    from gripstream.video import _av, pack_packets

    av = _av()
    n, ch = samples.shape
    sr = int(round(sample_rate))
    if codec == "flac":
        if samples.dtype != np.int16:
            return None
        fmt = "s16"
        ctx = av.CodecContext.create("flac", "w")
        x = samples
    else:  # opus
        fmt = "flt"
        ctx = av.CodecContext.create("libopus", "w")
        ctx.bit_rate = OPUS_BITRATE * ch
        x = samples.astype(np.float32) / 32768.0 if samples.dtype == np.int16 else samples
        x = x.astype(np.float32, copy=False)
    ctx.sample_rate = sr
    ctx.format = fmt
    ctx.layout = _layout(ch)
    try:
        ctx.open()
    except av.FFmpegError:
        if codec == "flac":
            return None  # a rate it does not have, above 1 MHz
        raise
    fs = ctx.frame_size or 1152
    packets: list[bytes] = []
    for i in range(0, n, fs):
        part = x[i : i + fs]
        if codec == "opus" and part.shape[0] < fs:  # Opus takes whole frames only
            part = np.concatenate([part, np.zeros((fs - part.shape[0], ch), part.dtype)])
        fr = av.AudioFrame.from_ndarray(
            np.ascontiguousarray(part).reshape(1, -1), format=fmt, layout=_layout(ch)
        )
        fr.sample_rate = sr
        fr.pts = i
        packets.extend(bytes(p) for p in ctx.encode(fr))
    packets.extend(bytes(p) for p in ctx.encode(None))
    blob = pack_packets(bytes(ctx.extradata or b""), packets)
    if codec == "flac":  # check the round trip; FLAC must be exact
        back = decode_audio(blob, codec, samples.dtype, ch, n, sr)
        if not np.array_equal(back, samples):
            return None
    return blob


def decode_audio(
    chunk: bytes, codec: str, dtype: Any, channels: int, count: int, sample_rate: float
) -> npt.NDArray[Any]:
    """One packet chunk back to (count, channels) samples in the stored dtype."""
    from gripstream.video import _av, split_packets

    av = _av()
    extradata, packets = split_packets(chunk)
    ctx = av.CodecContext.create("flac" if codec == "flac" else "libopus", "r")
    if extradata:
        ctx.extradata = extradata
    ctx.sample_rate = int(round(sample_rate))
    ctx.layout = _layout(channels)
    frames = []
    for p in packets:
        frames.extend(ctx.decode(av.Packet(p)))
    try:
        frames.extend(ctx.decode(None))
    except av.error.EOFError:
        pass
    sr = int(round(sample_rate))
    if codec == "opus" and frames and frames[0].sample_rate != sr:  # Opus decodes at 48 kHz
        res = av.AudioResampler(format="s16", layout=_layout(channels), rate=sr)
        out_frames = []
        for f in frames:
            f.pts = None
            out_frames.extend(res.resample(f))
        out_frames.extend(res.resample(None))
        frames = out_frames
    parts = [_interleaved(f.to_ndarray(), channels) for f in frames]
    raw = np.concatenate(parts) if parts else np.zeros((0, channels))
    out = raw[:count]
    if out.shape[0] < count:
        out = np.concatenate([out, np.zeros((count - out.shape[0], channels), out.dtype)])
    dt = np.dtype(dtype)
    if codec == "opus":
        f = out.astype(np.float32) / 32768.0 if out.dtype == np.int16 else out.astype(np.float32)
        if dt.kind == "f":
            return f.astype(dt)
        return np.clip(np.round(f * 32768.0), -32768, 32767).astype(dt)
    return out.astype(dt, copy=False)


def _interleaved(arr: npt.NDArray[Any], channels: int) -> npt.NDArray[Any]:
    """A decoded frame (packed (1, N*C) or planar (C, N)) as (N, C)."""
    if arr.shape[0] == 1 and channels > 1 and arr.shape[1] % channels == 0:
        return arr.reshape(-1, channels)
    if arr.shape[0] == channels:
        out: npt.NDArray[Any] = arr.T
        return out
    return arr.reshape(-1, channels)


def audio_rate(ts: npt.NDArray[np.float64]) -> float:
    """Sample rate from timestamps: the median gap, rounded to a whole Hz above 1 kHz."""
    if ts.shape[0] < 2:
        return 0.0
    gap = float(np.median(np.diff(ts)))
    if gap <= 0:
        return 0.0
    rate = 1.0 / gap
    return float(round(rate)) if rate > 1000 else rate


def same_rate(a: float | None, b: float | None) -> bool:
    """Whether two audio sample rates agree, give or take the 1% that a drifting clock or measuring
    a rate from timestamps can make. 0 and None, a rate nobody knows, agree with any."""
    return not a or not b or math.isclose(a, b, rel_tol=0.01)


class WindowResampler:
    """The last `n` samples at `rate` of audio that was recorded at `source_rate`.

    Each one is a weighted sum of the recorded samples around its time (a sinc under a Hann
    window). That is a low-pass filter too: tones that `rate` cannot hold disappear instead of
    coming back as lower ones. Nothing after the window's last sample is looked at.
    """

    ZEROS = 16  # zero crossings of the sinc on each side
    CUTOFF = 0.95  # of the filter, as a share of what the lower of the two rates can hold
    PHASES = 4096  # times between two recorded samples that are told apart

    def __init__(self, n: int, rate: float, source_rate: float) -> None:
        self._at = -(source_rate / rate) * np.arange(n - 1, -1, -1)  # 0: the last sample
        base, phase = np.divmod(np.round(self._at * self.PHASES).astype(np.int64), self.PHASES)
        used, self._phase = np.unique(phase, return_inverse=True)
        cut = min(1.0, rate / source_rate) * self.CUTOFF
        self._half = half = math.ceil(self.ZEROS / cut)
        away = used[:, None] / self.PHASES - np.arange(1 - half, half + 1)
        weights = np.sinc(cut * away) * np.cos(np.pi * away / (2 * half)) ** 2
        self._weights = (weights / weights.sum(axis=1, keepdims=True)).astype(np.float32)
        self._first = base - base[0]  # the first recorded sample each one is made of
        self.history = half - int(base[0])  # recorded samples a whole window is made of

    def __call__(
        self, x: npt.NDArray[np.float32]
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
        """`x` (T, channels) ends with the sample the window ends at, and has the `history`
        samples up to it, or as many as there are. Returns the window, and which of its samples
        are from before `x` starts (silence)."""
        t, n = x.shape[0], self._at.shape[0]
        before = np.repeat(x[:1], max(self.history - t, 0), axis=0)  # hold both ends
        held = np.concatenate([before, x[-self.history :], np.repeat(x[-1:], self._half, axis=0)])
        around = np.lib.stride_tricks.sliding_window_view(
            np.ascontiguousarray(held.T), self._weights.shape[1], axis=1
        )
        out = np.empty((n, x.shape[1]), dtype=np.float32)
        for a in range(0, n, 8192):  # all of a long window at once would take much memory
            part = slice(a, a + 8192)
            weights = self._weights[self._phase[part]]
            np.einsum("nk,cnk->nc", weights, around[:, self._first[part]], out=out[part])
        pad: npt.NDArray[np.bool_] = self._at < -(t - 1) - 1e-6
        out[pad] = 0
        return out, pad


def pcm_from_bytes(data: bytes, sample_format: str, channels: int) -> npt.NDArray[Any]:
    """Raw interleaved PCM bytes (`S16LE`, `S32LE`, `F32LE`, `U8`, ...) to (N, channels)."""
    fmt = sample_format.upper()
    dt = {
        "S16LE": "<i2",
        "S16BE": ">i2",
        "S32LE": "<i4",
        "S32BE": ">i4",
        "F32LE": "<f4",
        "F32BE": ">f4",
        "S8": "i1",
        "U8": "u1",
    }.get(fmt)
    if dt is None:
        raise ValueError(f"unsupported audio sample format {sample_format!r}")
    arr = np.frombuffer(data, dtype=dt)
    usable = (arr.shape[0] // channels) * channels
    return arr[:usable].reshape(-1, channels).astype(np.dtype(dt).newbyteorder("="))


def pcm_to_float(samples: npt.NDArray[Any]) -> npt.NDArray[np.float32]:
    """PCM samples as float32, with silence at 0.

    Integers are scaled by their full range to [-1, 1). Unsigned ones (`U8`, 8-bit WAV files)
    hold silence as the middle of theirs, which is taken off first. Floats stay as they are.
    """
    dt = samples.dtype
    if dt.kind not in "iu":
        return np.ascontiguousarray(samples, dtype=np.float32)
    half = 2.0 ** (8 * dt.itemsize - 1)
    exact: Any = np.float32 if dt.itemsize <= 2 else np.float64  # holds every such integer
    x: npt.NDArray[np.floating[Any]] = samples.astype(exact)
    if dt.kind == "u":
        x -= half
    x /= half
    return x.astype(np.float32, copy=False)


# -- per-step sources (RLDS, Zarr, HDF5) --------------------------------------------------

_TACTILE_HINTS = ("tactile", "gelsight", "digit", "taxel", "touch", "tac")
_WRENCH_HINTS = ("wrench", "force", "torque", "ft")
_AUDIO_HINTS = ("audio", "mic", "microphone", "sound")
STANDARD_AUDIO_RATES = (8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 96000)


def _tokens(key: str) -> list[str]:
    import re

    return [t for t in re.split(r"[^0-9a-z]+", key.lower()) if t]


def guess_sensor(key: str, sample_shape: tuple[int, ...], image: bool) -> Any:
    """The sensor kind a per-step feature looks like from its name and shape, or None.

    - tactile: an image (or an (H, W) / (H, W, C) array) named like tactile, gelsight, digit,
      taxel or touch
    - wrench: a 6-vector, or K 6-vectors per step, named like wrench, force, torque or ft
    - audio: a window of at least 256 samples per step, (N,) or (N, C), named like audio or
      mic
    """
    from gripstream.schema import StreamKind

    toks = _tokens(key)
    joined = "_".join(toks)

    def has(hints: tuple[str, ...]) -> bool:
        return any(h in toks for h in hints) or any(h in joined for h in hints if len(h) > 3)

    if has(_TACTILE_HINTS) and (
        image or (len(sample_shape) in (2, 3) and min(sample_shape[:2]) >= 4)
    ):
        if not has(_AUDIO_HINTS):
            return StreamKind.TACTILE
    if image:
        return None
    if has(_WRENCH_HINTS) and sample_shape[-1:] == (6,) and len(sample_shape) in (1, 2):
        return StreamKind.WRENCH
    if has(_AUDIO_HINTS) and len(sample_shape) in (1, 2) and sample_shape[0] >= 256:
        if len(sample_shape) == 1 or sample_shape[1] <= 8:
            return StreamKind.AUDIO
    return None


def sensor_stream_name(key: str, kind: Any) -> str:
    """`observation.<wrench|tactile|audio>.<key>` with the key's path flattened."""
    clean = ".".join(p for p in key.replace("/", ".").split(".") if p and p != "observation")
    return f"observation.{kind.value}.{clean}"


def stitch_windows(windows: npt.NDArray[Any]) -> tuple[npt.NDArray[Any], int]:
    """Per-step audio windows (T, N, C) as one track (M, C), and the hop between windows.

    Windows that overlap (each repeats the end of the one before, as with a sliding 1 s
    microphone buffer read at every step) are stitched where the samples match exactly;
    otherwise the windows are taken as back to back (hop N).
    """
    t, n = windows.shape[0], windows.shape[1]
    if t < 2:
        return windows.reshape(-1, *windows.shape[2:]), n
    hop = None
    probe = 64 if n > 128 else max(1, n // 2)
    for i in range(t - 1):
        a, b = windows[i], windows[i + 1]
        head = b[:probe]
        if not np.any(head):  # silence matches anywhere: look at another pair
            continue
        view = np.lib.stride_tricks.sliding_window_view(a, probe, axis=0)
        view = np.moveaxis(view, -1, 1) if a.ndim == 2 else view
        hits = np.flatnonzero(np.all((view == head).reshape(view.shape[0], -1), axis=1))
        for p in hits:
            if p > 0 and np.array_equal(a[p:], b[: n - p]):
                hop = int(p)
                break
        break
    if hop is not None and all(
        np.array_equal(windows[i][hop:], windows[i + 1][: n - hop]) for i in range(t - 1)
    ):
        tail = windows[1:, n - hop :].reshape(-1, *windows.shape[2:])
        return np.concatenate([windows[0], tail]), hop
    return windows.reshape(-1, *windows.shape[2:]), n


def per_step_sensor(
    kind: Any,
    data: npt.NDArray[Any],
    step_times: npt.NDArray[np.float64],
    step_period: float,
    sample_rate: float | None = None,
) -> tuple[npt.NDArray[Any], npt.NDArray[np.float64], dict[str, Any]]:
    """Turn one per-step feature into stream data, timestamps and metadata for its kind.

    - wrench: (T, 6) as is; (T, K, 6) is unrolled to K readings per step (`unroll`)
    - tactile: frames as they are
    - audio: per-step windows stitched into one track (`stitch_windows`); the sample rate is
      `sample_rate`, else the window length when it is a standard audio rate (1 s windows),
      else hop / step period. The last sample of the first window is at the first step's
      time. Returns {"sample_rate": rate} in the metadata.
    """
    from gripstream.schema import StreamKind

    if kind is StreamKind.WRENCH:
        arr = np.asarray(data)
        if arr.dtype.kind == "f":
            arr = arr.astype(np.float32, copy=False)
        if arr.ndim == 3:
            return (*unroll(arr, step_times, step_period), {})
        return arr, step_times.copy(), {}
    if kind is StreamKind.AUDIO:
        arr = np.asarray(data)
        if arr.ndim == 2:
            arr = arr[..., None]
        track, hop = stitch_windows(arr)
        n = arr.shape[1]
        if sample_rate is None:
            sample_rate = float(n) if n in STANDARD_AUDIO_RATES else hop / step_period
        t0 = float(step_times[0]) - (n - 1) / sample_rate if step_times.size else 0.0
        return track, even_times(track.shape[0], sample_rate, t0), {"sample_rate": sample_rate}
    return np.asarray(data), step_times.copy(), {}
