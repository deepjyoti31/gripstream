"""Hardware video on NVIDIA Jetson: NVENC encode and NVDEC decode through GStreamer.

Jetson boards encode and decode video on their own engines, reached through NVIDIA's
GStreamer plugins (`nvv4l2h264enc`, `nvv4l2h265enc`, `nvv4l2decoder`) rather than the desktop
CUDA path of `PacketDecoder(hw_device="cuda")`. gripstream runs `gst-launch-1.0` from the
board's JetPack install as a child process: raw I420 frames go in on stdin and an H.264 or
H.265 byte stream comes out on stdout (or the other way round to decode). That keeps the
uv-managed Python free of GStreamer bindings, which JetPack 5 only has for its system Python.

    from gripstream.hwvideo import HwEncoder, resolve_encoder

    resolve_encoder("auto", "h264")      # "jetson" on a board with NVENC, else "cpu"
    with HwEncoder(640, 480, fps=30, codec="h264", qp=23, gop=120) as enc:
        for rgb in frames:
            enc.put(rgb)
            for au in enc.poll():        # one access unit (encoded frame) at a time
                ...
    rest = enc.close()                   # the frames still in the encoder

What comes out is a standard H.264 or H.265 stream (Annex B, no B-frames, an IDR with SPS and
PPS every `gop` frames), stored in the same packet chunks as the CPU encoders' output, so any
machine decodes the shards. Colour conversion from RGB stays on the CPU with the same
bit-exact swscale path as the CPU encoders, so hardware and software chunks of the same frames
look alike.

Pipelines come from a profile: "jetson" (NVIDIA's plugins) or "software" (x264enc, x265enc
and avdec from GStreamer's own plugins: the same plumbing on any machine with GStreamer, for
tests). `GRIPSTREAM_GST_LAUNCH` points at another `gst-launch-1.0` (with `gst-inspect-1.0`
beside it), and `GRIPSTREAM_HW_PROFILE` swaps the profile behind `encoder="jetson"`.
"""

from __future__ import annotations

import os
import queue
import shutil
import subprocess
import threading
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
import numpy.typing as npt

ENCODERS = ("auto", "jetson", "cpu")
HW_CODECS = ("h264", "h265")

# profile -> codec -> encoder elements (between the raw I420 caps and the byte-stream caps).
# {gop} and {qp} are filled in; NVIDIA's encoder takes system-memory frames through nvvidconv.
_ENCODE: dict[str, dict[str, str]] = {
    "jetson": {
        "h264": (
            "nvvidconv ! video/x-raw(memory:NVMM),format=NV12 ! nvv4l2h264enc "
            "iframeinterval={gop} idrinterval={gop} insert-sps-pps=1 insert-aud=1 "
            "num-B-Frames=0 profile=4 preset-level=1 maxperf-enable=1 "
            "ratecontrol-enable=0 quant-i-frames={qp} quant-p-frames={qp}"
        ),
        "h265": (
            "nvvidconv ! video/x-raw(memory:NVMM),format=NV12 ! nvv4l2h265enc "
            "iframeinterval={gop} idrinterval={gop} insert-sps-pps=1 insert-aud=1 "
            "preset-level=1 maxperf-enable=1 "
            "ratecontrol-enable=0 quant-i-frames={qp} quant-p-frames={qp}"
        ),
    },
    "software": {
        "h264": (
            "x264enc key-int-max={gop} bframes=0 aud=true byte-stream=true threads=1 "
            "speed-preset=veryfast pass=quant quantizer={qp} "
            'option-string="min-keyint={gop}:scenecut=0:repeat-headers=1"'
        ),
        "h265": (
            "x265enc key-int-max={gop} speed-preset=veryfast qp={qp} "
            'option-string="min-keyint={gop}:scenecut=0:bframes=0:repeat-headers=1:aud=1"'
        ),
    },
}
_DECODE: dict[str, dict[str, str]] = {
    "jetson": {
        "h264": "h264parse ! nvv4l2decoder ! nvvidconv",
        "h265": "h265parse ! nvv4l2decoder ! nvvidconv",
    },
    "software": {
        "h264": "h264parse ! avdec_h264 ! videoconvert",
        "h265": "h265parse ! avdec_h265 ! videoconvert",
    },
}
_CAPS = {"h264": "video/x-h264", "h265": "video/x-h265"}
# Elements that must exist for a profile to be usable, by codec.
_NEEDS: dict[str, dict[str, tuple[str, ...]]] = {
    "jetson": {
        "h264": ("nvvidconv", "nvv4l2h264enc", "rawvideoparse"),
        "h265": ("nvvidconv", "nvv4l2h265enc", "rawvideoparse"),
    },
    "software": {
        "h264": ("x264enc", "rawvideoparse"),
        "h265": ("x265enc", "rawvideoparse"),
    },
}
_NEEDS_DECODE: dict[str, dict[str, tuple[str, ...]]] = {
    "jetson": {"h264": ("h264parse", "nvv4l2decoder"), "h265": ("h265parse", "nvv4l2decoder")},
    "software": {"h264": ("h264parse", "avdec_h264"), "h265": ("h265parse", "avdec_h265")},
}


class HwVideoError(RuntimeError):
    """The hardware encoder or decoder is missing, died, or produced an unusable stream."""


def gst_launch() -> str | None:
    """Path of `gst-launch-1.0` (`GRIPSTREAM_GST_LAUNCH` overrides the PATH lookup)."""
    env = os.environ.get("GRIPSTREAM_GST_LAUNCH")
    if env:
        return env if os.path.exists(env) else None
    return shutil.which("gst-launch-1.0")


def hw_profile() -> str:
    """The pipeline profile behind `encoder="jetson"` (`GRIPSTREAM_HW_PROFILE`, for tests)."""
    return os.environ.get("GRIPSTREAM_HW_PROFILE", "jetson")


_INSPECT_CACHE: dict[tuple[str, str], bool] = {}


def has_element(name: str) -> bool:
    """Whether GStreamer here has element `name` (asks `gst-inspect-1.0`, cached)."""
    launch = gst_launch()
    if launch is None:
        return False
    inspect = os.path.join(os.path.dirname(launch), "gst-inspect-1.0")
    if not os.path.exists(inspect):
        inspect = shutil.which("gst-inspect-1.0") or inspect
    key = (inspect, name)
    if key not in _INSPECT_CACHE:
        try:
            r = subprocess.run(
                [inspect, "--exists", name], capture_output=True, timeout=30, check=False
            )
            _INSPECT_CACHE[key] = r.returncode == 0
        except (OSError, subprocess.SubprocessError):
            _INSPECT_CACHE[key] = False
    return _INSPECT_CACHE[key]


def hw_support(codec: str = "h264", profile: str | None = None) -> str | None:
    """None if the hardware encoder can encode `codec` here, else the reason it cannot."""
    profile = profile or hw_profile()
    if codec not in HW_CODECS:
        return f"the hardware encoders do H.264 and H.265, not {codec}"
    if profile not in _ENCODE:
        return f"unknown hardware profile {profile!r}"
    if gst_launch() is None:
        return "gst-launch-1.0 not found (GStreamer is part of JetPack)"
    missing = [e for e in _NEEDS[profile][codec] if not has_element(e)]
    if missing:
        return f"GStreamer elements missing: {', '.join(missing)}"
    return None


def hw_decode_support(codec: str = "h264", profile: str | None = None) -> str | None:
    """None if the hardware decoder can decode `codec` here, else the reason it cannot."""
    profile = profile or hw_profile()
    if codec not in HW_CODECS:
        return f"the hardware decoders here do H.264 and H.265, not {codec}"
    if gst_launch() is None:
        return "gst-launch-1.0 not found (GStreamer is part of JetPack)"
    needs = (*_NEEDS_DECODE[profile][codec], "nvvidconv" if profile == "jetson" else "videoconvert")
    missing = [e for e in needs if not has_element(e)]
    return f"GStreamer elements missing: {', '.join(missing)}" if missing else None


def resolve_encoder(encoder: str, codec: str) -> str:
    """ "jetson" or "cpu" for an `--encoder` choice.

    auto: the hardware encoder when it can encode `codec` here, else the CPU encoder.
    jetson: the hardware encoder; raises `HwVideoError` if it cannot (with the reason).
    cpu: always the CPU encoder.
    """
    if encoder not in ENCODERS:
        raise ValueError(f"encoder must be one of {ENCODERS}, got {encoder!r}")
    if encoder == "cpu":
        return "cpu"
    why = hw_support(codec)
    if why is None:
        return "jetson"
    if encoder == "jetson":
        raise HwVideoError(f"cannot use the Jetson encoder for {codec}: {why}")
    return "cpu"


def qp_for_crf(crf: int) -> int:
    """Constant QP for the hardware encoder that roughly matches x264's `crf` in quality."""
    return int(max(0, min(51, crf)))


def _rate(fps: float) -> str:
    r = Fraction(fps).limit_denominator(1000)
    return f"{r.numerator}/{r.denominator}"


def encode_pipeline(
    width: int, height: int, fps: float, codec: str, qp: int, gop: int, profile: str
) -> list[str]:
    """gst-launch-1.0 arguments: I420 frames on stdin, an Annex B byte stream on stdout."""
    enc = _ENCODE[profile][codec].format(gop=int(gop), qp=int(qp))
    desc = (
        f"fdsrc fd=0 blocksize={width * height * 3 // 2} ! "
        f"rawvideoparse width={width} height={height} format=i420 framerate={_rate(fps)} ! "
        f"{enc} ! {_CAPS[codec]},stream-format=byte-stream,alignment=au ! fdsink fd=1 sync=false"
    )
    return _split_desc(desc)


def decode_pipeline(codec: str, profile: str) -> list[str]:
    """gst-launch-1.0 arguments: a byte stream on stdin, raw I420 frames on stdout."""
    dec = _DECODE[profile][codec]
    desc = f"fdsrc fd=0 ! {dec} ! video/x-raw,format=I420 ! fdsink fd=1 sync=false"
    return _split_desc(desc)


def _split_desc(desc: str) -> list[str]:
    """Pipeline description to argv words, keeping "quoted values" together."""
    import shlex

    return shlex.split(desc)


# -- Annex B access units ---------------------------------------------------------------------


def _nal_starts(buf: bytes | bytearray, start: int = 0) -> list[tuple[int, int]]:
    """(start code position, NAL header position) of every NAL unit from `start`."""
    out = []
    i = buf.find(b"\x00\x00\x01", start)
    while i >= 0:
        sc = i - 1 if i > 0 and buf[i - 1] == 0 else i
        out.append((sc, i + 3))
        i = buf.find(b"\x00\x00\x01", i + 3)
    return out


def _starts_au(codec: str, buf: bytes | bytearray, hdr: int, prev_vcl: bool) -> tuple[bool, bool]:
    """Whether the NAL at `hdr` begins a new access unit, and whether it is a VCL NAL.

    H.264 (7.4.1.2.3) and H.265 (7.4.2.4.4): an access unit delimiter, or a parameter set or
    prefix SEI after a slice, or the first slice of a picture after a slice.
    """
    if hdr >= len(buf):
        return False, False
    if codec == "h264":
        t = buf[hdr] & 0x1F
        vcl = 1 <= t <= 5
        if t == 9:
            return True, False
        if vcl:
            first = hdr + 1 < len(buf) and bool(buf[hdr + 1] & 0x80)  # first_mb_in_slice == 0
            return prev_vcl and first, True
        return prev_vcl and (t in (6, 7, 8) or 14 <= t <= 18), False
    t = (buf[hdr] >> 1) & 0x3F
    vcl = t < 32
    if t == 35:
        return True, False
    if vcl:
        first = hdr + 2 < len(buf) and bool(buf[hdr + 2] & 0x80)  # first_slice_segment_in_pic
        return prev_vcl and first, True
    return prev_vcl and (t in (32, 33, 34, 39) or 41 <= t <= 44 or 48 <= t <= 55), False


def is_keyframe(codec: str, au: bytes) -> bool:
    """Whether an access unit holds an IDR (H.264) or IRAP (H.265) picture."""
    for _, hdr in _nal_starts(au):
        if hdr >= len(au):
            continue
        if codec == "h264" and au[hdr] & 0x1F == 5:
            return True
        if codec == "h265" and 16 <= (au[hdr] >> 1) & 0x3F <= 21:
            return True
    return False


class AccessUnitSplitter:
    """Splits an Annex B byte stream, fed in pieces, into access units (one per frame)."""

    def __init__(self, codec: str) -> None:
        if codec not in HW_CODECS:
            raise ValueError(f"codec must be one of {HW_CODECS}")
        self.codec = codec
        self._buf = bytearray()
        self._scan = 0  # NAL starts before this offset have been classified
        self._cut = 0  # where the current (unfinished) access unit starts in _buf
        self._prev_vcl = False
        self._seen_vcl = False  # the current access unit has a slice in it

    def feed(self, data: bytes) -> list[bytes]:
        """Add bytes; return the access units completed by them."""
        self._buf += data
        return self._scan_nals(final=False)

    def flush(self) -> list[bytes]:
        """At the end of the stream: the access units still held back."""
        out = self._scan_nals(final=True)
        tail = bytes(self._buf[self._cut :])
        self._buf = bytearray()
        self._scan = self._cut = 0
        self._prev_vcl = self._seen_vcl = False
        if _nal_starts(tail):
            out.append(tail)
        return out

    def _scan_nals(self, final: bool) -> list[bytes]:
        out: list[bytes] = []
        for sc, hdr in _nal_starts(self._buf, self._scan):
            if not final and hdr + 2 >= len(self._buf):
                break  # its header bytes have not arrived yet: look again next time
            new, vcl = _starts_au(self.codec, self._buf, hdr, self._prev_vcl)
            if new and self._seen_vcl and sc > self._cut:
                out.append(bytes(self._buf[self._cut : sc]))
                self._cut = sc
                self._seen_vcl = False
            self._prev_vcl = vcl
            self._seen_vcl = self._seen_vcl or vcl
            self._scan = hdr
        if self._cut > 1 << 20:  # drop what has been handed out
            del self._buf[: self._cut]
            self._scan -= self._cut
            self._cut = 0
        return out


def split_access_units(codec: str, stream: bytes) -> list[bytes]:
    """All access units of a complete Annex B byte stream."""
    sp = AccessUnitSplitter(codec)
    return sp.feed(stream) + sp.flush()


# -- RGB to I420 on the CPU -------------------------------------------------------------------


def rgb_to_i420(rgb: npt.NDArray[np.uint8]) -> bytes:
    """(H, W, 3) RGB to planar I420 bytes, with the encoders' bit-exact swscale conversion."""
    import av

    from gripstream.video import BITEXACT_SWS

    vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
    vf = vf.reformat(format="yuv420p", interpolation=BITEXACT_SWS)
    h, w = rgb.shape[:2]
    parts = []
    sizes = ((w, h), (w // 2, h // 2), (w // 2, h // 2))
    for plane, (pw, ph) in zip(vf.planes, sizes, strict=True):
        line = int(plane.line_size)
        arr = np.frombuffer(plane, np.uint8)  # type: ignore[call-overload,unused-ignore]
        if line == pw:
            parts.append(arr[: pw * ph].tobytes())
        else:
            parts.append(arr.reshape(-1, line)[:ph, :pw].tobytes())
    return b"".join(parts)


def i420_to_rgb(data: bytes, width: int, height: int) -> npt.NDArray[np.uint8]:
    """Planar I420 bytes to (H, W, 3) RGB with the bit-exact conversion (`video.to_rgb`)."""
    import av

    from gripstream.video import to_rgb

    y = width * height
    c = (width // 2) * (height // 2)
    arr = np.frombuffer(data, np.uint8, count=y + 2 * c)
    frame = av.VideoFrame(width, height, "yuv420p")
    cw, ch = width // 2, height // 2
    layout = ((width, height, 0, y), (cw, ch, y, y + c), (cw, ch, y + c, y + 2 * c))
    for plane, (pw, ph, lo, hi) in zip(frame.planes, layout, strict=True):
        line = int(plane.line_size)
        src: npt.NDArray[np.uint8] = arr[lo:hi].reshape(ph, pw)
        if line != pw:
            src = np.pad(src, ((0, 0), (0, line - pw)))
        plane.update(np.ascontiguousarray(src).tobytes())
    return to_rgb(frame)


# -- encoder and decoder sessions -------------------------------------------------------------


class HwEncoder:
    """One hardware encoder process for one camera: frames in, access units out.

    `put` converts a frame to I420 and queues it for the process (it blocks only when
    `max_queue` frames are waiting, i.e. when the encoder cannot keep up); a thread feeds the
    process and another splits its output into access units, which `poll` and `close` hand
    out in order. `pending()` gives the I420 frames sent but not yet encoded, so a caller can
    keep them if the process dies (`alive` turns False and `error` says why).
    """

    def __init__(
        self,
        width: int,
        height: int,
        fps: float,
        codec: str = "h264",
        qp: int = 23,
        gop: int = 120,
        profile: str | None = None,
        max_queue: int = 120,
    ) -> None:
        if width % 2 or height % 2:
            raise ValueError(f"hardware encoding needs even frame sizes, got {width}x{height}")
        self.width, self.height, self.codec, self.gop = width, height, codec, gop
        self.profile = profile or hw_profile()
        launch = gst_launch()
        if launch is None:
            raise HwVideoError("gst-launch-1.0 not found")
        argv = [launch, "-q", *encode_pipeline(width, height, fps, codec, qp, gop, self.profile)]
        self.frame_bytes = width * height * 3 // 2
        try:
            self._proc = subprocess.Popen(
                argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
        except OSError as e:
            raise HwVideoError(f"cannot start {launch}: {e}") from e
        self._in: queue.Queue[bytes | None] = queue.Queue(max_queue)
        self._out: deque[bytes] = deque()
        self._sent: deque[bytes] = deque()  # I420 frames written, oldest first, not yet encoded
        self._lock = threading.Lock()
        self.frames_in = 0
        self.frames_out = 0
        self.error: str | None = None
        self._split = AccessUnitSplitter(codec)
        self._stderr = b""
        self._writer = threading.Thread(target=self._write_loop, daemon=True, name="gsx-hwenc-in")
        self._reader = threading.Thread(target=self._read_loop, daemon=True, name="gsx-hwenc-out")
        self._errs = threading.Thread(target=self._err_loop, daemon=True, name="gsx-hwenc-err")
        self._writer.start()
        self._reader.start()
        self._errs.start()
        self._closed = False
        self._aborted = False

    @property
    def alive(self) -> bool:
        return self.error is None and self._proc.poll() is None

    def put(self, rgb: npt.NDArray[np.uint8]) -> None:
        """Queue one (H, W, 3) RGB frame."""
        if rgb.shape != (self.height, self.width, 3):
            raise ValueError(f"frame shape {rgb.shape}, encoder is {self.height}x{self.width}")
        self.put_i420(rgb_to_i420(rgb))

    def put_i420(self, data: bytes) -> None:
        if self._closed:
            raise HwVideoError("encoder is closed")
        if self.error is not None:
            raise HwVideoError(self.error)
        self.frames_in += 1
        while True:
            try:
                self._in.put(data, timeout=1.0)
                return
            except queue.Full:
                if not self.alive:
                    raise HwVideoError(self.error or "encoder process exited") from None

    def poll(self) -> list[bytes]:
        """Access units encoded so far and not handed out yet."""
        with self._lock:
            out = list(self._out)
            self._out.clear()
        return out

    def pending(self) -> list[bytes]:
        """I420 frames given to the encoder whose access units have not come out, oldest first.

        Takes them out of the encoder's bookkeeping: call it once the process is stopped.
        """
        with self._lock:
            queued = list(self._sent)
        rest = []
        while True:
            try:
                item = self._in.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                rest.append(item)
        with self._lock:
            self._sent.clear()
        return queued + rest

    def close(self, timeout: float = 60.0) -> list[bytes]:
        """End the stream, wait for the encoder to finish, return the last access units.

        Raises `HwVideoError` if the process failed or fewer units came out than frames went in.
        """
        if not self._closed:
            self._closed = True
            self._in.put(None)
        self._writer.join(timeout)
        try:
            self._proc.wait(timeout)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self.error = self.error or f"encoder did not finish within {timeout} s"
        self._reader.join(timeout)
        self._errs.join(5)
        out = self.poll()
        if self.error is None and self._proc.returncode:
            self.error = f"exit code {self._proc.returncode}: {self._stderr_text()}"
        if self.error is None and self.frames_out != self.frames_in:
            self.error = f"{self.frames_in} frames in, {self.frames_out} access units out"
        if self.error is not None:
            self._pending_out = out
            raise HwVideoError(self.error)
        return out

    def kill(self) -> None:
        """Stop the process now (no flush)."""
        self._closed = True
        self._aborted = True
        if self._proc.poll() is None:
            self._proc.kill()
        self._proc.wait()

    def abort(self) -> tuple[list[bytes], list[bytes]]:
        """Stop the process now; return (access units that came out complete, I420 frames that
        went in and did not come out), so a caller can store those frames another way."""
        self.kill()
        try:
            self._in.put_nowait(None)  # wakes the feeding thread if it waits for a frame
        except queue.Full:
            pass
        self._writer.join(10)
        self._reader.join(10)
        return self.poll(), self.pending()

    def _stderr_text(self) -> str:
        return self._stderr.decode(errors="replace").strip()[-500:]

    def _write_loop(self) -> None:
        stdin = self._proc.stdin
        assert stdin is not None
        try:
            while True:
                item = self._in.get()
                if item is None:
                    break
                with self._lock:
                    self._sent.append(item)
                stdin.write(item)
                stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as e:
            if self.error is None:
                self.error = f"encoder input closed: {e}"
        finally:
            try:
                stdin.close()
            except OSError:
                pass

    def _read_loop(self) -> None:
        stdout = self._proc.stdout
        assert stdout is not None
        try:
            while True:
                data = stdout.read1(1 << 16)  # type: ignore[attr-defined]
                if not data:
                    break
                self._deliver(self._split.feed(data))
            # The last access unit is only known complete when the encoder finished cleanly
            # after its input was closed; a killed or crashed encoder may have cut it short.
            if self._proc.wait() == 0 and self._closed and not self._aborted:
                self._deliver(self._split.flush())
        except Exception as e:  # noqa: BLE001
            if self.error is None:
                self.error = f"reading the encoder: {type(e).__name__}: {e}"

    def _deliver(self, units: list[bytes]) -> None:
        if not units:
            return
        with self._lock:
            self._out.extend(units)
            self.frames_out += len(units)
            for _ in units:
                if self._sent:
                    self._sent.popleft()

    def _err_loop(self) -> None:
        stderr = self._proc.stderr
        assert stderr is not None
        for line in stderr:
            self._stderr = (self._stderr + line)[-4000:]

    def __enter__(self) -> HwEncoder:
        return self

    def __exit__(self, exc_type: object, *exc: object) -> None:
        if exc_type is not None:
            self.kill()
        elif not self._closed:
            self.close()


def encode_chunks(
    frames: npt.NDArray[np.uint8] | Sequence[npt.NDArray[np.uint8]],
    fps: float,
    codec: str = "h264",
    crf: int = 23,
    gop: int = 120,
    profile: str | None = None,
) -> list[bytes]:
    """Encode frames with the hardware encoder into packet chunks of `gop` frames each.

    Each chunk starts with a keyframe and has the layout of `video.encode_packets` (no
    extradata: SPS and PPS are in band), so the shard writer stores it as it would a CPU
    chunk. Raises `HwVideoError` if the encoder fails or its stream does not have one access
    unit per frame with a keyframe at every chunk start.
    """
    n = len(frames)
    if n == 0:
        return []
    h, w = np.asarray(frames[0]).shape[:2]
    enc = HwEncoder(w, h, fps, codec, qp_for_crf(crf), gop, profile)
    units: list[bytes] = []
    try:
        for f in frames:
            enc.put(np.asarray(f))
            units += enc.poll()
        units += enc.close()
    except BaseException:
        enc.kill()
        raise
    return chunk_units(codec, units, gop)


def chunk_units(codec: str, units: list[bytes], gop: int) -> list[bytes]:
    """Group access units into packet chunks of `gop`, checking each starts on a keyframe."""
    from gripstream.video import pack_packets

    chunks = []
    for start in range(0, len(units), gop):
        part = units[start : start + gop]
        if not is_keyframe(codec, part[0]):
            raise HwVideoError(f"access unit {start} should be a keyframe and is not")
        chunks.append(pack_packets(b"", part))
    return chunks


def decode_chunk(
    chunk: bytes, codec: str, size: tuple[int, int], profile: str | None = None, rgb: bool = True
) -> list[Any]:
    """Decode one packet chunk with the hardware decoder (see `decode_units`)."""
    from gripstream.video import split_packets

    extradata, packets = split_packets(chunk)
    return decode_units(codec, [extradata, *packets] if extradata else packets, size, profile, rgb)


def decode_units(
    codec: str,
    units: Sequence[bytes],
    size: tuple[int, int],
    profile: str | None = None,
    rgb: bool = True,
) -> list[Any]:
    """Decode access units (starting with a keyframe) with the hardware decoder.

    size is (height, width) as coded. Frames come out of the decoder as I420; with `rgb` they
    are converted to (H, W, 3) RGB on the CPU (bit-exact swscale, BT.601), else returned as
    I420 bytes, which compare exactly with a software decoder's planes.
    """
    profile = profile or hw_profile()
    launch = gst_launch()
    if launch is None:
        raise HwVideoError("gst-launch-1.0 not found")
    h, w = size
    frame_bytes = w * h * 3 // 2
    argv = [launch, "-q", *decode_pipeline(codec, profile)]
    pipe = subprocess.PIPE
    proc = subprocess.Popen(argv, stdin=pipe, stdout=pipe, stderr=pipe)
    err: list[bytes] = []

    def feed() -> None:
        assert proc.stdin is not None
        try:
            for u in units:
                proc.stdin.write(u)
            proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass

    def drain_err() -> None:
        assert proc.stderr is not None
        err.append(proc.stderr.read())

    t_in = threading.Thread(target=feed, daemon=True)
    t_err = threading.Thread(target=drain_err, daemon=True)
    t_in.start()
    t_err.start()
    assert proc.stdout is not None
    raw = proc.stdout.read()
    proc.wait()
    t_in.join()
    t_err.join()
    if proc.returncode:
        text = b"".join(err).decode(errors="replace")[-500:]
        raise HwVideoError(f"decoder exit code {proc.returncode}: {text}")
    n = len(raw) // frame_bytes
    if n != len(units):
        raise HwVideoError(f"{len(units)} access units in, {n} frames out")
    frames = [raw[i * frame_bytes : (i + 1) * frame_bytes] for i in range(n)]
    return [i420_to_rgb(f, w, h) for f in frames] if rgb else frames


@dataclass
class EncodedFrames:
    """Camera frames held as encoded packet chunks (live hardware encoding).

    Looks enough like a (T, H, W, 3) uint8 array for `Stream` and the readers of episodes:
    `shape`, `dtype`, `len()`, slicing and `numpy.asarray` decode the chunks they need with
    the CPU decoder (one chunk is kept decoded). The shard writer stores the chunks as they are
    when their codec is the dataset's, so live-encoded video is not encoded twice.

    chunks: packet chunks, each starting with a keyframe; counts: frames in each.
    frames: (H, W, 3) frames to append after the chunks (a raw tail, e.g. frames a failed
        encoder never returned); a stream with a tail is decoded and encoded again on packing.
    """

    chunks: list[bytes]
    counts: list[int]
    frame_shape: tuple[int, int, int]
    codec: str
    tail: npt.NDArray[np.uint8] | None = None

    def __post_init__(self) -> None:
        self._starts = np.concatenate([[0], np.cumsum(self.counts, dtype=np.int64)])
        self._cached: tuple[int, npt.NDArray[np.uint8]] | None = None

    @property
    def encoded_frames(self) -> int:
        return int(self._starts[-1])

    @property
    def shape(self) -> tuple[int, ...]:
        extra = 0 if self.tail is None else int(self.tail.shape[0])
        return (self.encoded_frames + extra, *self.frame_shape)

    @property
    def dtype(self) -> np.dtype[np.uint8]:
        return np.dtype(np.uint8)

    @property
    def ndim(self) -> int:
        return 4

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    @property
    def nbytes(self) -> int:
        return self.size

    @property
    def passthrough(self) -> bool:
        """Whether the writer can store the chunks as they are (no raw tail)."""
        return self.tail is None or self.tail.shape[0] == 0

    def __len__(self) -> int:
        return self.shape[0]

    def _chunk(self, i: int) -> npt.NDArray[np.uint8]:
        if self._cached is not None and self._cached[0] == i:
            return self._cached[1]
        from gripstream.video import PacketDecoder, to_rgb

        h, w = self.frame_shape[:2]
        frames = PacketDecoder().decode(self.chunks[i], self.codec, (h + h % 2, w + w % 2))
        arr = np.stack([to_rgb(f)[:h, :w] for f in frames[: self.counts[i]]])
        self._cached = (i, arr)
        return arr

    def _range(self, lo: int, hi: int) -> npt.NDArray[np.uint8]:
        out = np.empty((max(0, hi - lo), *self.frame_shape), dtype=np.uint8)
        enc = self.encoded_frames
        pos = lo
        while pos < min(hi, enc):
            ci = int(np.searchsorted(self._starts, pos, side="right") - 1)
            a = int(self._starts[ci])
            arr = self._chunk(ci)
            take = min(hi, a + arr.shape[0]) - pos
            out[pos - lo : pos - lo + take] = arr[pos - a : pos - a + take]
            pos += take
        if hi > enc and self.tail is not None:
            t0 = max(lo, enc)
            out[t0 - lo :] = self.tail[t0 - enc : hi - enc]
        return out

    def __getitem__(self, key: Any) -> Any:
        n = len(self)
        if isinstance(key, (int, np.integer)):
            k = int(key) + (n if key < 0 else 0)
            if not 0 <= k < n:
                raise IndexError(key)
            return self._range(k, k + 1)[0]
        if isinstance(key, slice):
            lo, hi, step = key.indices(n)
            arr = self._range(lo, max(lo, hi)) if step > 0 else np.asarray(self)[key]
            return arr[::step] if step > 1 else arr
        return np.asarray(self)[key]

    def __array__(self, dtype: Any = None, copy: Any = None) -> npt.NDArray[Any]:
        arr = self._range(0, len(self))
        return arr if dtype is None else arr.astype(dtype)
