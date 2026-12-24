"""Taking the video of a source over as it is, instead of decoding and encoding it again.

LeRobot stores cameras as video, usually AV1 with a keyframe every second frame. A camera chunk is
the packets of a video from one keyframe to another, without a container, so such a video can be
cut into chunks by copying bytes: `pack --copy-video` (`PackOptions.copy_video`) takes seconds and
loses nothing.

Not every video can be copied. `read_packets` refuses, with the reason, what some reader of the
dataset could not decode as it does the chunks that gripstream encodes: frames stored in another
order than they are shown in (B-frames), other pixel formats or colours than 8-bit 4:2:0 in BT.601
and limited range, and keyframes too far apart to read frames in random order. The writer encodes
those streams.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from gripstream.video import (
    _EPS_S,
    PacketDecoder,
    VideoFrames,
    _av,
    _frames_between,
    pack_packets,
)

# The longest chunk to copy, in seconds: that of the "compact" profile.
MAX_CHUNK_SECONDS = 4.0

# FFmpeg decoder name -> (gripstream's codec name, filter that puts the parameter sets in band)
_CODECS: dict[str, tuple[str, str]] = {
    "av1": ("av1", ""),
    "libdav1d": ("av1", ""),
    "libaom-av1": ("av1", ""),
    "h264": ("h264", "h264_mp4toannexb"),
    "hevc": ("h265", "hevc_mp4toannexb"),
}
_LIMITED = (0, 1)  # AVColorRange: not given (read as limited), limited
_BT601 = (2, 5, 6)  # AVColorSpace: not given (read as BT.601), BT.470BG, SMPTE 170M


class NotCopyable(ValueError):
    """Why a stream has to be encoded, in a few words."""


@dataclass
class SourcePackets:
    """The encoded frames of one episode's camera, one packet each, in the order they are shown."""

    codec: str
    extradata: bytes
    packets: list[bytes]
    keys: list[int]  # frames that decode without the ones before them, frame 0 among them
    kind: tuple[Any, ...]  # the same for videos made with the same settings

    @property
    def gop(self) -> int | None:
        """The most frames from one keyframe to the next, or None with a single keyframe."""
        return max((b - a for a, b in zip(self.keys, self.keys[1:], strict=False)), default=None)

    def starts(self, step: int) -> list[int]:
        """First frames of chunks of `step` frames; a chunk that would not start at a keyframe
        starts at the one before."""
        out = [0]
        for at in range(step, len(self.packets), step):
            key = self.keys[bisect.bisect_right(self.keys, at) - 1]
            if key > out[-1]:
                out.append(key)
        return out

    def chunks(self, starts: Sequence[int]) -> list[tuple[bytes, int, int]]:
        """(bytes, first frame, frames) of the chunks that start at `starts`."""
        ends = [*starts[1:], len(self.packets)]
        return [
            (pack_packets(self.extradata, self.packets[a:b]), a, b - a)
            for a, b in zip(starts, ends, strict=True)
        ]


def read_packets(frames: Any, fps: float) -> SourcePackets:
    """The packets of a camera stream that is read from a video file. Raises `NotCopyable`."""
    if not isinstance(frames, VideoFrames):
        raise NotCopyable("the source has no video file for it")
    n, start, end = len(frames), frames.start_s, frames.end_s
    packets: list[bytes] = []
    keys: list[int] = []
    last, surplus = None, 0
    with _av().open(str(frames.path)) as container:
        stream = container.streams.video[0]
        ctx = stream.codec_context
        if ctx.name not in _CODECS:
            raise NotCopyable(f"{ctx.name} video")
        codec, to_annexb = _CODECS[ctx.name]
        if ctx.pix_fmt != "yuv420p":
            raise NotCopyable(f"{ctx.pix_fmt} pixels")
        if ctx.width % 2 or ctx.height % 2:
            raise NotCopyable("an odd frame size")
        extradata = bytes(ctx.extradata or b"")
        kind = (codec, extradata, ctx.width, ctx.height, int(ctx.color_range), int(ctx.colorspace))
        band = None
        if to_annexb:  # H.264 and H.265 chunks carry their parameter sets themselves
            from av.bitstream import BitStreamFilterContext

            band, extradata = BitStreamFilterContext(to_annexb, stream), b""
        tb = stream.time_base
        if start > 0:
            container.seek(int(start / tb), stream=stream, backward=True, any_frame=False)
        for packet in container.demux(stream):
            if not packet.size:
                continue
            if packet.pts is None or packet.is_corrupt or getattr(packet, "is_discard", False):
                raise NotCopyable("frames without a time, damaged or marked to be left out")
            if last is not None and packet.pts <= last:
                raise NotCopyable("B-frames")
            last = packet.pts
            at = float(packet.pts * tb)
            if at < start - _EPS_S:
                continue
            if end is not None and at >= end - _EPS_S:
                break
            if len(packets) == n:  # `VideoFrames` leaves out a few frames too many, as here
                surplus += 1
                continue
            if packet.is_keyframe:
                keys.append(len(packets))
            elif not packets:
                raise NotCopyable("an episode that does not start at a keyframe")
            coded = [packet] if band is None else band.filter(packet)
            if len(coded) != 1:
                raise NotCopyable("a packet that does not hold one frame")
            packets.append(bytes(coded[0]))
    if len(packets) != n or not n or surplus > frames.slack:
        raise NotCopyable(f"{len(packets) + surplus} frames for {n} samples")
    longest = max(np.diff([*keys, n]))
    if longest > MAX_CHUNK_SECONDS * fps:
        raise NotCopyable(f"keyframes up to {longest / fps:.1f} s apart")
    return SourcePackets(codec, extradata, packets, keys, kind)


def check_chunk(frames: Any, video: SourcePackets, count: int) -> None:
    """Decode the first `count` frames of `video` as a chunk and compare them with those that its
    file (`frames`) gives. Raises `NotCopyable` if they differ, or if their colours are not what
    readers assume."""
    h, w = frames.shape[1:3]
    chunk = pack_packets(video.extradata, video.packets[:count])
    try:
        got = PacketDecoder().decode(chunk, video.codec, (h, w))
    except Exception as e:  # noqa: BLE001  whatever the decoder makes of it
        raise NotCopyable(f"a chunk that does not decode on its own ({e})") from e
    if len(got) != count:
        raise NotCopyable(f"a chunk of {count} packets that decodes to {len(got)} frames")
    source = _frames_between(frames.path, frames.start_s, frames.end_s, threads=1)
    for ours, (theirs, _) in zip(got, source, strict=False):
        if theirs.format.name != "yuv420p" or ours.format.name != "yuv420p":
            raise NotCopyable(f"{theirs.format.name} pixels")
        if int(theirs.color_range) not in _LIMITED:
            raise NotCopyable("full-range colours")
        if int(theirs.colorspace) not in _BT601:
            raise NotCopyable("colours other than BT.601")
        if not np.array_equal(ours.to_ndarray(), theirs.to_ndarray()):
            raise NotCopyable("a chunk that decodes to other frames on its own")
