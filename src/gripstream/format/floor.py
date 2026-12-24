"""A quality floor for camera streams: stored frames stay above a given PSNR.

The same CRF gives very different quality on different footage: AV1's default keeps the worst
frame of a 480x640 camera near 38 dB, but drops to 30 dB on 96x96 images with sharp edges, and
within one dataset the worst frames of two video chunks can be 5 dB apart. With
`PackOptions.min_psnr` the writer starts each camera at a CRF that suits it (`choose_crf`, from
the dataset's first episode) and checks every chunk it encodes against its source frames. A
chunk with a frame below the floor is encoded again at a lower CRF (`encode_above`), so the
floor holds for the whole dataset and not only for the episode that was looked at beforehand.

Frames of up to `CHECK_ALL_PIXELS` are all checked. Checking larger ones takes a fifth of the time
of encoding them, so there it is every second frame, from the second on: the frames AV1 spends
the fewest bits on. On SO-101 and ALOHA the ones between were never more than 0.2 dB below them.

PSNR is measured on the 8-bit RGB frames readers return, with the same colour conversion. Packing
the same frames again gives the same bytes, and so the same fingerprint, on machines of one
kind; FFmpeg rounds that conversion slightly differently on ARM and x86, so a chunk right at the
floor may be stored at another CRF there.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

DEFAULT_MIN_PSNR = 35.0  # dB; for AV1 packs whose CRF is not set by hand
MIN_CRF = {"av1": 8, "h264": 8, "h265": 10}  # give up below these
# how far one CRF step moves the worst frame, on the careful side (measured on pusht, SO-101)
DB_PER_CRF = {"av1": 0.3, "h264": 0.7, "h265": 0.7}
# 4:2:0 video cannot hold every image: a frame it already costs this much is asked to stay
# within CEILING_MARGIN of what the format can do
CEILING_MARGIN = 1.0
CHECK_ALL_PIXELS = 256 * 256
PROBE_CHUNKS = 16  # chunks of the first episode that choose a stream's CRF

_local = threading.local()


@dataclass
class Encoded:
    """One encoded chunk: its bytes, the CRF it took, the PSNR in dB of the worst frame that was
    checked, and how many times it was encoded."""

    data: bytes
    crf: int
    worst: float = math.inf
    passes: int = 1


def _decoder() -> Any:
    """A decoder per thread, reused from chunk to chunk."""
    dec = getattr(_local, "decoder", None)
    if dec is None:
        from gripstream.video import PacketDecoder

        dec = _local.decoder = PacketDecoder()
    return dec


def _room(n: int) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint8], npt.NDArray[np.uint16]]:
    """Scratch arrays for `frame_psnr`: frames are large, and fresh memory for each one costs
    more than the arithmetic."""
    room = getattr(_local, "room", None)
    if room is None or room[0].size != n:
        room = _local.room = (np.empty(n, np.uint8), np.empty(n, np.uint8), np.empty(n, np.uint16))
    return room


def frame_psnr(a: npt.NDArray[np.uint8], b: npt.NDArray[np.uint8]) -> float:
    """PSNR of one uint8 image against another in dB."""
    x, y = a.reshape(-1), b.reshape(-1)
    hi, lo, sq = _room(x.size)
    np.maximum(x, y, out=hi)
    np.minimum(x, y, out=lo)
    np.subtract(hi, lo, out=hi)
    np.multiply(hi, hi, out=sq, dtype=np.uint16)
    total = int(sq.sum(dtype=np.uint64))
    return math.inf if total == 0 else 10 * math.log10(255.0**2 * x.size / total)


def _ceiling(rgb: npt.NDArray[np.uint8]) -> float:
    """PSNR of a frame after conversion to 4:2:0 and back, before any compression."""
    from gripstream.video import BITEXACT_SWS, _av

    frame = _av().VideoFrame.from_ndarray(rgb, format="rgb24")
    frame = frame.reformat(format="yuv420p", interpolation=BITEXACT_SWS)
    return frame_psnr(frame.to_ndarray(format="rgb24"), rgb)


def shortfall(
    data: bytes,
    frames: npt.NDArray[np.uint8],
    codec: str,
    floor: float,
    size: tuple[int, int] | None = None,
) -> tuple[float, float]:
    """(worst PSNR, how far the frame that misses its target by most is below it; 0 if none
    does) of an encoded chunk, over the frames that are checked (see the module docs). `size`
    is the part of the frames that readers return."""
    h, w = size or (int(frames.shape[1]), int(frames.shape[2]))
    decoded = _decoder().decode(data, codec, (int(frames.shape[1]), int(frames.shape[2])))
    if len(decoded) != len(frames):
        raise RuntimeError(f"chunk of {len(frames)} frames decodes to {len(decoded)}")
    checked = slice(None) if h * w <= CHECK_ALL_PIXELS or len(frames) == 1 else slice(1, None, 2)
    worst, gap = math.inf, 0.0
    for got, want in zip(decoded[checked], frames[checked], strict=True):
        rgb = got.to_ndarray(format="rgb24")  # as `GsxDataset` reads it
        psnr = frame_psnr(np.ascontiguousarray(rgb[:h, :w]), np.ascontiguousarray(want[:h, :w]))
        worst = min(worst, psnr)
        if psnr < floor:
            target = min(floor, _ceiling(want) - CEILING_MARGIN)
            gap = max(gap, target - psnr)
    return worst, gap


def encode_above(
    frames: npt.NDArray[np.uint8],
    fps: float,
    codec: str,
    crf: int,
    gop: int,
    floor: float = 0.0,
    size: tuple[int, int] | None = None,
) -> Encoded:
    """Encode one chunk at `crf`, then at lower ones until no frame is below `floor` dB (0: no
    check, and lossless codecs need none)."""
    from gripstream.video import encode_packets

    data = encode_packets(frames, fps, codec, crf, gop, 1)
    if floor <= 0 or codec == "ffv1":
        return Encoded(data, crf)
    passes, lowest = 1, MIN_CRF[codec]
    while True:
        worst, gap = shortfall(data, frames, codec, floor, size)
        if gap <= 0 or crf <= lowest:
            return Encoded(data, crf, worst, passes)
        crf = max(lowest, crf - max(1, math.ceil(gap / DB_PER_CRF[codec])))
        data = encode_packets(frames, fps, codec, crf, gop, 1)
        passes += 1


def probe_starts(length: int, gop: int) -> list[int]:
    """First frames of up to `PROBE_CHUNKS` chunks spread over an episode."""
    chunks = max(1, -(-length // gop))
    picks = np.linspace(0, chunks - 1, min(chunks, PROBE_CHUNKS)).round().astype(int)
    return [int(c) * gop for c in dict.fromkeys(picks.tolist())]


def choose_crf(
    chunks: Sequence[npt.NDArray[np.uint8]],
    fps: float,
    codec: str,
    crf: int,
    gop: int,
    floor: float,
    size: tuple[int, int] | None = None,
    run: Callable[..., Iterable[Any]] = map,
) -> tuple[int, dict[int, Encoded]]:
    """The CRF a camera starts at: the highest one, up to `crf`, that holds the floor on all but
    one of the probe chunks (on all of them if there are fewer than 8), so that a single odd
    chunk does not decide for the dataset. Starting higher means more second passes, starting
    lower more bytes for every chunk. `run` maps a function over the chunks
    (`ThreadPoolExecutor.map` to use several cores).

    Also returns the probe chunks that were encoded at just that CRF and hold the floor, by
    their place in `chunks`: encoding them again would give the same bytes."""
    from gripstream.video import encode_packets

    if floor <= 0 or codec == "ffv1" or not chunks:
        return crf, {}
    done: dict[int, dict[int, Encoded]] = {}

    def misses(at: int, which: Sequence[int]) -> dict[int, float]:
        """How far below its target each chunk of `which` that misses it at CRF `at` is."""

        def one(i: int) -> tuple[Encoded, float]:
            data = encode_packets(chunks[i], fps, codec, at, gop, 1)
            worst, gap = shortfall(data, chunks[i], codec, floor, size)
            return Encoded(data, at, worst), gap

        got = dict(zip(which, run(one, which), strict=True))
        done[at] = {i: e for i, (e, gap) in got.items() if gap <= 0}
        return {i: gap for i, (_, gap) in got.items() if gap > 0}

    spare, lowest = 1 if len(chunks) >= 8 else 0, MIN_CRF[codec]
    bad, good = crf, None
    left = misses(crf, range(len(chunks)))
    if len(left) <= spare or crf <= lowest:
        return crf, done[crf]
    # Between `bad`, where too many chunks miss, and `good`. A chunk that holds at one CRF holds
    # at every lower one, so only those that missed at `bad` are encoded again.
    while good is None or bad - good > 1:
        if good is None:
            step = sorted(left.values())[-1 - spare] / DB_PER_CRF[codec]
            at = max(lowest, bad - max(1, math.ceil(step)))
        else:
            at = (good + bad) // 2
        missing = misses(at, sorted(left))
        if len(missing) <= spare or at == lowest:
            good = at
        else:
            bad, left = at, missing
    return good, done[good]


def stream_quality(
    manifest: Mapping[str, Any], name: str, codec: str | None = None
) -> tuple[int, float]:
    """(CRF, floor) a camera stream of a packed dataset is stored with (`"<camera>@224x224"` for
    a rendition), for tools that encode some of its chunks again in `codec`. An episode may be in
    another codec than the one the dataset's CRFs are for: that of a copied video, or of a dataset
    merged into this one. It gets the default for that codec."""
    from gripstream.format.writer import DEFAULT_CRF

    pack = manifest.get("pack", {})
    if codec in DEFAULT_CRF and codec != pack.get("codec", codec):
        return DEFAULT_CRF[codec], float(pack.get("min_psnr") or 0.0)
    base, _, size = name.partition("@")
    spec = manifest["streams"].get(base, {})
    if size:
        spec = (spec.get("renditions") or {}).get(size, {})
    return int(spec.get("crf", pack.get("crf", 23))), float(pack.get("min_psnr") or 0.0)
