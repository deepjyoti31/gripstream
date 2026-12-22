"""Segment codecs for .gsx shards."""

from __future__ import annotations

import struct
from typing import Any

import numpy as np
import numpy.typing as npt


def _zstd() -> Any:
    try:
        import zstandard
    except ImportError as e:  # pragma: no cover
        raise ImportError("packing needs zstandard: pip install 'gripstream[compress]'") from e
    return zstandard


# Delta-coded segments (format v6) start with this header; a segment without it is a plain
# byte-shuffled zstd frame (every version), which always starts with zstd's own magic.
DELTA_MAGIC = b"GSD1"
_HEAD = struct.Struct("<4sBII")  # magic | mode | columns | values
MODE_SHUFFLE, MODE_DELTA, MODE_DELTA_BITS = 0, 1, 2
_UINT = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}


def _shuffle(b: npt.NDArray[np.uint8], k: int) -> bytes:
    """Group the k-th byte of every value together."""
    return b.reshape(-1, k).T.tobytes() if k > 1 and b.size else b.tobytes()


def _unshuffle(raw: npt.NDArray[np.uint8], k: int) -> npt.NDArray[np.uint8]:
    return raw.reshape(k, -1).T.reshape(-1) if k > 1 and raw.size else raw


_U64 = np.dtype("<u8")


def _transpose8(x: npt.NDArray[np.uint64]) -> npt.NDArray[np.uint64]:
    """Transpose the 8x8 bit matrix held in each uint64 (Hacker's Delight, 7-3)."""
    x = x.copy()
    for shift, mask in ((7, 0x00AA00AA00AA00AA), (14, 0x0000CCCC0000CCCC), (28, 0xF0F0F0F0)):
        s, m = np.uint64(shift), np.uint64(mask)
        t = (x ^ (x >> s)) & m
        x ^= t ^ (t << s)
    return x


def _bitshuffle(b: npt.NDArray[np.uint8], k: int) -> bytes:
    """Group the j-th bit of every value together (bit 7 of every value's first stored byte,
    then bit 6, ..., then the next byte's): the bytes
    `np.packbits(np.unpackbits(b.reshape(-1, k), axis=1).T, axis=1)` gives, computed as 8x8
    bit transposes."""
    n = b.size // k
    m = -(-n // 8)
    u = np.zeros((m * 8, k), np.uint8)
    u[:n] = b.reshape(n, k)
    y = np.ascontiguousarray(u.T.reshape(k, m, 8)[:, :, ::-1]).view(_U64).reshape(k, m)
    x = _transpose8(y).view(np.uint8).reshape(k, m, 8)[:, :, ::-1]
    return np.ascontiguousarray(x.transpose(0, 2, 1)).tobytes()


def _unbitshuffle(raw: npt.NDArray[np.uint8], k: int, n: int) -> npt.NDArray[np.uint8]:
    m = raw.size // (8 * k)
    planes = raw.reshape(k, 8, m)[:, ::-1]
    x = np.ascontiguousarray(planes.transpose(0, 2, 1)).view(_U64).reshape(k, m)
    y = _transpose8(x).view(np.uint8).reshape(k, m, 8)[:, :, ::-1]
    return np.ascontiguousarray(y.reshape(k, m * 8)[:, :n].T).reshape(-1)


def _columns(a: npt.NDArray[Any]) -> int:
    return int(np.prod(a.shape[1:])) if a.ndim > 1 else 1


def encode_array(arr: npt.NDArray[Any], level: int = 9) -> bytes:
    """Lossless and bit-exact; picks the smallest of three codings of the samples.

    - byte-shuffle + zstd: the k-th byte of every value grouped together, which puts the
      slowly changing high bytes of smooth float signals next to each other (every version).
    - column delta + byte-shuffle + zstd: each column (axis 0 is time) stored column-major as
      its first value and then differences of consecutive bit patterns (wrapping integer
      subtraction, so floats come back bit-exact); smooth signals and regular timestamps
      become runs of small numbers (format v6).
    - column delta + bit-shuffle + zstd: the same, with the j-th bit of every value grouped
      together instead of bytes (format v6).
    """
    a = np.ascontiguousarray(arr)
    k = a.dtype.itemsize
    level_c = _zstd().ZstdCompressor(level=level)
    plain = bytes(level_c.compress(_shuffle(a.reshape(-1).view(np.uint8), k)))
    if k not in _UINT or a.size < 2 or a.dtype.kind == "O":
        return plain
    cols = _columns(a)
    u = a.reshape(-1, cols).view(_UINT[k])
    d = u.copy()
    d[1:] -= u[:-1]
    flat = np.ascontiguousarray(d.T).reshape(-1).view(np.uint8)
    best, mode = plain, MODE_SHUFFLE
    for m, data in ((MODE_DELTA, _shuffle(flat, k)), (MODE_DELTA_BITS, _bitshuffle(flat, k))):
        out = _HEAD.pack(DELTA_MAGIC, m, cols, a.size) + level_c.compress(data)
        if len(out) < len(best):
            best, mode = out, m
    return best if mode != MODE_SHUFFLE else plain


def decode_array(data: bytes, dtype: str, shape: tuple[int, ...]) -> npt.NDArray[Any]:
    dt = np.dtype(dtype)
    k = dt.itemsize
    if data[:4] == DELTA_MAGIC:
        _, mode, cols, n = _HEAD.unpack_from(data, 0)
        raw = np.frombuffer(_zstd().ZstdDecompressor().decompress(data[_HEAD.size :]), np.uint8)
        b = _unbitshuffle(raw, k, n) if mode == MODE_DELTA_BITS else _unshuffle(raw, k)
        d = np.frombuffer(b.tobytes(), _UINT[k]).reshape(cols, -1)
        u = np.cumsum(d, axis=1, dtype=_UINT[k]).T  # wraps like the encoder's subtraction
        if shape == (-1,):
            shape = (n,)
        return np.ascontiguousarray(u).view(dt).reshape(shape)
    raw = np.frombuffer(_zstd().ZstdDecompressor().decompress(data), dtype=np.uint8)
    if shape == (-1,):  # a 1-D array of whatever length was stored
        shape = (raw.size // k,)
    n = int(np.prod(shape)) if shape else 1
    if k > 1 and n:
        raw = raw.reshape(k, n).T.copy()
    out: npt.NDArray[Any] = np.frombuffer(raw.tobytes(), dtype=dt).reshape(shape).copy()
    return out
