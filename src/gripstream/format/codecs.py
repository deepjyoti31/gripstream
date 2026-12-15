"""Segment codecs for .gsx shards."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt


def _zstd() -> Any:
    try:
        import zstandard
    except ImportError as e:  # pragma: no cover
        raise ImportError("packing needs zstandard: pip install 'gripstream[compress]'") from e
    return zstandard


def encode_array(arr: npt.NDArray[Any], level: int = 9) -> bytes:
    """Lossless: byte-shuffle (group the k-th byte of every value together), then zstd.

    Shuffling puts the slowly changing high bytes of smooth float signals next to each other,
    which zstd compresses far better than the raw interleaved layout.
    """
    a = np.ascontiguousarray(arr)
    itemsize = a.dtype.itemsize
    raw = a.view(np.uint8).reshape(-1, itemsize).T.copy() if a.size and itemsize > 1 else a
    return bytes(_zstd().ZstdCompressor(level=level).compress(np.asarray(raw).tobytes()))


def decode_array(data: bytes, dtype: str, shape: tuple[int, ...]) -> npt.NDArray[Any]:
    dt = np.dtype(dtype)
    raw = np.frombuffer(_zstd().ZstdDecompressor().decompress(data), dtype=np.uint8)
    if shape == (-1,):  # a 1-D array of whatever length was stored
        shape = (raw.size // dt.itemsize,)
    n = int(np.prod(shape)) if shape else 1
    if dt.itemsize > 1 and n:
        raw = raw.reshape(dt.itemsize, n).T.copy()
    out: npt.NDArray[Any] = np.frombuffer(raw.tobytes(), dtype=dt).reshape(shape).copy()
    return out
