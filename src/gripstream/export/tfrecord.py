"""TFRecord files of `tf.train.Example` records, written without TensorFlow or protobuf.

`encode_example` serializes `{key: bytes list | numeric array}` (floats become a FloatList,
integers and bools an Int64List, lists of bytes a BytesList); `example_parts` gives the same
bytes as pieces so that large episodes are written without being joined in memory.
`TFRecordWriter` frames records with the masked CRC32C checksums that TensorFlow checks.
CRC32C uses `google-crc32c` when installed (part of the `rlds` extra) and a slow pure-Python
table otherwise.
"""

from __future__ import annotations

import struct
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np

# -- protobuf -------------------------------------------------------------------------------


def _varint(n: int) -> bytes:
    n &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _varints(arr: np.ndarray[Any, Any]) -> bytes:
    """Packed varints of an integer array (two's complement for negatives), vectorised."""
    v = np.asarray(arr).astype(np.int64, copy=False).ravel().view(np.uint64)
    if v.size == 0:
        return b""
    if int(np.max(v)) < 0x80:
        return v.astype(np.uint8).tobytes()
    cols = []
    rest = v.copy()
    nbytes = np.ones(v.shape, dtype=np.int64)
    for i in range(10):
        cols.append((rest & np.uint64(0x7F)).astype(np.uint8))
        rest >>= np.uint64(7)
        more = rest > 0
        if i < 9:
            nbytes += more
        if not more.any():
            break
    mat = np.stack(cols, axis=1)  # (n, k) little-endian 7-bit groups
    k = mat.shape[1]
    pos = np.arange(k)[None, :]
    cont = pos < (nbytes[:, None] - 1)
    mat = (mat | (cont.astype(np.uint8) << 7)).astype(np.uint8)
    keep = pos < nbytes[:, None]
    return bytes(mat[keep].tobytes())


Parts = tuple[list[bytes], int]  # byte pieces in order, and their total length


def _ld(num: int, parts: list[bytes], size: int) -> Parts:
    """A length-delimited field around `parts`; the payload pieces are not copied."""
    head = _varint(num << 3 | 2) + _varint(size)
    return [head, *parts], len(head) + size


def _feature(value: Any) -> Parts:
    if isinstance(value, list):  # BytesList
        parts: list[bytes] = []
        size = 0
        for v in value:
            p, n = _ld(1, [v], len(v))
            parts += p
            size += n
        return _ld(1, parts, size)
    arr = np.asarray(value)
    if arr.dtype.kind == "f":  # FloatList, packed
        payload = arr.astype("<f4").tobytes()
        return _ld(2, *_ld(1, [payload], len(payload)))
    payload = _varints(arr)  # Int64List, packed
    return _ld(3, *_ld(1, [payload], len(payload)))


def example_parts(features: dict[str, Any]) -> Parts:
    """A serialized `tf.train.Example` as byte pieces, so large values are never copied."""
    parts: list[bytes] = []
    size = 0
    for k, v in features.items():
        key = k.encode()
        kp, ks = _ld(1, [key], len(key))
        vp, vs = _ld(2, *_feature(v))
        ep, es = _ld(1, kp + vp, ks + vs)
        parts += ep
        size += es
    return _ld(1, parts, size)


def encode_example(features: dict[str, Any]) -> bytes:
    """Serialize {key: list of bytes | numeric array} as a `tf.train.Example`."""
    parts, _ = example_parts(features)
    return b"".join(parts)


# -- CRC32C (Castagnoli) ----------------------------------------------------------------------


def _table() -> list[int]:
    out = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ (0x82F63B78 & -(c & 1))
        out.append(c)
    return out


_TABLE = _table()


def _crc32c_py(data: bytes, crc: int = 0) -> int:
    c = crc ^ 0xFFFFFFFF
    t = _TABLE
    for b in data:
        c = t[(c ^ b) & 0xFF] ^ (c >> 8)
    return c ^ 0xFFFFFFFF


def _crc32c_impl() -> Any:
    try:
        import google_crc32c

        if google_crc32c.implementation == "c":
            return google_crc32c.extend
    except ImportError:  # pragma: no cover
        pass
    return lambda crc, data: _crc32c_py(data, crc)  # pragma: no cover


_extend = _crc32c_impl()


def crc32c(data: bytes, crc: int = 0) -> int:
    """CRC32C of `data`, continuing from `crc` (the CRC of the bytes before it)."""
    return int(_extend(crc, data))


def _mask(c: int) -> int:
    return (((c >> 15) | (c << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def masked_crc(data: bytes) -> int:
    return _mask(crc32c(data))


class TFRecordWriter:
    """Append records to a TFRecord file; tracks the record count and bytes written."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._f = open(self.path, "wb")  # noqa: SIM115
        self.records = 0
        self.bytes = 0

    def write(self, record: bytes | Parts) -> None:
        """Append one record: serialized bytes, or (pieces, total length) from
        `example_parts`, which is written piece by piece without joining."""
        parts, size = ([record], len(record)) if isinstance(record, bytes) else record
        head = struct.pack("<Q", size)
        self._f.write(head + struct.pack("<I", masked_crc(head)))
        crc = 0
        for part in parts:
            self._f.write(part)
            crc = crc32c(part, crc)
        self._f.write(struct.pack("<I", _mask(crc)))
        self.records += 1
        self.bytes += size + 16

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> TFRecordWriter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def write_tfrecord(path: str | Path, records: list[bytes]) -> None:
    """Write `records` to one TFRecord file."""
    with TFRecordWriter(path) as w:
        for r in records:
            w.write(r)
