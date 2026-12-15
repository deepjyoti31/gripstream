"""Low-level .gsx shard file: header, segments, msgpack footer, trailer.

Layout (all integers little-endian):

    header   b"GSX0" | u16 version | u16 flags | u32 reserved
    segments raw bytes, back to back
    footer   msgpack map (see FORMAT.md)
    trailer  u64 footer_offset | u64 footer_length | b"GSX0"
"""

from __future__ import annotations

import struct
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

MAGIC = b"GSX0"
FORMAT_VERSION = 3
_HEADER = struct.Struct("<4sHHI")
_TRAILER = struct.Struct("<QQ4s")


def _msgpack() -> Any:
    try:
        import msgpack
    except ImportError as e:  # pragma: no cover
        raise ImportError("packing needs msgpack: pip install 'gripstream[compress]'") from e
    return msgpack


class ShardFileWriter:
    """Append segments to a shard file, then write the footer on close."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._f: IO[bytes] = open(self.path, "wb")  # noqa: SIM115
        self._f.write(_HEADER.pack(MAGIC, FORMAT_VERSION, 0, 0))
        self.closed = False

    @property
    def size(self) -> int:
        return self._f.tell()

    def append(self, data: bytes) -> tuple[int, int]:
        """Write one segment; return (offset, length)."""
        offset = self._f.tell()
        self._f.write(data)
        return offset, len(data)

    def close(self, footer: dict[str, Any]) -> int:
        """Write footer and trailer; return the final file size."""
        packed = _msgpack().packb(footer, use_bin_type=True)
        offset = self._f.tell()
        self._f.write(packed)
        self._f.write(_TRAILER.pack(offset, len(packed), MAGIC))
        size = self._f.tell()
        self._f.close()
        self.closed = True
        return size


def read_footer_ranged(read: Callable[[int, int], bytes], size: int, name: str) -> dict[str, Any]:
    """Footer of a shard read through `read(offset, length)` (local or remote ranged reads)."""
    magic, version, _, _ = _HEADER.unpack(read(0, _HEADER.size))
    if magic != MAGIC:
        raise ValueError(f"{name}: not a .gsx shard")
    if version > FORMAT_VERSION:
        raise ValueError(f"{name}: format version {version} is newer than this gripstream")
    offset, length, tail = _TRAILER.unpack(read(size - _TRAILER.size, _TRAILER.size))
    if tail != MAGIC:
        raise ValueError(f"{name}: truncated shard (bad trailer)")
    footer: dict[str, Any] = _msgpack().unpackb(read(offset, length), raw=False)
    return footer


def read_footer(path: str | Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        magic, version, _, _ = _HEADER.unpack(f.read(_HEADER.size))
        if magic != MAGIC:
            raise ValueError(f"{path}: not a .gsx shard")
        if version > FORMAT_VERSION:
            raise ValueError(f"{path}: format version {version} is newer than this gripstream")
        f.seek(-_TRAILER.size, 2)
        offset, length, tail = _TRAILER.unpack(f.read(_TRAILER.size))
        if tail != MAGIC:
            raise ValueError(f"{path}: truncated shard (bad trailer)")
        f.seek(offset)
        footer: dict[str, Any] = _msgpack().unpackb(f.read(length), raw=False)
        return footer
