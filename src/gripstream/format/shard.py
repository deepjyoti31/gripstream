"""Low-level .gsx shard file: header, segments, msgpack footer, trailer.

Layout (all integers little-endian):

    header   b"GSX0" | u16 version | u16 flags | u32 reserved
    segments raw bytes, back to back
    footer   msgpack map (see FORMAT.md) | u32 CRC32 of the header and the map
    trailer  u64 footer_offset | u64 footer_length | b"GSX0"

Since format v7 the footer lists the length and CRC32 of every stored block (`BlockSums`), and
readers check each block they use.
"""

from __future__ import annotations

import struct
import zlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import IO, Any

import numpy as np

MAGIC = b"GSX0"
FORMAT_VERSION = 7
CHECKED_VERSION = 7  # the first version whose footer carries checksums
_HEADER = struct.Struct("<4sHHI")
_TRAILER = struct.Struct("<QQ4s")
_U32 = struct.Struct("<I")
_BLOCK = struct.Struct("<II")  # one entry of the footer's block table: length | CRC32
_BLOCK_DTYPE = np.dtype([("length", "<u4"), ("crc32", "<u4")])


class CorruptShardError(ValueError):
    """Stored bytes of a shard do not match their checksum (or the shard is cut short)."""


def _msgpack() -> Any:
    try:
        import msgpack
    except ImportError as e:  # pragma: no cover
        raise ImportError("packing needs msgpack: pip install 'gripstream[compress]'") from e
    return msgpack


class BlockSums:
    """The checksums of a shard's stored blocks (format v7).

    A block is the smallest range a reader fetches: a whole segment, or for chunks read in
    part (see `read_parts`) their header and each packet. Blocks lie back to back from the end
    of the file header, so their lengths give their offsets.
    """

    def __init__(self, table: bytes) -> None:
        t = np.frombuffer(table, _BLOCK_DTYPE)
        self.crc32 = t["crc32"]
        self.starts = np.empty(len(t) + 1, np.int64)  # start of each block, then the end
        self.starts[0] = _HEADER.size
        np.cumsum(t["length"], dtype=np.int64, out=self.starts[1:])
        self.starts[1:] += _HEADER.size

    def length_at(self, offset: int) -> int:
        """Length of the block that starts at `offset`."""
        i = int(np.searchsorted(self.starts, offset))
        return int(self.starts[i + 1] - self.starts[i])

    def matches(self, offset: int, length: int, data: bytes) -> bool:
        """Whether `data`, read from [offset, offset + length), is what was written there. The
        range must be made of whole blocks."""
        end = offset + length
        i, j = (int(k) for k in np.searchsorted(self.starts, (offset, end)))
        if j >= len(self.starts) or self.starts[i] != offset or self.starts[j] != end:
            return False
        if len(data) != length:
            return False
        view = memoryview(data)
        for k in range(i, j):
            block = view[int(self.starts[k]) - offset : int(self.starts[k + 1]) - offset]
            if zlib.crc32(block) != self.crc32[k]:
                return False
        return True


def read_parts(kind: str, meta: Mapping[str, Any], data: bytes) -> list[int] | None:
    """Lengths of the parts of a chunk that readers fetch on their own, for
    `ShardFileWriter.append`; None when the chunk is always read whole.

    Chunks of keyframes only (footer `meta` with `"intra"`: FFV1 depth and tactile) are read as
    their header (a depth chunk's value table, extradata and packet sizes) and then the packets
    asked for.
    """
    if not meta.get("intra"):
        return None
    pos = 0
    if kind == "depth":  # u32 table bytes | value table
        pos = 4 + int(_U32.unpack_from(data, 0)[0])
    pos += 4 + int(_U32.unpack_from(data, pos)[0])  # u32 extradata bytes | extradata
    count = int(_U32.unpack_from(data, pos)[0])
    sizes = struct.unpack_from(f"<{count}I", data, pos + 4)
    return [pos + 4 + 4 * count, *sizes]


class ShardFileWriter:
    """Append segments to a shard file, then write the footer on close. Every segment's
    checksum goes into the footer."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._f: IO[bytes] = open(self.path, "wb")  # noqa: SIM115
        self._f.write(_HEADER.pack(MAGIC, FORMAT_VERSION, 0, 0))
        self._blocks = bytearray()
        self.closed = False

    @property
    def size(self) -> int:
        return self._f.tell()

    def append(self, data: bytes, parts: Sequence[int] | None = None) -> tuple[int, int]:
        """Write one segment; return (offset, length). `parts` (see `read_parts`) gives the
        lengths of the pieces that need a checksum of their own because they are read alone."""
        if parts is not None and sum(parts) != len(data):
            raise ValueError(f"parts add up to {sum(parts)} bytes of a {len(data)} byte segment")
        offset = self._f.tell()
        self._f.write(data)
        view, pos = memoryview(data), 0
        for n in (len(data),) if parts is None else parts:
            self._blocks += _BLOCK.pack(n, zlib.crc32(view[pos : pos + n]))
            pos += n
        return offset, len(data)

    def close(self, footer: dict[str, Any]) -> int:
        """Write footer and trailer; return the final file size."""
        packed = _msgpack().packb({**footer, "blocks": bytes(self._blocks)}, use_bin_type=True)
        header = _HEADER.pack(MAGIC, FORMAT_VERSION, 0, 0)
        offset = self._f.tell()
        self._f.write(packed)
        self._f.write(_U32.pack(zlib.crc32(packed, zlib.crc32(header))))
        self._f.write(_TRAILER.pack(offset, len(packed), MAGIC))
        size = self._f.tell()
        self._f.close()
        self.closed = True
        return size


class EpisodeTable:
    """The episodes of a shard footer, unpacked one at a time when asked for.

    A shard can hold tens of thousands of short episodes. Unpacked, their entries take about
    ten times the memory of the packed footer, in every loader worker.
    """

    def __init__(self, packed: bytes) -> None:
        self._packed = b""
        self._ends = np.zeros(1, np.int64)  # where the entries start and end in `packed`
        self.fields: dict[str, Any] = {}  # the rest of the footer
        u = _msgpack().Unpacker(raw=False, max_buffer_size=max(1, len(packed)))
        u.feed(packed)
        for _ in range(u.read_map_header()):
            key = u.unpack()
            if key != "episodes":
                self.fields[key] = u.unpack()
                continue
            n = u.read_array_header()
            self._ends = np.empty(n + 1, np.int64)
            self._ends[0] = u.tell()
            for i in range(n):
                u.skip()
                self._ends[i + 1] = u.tell()
            a, b = int(self._ends[0]), int(self._ends[-1])
            self._packed = packed[a:b]
            self._ends -= a

    def __len__(self) -> int:
        return len(self._ends) - 1

    def __getitem__(self, i: int) -> dict[str, Any]:
        if not 0 <= i < len(self):
            raise IndexError(i)
        entry = self._packed[int(self._ends[i]) : int(self._ends[i + 1])]
        out: dict[str, Any] = _msgpack().unpackb(entry, raw=False)
        return out

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return (self[i] for i in range(len(self)))


def _footer_bytes(read: Callable[[int, int], bytes], size: int, name: str) -> tuple[int, bytes]:
    """(format version, msgpack map) of a shard's footer, checked against its CRC32 (v7)."""
    header = read(0, _HEADER.size)
    if len(header) != _HEADER.size or header[:4] != MAGIC:
        raise ValueError(f"{name}: not a .gsx shard")
    _, version, _, _ = _HEADER.unpack(header)
    if version > FORMAT_VERSION:
        raise ValueError(f"{name}: format version {version} is newer than this gripstream")
    trailer = read(max(0, size - _TRAILER.size), _TRAILER.size)
    if len(trailer) != _TRAILER.size or trailer[-4:] != MAGIC:
        raise CorruptShardError(f"{name}: truncated shard (bad trailer)")
    offset, length, _ = _TRAILER.unpack(trailer)
    crc_bytes = _U32.size if version >= CHECKED_VERSION else 0
    if offset + length + crc_bytes + _TRAILER.size != size:
        raise CorruptShardError(f"{name}: damaged shard (the trailer does not fit the file)")
    data = read(offset, length + crc_bytes)
    packed = data[:length]
    if crc_bytes and data[length:] != _U32.pack(zlib.crc32(packed, zlib.crc32(header))):
        raise CorruptShardError(f"{name}: checksum mismatch in the shard footer")
    return version, packed


def _drop_unchecked_blocks(version: int, footer: dict[str, Any], name: str) -> None:
    """Only trust a block table whose footer was checked."""
    if version < CHECKED_VERSION:
        if int(footer.get("version", 0)) >= CHECKED_VERSION:
            raise CorruptShardError(f"{name}: damaged shard (header and footer versions differ)")
        footer.pop("blocks", None)


def read_episode_table(
    read: Callable[[int, int], bytes], size: int, name: str
) -> tuple[EpisodeTable, BlockSums | None]:
    """Episodes and checksums of a shard read through `read(offset, length)` (local or remote
    ranged reads). Shards from before format v7 have no checksums (None)."""
    version, packed = _footer_bytes(read, size, name)
    table = EpisodeTable(packed)
    _drop_unchecked_blocks(version, table.fields, name)
    blocks = table.fields.pop("blocks", None)
    return table, BlockSums(blocks) if blocks is not None else None


def read_footer(path: str | Path) -> dict[str, Any]:
    """The whole footer of a local shard file. From format v7 it is checked against its CRC32,
    and its `"blocks"` hold the table for `BlockSums`."""
    with open(path, "rb") as f:

        def read(offset: int, length: int) -> bytes:
            f.seek(offset)
            return f.read(length)

        version, packed = _footer_bytes(read, Path(path).stat().st_size, str(path))
    footer: dict[str, Any] = _msgpack().unpackb(packed, raw=False)
    _drop_unchecked_blocks(version, footer, str(path))
    return footer
