"""Turn a freshly packed dataset into one with format v6 shards (no checksums), for tests and
benchmarks of reading older data."""

from __future__ import annotations

import json
from pathlib import Path

from gripstream.format.shard import _HEADER, _TRAILER, MAGIC, _msgpack, read_footer


def downgrade_to_v6(root: str | Path) -> None:
    """Rewrite the shards of a local dataset in place the way format v6 stored them: the same
    segments at the same offsets, without the footer's block table and CRC."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    for shard in manifest["shards"]:
        path = root / shard["file"]
        footer = read_footer(path)
        footer.pop("blocks", None)
        raw = path.read_bytes()
        offset = int(_TRAILER.unpack(raw[-_TRAILER.size :])[0])
        packed = _msgpack().packb({**footer, "version": 6}, use_bin_type=True)
        head = _HEADER.pack(MAGIC, 6, 0, 0)
        trailer = _TRAILER.pack(offset, len(packed), MAGIC)
        path.write_bytes(head + raw[_HEADER.size : offset] + packed + trailer)
        shard["bytes"] = path.stat().st_size
    manifest["version"] = 6
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1))
