"""M44 check: a blurred copy keeps every stream and chunk without a detection bit-exact.

    python benchmarks/m44_bitexact.py SOURCE BLURRED [--json out.json]

Streams the blur did not touch must have the same stream hash as the source; in blurred
camera streams every chunk not listed in blur.json must hold the same stored bytes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gripstream.blur import load_blur
from gripstream.format import GsxDataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("blurred")
    ap.add_argument("--json")
    a = ap.parse_args()
    src, out = GsxDataset(a.source, cache_bytes=0), GsxDataset(a.blurred, cache_bytes=0)
    blur = load_blur(a.blurred) or {"episodes": {}}
    s_eps, o_eps = src.manifest["episodes"], out.manifest["episodes"]
    assert len(s_eps) == len(o_eps)
    r = {
        "episodes": len(s_eps),
        "streams_same": 0,
        "streams_blurred": 0,
        "chunks_same": 0,
        "chunks_reencoded": 0,
        "mismatches": [],
    }
    for pos, (se, oe) in enumerate(zip(s_eps, o_eps, strict=True)):
        touched = blur["episodes"].get(str(pos), {}).get("streams", {})
        for name, h in se["stream_hashes"].items():
            if name not in touched:
                if oe["stream_hashes"][name] == h:
                    r["streams_same"] += 1
                else:
                    r["mismatches"].append([pos, name, "stream hash"])
                continue
            r["streams_blurred"] += 1
            listed = set(touched[name]["chunks"])
            n = len(src._stream(pos, name).chunks)
            for ci in range(n):
                if ci in listed:
                    r["chunks_reencoded"] += 1
                elif src.read_chunk(pos, name, ci) == out.read_chunk(pos, name, ci):
                    r["chunks_same"] += 1
                else:
                    r["mismatches"].append([pos, name, ci])
    r["ok"] = not r["mismatches"]
    print(json.dumps(r, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1) + "\n")
    raise SystemExit(0 if r["ok"] else 1)


if __name__ == "__main__":
    main()
