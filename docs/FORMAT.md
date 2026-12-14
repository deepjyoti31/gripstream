# .gsx dataset format (v0)

Status: v0, implemented in `gripstream.format`. The layout may change until v1; any change
bumps `FORMAT_VERSION` in `format/shard.py` and is recorded here.

## Dataset folder

```
dataset/
  manifest.json      name, streams (kind, shape, dtype, rate), pack options, episodes
                     (index, shard, local position, length, duration, task), shards, totals
  norm_stats.json    per state/action stream: count, mean, std, min, max, p01, p99 (exact)
  shards/
    shard-00000.gsx
    shard-00001.gsx
```

A shard holds whole episodes. The writer closes a shard once it passes `shard_bytes`
(default 256 MB), so episodes never span shards.

## Shard file

All integers little-endian.

```
header    b"GSX0" | u16 format version | u16 flags | u32 reserved
segments  raw bytes, back to back
footer    msgpack map
trailer   u64 footer offset | u64 footer length | b"GSX0"
```

Footer:

```
{"version": 0,
 "episodes": [
   {"index": int, "task": str | null, "length": int,
    "streams": {
      "<name>": {"kind": "camera" | "state" | "action" | "other",
                 "dtype": str, "shape": [per-sample dims], "length": int,
                 "codec": "h264" | "av1" | "ffv1" | "zstd-shuffle",
                 "timestamps": [offset, length],
                 "chunks": [[offset, length, first sample, sample count], ...]}}}]}
```

## Segment codecs

| Stream kind | Codec | Notes |
| --- | --- | --- |
| camera | H.264 (default), AV1, or FFV1 (lossless) | each chunk is a small self-contained video file (MP4, or Matroska for FFV1) that starts on a keyframe, one GOP long; odd frame sizes are edge-padded and cropped on read |
| state, action, other | byte-shuffle + zstd | lossless and bit-exact; chunked every `lowdim_chunk` samples (default 1024) |
| timestamps | float64, byte-shuffle + zstd | one segment per stream, seconds from episode start |

Reading sample `i` of a camera stream decodes only the chunk that contains it, from that
chunk's keyframe forward.

## Pack profiles

| Profile | GOP | Use |
| --- | --- | --- |
| `compact` | 4 s | smallest files, sequential reads |
| `random_access` | 0.5 s | shuffled training; roughly 5x faster single-frame reads in our synthetic test |

`gop_seconds`, `codec` and `crf` (default 23) can be set directly in `PackOptions`.
