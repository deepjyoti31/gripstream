# .gsx shard format (draft v0)

Status: draft, finalised in milestone M3. Byte layout may change until v1.

## Dataset folder

```
dataset/
  manifest.json      episodes, streams, rates, task strings, shard map, format version
  norm_stats.json    per-column count, mean, std, min, max, p01, p99 for state and action
  shards/
    shard-00000.gsx
    shard-00001.gsx
```

## Shard file

A shard holds whole episodes (target size about 256 MB).

```
[header]   magic "GSX0", u16 format version, u16 flags, u64 footer offset
[segments] one or more per episode and stream, back to back
[footer]   msgpack index: episode -> stream -> segment list (offset, length, codec,
           first sample, sample count, keyframe table for video)
[trailer]  u64 footer length, magic "GSX0"
```

## Segment codecs

| Stream kind | Codec | Notes |
| --- | --- | --- |
| camera | H.264 (default) or AV1 bitstream | keyframe table enables seek then decode forward |
| state, action, other | float32, optional delta, zstd | chunked so random access decompresses one chunk |
| timestamps | float64, delta, zstd | stored per stream |

## Pack profiles

- `compact`: long GOP, highest compression, best for sequential reads.
- `random_access`: short GOP, faster seeks for shuffled training.
