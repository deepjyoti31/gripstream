# .gsx dataset format (v1)

Status: v1, implemented in `gripstream.format`. The layout may change until v1; any change
bumps `FORMAT_VERSION` in `format/shard.py` and is recorded here.

## Dataset folder

```
dataset/
  manifest.json      name, streams (kind, shape, dtype, rate), pack options, episodes
                     (index, shard, local position, length, duration, task), shards, totals
  norm_stats.json    per state/action stream: count, mean, std, min, max, p01, p99 (exact)
  annotations.json   optional: human review (rating, tags, notes, marks); see below
  quality.json       optional: automatic quality-check report, read by the review dashboard
  labels.json        optional: model captions, steps and success guesses (gripstream label)
  shards/
    shard-00000.gsx
    shard-00001.gsx
```

A shard holds whole episodes. The writer closes a shard once it passes `shard_bytes`
(default 256 MB), so episodes never span shards.

`manifest.json` stream entries carry an optional `"names"` list with one name per column when
the source names them (LeRobot `info.json` names, ALOHA joint names). Readers ignore it if
absent; the quality checks use it to find gripper columns and label flags.

Every dataset written by gripstream 0.2 or later also carries content hashes and lineage
(optional fields; readers ignore them if absent, `gripstream hash` adds them to older
datasets):

```
"hash_algo":   "sha256"
"fingerprint": hex     sha256 of the stream layout (name, kind, shape, dtype, sorted by name)
                       followed by the ordered episode hashes; equal fingerprints mean equal samples
"lineage":     [{"op": "pack" | "subset" | "split" | "merge" | "append" | "hash",
                 "time": iso8601, "gripstream_version": str, ...op fields}]
episodes[i]:   "hash": hex, "stream_hashes": {"<stream>": hex}
```

While a pack runs, the manifest is rewritten (atomically) after every closed shard with
`"in_progress": true` and only the episodes in closed shards, so an interrupted dataset is
readable and `pack --resume` continues it. A `pack` or `append` lineage step records `source`,
`first` (first source episode position) and `episodes` (how many it added).

H.264 encoding (x264 with mb-tree rate control) is not bit-reproducible: packing the same
frames twice can give slightly different bytes, so two separate packs of one source can
differ in fingerprint. FFV1 is reproducible. Copies made by the dataset tools always keep
their hashes.

A stream hash is sha256 over its stored segments in footer order (timestamps, then chunks),
each prefixed by its length as u64 little-endian. An episode hash is sha256 over its stream
hashes sorted by value, so it does not depend on stream names. Hashes cover the stored bytes,
so the dataset tools (which copy segments) keep them, and checking them needs no decoding.
`subset` and `split` append their step to the parent's lineage with the parent's
`source_fingerprint`; `merge` starts a new lineage whose step lists its `inputs` (path,
fingerprint, episode count and each input's own lineage).

Datasets written by the dataset tools (`subset`, `split`, `merge`) add optional fields that
readers ignore if absent: each manifest episode gets `"origin": {"dataset", "position",
"index"}` (source dataset name, position and index), the manifest gets a `"lineage"` list of
operations, and `"pack"` gets `"mixed": true` when sources were packed with different
settings (each episode's codec is always in its shard footer). Shards are copied segment by
segment, so the shard format is unchanged.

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
{"version": 1,
 "episodes": [
   {"index": int, "task": str | null, "length": int,
    "streams": {
      "<name>": {"kind": "camera" | "state" | "action" | "other",
                 "dtype": str, "shape": [per-sample dims], "length": int,
                 "codec": "h264" | "av1" | "ffv1" | "zstd-shuffle",
                 "container": "packets",          (camera streams, v1 and later)
                 "timestamps": [offset, length],
                 "chunks": [[offset, length, first sample, sample count], ...]}}}]}
```

## Segment codecs

| Stream kind | Codec | Notes |
| --- | --- | --- |
| camera | H.264 (default), AV1, or FFV1 (lossless) | each chunk is one GOP of raw encoded packets that starts on a keyframe (layout below); odd frame sizes are edge-padded to even for H.264 and AV1 and cropped on read |
| state, action, other | byte-shuffle + zstd | lossless and bit-exact; chunked every `lowdim_chunk` samples (default 1024) |
| timestamps | float64, byte-shuffle + zstd | one segment per stream, seconds from episode start |

Camera chunk layout (`"container": "packets"`), all integers u32 little-endian:

```
extradata length | extradata | packet count N | N packet sizes | N packets back to back
```

H.264 is Annex B with SPS and PPS in band, so its extradata is empty; FFV1 needs its
extradata. Packets go straight into a long-lived decoder, with no container to open per chunk.

Reading sample `i` of a camera stream decodes the chunk that contains it from its keyframe up
to sample `i` and no further.

## Sidecar files

Sidecars sit next to `manifest.json`, never inside shards, so editing them does not touch the
shard format or its version. All of them key episodes by their position in `manifest.json`
`episodes` (as a string), which is the number the loader's `episodes=` argument takes, and
repeat the source `index` so the file reads on its own.

`annotations.json` is written by `gripstream review` and read with
`gripstream.annotations.Annotations`:

```
{"format": "gsx-annotations", "version": 1, "dataset": str,
 "episodes": {
   "<position>": {"index": int, "rating": "good" | "bad" | null, "tags": [str],
                  "notes": str, "marks": [{"t": seconds from episode start, "label": str}],
                  "updated": ISO-8601 UTC}}}
```

Episodes with nothing set are left out. Writes go to a temp file and `os.replace`, so a crash
never leaves half a file. Episode times are the stream timestamps (seconds from episode start).

`quality.json` is the report of the automatic quality checks (spec below). The dashboard
reads, per episode, `status`, `score` and `flags` (`check`, `severity`, `message`, `t_start`,
`t_end`, `stream`), plus each check's `description`; it ignores any other fields.

`labels.json` is written by `gripstream label` and read with `gripstream.labels.Labels`; the
dashboard shows the caption, the steps (on the timeline and in a list) and the success guess:

```
{"format": "gsx-labels", "version": 1, "updated": ISO-8601 UTC, "dataset": str,
 "model": str (model of the last run), "config": {label options of the last run},
 "episodes": {
   "<position>": {"index": int, "caption": str,
                  "segments": [{"t_start": s, "t_end": s, "label": str}],
                  "success": true | false | null, "success_p": float | null,
                  "success_answer": str, "camera": str, "model": str,
                  "seconds": float, "created": ISO-8601 UTC}}}
```

`success_p` is the model's probability of answering "yes" when the backend exposes token
probabilities (the in-process `transformers` backend does); `success` is `success_p >= 0.5`,
or parsed from the text answer otherwise. Segment times use the camera's timestamps. The
version is the file's own and is independent of `FORMAT_VERSION`.

### quality.json (report version 1)

Written by `gripstream check` and `pack --check`; read by the review dashboard. Separate from
the shard format: changing it bumps the report's own `"version"`, not `FORMAT_VERSION`. It is
written to a temporary file and renamed, so readers never see a partial file.

```
{"format": "gsx-quality", "version": 1,
 "created": iso8601, "gripstream_version": str, "dataset": str, "source": str | null,
 "profile": "conservative" | "standard" | "strict", "video_checked": bool,
 "checks":  {"<check>": {"severity": "info" | "warn" | "fail", "description": str}},
 "config":  {every threshold used, plus "gripper" and "limits"},
 "summary": {"episodes": int, "pass": int, "warn": int, "fail": int,
             "flag_counts": {"<check>": int}},
 "episodes": {
   "<position in manifest episodes, as a string>": {
     "index": int, "length": int, "duration_s": float, "task": str | null,
     "status": "pass" | "warn" | "fail",        (worst flag severity; info does not count)
     "score": float,                            (1.0 clean; -0.5 per failing check, -0.15 per warning)
     "flags": [{"check": str, "severity": "info" | "warn" | "fail", "message": str,
                "stream": str | null,
                "start": int | null, "end": int | null,   (sample indices of stream, end exclusive)
                "t_start": float | null, "t_end": float | null,  (seconds from episode start)
                "value": float | null}],
     "metrics": {"<name>": float}}}}            (idle_frac, camera_lag_s.<cam>, max_step_frac.<stream>, ...)
```

The checks and their meaning are listed in the README. Flags are advisory; nothing in the
dataset changes when they are written.

## Version history

- v1: camera chunks are raw packet chunks (`"container": "packets"`). Opening one MP4 per
  chunk cost about 1 ms of demuxer and decoder setup per random read, more than decoding a
  96x96 frame; dropping the container also saves 10 to 20% of camera bytes. Readers still
  read v0 shards.
- v0: camera chunks were one small MP4 (Matroska for FFV1) per GOP.

## Pack profiles

| Profile | GOP | Use |
| --- | --- | --- |
| `compact` | 4 s | smallest files; fast with the `chunk` or `block` loader shuffle, slow with a global shuffle of large frames |
| `random_access` | 0.5 s | shuffled training on large or many cameras; about 5x faster than `compact` under a global or block shuffle on 480x640 ALOHA data, for 17% more bytes |

`gop_seconds`, `codec` and `crf` (default 23) can be set directly in `PackOptions`.
