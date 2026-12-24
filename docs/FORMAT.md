# .gsx dataset format (v7)

Status: v7, implemented in `gripstream.format`. Any change bumps `FORMAT_VERSION` in
`format/shard.py` and is recorded under [Version history](#version-history).

## Dataset folder

```
dataset/
  manifest.json      name, streams (kind, shape, dtype, rate), pack options, episodes
                     (index, shard, local position, length, duration, task), shards, totals
  norm_stats.json    per state/action stream: count, mean, std, min, max, p01, p99 (exact, over
                     finite values: NaN and inf samples are left out of each dimension)
  annotations.json   optional: human review (rating, tags, notes, marks); see below
  quality.json       optional: automatic quality-check report, read by the review dashboard
  labels.json        optional: model captions, steps and success guesses (gripstream label)
  edits.json         optional: trims, cut sections and splits (review dashboard); see below
  embeddings.npz     optional: frame embeddings for visual search (gripstream embed)
  duplicates.json    optional: exact and near-duplicate episodes (gripstream dedupe)
  scores.json        optional: learned quality score per episode (gripstream score)
  reviews.json       optional: every reviewer's own review (gripstream review --team)
  queues.json        optional: review queues (gripstream review --team)
  masks/             optional: object masks per frame (gripstream masks track); see below
  blur.json          optional: boxes blurred in each frame (gripstream blur, record --blur)
  operators.json     optional: who recorded each episode (record --operator); see below
  evals.json         optional: policy evaluation runs and rollout outcomes (gripstream eval)
  influence.json     optional: each episode's influence on a policy's held-out loss
                     (gripstream influence)
  shards/
    shard-00000.gsx
    shard-00001.gsx
```

A shard holds whole episodes. The writer closes a shard once it passes `shard_bytes`
(default 256 MB), so episodes never span shards.

The optional files name episodes by their position in the manifest, so they belong to the dataset
they were written for. A pack that replaces the dataset in a folder moves them to
`replaced-<UTC time>/` there (`gripstream.sidecars`); readers ignore such folders.

`manifest.json` stream entries carry an optional `"names"` list with one name per column when
the source names them (LeRobot `info.json` names, ALOHA joint names). Readers ignore it if
absent; the quality checks use it to find gripper columns and label flags.

Camera and depth stream entries (v3) list their stored renditions (see
[Renditions](#renditions)):

```
"renditions": {"224x224": {"shape": [224, 224, 3], "mode": "stretch" | "pad" | "crop"}}
```

and each episode lists a hash per rendition, kept apart from `stream_hashes` so that the
fingerprint covers full-resolution data only:

```
episodes[i]:   "rendition_hashes": {"<stream>@224x224": hex}
```

Datasets packed with a quality floor have `"min_psnr"` (dB) in `"pack"`, and their camera
streams the CRF their chunks start at and the worst frame that was checked (readers ignore
these; they are not part of the fingerprint, and the shard format is unchanged):

```
"crf": int                (also in the entries of "renditions")
"worst_psnr": float       dB, against the source frames
```

Some chunks are stored at a lower CRF, where the floor asked for it. `append`, `resume` and the
tools that encode chunks again take these settings from here (`format.floor.stream_quality`).
A merge keeps the lowest floor of its sources, or none if one has none.

Streams read from a ROS recording carry an optional `"ros"` entry (readers ignore it if
absent; it is not part of the fingerprint), used by `gripstream play`:

```
"ros": {"topic": str, "type": "pkg/msg/Name", "field": str (optional), "frame_id": str,
        "encoding": str (Image) | "format": str (CompressedImage),
        "names": [str] (JointState names), "sizes": [int] (array lengths in field order)}
```

Sensor stream entries (v5) add: `wrench` entries get default `"names"` (`force.x`,
`force.y`, `force.z`, `torque.x`, `torque.y`, `torque.z`) when the source has none, and
`audio` entries add `"sample_rate": float` (samples per second). It is that of the first episode;
the footer entry of every episode has its own.

Depth stream entries (v2) add:

```
"depth_unit":  float   metres per depth value as read (0.001 for millimetres), for every episode;
                       older versions could append or merge episodes in another unit, so readers
                       take the unit in an episode's footer, where it has one
"depth_step":  float   float depth only: source units per stored step in stepped chunks
                       (kept for the whole dataset so appended episodes match)
"intrinsics":  {"fx", "fy", "cx", "cy", "width", "height"}   optional, from ROS CameraInfo
                       or the reader; pixels, for the image size in "width" and "height"
```

Camera stream entries can have `"intrinsics"` too. They are those of the first episode. An episode
with others, because it was recorded with another camera, lists its own in its manifest entry, and
null for a stream whose source gave none. A stream that is not listed has those of its entry:

```
episodes[i]:   "intrinsics": {"<stream>": {"fx", "fy", "cx", "cy", "width", "height"} | null}
```

`GsxDataset.intrinsics(ep, name)` reads them. The field needed no new format version: shards are
unchanged, and readers that do not know it (0.5.1 and older) ignore it and take the stream entry's
for every episode, as they always did. It is not part of the fingerprint, which covers samples only.
Datasets that 0.5.1 or older merged, appended to or packed from several cameras lack the field, so
their stream entry may be wrong for some of their episodes.

Every dataset written by gripstream 0.2 or later also carries content hashes and lineage
(optional fields; readers ignore them if absent, `gripstream hash` adds them to older
datasets):

```
"hash_algo":   "sha256"
"fingerprint": hex     sha256 of the stream layout (name, kind, shape, dtype, sorted by name)
                       followed by the ordered episode hashes; equal fingerprints mean equal samples
"lineage":     [{"op": "pack" | "subset" | "split" | "merge" | "append" | "hash" | "rendition"
                       | "apply-edits" | "blur",
                 "time": iso8601, "gripstream_version": str, ...op fields}]
episodes[i]:   "hash": hex, "stream_hashes": {"<stream>": hex}
```

While a pack runs, the manifest is rewritten (atomically) after every closed shard with
`"in_progress": true` and only the episodes in closed shards, so an interrupted dataset is
readable and `pack --resume` continues it. A `pack` or `append` lineage step records `source`,
`first` (first source episode position) and `episodes` (how many it added).

Packing the same frames twice on one machine gives the same bytes, and so the same fingerprint,
with every codec on the CPU encoders (the Jetson's hardware encoder has not been checked). H.265
chunks also name the CPU features x265 used, so they differ between CPU types. Before v0.5, two
H.264 packs, or two H.265 packs of frames up to 64 pixels wide, could differ in fingerprint,
because x264 and x265 read unset memory. Copies made by the dataset tools always keep their
hashes.

A stream hash is sha256 over its stored segments in footer order (timestamps, then chunks),
each prefixed by its length as u64 little-endian. An episode hash is sha256 over its stream
hashes sorted by value, so it does not depend on stream names. Hashes cover the stored bytes,
so the dataset tools (which copy segments) keep them, and checking them needs no decoding.
`subset` and `split` append their step to the parent's lineage with the parent's
`source_fingerprint`; `merge` starts a new lineage whose step lists its `inputs` (path,
fingerprint, episode count and each input's own lineage).

Policy rollouts recorded by `gripstream eval` (or tagged with `gripstream eval tag`) carry an
optional link on their manifest episode, which readers ignore if absent and the dataset tools
copy along:

```
episodes[i]:   "eval": {"run": str (run id in evals.json), "checkpoint": sha256 of the policy
                        file, "train_fingerprint": fingerprint of the training dataset or null,
                        "preprocessor": sha256 of the preprocessor file or null,
                        "seed": int or null}
```

The link is not part of the fingerprint (which covers samples only), so tagging rollouts
after the fact leaves the fingerprint unchanged. The shard format is unchanged.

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
footer    msgpack map | u32 CRC32 of the header and the map (v7)
trailer   u64 footer offset | u64 footer length | b"GSX0"
```

The footer length in the trailer counts the msgpack map only.

Footer:

```
{"version": 7,
 "blocks": bytes,                                 (v7; see Checksums)
 "episodes": [
   {"index": int, "task": str | null, "length": int,
    "streams": {
      "<name>": {"kind": "camera" | "depth" | "points" | "state" | "action" | "other"
                         | "wrench" | "tactile" | "audio",
                 "dtype": str, "shape": [per-sample dims], "length": int,
                 "codec": "h264" | "h265" | "av1" | "ffv1" | "flac" | "opus" | "zstd-shuffle",
                 "container": "packets",          (camera, FFV1 depth and tactile, audio)
                 "timestamps": [offset, length],
                 "chunks": [[offset, length, first sample, sample count], ...],
                 ...depth fields below}}}]}
```

FFV1 depth streams (v2) add:

```
"pix_fmt":         "gray16le"
"intra":           true     every packet is a keyframe: any frame decodes on its own
"depth_unit":      float    metres per value
"depth_tables":    int      chunks stored through a value table
"depth_step":      float    float depth: source units per stored step (stepped chunks)
"depth_invalid":   "nan" | "zero"   float depth: what a stored 0 reads back as
"depth_max_error": float    float depth: largest error in metres over stepped chunks
```

Depth stored with zstd (`--depth-codec zstd`, or integers that do not fit 16 bits even
through tables) carries only `"depth_unit"`.

Tactile streams stored with FFV1 (v5) add `"pix_fmt": "gray" | "gray16le" | "bgr0"` and
`"intra": true`. Audio streams (v5) add:

```
"sample_rate":     float    samples per second in this episode
"timestamp_runs":  true     the timestamps segment holds runs, not one stamp per sample
```

Up to 0.5.1 packing wrote the stream entry's rate for every episode, also where the audio of one was
recorded at another. Such an episode has no `"timestamp_runs"`, and its timestamps tell its rate:
`GsxDataset.sample_rate(episode, stream)` looks at them.

With `"timestamp_runs"`, the timestamps segment is a (runs, 2) float64 array of
`[first sample, time of that sample]`; sample `i` of the run that starts at sample `s` with
time `t` is at `t + (i - s) / sample_rate`, computed in float64 exactly like that (the writer
checks that this gives back every stamp bit for bit, and stores the stamps as they are when
it does not, or when it would take more than one run per 64 samples).

Camera and depth streams (v3) may add renditions, each with its own chunks in the same shard:

```
"renditions": {"224x224": {"shape": [224, 224, 3], "mode": str, "codec": str,
                           "container": "packets",     (video and FFV1 depth)
                           ...the stream's depth fields,
                           "chunks": [[offset, length, first sample, sample count], ...]}}
```

### Checksums

`"blocks"` (v7) holds one entry per stored block, in file order:

```
u32 length | u32 CRC32 of the block's bytes
```

Blocks lie back to back from the end of the header (offset 16) to the footer, so the lengths
give their offsets and every stored byte belongs to one block. A block is the smallest range a
reader fetches. That is a whole segment, except in chunks with `"intra": true` (FFV1 depth and
tactile), which readers fetch in part: there the chunk's header (depth value table, extradata
and packet sizes) is one block and each packet another.

Readers check every block they use and raise `CorruptShardError`, which names the shard,
episode, stream and chunk, instead of returning samples decoded from damaged bytes. CRC32 is
the one zlib and PNG use (`zlib.crc32`); it is there to catch accidental damage, not deliberate
changes. The block table is not part of the content hashes or the fingerprint, so a dataset
keeps its fingerprint when the dataset tools copy it from an older format. Shards from before v7 have no checksums:
they are read unchecked, and the tools compare their episodes with the manifest's hashes before
copying them.

## Segment codecs

| Stream kind | Codec | Notes |
| --- | --- | --- |
| camera | AV1 (default for new packs since M51; SVT-AV1 encode, dav1d decode), H.264, H.265, or FFV1 (lossless) | each chunk holds raw encoded packets, starts on a keyframe and decodes on its own (layout below): one GOP, or several of a [copied video](#copied-video); odd frame sizes are edge-padded to even for H.264 and AV1 and cropped on read |
| depth | FFV1 `gray16le`, all keyframes (default), or byte-shuffle + zstd | (T, H, W); one chunk per GOP; see [Depth chunks](#depth-chunks) |
| points | zstd array (below) | (T, N, C) with x, y, z first, then optional r, g, b in [0, 1] |
| state, action, other, wrench | zstd array (below) | lossless and bit-exact; chunked every `lowdim_chunk` samples (default 1024) |
| tactile | FFV1 intra (`gray`, `gray16le`, `bgr0`) or byte-shuffle + zstd | lossless and bit-exact; FFV1 for uint8 with 1 or 3 channels and uint16 with 1 channel, one chunk per GOP; zstd for anything else |
| audio | FLAC (int16, default), Opus (`audio_codec="opus"`, lossy), or byte-shuffle + zstd | (T, channels); a chunk holds about 1 s; FLAC and zstd are bit-exact |

zstd chunks of every kind also stop at 1 MiB of raw data (`MAX_LOWDIM_CHUNK_BYTES`), so a
random read of one large sample (a point cloud, a depth image) never decompresses much more.
| timestamps | float64, zstd array (below) | one segment per stream, seconds from episode start; streams of one episode with identical timestamps point at one shared segment (v6) |

A "zstd array" segment (every byte-shuffle + zstd entry above, depth value tables included)
is one of two layouts, chosen per segment by size; readers tell them apart by the first four
bytes:

- byte-shuffle + zstd (every version): one zstd frame of the values with the k-th byte of
  every value grouped together. Starts with zstd's magic `28 B5 2F FD`.
- delta (v6): a 13-byte header `b"GSD1" | u8 mode | u32 columns | u32 values`, then one zstd
  frame. Axis 0 is time and the other axes are flattened into `columns`; each column is
  stored column-major as its first value then the differences of consecutive bit patterns,
  as unsigned integers of the value's width with wrap-around (so floats come back
  bit-exact; decode is a wrapping cumulative sum). Mode 1 then byte-shuffles the values as
  above, mode 2 bit-shuffles them: for each of a value's 8k bits in storage order (its
  first little-endian byte from bit 7 down to bit 0, then the next byte the same way), that
  bit of every value, packed MSB first per byte as `numpy.packbits` and zero-padded to whole
  bytes; that is `packbits(unpackbits(values_as_bytes.reshape(n, k), axis=1).T, axis=1)`.

Camera chunk layout (`"container": "packets"`), all integers u32 little-endian:

```
extradata length | extradata | packet count N | N packet sizes | N packets back to back
```

H.264 and H.265 are Annex B with parameter sets in band, so their extradata is empty; FFV1
needs its extradata. Chunks from the Jetson's hardware encoder (`--encoder jetson`, see
`gripstream.hwvideo`) have the same layout, one access unit per packet (they may also carry
access unit delimiters), and decode with any H.264 or H.265 decoder. Packets go straight into a long-lived decoder, with no container to open per chunk.

#### Copied video

`pack --copy-video` fills camera chunks with the packets of the source's video as they are, one per
frame and in the order the frames are shown, with the same layout. H.264 and H.265 get their
parameter sets in band; the extradata of AV1 is the `av1C` record of the source file. A chunk may
have keyframes inside. The dataset has `"copy_video": true` in `"pack"`, where `"gop_seconds"` is
the length of its chunks. `"codec"`, `"crf"` and `"min_psnr"` there hold for renditions and for the
cameras that could not be copied, so a stream's codec has to be read from the shard footer, as it
may change from episode to episode. This is an optional field that needs no new format version: v7
readers read these datasets.

Audio chunks use the same packet layout: FLAC packets of the chunk's samples (extradata is
the FLAC stream info), or Opus packets (extradata is the Opus header; the encoder delay is
trimmed and the last frame padded, so a chunk decodes to exactly its sample count, resampled
from Opus's 48 kHz to `sample_rate`). The writer checks every FLAC chunk decodes bit-exact and
falls back to zstd for the whole stream if one does not.

Reading sample `i` of a camera stream decodes the chunk that contains it from its keyframe up
to sample `i` and no further.

### Depth chunks

An FFV1 depth chunk starts with a value table, then the camera packet layout:

```
table length (u32) | table: byte-shuffle + zstd array of the stream dtype (may be empty)
extradata length | extradata | packet count N | N packet sizes | N packets back to back
```

Every frame is one FFV1 keyframe of 16-bit samples (`g=1`, level 3), so reading depth frame
`i` reads the chunk header and that frame's packet only. A stored sample `q` means:

- with a table: `table[q - 1]`, or NaN for `q = 0` (integers never store 0 this way). The
  table holds the chunk's distinct values sorted by value; float values are kept by their
  bits (`-0.0`, `inf`), NaN payloads are not;
- without a table, integer streams: `q` itself;
- without a table, float streams: `q * depth_step` (computed as `q / (1 / depth_step)` when
  that is a whole number), and `q = 0` reads as NaN or 0 by `depth_invalid`.

The writer uses a table for float chunks with at most 65535 distinct values, unless the
first frame of the episode has more than 16384 (continuous depth, stepped throughout) or a
`depth_resolution` was asked for; for integer chunks that use at most half of the values
between their minimum and maximum; and for every chunk of integer depth outside 0..65535.
Other chunks are stepped.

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
                  "segments_by": "human" | null,   "human": a person marked or changed them
                  "success": true | false | null, "success_p": float | null,
                  "success_answer": str, "camera": str, "model": str,
                  "seconds": float, "created": ISO-8601 UTC}}}
```

`success_p` is the model's probability of answering "yes" when the backend exposes token
probabilities (the in-process `transformers` backend does); `success` is `success_p >= 0.5`,
or parsed from the text answer otherwise. Segment times use the camera's timestamps.
`gripstream label` keeps segments that a person marked (`"segments_by"`, or `"model": "human"`)
unless `--overwrite` is given. The version is the file's own and is independent of
`FORMAT_VERSION`.

### Object masks

`masks/` is written by `gripstream masks track` and the dashboard's mask editor, and read
with `gripstream.masks.Masks` and the loaders (`masks=True`). One file per episode keeps an
edit cheap and lets the loader read only the episodes it samples.

```
masks/index.json
{"format": "gsx-masks", "version": 1, "dataset": str, "updated": ISO-8601 UTC,
 "labels": [str],            class list; label images number pixels by place + 1
 "model": str | null,        SAM and detector of the last tracking run
 "episodes": {"<position>": {"index": int, "updated": ISO-8601 UTC,
   "cameras": {"<camera>": {"objects": {"<id>": label}, "frames": int}}}}}

masks/<position>.json
{"format": "gsx-masks-episode", "version": 1, "index": int,
 "cameras": {"<camera>": {"size": [H, W],
   "objects": {"<id>": {"label": str, "source": "model" | "human" | "model+human",
     "prompt": {"text": str} | {"points": [[x, y]], "labels": [1 | 0]} | {"box": [x0, y0, x1, y1]}
               (with "frame": int) | absent,
     "updated": ISO-8601 UTC, "by": str | absent,
     "frames": {"<frame>": {"counts": str, "score": float | absent, "edited": true | absent}}}}}}}
```

Masks are COCO run-length encodings over the stored frame size: column-major (Fortran
order), alternating runs starting with background, counts written in COCO's compact string
form (the same as `pycocotools`). A frame with no entry has an empty mask; `<frame>` is the
stored frame number of the camera stream. Boxes are not stored: `gripstream.masks.rle.bbox`
gives the box of a mask. Object ids are per camera and per episode; the class is the label.
The version is the sidecar's own and is independent of `FORMAT_VERSION`.

### evals.json (version 1)

`gripstream eval` (`gripstream.evals`) writes the runs and every rollout's outcome; the
catalog and the review dashboard read it:

```
{"format": "gsx-evals", "version": 1, "updated": ISO-8601 UTC, "dataset": str,
 "runs": {
   "<run id>": {"name": str, "created": ISO-8601 UTC,
                "checkpoint": {"path": str, "sha256": hex, "bytes": int},
                "train_dataset": {"fingerprint": hex | null, "name": str | null,
                                  "path": str | null},
                "preprocessor": {"path", "sha256", "dataset_fingerprint",
                                 "dataset_name"} | null,
                "policy": str | null,
                "env": {"kind": "sim" | "real", "id": str | null, "kwargs": {}},
                "settings": {"episodes", "seed", "max_steps", "fps", ...},
                "env_reported": {"episodes": int, "successes": int} | null,
                "summary": {"episodes", "judged", "successes", "success_rate",
                            "ci95": [lo, hi], "metrics": {name: mean}}}},
 "episodes": {
   "<position>": {"index": int, "run": str, "seed": int | null,
                  "success": true | false | null,
                  "metrics": {"return", "max_reward", "final_reward", "steps",
                              "success_step", "max_<info key>", ...}}}}
```

Run ids are the first 10 hex digits of the checkpoint hash and a random suffix. `summary` is
recomputed from `episodes` on every write (`ci95` is the 95% Wilson interval of the success
rate over judged rollouts); readers that need exact numbers recompute it the same way.
`env_reported` is what the environment (or the operator) reported while the run was
recorded, kept so the per-episode outcomes can be checked against it. `subset`, `split` and
`merge` carry the file over and re-key it; merged inputs keep their run ids unless two clash.

### influence.json (version 1)

`gripstream influence` (`gripstream.influence`) writes it; the dashboard and
`subset --min-influence` read it:

```
{"format": "gsx-influence", "version": 1, "created": ISO-8601 UTC, "dataset": str,
 "method": "combined" | "tracin" | "cosine" | "loss",
 "model": {"kind": "probe", "config": {...}, "camera", "state_streams", "action_stream",
           "precondition": "adam" | null} | {"kind": "custom", "checkpoints": [str]},
 "heldout": {"kind": "folds", "folds": int} | {"kind": "positions", "positions": [int]}
            | {"kind": "dataset", "path": str} | {"kind": "custom"},
 "folds": [{"train": int, "heldout": int, "heldout_loss": float,
            "checkpoint_heldout_loss": [float], "checkpoint_weights": [float]}],
 "episodes": {
   "<position>": {"index": int, "score": float, "heldout_term": float | null,
                  "loss_term": float | null, "oof_loss_term": float | null, "rank": int,
                  "final_loss": float | null, "fold": int}},
 "confirmation": [{"group": "lowest" | "random-<k>", "positions": [int],
                   "heldout_loss_all": float, "heldout_loss_without": float,
                   "delta": float}],
 "copied_from": {"path": str, "episodes": int}}   (only in copies made by subset/split)
```

`score` is a robust z-score (median 0, scaled by 1.4826 times the median absolute
deviation): negative episodes raise the held-out loss. `heldout_term` is the standardised
gradient-similarity (TracIn) term and `loss_term` the standardised loss of the episode
(both summed over checkpoints with the learning-rate weights). With cross-fitted folds,
`oof_loss_term` is the standardised loss of the episode under the fold model that did not
train on it, and `loss_term` includes it. With `combined` the score is
`0.5 * heldout_term - loss_term`, standardised again. `final_loss` is the policy's loss on the
episode at the last checkpoint. Episodes in a held-out set given by position are not scored.

### Episode edits

`edits.json` is written by the review dashboard (and `gripstream edits --clear`) and read
with `gripstream.edits.Edits`:

```
{"format": "gsx-edits", "version": 1, "updated": ISO-8601 UTC, "dataset": str,
 "episodes": {
   "<position>": {"index": int,
                  "start": s | null,          keep samples with t >= start
                  "end": s | null,            keep samples with t < end
                  "cuts": [[a, b], ...],      drop samples with a <= t < b (sorted, merged)
                  "splits": [s, ...],         a new episode starts at each (sorted)
                  "updated": ISO-8601 UTC, "by": str | null}}}
```

Times are the episode's stream timestamps; each stream is cut by its own. The kept ranges, cut again
at every split, are the episodes of the edited view ("pieces"); a cut separates the parts on its
sides. A piece in which some stream has no sample is dropped. Episodes without edits are left out
and the file is removed when none are left, so reverting every edit leaves the dataset as packed.
Loaders and `export` apply the edits; `gripstream apply-edits` writes a clean copy whose manifest
episodes record `"origin": {..., "edit": {"pos", "part", "t_start", "t_end", "length", "index"}}`.
Subtask boundaries made in the dashboard are `labels.json` segments with `"segments_by": "human"`
(and `"model": "human"` on episodes that had no model labels). The version is the file's own and is
independent of `FORMAT_VERSION`.

`embeddings.npz` is written by `gripstream embed` and read with
`gripstream.embed.EmbeddingIndex`. It is a NumPy `.npz` archive (no pickles) with one row per
embedded frame:

```
meta     uint8[]        UTF-8 JSON: {"format": "gsx-embeddings", "version": 1,
                        "created", "updated": ISO-8601 UTC, "dataset": str, "model": str,
                        "dim": int, "logit_scale": float | null, "logit_bias": float | null,
                        "config": {embed options}, "cameras": [camera stream names],
                        "episodes": {"<position>": episode content hash | null}}
vectors  float16 (N, D) unit-length frame embeddings
episode  int32 (N,)     episode position in manifest.json
camera   int16 (N,)     index into meta.cameras
t        float64 (N,)   frame time in the episode (the camera's timestamps)
frac     float32 (N,)   where the frame sits in the episode, 0 (first) to 1 (last)
```

Rows are sorted by episode, camera and time. `meta.episodes` records each embedded episode's
content hash at embedding time, so a later run re-embeds an episode whose hash changed.
`logit_scale` and `logit_bias` turn a text-image cosine into SigLIP's match probability
`sigmoid(scale * cos + bias)`.

`duplicates.json` is written by `gripstream dedupe` and read with
`gripstream.embed.load_duplicates`:

```
{"format": "gsx-duplicates", "version": 1, "created": ISO-8601 UTC, "dataset": str,
 "method": {"embeddings": model | null, "trajectory_stream": str | null,
            "episodes_without_embeddings": [position], "config": {thresholds},
            "num_episodes": int},
 "summary": {"pairs": int, "exact_pairs": int, "groups": int, "redundant_episodes": int},
 "pairs": [{"a": position, "b": position (a < b), "exact": bool,
            "visual": mean cosine of time-aligned frames | null,
            "trajectory": RMS state difference in standard deviations at the best time
                          shift | null,
            "duration_ratio": float}],
 "groups": [[position, ...]],               (sorted; the first member is the one to keep)
 "episodes": {"<position>": {"group": int, "size": int, "duplicate_of": position | null}}}
```

`scores.json` is written by `gripstream score` (and the dashboard's **Train from ratings**)
and read with `gripstream.scoring.load_scores`:

```
{"format": "gsx-scores", "version": 1, "created": ISO-8601 UTC, "dataset": str,
 "model": {"kind": "logistic", "features": [name], "center": [float], "scale": [float],
           "weights": [float], "bias": float, "l2": float},
 "training": {"labels": str, "good": int, "bad": int, "cv_auc": float | null,
              "cv_accuracy": float, "cv_folds": int, "l2": float, "l2_grid": {str: float},
              "sources": ["motion of <stream>", "quality.json", "labels.json",
                          "embeddings.npz"] (the inputs that were present)},
 "features": {name: description},
 "weights": [{"feature": name, "weight": float, "description": str}],   (largest first)
 "episodes": {"<position>": {"index": int, "p_good": float, "rating": "good" | "bad" | null,
                             "top": [{"feature": name, "contribution": float, "z": float}]}}}
```

`p_good` is `sigmoid(bias + sum(weights * clip((x - center) / scale, -6, 6)))` over the
episode's features `x` (missing features count as `center`); `top` lists the three largest
terms of that sum. `model` is everything needed to score another dataset
(`gripstream score --model`); there `training` holds `auc_on_this_dataset` and
`missing_features` instead of the cross-validation fields.

`reviews.json` and `queues.json` are written by `gripstream review --team` (read with
`gripstream.review.Reviews` and `gripstream.review.Queues`). Each reviewer's review has the
shape of an `annotations.json` entry; `final` is an admin's override:

```
{"format": "gsx-reviews", "version": 1, "dataset": str,
 "episodes": {"<position>": {"index": int,
                             "reviews": {"<user>": {annotation entry, as above}},
                             "final": {"rating": "good" | "bad" | null, "by": user,
                                       "time": ISO-8601 UTC, "note": str} | null}}}

{"format": "gsx-queues", "version": 1,
 "queues": {"<id>": {"id": str, "name": str, "episodes": [position],
                     "reviews_per_episode": int, "assignees": [user] | null,
                     "created": ISO-8601 UTC, "created_by": user, "closed": bool}}}
```

`operators.json` is written by the teleop operator app (`gripstream record --operator`,
`gripstream.record.OperatorApp`) and read with `gripstream.record.read_operators`:

```
{"version": 1,
 "episodes": {"<position>": {"index": int, "operator": str | null, "task": str | null,
                             "duration_s": float, "warnings": [live check],
                             "recorded_at": ISO-8601}},
 "discarded": [{"index", "operator", "task", "duration_s", "warnings", "at"}],
 "failed": [{"index", "operator", "task", "status": "rejected" | "failed", "error", "at"}]}
```

Live checks are `frozen_camera`, `dropped_stream`, `no_data`, `gripper_idle`,
`episode_too_short` and `episode_too_long`.

In team mode `annotations.json` holds the consensus (final rating, else the majority once an
episode has enough ratings; tags merged, notes joined with author names), so every reader of
`annotations.json` sees the team's verdict.

`blur.json` is written by `gripstream blur` (and by `record --blur`) and read with
`gripstream.blur.load_blur`. Only episodes with at least one blurred frame are listed:

```
{"format": "gsx-blur", "version": 1, "created": ISO-8601 UTC, "dataset": str,
 "models": {"faces" | "people": {"name": str, "sha256": hex, "licence": str}},
 "options": {BlurOptions fields: faces, people, face_score, person_score, margin, hold_s,
             min_side, tile, method, streams},
 "episodes": {
   "<position>": {"index": int,
                  "streams": {"<camera>": {
                      "frames": int,                  frames with at least one box
                      "chunks": [chunk index],        chunks encoded again (gripstream blur)
                      "total_chunks": int,
                      "boxes": {"<frame>": [[x0, y0, x1, y1, score], ...]}}}}}}
```

Boxes are in pixels of the stored frame, already grown by `margin`, and include the boxes
held from neighbouring frames (`hold_s`). A blurred copy's lineage ends with a `blur` step:
`source`, `source_fingerprint`, `faces`, `people`, `models`, `options`, `streams` and the
counts `episodes`, `frames`, `detections`, `chunks_blurred` and `chunks_copied` (record-time
blurring adds `"at": "record"` and has no chunk counts). Chunks that are not listed were
copied byte for byte, so they keep their bytes and hashes. The version is the file's own and
is independent of `FORMAT_VERSION`.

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

## Renditions

A rendition is a smaller copy of a camera or depth stream for training at that size
(`pack --rendition 224x224`, `gripstream rendition add`). It has the same chunk boundaries
(first sample and count) and codec as its stream and is coded the same way, at its own shape.
Readers open it as the stream `"<name>@224x224"`, with the stream's timestamps. Frames are
fit to the size by `mode`: `stretch` resizes to it, `pad` resizes to fit inside and pads with
black (cameras) or 0 and NaN (integer and float depth), `crop` resizes to cover and keeps the
centre. Cameras use an area filter and depth nearest-neighbour. Stream hashes and the
fingerprint do not include renditions; `rendition_hashes` cover each rendition's chunks the
same way.

## Version history

- v7: checksums. The footer gains `"blocks"`, the length and CRC32 of every stored block, and
  is followed by a CRC32 of its own (see [Checksums](#checksums)). Segments are stored as in
  v6, so content hashes and fingerprints do not change. Readers still read v0 to v6 shards.

- v6: low-dim, points, tactile and audio zstd segments and timestamps may use the delta
  layout (`GSD1` header, see [Segment codecs](#segment-codecs)); streams of one episode with
  identical timestamps share one timestamp segment. Readers still read v0 to v5 shards.

- v5: `wrench`, `tactile` and `audio` stream kinds (see `gripstream.sensors`): FFV1 tactile
  chunks with `pix_fmt` `gray`, `gray16le` or `bgr0`; FLAC and Opus audio chunks; audio
  timestamps stored as runs (`"timestamp_runs"`); `"sample_rate"` on audio streams; the
  manifest episode `"length"` no longer counts audio samples (it counts the longest other
  stream). Readers still read v0 to v4 shards.

- v4: H.265 camera chunks (`"codec": "h265"`, from the CPU's libx265 or the Jetson's
  hardware encoder). Nothing else changed; readers still read v0 to v3 shards.

- v3: renditions (`"renditions"` in footer and manifest stream entries, `rendition_hashes`
  per episode). Readers still read v0, v1 and v2 shards.
- v2: `depth` and `points` stream kinds; FFV1 `gray16le` depth chunks with value tables;
  depth fields in the footer and manifest; zstd chunks capped at 1 MiB raw. Readers still
  read v0 and v1 shards.
- v1: camera chunks are raw packet chunks (`"container": "packets"`). Opening one MP4 per
  chunk cost about 1 ms of demuxer and decoder setup per random read, more than decoding a
  96x96 frame; dropping the container also saves 10 to 20% of camera bytes. Readers still
  read v0 shards.
- v0: camera chunks were one small MP4 (Matroska for FFV1) per GOP.

## Pack profiles

| Profile | GOP | Use |
| --- | --- | --- |
| `balanced` | 1 s | default with AV1, where ALOHA packs are more than 2x smaller than H.264 `compact` ones at the same quality; a random read decodes 4x fewer frames |
| `compact` | 4 s | default with the other codecs: smallest files; fast with the `chunk` or `block` loader shuffle, slow with a global shuffle of large frames |
| `random_access` | 0.5 s | shuffled training on large or many cameras; about 5x faster than `compact` under a global or block shuffle on 480x640 ALOHA data, for 17% more bytes |

`gop_seconds`, `codec`, `crf` and `min_psnr` can be set directly in `PackOptions`. With
`copy_video` and no `gop_seconds`, chunks are as long as the profile allows in whole GOPs of the
source, or one GOP where that is longer.
