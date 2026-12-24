# Dataset tools and versioning

`subset`, `split` and `merge` build new datasets from packed ones by copying the compressed
segments of the chosen episodes byte for byte, so nothing is decoded or re-encoded and samples
read back bit-identical. They take seconds even for large camera datasets. Norm stats are
recomputed, and `annotations.json`, `quality.json` and `edits.json` (dashboard trims, cuts
and splits, see [Trimming and splitting episodes](editing.md)) follow their episodes to the
new positions. Each output episode records where it came from (`origin` in the manifest) and keeps
its camera [intrinsics](depth.md#intrinsics).

```bash
gripstream subset data/aloha_gsx -o data/aloha_clean --quality warn          # drop failed episodes
gripstream subset data/aloha_gsx -o data/aloha_good --select good+tag:grasp  # from the review dashboard
gripstream subset data/aloha_gsx -o data/aloha_lowdim --streams observation.state,action
gripstream split  data/aloha_gsx -o data/aloha_splits --ratios train=0.8,val=0.1,test=0.1 --seed 0
gripstream merge  data/day1_gsx data/day2_gsx -o data/all_gsx --rename cam_top=cam_high
```

Filters (all commands that select): `--episodes 0,3,5-9`, `--task REGEX`, `--select` (review
ratings and tags; join with `+`), `--quality pass|warn`, `--min-length N`. `split` shuffles
with `--seed` and can `--stratify-task`; it writes `splits.json` with the source positions of
every split. `merge` needs the same streams (kind, shape, dtype, depth unit) in every source:
rename them, pick some with `--streams`, or keep the shared ones with `--common-streams`. Episode
indices are renumbered when they collide. The same tools are in `gripstream.tools` for Python.

`--overwrite` replaces everything in an output folder that is not empty. The new dataset takes the
old one's place once it is complete, so an error or a refused merge leaves the old one as it was; the
disk needs room for both. An output folder that is a source, or has one in it, is refused.

## Versioning and lineage

Every packed dataset records a sha256 content hash per episode and stream, a dataset
fingerprint, and the steps that made it. Hashes cover the stored bytes, so the dataset tools
keep them and checking needs no decoding.

```bash
gripstream verify data/aloha_gsx --hash-only     # catch bit rot or a bad copy in seconds
gripstream diff data/aloha_gsx data/aloha_clean  # episodes only in a, only in b, shared
gripstream log data/aloha_clean                  # pack -> subset (filters, source fingerprint)
gripstream hash data/old_gsx                     # add hashes to a dataset packed before 0.2
```

Reads are checked too: since shard format v7 every stored block has a checksum, so damaged
bytes stop training with a `CorruptShardError` that names the shard, episode, stream and chunk
instead of feeding the policy wrong samples. Datasets packed before that are read unchecked;
copying one with `gripstream subset data/old_gsx -o data/new_gsx` adds checksums and keeps its
fingerprint.

Equal fingerprints mean the two datasets read back the same samples, so a training run can
log the fingerprint and be traced back to its exact data.
