# Trimming and splitting episodes

Recorded episodes often start before the operator is ready, end after the task is done, or
hold a section that should not be learned from (a regrasp, a reset, a person walking into
view). The review dashboard edits them without touching the shards:

| Key | Button | What it does |
| --- | --- | --- |
| `[` | Start here | the episode starts at the frame under the cursor |
| `]` | End here | the episode ends after the frame under the cursor |
| `x` | Cut section | press at the first frame to drop, move, press again at the last one |
| `s` | Split here | a new episode starts at the frame under the cursor |
| `p` | Step boundary | a new subtask step starts here (type its name in the list) |

Removed time is dimmed and hatched on the timeline and the plots, splits are amber lines, and
the panel shows how many episodes and frames the edited episode makes. Each edit has an undo
button, and "Revert edits" puts the episode back as it was. Edited episodes carry an "edited"
badge in the list. In [team mode](team-review.md) only admins edit.

## Where edits go

Trims, cuts and splits are stored as time ranges in `edits.json` next to `manifest.json`
(layout in [the shard format](../FORMAT.md#episode-edits)); subtask steps go to
`labels.json` as steps, the same place `gripstream label` writes them, so
[language conditioning](loading.md) can use them. Times are in the episode's own timestamps:
a start keeps samples at or after it, an end keeps samples before it, and a cut drops
`start <= t < end`. Every stream is cut by its own timestamps.

The kept ranges, cut again at each split, become separate episodes. A cut also separates the
parts on its two sides, so no training window spans the dropped section.

## Who honours them

- **Loaders.** `GsxFrameDataset` and everything built on it (`GsxTorchDataset`,
  `NumpyLoader`, the JAX helpers, `MixtureDataset`, `make_dataloader`) read the edited view
  by default: no sample comes from a removed range and windows (`delta_timestamps`,
  `chunk_len`) pad at piece ends as they do at episode ends. Pass `edits=False` for the
  stored episodes. `episodes=` still names source positions.
- **Export.** `gripstream export` writes the edited episodes (`--no-edits` for the stored
  ones).
- **Dataset tools.** `subset`, `split` and `merge` copy whole episodes and carry their edits
  along in the copy's `edits.json`.
- **apply-edits.** `gripstream apply-edits data/pusht_gsx data/pusht_clean` writes a clean
  copy in which each kept piece is an episode. Chunks wholly inside a kept range are copied
  byte for byte; only the video chunks a cut passes through are decoded and encoded again
  (FFV1 and depth stay exact). Its samples match what the loader reads from the edited source,
  review marks and `labels.json` steps are cut to each piece, and `quality.json` is left out
  because its flags may no longer apply.

```bash
gripstream edits data/pusht_gsx                 # what is edited, and the edited view
gripstream edits data/pusht_gsx --clear 3,7     # revert episodes 3 and 7 (or --clear all)
gripstream apply-edits data/pusht_gsx data/pusht_clean
```

With no edits left, the edited view has the dataset's own fingerprint, and an `apply-edits`
copy is byte for byte the same data, so it has that fingerprint too.

Episode indices follow the dataset tools: the source index is kept unless a split makes two
pieces share one, then pieces are numbered 0 to N-1 (in the loader and in `apply-edits`
alike). Timestamps stay those of the source; `frame_index` counts from each piece's start.
A piece shorter than some stream's sample period (no sample of that stream in it) is dropped
and listed by `gripstream edits`.
