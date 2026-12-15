# Visual search and duplicates

```bash
uv sync --extra embed                        # transformers, torch, pillow, sentencepiece
gripstream embed data/libero_gsx             # SigLIP 2 on this machine's CPU (or --device cuda)
gripstream search data/libero_gsx "moka pot on the stove"   # best moments, one per episode
gripstream search data/libero_gsx --like 12@3.5   # moments that look like episode 12 at 3.5 s
gripstream search data/libero_gsx --similar 12    # episodes that look most like episode 12
gripstream dedupe data/libero_gsx            # exact and near-duplicate episodes
gripstream subset data/libero_gsx -o data/libero_dedup --drop-duplicates
```

## Embeddings

`gripstream embed` runs an image-text model (default `google/siglip2-base-patch16-224`) over
frames of every camera of every episode, about one frame per second (`--every-s`), at least 4
and at most 16 per camera (`--min-frames`, `--max-frames`), first and last frame included.
The unit vectors go to `embeddings.npz` next to the manifest, with each frame's episode,
camera, time and position in the episode (layout in [the format spec](../FORMAT.md)).

Embedding is incremental: episodes already embedded with an unchanged content hash are
skipped, so after `pack --append` it only embeds the new episodes. `subset`, `split` and
`merge` copy the embeddings of the episodes they keep. Switching models needs `--overwrite`.

On 4 CPU cores SigLIP 2 base embeds about 10 frames per second including decoding: 379
LIBERO episodes with 2 cameras (12,128 frames) took about 21 minutes.

## Search

A text query is embedded with the same model and compared with every stored frame; each
episode is represented by its best frame, so results are moments ("at 4.2 s on the wrist
camera") rather than whole episodes. SigLIP's sigmoid turns the cosine into a match
probability, shown next to each result; scores are only comparable between queries through
that probability. `--like POS@T` and `--similar POS` need no model: they compare stored
vectors only.

On LIBERO-10 (`lerobot/libero_10`, 379 episodes of 10 tasks, two 256x256 cameras) a query that
names one object puts episodes showing it first for large objects: "moka pot", "microwave",
"basket" and "stove" fill all 10 of the top 10, "plate" 9. Small objects are harder: "book in
a caddy" finds 3 of 10 (labelled grocery boxes outrank the book). A whole task string as the
query picks the right task in 55 percent of the top 10 on average, against 10 percent by
chance; tasks that differ only in which two groceries go in the basket are the hardest. A
query takes about 1.7 s on CPU, most of it the text encoder.

## Near-duplicates

`gripstream dedupe` looks for three kinds of evidence:

- **exact**: equal episode content hashes (identical stored bytes), no model needed;
- **trajectory**: the robot state (or the first action stream) resampled on a fixed time
  grid and scaled by the dataset's standard deviation; two episodes score the RMS
  difference at the time shift (up to `--max-shift-s`, 1 s) that fits them best, so a copy
  with a few frames trimmed from either end still lines up with its original;
- **visual**: each camera is sampled at 8 evenly spaced points of the episode and two
  episodes score the mean cosine of matching frames.

A pair is a near-duplicate when its trajectories are at most 0.12 standard deviations apart
after the best shift, its durations are within 20 percent, and, when `embeddings.npz`
exists, its frames agree visually (mean cosine at least 0.9). Only candidate pairs whose
coarse trajectory signatures are close are compared in full, so a dataset of thousands of
episodes takes seconds. A dataset with no low-dim stream falls back to the visual score
alone with a stricter threshold (0.98). Groups are joined transitively; the first episode
of a group is the one to keep. `duplicates.json` lists pairs with their evidence and groups;
`--drop-list` prints the positions to remove, and `subset` or `split --drop-duplicates`
leave them out.

The trajectory is the deciding signal on purpose. Two different demonstrations of the same
task in the same scene look almost the same to an image model (LIBERO's 50 takes per task
score 0.95 and up against each other), and they often follow similar paths, but a person
never repeats a path to within a tenth of a standard deviation over the whole episode. A
re-encoded copy does, even after lossy video compression and trimming.

Checked with `benchmarks/embed_real_data.py`, which plants 20 copies of random episodes in
a real dataset and runs `dedupe`. Each copy has 0 to 5 frames cut from each end, noise at
0.1 percent of each low-dim value's spread, and its cameras re-encoded at a lower quality
(H.264 CRF 30). The robomimic files are the low-dim HDF5 releases, so they test the
trajectory alone:

| Dataset | Episodes | Planted found | False pairs | Largest planted distance | Smallest distance between originals |
| --- | --- | --- | --- | --- | --- |
| robomimic can (mh) | 300 | 20 / 20 | 0 | 0.030 | 0.126 |
| robomimic square (mh) | 300 | 20 / 20 | 0 | 0.034 | 0.167 |
| robomimic lift (mh) | 300 | 20 / 20 | 0 | 0.001 | 0.155 |
| LIBERO-10, 2 cameras | 379 | 20 / 20 | 0 | 0.050 | 0.160 |

On LIBERO the visual score alone could not have done it: the planted copies score 0.946 and
up against their originals, while the closest pair of distinct demonstrations scores 0.970.

Results are in `benchmarks/results/dedupe_robomimic_*.json` and
`benchmarks/results/embed_libero_10.json`.

## In the dashboard

With `embeddings.npz` present, `gripstream review` adds:

- a **Visual** switch next to the search box (key `v`): type a description and press Enter;
  the episode list becomes the ranked matches with a thumbnail of the best frame, and a click
  opens the episode at that moment. The model is loaded on the first search.
- **Similar episodes** in the side panel, and **Find moments like this frame** (key `f`),
  which ranks moments of other episodes by how much they look like the current frame.

With `duplicates.json` present, redundant copies carry a `copy` badge, a filter shows groups,
copies, or hides copies, and the side panel lists an episode's duplicates with the evidence.
