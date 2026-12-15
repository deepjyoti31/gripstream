# Dataset catalog

Once a team has more than a handful of packed datasets, the question changes from "what is in
this dataset" to "which episodes, across everything we have, show a cube being picked, passed
quality checks and were rated good". `gripstream catalog` answers it from one SQLite file that
indexes many datasets: local folders, object storage (S3, GCS, Azure, MinIO, through fsspec)
and the Hugging Face Hub.

## Build a catalog

```bash
gripstream catalog add ../data -c team.sqlite --robot so101      # every dataset under ../data
gripstream catalog add s3://robot-data/aloha_coffee -c team.sqlite --robot aloha
gripstream catalog add hf://datasets/me/pusht_gsx -c team.sqlite
gripstream catalog list -c team.sqlite
```

`-c` defaults to `$GRIPSTREAM_CATALOG`, else `catalog.sqlite`. `--robot` names the robot when
the manifest does not; `--storage-options` passes JSON credentials or endpoints to fsspec.

Per episode the catalog stores: task, length, duration, source episode index, review rating,
tags, notes and marks (`annotations.json`), quality status and flagged checks
(`quality.json`), learned score (`scores.json`), duplicate groups (`duplicates.json`),
caption, steps and success guess (`labels.json`), whether it has edits (`edits.json`) and its
frame embeddings (`embeddings.npz`, for visual search). Per dataset it stores the manifest
summary: streams and cameras, robot, source format, sizes, norm stats, fingerprint and
lineage. Shards are never read, so indexing is fast (five datasets in about 10 ms here).

## Keep it current

```bash
gripstream catalog update -c team.sqlite
```

Each dataset has a signature: size and modification time of its manifest and sidecars (the
ETag or modification time from the store for remote ones). `update` and `add` read a dataset
again only when its signature changed, so re-indexing after someone rates episodes in one
dataset touches that dataset only. `--force` re-reads anyway; `catalog remove` drops a
dataset from the index (its files stay).

## Search

```bash
gripstream catalog search "pick cube" -c team.sqlite                  # words
gripstream catalog search --task "pick|place" --robot so101 --select good --quality warn
gripstream catalog search "a gripper holding a red cube" --visual --top-k 20
```

- Words are matched the same way as the review dashboard's search box: every word must
  appear in the task, notes, tags, `#index`, `ep N`, flagged quality checks, mark labels,
  caption or step names. A word search over the catalog returns exactly what typing the
  same words in the dashboard of each dataset returns.
- Filters are the ones of `gripstream subset`: `--task` (regular expression), `--select`
  (review selection such as `good`, `not-bad`, `unreviewed`, `tag:clean`),
  `--quality pass|warn`, `--min-length`, `--max-length`, `--min-score`,
  `--drop-duplicates`, plus `--robot`, `--camera`, `--dataset` and `--source-format`. A
  filter over the catalog returns exactly what `select_episodes` returns on each dataset.
- `--visual` ranks episodes by their best-matching frame with the SigLIP model their
  embeddings were made with (`gripstream embed`); filters still apply.

`--json` prints the hits. From Python:

```python
from gripstream.catalog import Catalog, Query

cat = Catalog("team.sqlite")
hits = cat.search(Query(text="cube", annotations="good", quality="warn"))
```

## Train on a search result

A search result can become a mixture file or a new dataset:

```bash
gripstream catalog search --select not-bad --quality warn --mixture good.json --weighting episodes
gripstream catalog search --robot aloha --select good --subset ../data/aloha_good
```

The mixture file lists each dataset (with its fingerprint) and the chosen episode positions.
`load_mixture` builds a `MixtureDataset` from it, one `GsxFrameDataset` source per dataset,
weighted by frames, episodes or equally:

```python
from gripstream.catalog import load_mixture
from gripstream.loader import MixtureSampler

mix = load_mixture(
    "good.json",
    torch=True,
    image_size=(96, 96),
    normalize=True,
    key_maps=[{"observation.image": "image"}, {"observation.images.top": "image"}],
)
loader = torch.utils.data.DataLoader(
    mix, batch_size=32, sampler=MixtureSampler(mix), num_workers=4, multiprocessing_context="spawn"
)
```

Low-dim keys of different widths are padded (see [mixing datasets](loading.md)). Loading
refuses a dataset whose fingerprint changed since the search; search again or pass
`check_fingerprint=False`.

`--subset` copies the episodes into one new dataset without re-encoding (like
`gripstream merge`); datasets with different streams need `--common-streams`, which keeps the
streams they share. The new dataset's lineage names the catalog and the source positions.

## In the dashboard

```bash
gripstream review --catalog team.sqlite        # serves the catalog's local datasets
gripstream review ../data --catalog team.sqlite
```

The catalog page (`/catalog`, linked from the review top bar) has the same text box, filters
and visual search, groups hits by dataset with links into the review dashboard, downloads a
mixture file for the result, builds a subset next to the catalog file (`subsets/<name>`, then
catalogued), re-indexes changed datasets and draws the lineage graph: which datasets were
packed from which sources and which were made from others by `subset`, `split`, `merge` or
`apply-edits`. In [team mode](team-review.md) only admins build subsets or re-index.

```bash
gripstream catalog lineage -c team.sqlite --dot | dot -Tsvg > lineage.svg
```
