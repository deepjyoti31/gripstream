# Sharing on the Hugging Face Hub

A packed dataset can live in a Hugging Face dataset repo: push it once, then pull it on
another machine or stream it straight into training with an `hf://` URL. Needs
`pip install 'gripstream[hub]'` (it adds `huggingface_hub`).

```bash
gripstream push data/so101_gsx you/so101-gsx --private   # one commit
gripstream info hf://datasets/you/so101-gsx               # look before downloading
gripstream pull you/so101-gsx --out data/so101_gsx        # resumable, hash checked
```

```python
from gripstream.loader import GsxTorchDataset

ds = GsxTorchDataset("hf://datasets/you/so101-gsx", chunk_len=16)  # no full download
```

## Signing in

Reading a public repo needs nothing. Pushing, and reading a private repo, need a token with
the right access: pass `--token`, set `HF_TOKEN`, or run `hf auth login` once. In Python the
functions take `token=`, and streaming takes `storage_options={"token": ...}`. A private
repo that the token cannot read reports "no such dataset repo, or it is private".

## What a push uploads

The repo holds the dataset folder as it is on disk: `manifest.json`, `norm_stats.json`, the
sidecars (`labels.json`, `annotations.json`, `quality.json`, `embeddings.npz`, the object masks in
`masks/`) and any other top-level files, the shards that the manifest lists, and a dataset card
(`README.md`). Hidden files, other folders and shards the manifest does not list stay local. Every
push is a single commit:

- files whose content did not change are not uploaded again, and a push with no changes makes
  no commit at all;
- shards the manifest no longer lists (after `gripstream subset` or a repack) are deleted in
  the same commit;
- a dataset that is still being packed (`in_progress` in the manifest) is refused.

`--dry-run` lists what would be uploaded and deleted. `--revision v2` commits to a branch
(created from `main` if missing), `--path-in-repo sub/folder` puts the dataset in a folder so
one repo can hold several, and `--create-pr` opens a pull request instead of committing.

The generated card lists the streams, tasks, size and fingerprint, and shows how to pull or
stream the data. `--card auto` (the default) uploads your own `README.md` if the dataset folder
has one, and never overwrites a card on the Hub that gripstream did not write; `--card always`
regenerates it and `--card never` leaves it alone. The Hub's table viewer is turned off in the
card because shards are not a table format.

## Pulling

`gripstream pull` downloads everything a push uploads into a folder and then recomputes every
episode's content hash from the shard bytes (no decoding, so it takes seconds). Shards that fail are
fetched once more; if they still fail, the command exits with the failing episodes. Running the same
pull again after an interruption downloads only what is missing. `--no-shards` fetches only the
manifest, stats and sidecars, and `--no-verify` skips the hash check.

The fingerprint of the pulled copy equals the fingerprint of the pushed dataset, so a training
run that logs it can be traced back to the exact Hub commit.

## Streaming

`hf://datasets/<namespace>/<name>[@revision][/folder]` URLs work in every loader, like the
other [remote datasets](loading.md#remote-datasets): shards are read with range requests into
the shared on-disk block cache, and only the blocks a run touches are downloaded. When the
dataset opens, the revision (default `main`) is resolved to its current commit and every
worker reads that commit, so a push during a training run never mixes two versions. A
40-character commit hash in the URL pins it for good:

```python
ds = GsxTorchDataset("hf://datasets/you/so101-gsx@5f0c1d7e...", chunk_len=16)
```

`ds.ds.store.warm()` fetches everything up front, for example before going offline.
