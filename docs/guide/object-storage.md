# Object storage: S3, MinIO, GCS, Azure

`gripstream push` and `pull` also take bucket URLs, so a lab can keep its datasets on its own
MinIO server or in a cloud bucket, upload only what changed, and stream them into training
without a full download.

```bash
pip install 'gripstream[s3]'        # or [gcs], [azure], or [cloud] for all three

gripstream push data/so101_gsx s3://lab-data/so101                                # AWS S3
gripstream push data/so101_gsx s3://lab-data/so101 --endpoint http://minio:9000  # MinIO
gripstream push data/so101_gsx gs://lab-data/so101                                # GCS
gripstream push data/so101_gsx az://lab-data/so101                                # Azure

gripstream info s3://lab-data/so101 --endpoint http://minio:9000
gripstream pull s3://lab-data/so101 --out data/so101_gsx --endpoint http://minio:9000
```

```python
from gripstream.loader import GsxTorchDataset

ds = GsxTorchDataset(
    "s3://lab-data/so101",
    chunk_len=16,
    storage_options={"endpoint_url": "http://minio:9000"},  # leave out for AWS
)
```

Any other fsspec URL that can be written to works the same way (`file://` for a mounted
network share, for example). Plain `namespace/name` and `hf://` still go to the
[Hugging Face Hub](hub.md).

## Credentials and endpoints

Each store reads its usual credentials:

| Store | Package | Credentials |
| --- | --- | --- |
| S3, MinIO, Ceph, R2 | `s3fs` | `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`, `~/.aws` profiles, instance roles |
| Google Cloud Storage | `gcsfs` | application default credentials (`gcloud auth application-default login`) |
| Azure Blob Storage | `adlfs` | `AZURE_STORAGE_CONNECTION_STRING`, or `AZURE_STORAGE_ACCOUNT_NAME` plus a key or Azure AD |

`--endpoint` points `s3://` at MinIO or another S3-compatible server (the same as
`AWS_ENDPOINT_URL`), `gs://` at an emulator, and `az://` at an account host. Anything else
goes through `--storage-option KEY=VALUE` (or `-S`, repeatable), which is passed to the
fsspec file system: `-S profile=lab`, `-S anon=true`, `-S account_name=labstore`. In Python
the same settings are `storage_options={...}` and `endpoint=`.

## What a push does

The bucket prefix holds the dataset folder as it is on disk: the shards the manifest lists,
`manifest.json`, `norm_stats.json`, the sidecars (with the object masks in `masks/`) and any other
top-level files. Hidden files, other folders and shards the manifest does not list stay local. Next
to the dataset the push writes `.gripstream-index.json` with the SHA-256, size and server ETag of
every file.

- **Only changed files are uploaded.** The push hashes the local files (hashes are cached in
  `.gripstream/` inside the dataset folder, keyed by size and modification time) and skips
  every file whose hash the index already records. An index entry only counts while the
  server still reports the ETag it recorded, so a file someone replaced by hand is uploaded
  again. A second push of an unchanged dataset sends nothing at all.
- **Readers never see a half-pushed dataset.** Shards go first, then the sidecars, then
  `manifest.json`. A loader streaming from the prefix during a push keeps reading the old
  manifest's shards until the new manifest lands.
- **Interrupted pushes resume.** Run the same command again. Files that arrived are not sent
  again (they are recorded in the index and in `.gripstream/` as each one finishes, and
  matched by their ETag when the push was killed before it could record them), and a large
  file that was cut off continues from its last finished part: S3 and MinIO multipart
  uploads, GCS resumable sessions and Azure staged blocks all keep finished parts on the
  server for about a week. `--part-size` sets the part size in MiB (default 64, at least 5).
- **Stale files are kept unless you ask.** Shards the manifest no longer lists (after
  `gripstream subset` or a repack) stay in the bucket and the push says how many;
  `--delete` removes them after the new manifest is in place.
- `--dry-run` lists what would be uploaded or deleted, and `-j` sets how many files go up at
  once (default 4).

A dataset that is still being packed (`in_progress` in the manifest) is refused.

## Pulling

`gripstream pull <url> --out <folder>` downloads the dataset, checks every file against the
SHA-256 in the push index, writes `manifest.json` last, and then recomputes every episode's
content hash from the shards (no decoding). Files already in the folder with the right hash
are kept and a download that was cut off continues from the bytes already on disk, so
running the same pull again after an interruption fetches only what is missing. The pulled
copy has the same fingerprint as the pushed dataset. `--no-shards` fetches only the
manifest, stats and sidecars.

## Streaming

Every loader opens `s3://`, `gs://` and `az://` URLs through the shared on-disk block cache
(see [Remote datasets](loading.md#remote-datasets)); pass the endpoint and credentials as
`storage_options`. On a local MinIO server the samples are identical to the local folder's
(`benchmarks/m35_object_store.py`).

## Checking it against MinIO

```bash
go install github.com/minio/minio@latest     # MinIO no longer ships binaries
uv run python benchmarks/m35_object_store.py data/pusht_gsx data/aloha_sim_gsx --minio ~/go/bin/minio
```

The script starts MinIO on a free port and, for each dataset, pushes and pulls it back
(byte-identical files, matching fingerprint), pushes again (no write requests), kills a push
with SIGKILL halfway and resumes it (no finished file sent again, unfinished multipart uploads
continued), and compares streamed samples with the local folder. Results go to
`benchmarks/results/m35_object_store.json`.
