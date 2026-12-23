# Packing

`pack` keeps memory to about one decoded episode plus 0.5 GB (frames are decoded straight
into one array per camera), checkpoints the manifest after every shard, and can add to an
existing dataset:

```bash
gripstream pack lerobot/aloha_static_coffee -o data/coffee --memory-budget 6GB   # --workers auto
gripstream pack lerobot/aloha_static_coffee -o data/coffee --resume     # after a crash or Ctrl-C
gripstream pack /data/day2 -o data/coffee --append                      # more episodes, same settings
```

`--workers auto` reads episodes ahead on threads while the encoders work, as many as fit in
`--memory-budget` (default 60% of RAM), judged from the size of the first decoded episode.
On `lerobot/aloha_static_coffee` (4 cameras, 3.8 GB per decoded episode) the 50 episodes pack
with a 4.2 GB peak under a 6 GB budget (8.9 GB per episode before this change). A pack killed
with SIGKILL after 27 episodes resumes from its last shard to the same 50 episodes, with the
same fingerprint, as an uninterrupted pack (`benchmarks/pack_large_real_data.py`). Read-ahead
pays off when reading is slower than encoding (network storage, many cores); on 4 cores with
AV1 sources both sides already use every core. A crash loses at most the open shard
(`--shard-mb`, default 256).

Depth images pack losslessly as 16-bit FFV1 (`--depth-codec`, `--depth-unit`,
`--depth-resolution`); see [Depth and point clouds](depth.md).

`--rendition 224x224` also stores every camera and depth stream at the training size; see
[Training-resolution renditions](renditions.md).

## Video quality

The same CRF gives very different quality on different footage: AV1's default of 48 keeps
640x480 cameras near 36 dB at worst, but drops to 30 dB on pusht's 96x96 images. So AV1 packs have
a quality floor instead of a fixed setting. Every camera starts at the highest CRF, up to 48,
that suits the first episode, every chunk is compared with its source as it is packed, and
chunks with a frame below 35 dB are encoded again at a lower CRF. `pack` and `info` say what
came out:

```
quality floor 35 dB: observation.image crf 35 (worst frame 35.0 dB)
```

- `--min-psnr 38` sets another floor, `--min-psnr 0` none. It works with `--codec h264` and
  `h265` too, which have no floor by default.
- `--crf 40` alone uses that CRF as it is. With `--min-psnr` it is the highest CRF to use.
- Footage that already holds the floor at CRF 48 is stored just as without one. The comparison
  takes 7 to 14% of the packing time.
- 4:2:0 video cannot hold every image: sharp edges between saturated colours lose detail at any
  CRF. Such frames are asked to come within 1 dB of what the format can do. Use
  `--codec ffv1` where every pixel counts.
- 35 dB is a cautious default. In short training runs on pusht, neither 35 dB nor plain CRF 48
  could be told apart from lossless video ([numbers](../benchmarks.md#quality-floor-m59)), so
  `--crf 48` is worth a try where size matters most.
- `--append`, `--resume`, `--distributed`, renditions and the dataset tools keep a dataset's
  floor. Live recording has none, because the check would take time from the recording.

## Same bytes every time

Whether packing the same frames again on the same machine gives the same bytes, and so the
same fingerprint (`gripstream info`), depends on the codec:

| Codec | Same bytes |
|---|---|
| AV1 (default), FFV1, H.265, low-dim zstd | always |
| H.264, a side below 96 pixels | always |
| H.264, 96x96 and larger | if the width is a multiple of 128 pixels, such as 640 or 1280 |

At other widths (96, 224, 320) x264 reads unset memory on CPUs with AVX-512, so a few chunks can
differ from one pack to the next. The video is fine, but the fingerprint changes: use AV1 or FFV1
where that matters. For packs made on different machines, see
[Same bytes on every machine](jetson.md#same-bytes-on-every-machine).

## Distributed packing

`--distributed local|slurm|ray` packs a source on many worker processes that share the
output folder, for Open X-Embodiment-sized sources:

```bash
# this machine, 8 worker processes, reading straight from the public bucket
gripstream pack gs://gresearch/robotics/bridge/0.1.0 -o data/bridge --distributed local --procs 8
# a Slurm cluster: an sbatch array job of 64 workers plus a merge job that runs after it
gripstream pack /lustre/raw/aloha -o /lustre/gsx/aloha --distributed slurm --procs 64 \
    --slurm-arg=--partition=cpu --slurm-arg=--cpus-per-task=8 --slurm-arg=--mem=32G
gripstream distributed status /lustre/gsx/aloha
# a Ray cluster (workers run as Ray tasks, retried if their process dies)
gripstream pack s3://lab/rlds/so101/1.0.0 -o /shared/so101 --distributed ray --procs 32 \
    --ray-address auto
```

The coordinator cuts the episodes into work units (`--unit-episodes`, default about four per
worker, ending at TFRecord file boundaries where it can) and writes a plan into
`<out>/.gripstream-pack/`. Each worker claims a unit, packs it into its own attempt folder
and commits it with an atomic rename; `merge` then moves the unit shards into `shards/`,
writes one manifest with the episodes in source order and recomputes the norm stats.

- **Same result as one process.** Settings that the first episode decides (stream table,
  depth units and steps) are fixed in the plan, so every worker stores each episode exactly as
  a single-process pack would, and the fingerprint is the same whenever the codec is
  [reproducible](#same-bytes-every-time). Shards end at unit boundaries, so there may be a few
  more of them.
- **Losing a worker loses only its unit.** A claim held by a dead process on the same host
  is taken over at once (the local backend also restarts the worker); a claim whose heartbeat
  stopped two minutes ago is taken over from any host. A unit that fails three times is left
  out and reported by `gripstream distributed status`.
- **Resumable.** Run the same command with `--resume` to keep committed units and pack the
  rest; `gripstream distributed merge <out>` finishes a pack whose merge did not run.
- **Any scheduler.** Workers are `python -m gripstream.format.distributed worker <out>`
  (or `gripstream distributed worker <out>`) on as many machines as you like, followed by one
  `... merge <out>`. On a single machine, `local` gives each worker CPUs / procs encoder
  threads; on Slurm and Ray each worker uses the CPUs it is given.

`benchmarks/oxe_pack.py` packs a list of Open X-Embodiment datasets from the public bucket and
measures throughput, worker scaling, the fingerprint match and a killed worker; results are
in `benchmarks/results/oxe_pack.json`.
