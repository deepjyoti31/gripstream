# Packing

`pack` reads camera and depth frames in windows of one video chunk and hands them straight to the
encoders, so its memory depends on the size of the frames and the number of cores and not on the
length of an episode: 10 minutes of four 480x640 cameras at 30 fps, 66 GB of pixels, pack with a
1.7 GB peak on 4 cores. That holds for LeRobot, HDF5 and ROS sources and for folders of
videos; Zarr and RLDS episodes are still read whole. The manifest is checkpointed after every
shard, and more episodes can be added to an existing dataset:

```bash
gripstream pack lerobot/aloha_static_coffee -o data/coffee --memory-budget 6GB   # --workers auto
gripstream pack lerobot/aloha_static_coffee -o data/coffee --resume     # after a crash or Ctrl-C
gripstream pack /data/day2 -o data/coffee --append                      # more episodes, same settings
```

`--workers auto` opens episodes ahead while the encoders work, as many as fit in
`--memory-budget` (default 60% of RAM), judged from what the first one takes: next to nothing
when its images are read in windows, all of them otherwise. `lerobot/aloha_static_coffee`
(4 cameras, 4.1 GB per decoded episode) packs with a 2.4 GB peak. A pack killed
with SIGKILL after 27 episodes resumes from its last shard to the same 50 episodes, with the
same fingerprint, as an uninterrupted pack (`benchmarks/pack_large_real_data.py`). Read-ahead
pays off when reading is slower than encoding (network storage, many cores); on 4 cores with
AV1 sources both sides already use every core. A crash loses at most the open shard
(`--shard-mb`, default 256).

Without `--append` or `--resume`, packing into a folder that holds a dataset replaces it. Its
reviews, edits, labels, masks and other sidecars name episodes by their position and would apply to
the new ones, so they move to `replaced-<UTC time>/` in that folder, and `pack` says so. Delete that
folder once you do not need them.

Depth images pack losslessly as 16-bit FFV1 (`--depth-codec`, `--depth-unit`,
`--depth-resolution`); see [Depth and point clouds](depth.md).

`--rendition 224x224` also stores every camera and depth stream at the training size; see
[Training-resolution renditions](renditions.md).

## Copying the video

LeRobot datasets store their cameras as video already. `--copy-video` cuts that video into chunks
without decoding it, which takes seconds and changes no pixel:

```bash
gripstream pack lerobot/aloha_static_coffee -o data/coffee --copy-video
```

Use it to try gripstream on a dataset, or to keep the quality of the source. Without it the video
is encoded again, which takes minutes to hours but makes the dataset several times smaller and
faster to load ([numbers](../benchmarks.md#copying-the-video-m64)). It works for LeRobot datasets
and folders of videos.

A camera is copied if every loader can read its video as it is: AV1, H.264 or H.265 in 8-bit 4:2:0
with even frame sizes and BT.601 colours, frames stored in the order they are shown (no B-frames),
and a keyframe at the start of every episode and at least every 4 s. That holds for most LeRobot
datasets, which have a keyframe every second frame. Any other camera is encoded as usual, and
`pack` says which ones and why:

```
note: observation.images.wrist was encoded as av1 in 50 of 50 episodes: B-frames
```

- One chunk of each kind of video is decoded and compared with its source before it is copied.
- Chunks are as long as `--profile` asks (1 s) in whole steps of the source's keyframes.
- `--codec`, `--crf` and `--min-psnr` hold for the cameras that are encoded, and `--rendition` sizes
  always are.
- Trimming and blurring later encode the chunks they change, in the codec of the video.
- `--append` and `--resume` go on copying. `--distributed` does not combine with it.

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
  a single-process pack would, and the fingerprint is the same: every codec gives the same bytes
  for the same frames (H.265 only on one type of CPU, since its chunks name the CPU features
  used). Shards end at unit boundaries, so there may be a few more of them.
- **Losing a worker loses only its unit.** A claim held by a dead process on the same host
  is taken over at once (the local backend also restarts the worker); a claim whose heartbeat
  stopped two minutes ago is taken over from any host. A unit that fails three times is left
  out and reported by `gripstream distributed status`.
- **Resumable.** Run the same command with `--resume` to keep committed units and pack the
  rest, with three new attempts for the units that had failed; `gripstream distributed merge
  <out>` finishes a pack whose merge did not run.
- **Any scheduler.** Workers are `python -m gripstream.format.distributed worker <out>`
  (or `gripstream distributed worker <out>`) on as many machines as you like, followed by one
  `... merge <out>`. On a single machine, `local` gives each worker CPUs / procs encoder
  threads; on Slurm and Ray each worker uses the CPUs it is given.

`benchmarks/oxe_pack.py` packs a list of Open X-Embodiment datasets from the public bucket and
measures throughput, worker scaling, the fingerprint match and a killed worker; results are
in `benchmarks/results/oxe_pack.json`.
