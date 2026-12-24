# gripstream

[![CI](https://github.com/deepjyoti31/gripstream/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/deepjyoti31/gripstream/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/gripstream)](https://pypi.org/project/gripstream/)
[![Python](https://img.shields.io/pypi/pyversions/gripstream)](https://pypi.org/project/gripstream/)
[![Licence](https://img.shields.io/pypi/l/gripstream)](https://github.com/deepjyoti31/gripstream/blob/main/LICENSE)

**Turn robot learning datasets into compact shards and stream them fast into training.**

gripstream reads LeRobot, HDF5, Zarr, ROS bag, RLDS and video datasets, packs them into small `.gsx`
files, and feeds them to PyTorch or JAX. Everything runs on your own machines, without an account.

## Why gripstream

- **Smaller datasets.** Cameras are stored as video with a checked quality floor; states and actions
  stay bit-exact. ALOHA's `aloha_static_coffee` (4 cameras) shrinks from 1.5 GB to 344 MB.
- **Faster loading.** That pack loads 2.6x as fast as with LeRobot's own loader, on 4 CPU cores and
  with the `chunk` shuffle. Both were measured with version 0.1.0; see the
  [benchmarks](https://deepjyoti31.github.io/gripstream/benchmarks/).
- **Data you can trust.** Every read is checked: a damaged file raises an error instead of
  returning wrong samples.
- **Training that resumes.** A stopped run carries on from the exact next batch, inside an epoch and
  on several GPUs too.
- **The work around training.** Recording from ROS 2 or LeRobot, a review dashboard, quality checks,
  automatic labels, face blurring, versioning and policy evaluation.

## Quick start

```bash
pip install "gripstream[lerobot,video,compress,torch]"
gripstream pack lerobot/pusht --out pusht_gsx      # a Hugging Face dataset, or a local folder
```

```python
from gripstream.loader import GsxTorchDataset, make_dataloader

if __name__ == "__main__":  # the loader's workers are separate processes
    dataset = GsxTorchDataset("pusht_gsx", chunk_len=16)
    loader = make_dataloader(dataset, batch_size=64, num_workers=4)
    for batch in loader:
        images = batch["observation.image"]  # (64, 3, 96, 96), float32 in [0, 1]
        actions = batch["action"]  # (64, 16, 2): the next 16 actions
```

The [documentation](https://deepjyoti31.github.io/gripstream/) has a guide for every part, and the sections below give an
overview.

## Install

`pip install gripstream` alone gives only the small core. Add the extras you need in brackets:

| For | Extras |
| --- | --- |
| Reading datasets | `lerobot`, `hdf5`, `zarr`, `ros`, `rlds`, `video` |
| Packing and loading `.gsx` files | `video`, `compress` |
| Training | `torch`, `jax`, `vla` |
| Remote datasets | `remote`, `hub` (Hugging Face), `s3`, `gcs`, `azure`, `cloud` (all three) |
| Labelling, search, masks, blurring | `label`, `embed`, `masks`, `blur` |
| Everything except JAX | `all` |

It needs Python 3.10 or newer. Every [GitHub release](https://github.com/deepjyoti31/gripstream/releases) has the package as well, for
machines without internet access.

## Usage

```bash
gripstream inspect lerobot/pusht                  # Hub repo id or local folder, LeRobot or HDF5
gripstream pack lerobot/pusht --out data/pusht_gsx
gripstream pack lerobot/pusht --out data/pusht_copy --copy-video   # keep the video as it is, in seconds
gripstream info data/pusht_gsx
gripstream verify data/pusht_gsx
gripstream bench data/pusht_gsx --shuffle interleave
gripstream check data/pusht_gsx                   # quality flags -> data/pusht_gsx/quality.json
gripstream export data/pusht_gsx --out data/pusht_lerobot   # back to LeRobot v3.0
gripstream export data/pusht_gsx --to zarr --out data/pusht.zarr   # or hdf5, rlds
gripstream split data/pusht_gsx --out data/pusht_splits      # train/val datasets, no re-encode
```

Sources (format detected from the path, or pass `--format`):

| Format | What to point at | Extra |
|---|---|---|
| LeRobot v2/v3 | dataset folder or Hub repo id | `lerobot` |
| HDF5 | ALOHA/robomimic file or folder, or `--mapping` | `hdf5` |
| Zarr | diffusion-policy replay buffer (`.zarr` folder or `.zarr.zip`) | `zarr` |
| ROS | ROS1 `.bag`, ROS2 `.mcap`/`.db3`, rosbag2 folder, or a folder of them | `ros` |
| RLDS | TFDS folder (Open X-Embodiment), no TensorFlow needed | `rlds` |
| Video | folder of videos, optional `.npz` sidecars | `video` |

Details, topic and key mappings, and real-data checks: [source formats](https://deepjyoti31.github.io/gripstream/FORMATS/).

`gripstream export --to` writes any of these back out: `lerobot` (LeRobot v3.0), `hdf5`
(robomimic or ALOHA layout), `zarr` (Diffusion Policy replay buffer) or `rlds` (TFDS folder,
no TensorFlow needed), depth and point clouds included.

```python
from gripstream.loader import GsxTorchDataset, make_dataloader

ds = GsxTorchDataset("data/pusht_gsx", chunk_len=16, image_dtype="uint8")
loader = make_dataloader(ds, batch_size=64, num_workers=4)
for batch in loader:
    ...  # batch["observation.image"] uint8 (B, 3, H, W), batch["action"] (B, 16, D)
```

Without PyTorch, `NumpyLoader` takes the same arguments as `make_dataloader` (same samplers,
spawn workers and prefetch) and yields dicts of numpy arrays, equal to the PyTorch batches for
the same indices. For JAX, ask for channels-last images and prefetch onto the device
(`pip install 'gripstream[jax]'`):

```python
from gripstream.loader import GsxFrameDataset, NumpyLoader
from gripstream.loader.jax import prefetch_to_device

ds = GsxFrameDataset("data/pusht_gsx", chunk_len=16, image_dtype="uint8", image_layout="hwc")
with NumpyLoader(ds, batch_size=64, num_workers=4) as loader:
    for epoch in range(10):
        loader.set_epoch(epoch)
        for batch in prefetch_to_device(loader, size=2):  # jax.Array, (B, H, W, 3) images
            params, loss = train_step(params, batch)
```

### Depth and point clouds

Depth images (ROS 16UC1 and 32FC1, RLDS, HDF5, Zarr) pack losslessly as 16-bit FFV1, and
the loader turns them into metres or into fixed-size point clouds per sample:

```python
from gripstream.depth import PointCloudSpec

ds = GsxTorchDataset(
    "data/tum_gsx",
    point_clouds={"pc": PointCloudSpec("observation.depth.camera", num_points=1024)},
)  # item["pc"] (1024, 3) metres in the camera frame, item["pc_valid"] (1024,)
```

Intrinsics come from ROS `CameraInfo` (or `intrinsics=`); colour, a camera-to-base
transform, a crop box and farthest-point, random or uniform sampling are options. See
[the depth guide](https://deepjyoti31.github.io/gripstream/guide/depth/).

### Training-resolution renditions

`pack --rendition 224x224` (or `gripstream rendition add DATASET 224x224` later) also stores
every camera and depth stream at the training size. Loaders given `image_size=(224, 224)` read
that copy and skip decoding full frames; without one they resize on the fly the same way. See
[the renditions guide](https://deepjyoti31.github.io/gripstream/guide/renditions/).

### Mixing datasets

`MixtureDataset` trains on several packed datasets at once. Each source keeps its own settings,
so `normalize=True` normalises its samples with its own stats. Keys are renamed per source
(`None` drops a key, `*` wildcards work), cameras are resized to one size, state and action are
zero-padded to the widest source with a `<key>_mask`, keys a source lacks are zero-filled with
`<key>_present` False, and every sample carries `dataset_index`. The sampler keeps the weights
exact over an epoch (smooth weighted round-robin); small sources repeat, large ones are
subsampled. Mixtures load about as fast as one dataset: the default shuffle reads video chunks
of every source side by side in each worker, so use the loaders below rather than a plain
`DataLoader` with a `MixtureSampler`, whose workers decode the same chunks again.

```python
from gripstream.loader import GsxFrameDataset, MixtureDataset, NumpyLoader

kw = dict(chunk_len=16, image_dtype="uint8", normalize=True)
mix = MixtureDataset(
    [GsxFrameDataset("data/pusht_gsx", **kw), GsxFrameDataset("data/aloha_gsx", **kw)],
    weights=[0.7, 0.3],
    key_maps=[{}, {"observation.images.top": "observation.image"}],
    image_size=(96, 96),
)
loader = NumpyLoader(mix, batch_size=64)  # PyTorch: make_dataloader(TorchMixtureDataset(...))
```

### Remote datasets

Every loader also opens a packed dataset by URL (`https://`, `s3://`, `gs://`; needs
`pip install 'gripstream[remote]'`, plus `s3fs` or `gcsfs` for buckets), or from the Hugging
Face Hub as `hf://datasets/<namespace>/<name>` (see below). Shards are read with
range requests in 4 MB blocks, a couple of blocks ahead, into a sparse on-disk cache
(`~/.cache/gripstream` or `$GRIPSTREAM_CACHE`) that all workers share. With a warm cache the
loader runs at local speed (within 6 percent on pusht and ALOHA). The cache is dropped when
the remote `manifest.json` changes.

```python
ds = GsxTorchDataset(
    "s3://my-bucket/pusht_gsx",
    chunk_len=16,
    cache_dir="/nvme/gsx-cache",
    storage_options={"anon": False},
)
ds.ds.store.warm()  # optional: fetch every shard up front
```

### Stopping and resuming

A loader's `state_dict()` goes into your checkpoint, and a loader made the same way carries on
from the next batch, in the middle of an epoch too: same batches, byte for byte, for every
shuffle, for mixtures and on several GPUs. Details in
[the loading guide](https://deepjyoti31.github.io/gripstream/guide/loading/#stopping-and-resuming).

### Multi-GPU training and GPU decoding

Under `torchrun` every loader splits the data across GPUs by itself: each rank gets its own
share, all ranks take the same number of steps (or DDP would hang), and with
`drop_last=False` every sample is used exactly once per epoch. `video_decode="device"`
decodes camera frames on the GPU (NVDEC, through PyAV's CUDA decoder) instead of in CPU
workers, with a fallback to software decoding:

```python
info = init_distributed()  # from gripstream.loader; no-op without torchrun
ds = GsxTorchDataset("data/aloha_gsx", chunk_len=50, image_dtype="uint8", video_decode="device")
loader = make_dataloader(ds, batch_size=8, device=f"cuda:{info.local_rank}")
```

Details in [the multi-GPU guide](https://deepjyoti31.github.io/gripstream/guide/multi-gpu/). `benchmarks/gpu_check.py`
checks a GPU machine (NVDEC against CPU decoding, throughput, and a DDP run).

### Review dashboard

```bash
gripstream review data/                     # every packed dataset under data/ (2 levels deep)
gripstream annotations data/pusht_gsx       # summary of ratings and tags
gripstream annotations data/pusht_gsx --select not-bad   # positions for a training split
```

`review` starts a local web app (http://127.0.0.1:8765, opens a browser tab) to browse
datasets and episodes, play every camera in sync, scrub plots of state and action, and rate
(good or bad), tag, note and mark moments in episodes. Ratings and notes are saved as you go to
`annotations.json` in the dataset folder. Flags from the automatic quality checks
(`quality.json`) show in the episode list, on the timeline and in a side panel. Everything is
served from the package and bound to localhost: no CDN, account or upload. H.264 and AV1 camera
streams are remuxed for the browser without re-encoding; FFV1 is transcoded once and cached.

Keys: Space play, Left and Right step a frame, j and k next and previous episode, g good,
b bad, m mark, t tag, n notes, / search, ? all shortcuts.

The dashboard also trims (`[` and `]`), cuts sections out of (`x`) and splits (`s`) episodes,
and marks subtask steps (`p`). Edits are time ranges in `edits.json` that the loaders and
`export` apply without re-encoding; `gripstream apply-edits SRC OUT` writes a clean copy (see
[the editing guide](https://deepjyoti31.github.io/gripstream/guide/editing/)).

`gripstream catalog add ../data -c team.sqlite` indexes many datasets (local, S3, Hub) into
one SQLite file; `gripstream catalog search "pick cube" --select good --mixture mix.json`
searches across them and saves the result for training, and `gripstream review --catalog
team.sqlite` adds a catalog page with the lineage graph (see [the catalog guide](https://deepjyoti31.github.io/gripstream/guide/catalog/)).

```python
from gripstream.annotations import Annotations

keep = Annotations.load("data/pusht_gsx").select(exclude_bad=True, num_episodes=206)
ds = GsxTorchDataset("data/pusht_gsx", episodes=keep, chunk_len=16)
```

The defaults suit small and large cameras alike: packs store cameras as AV1 with a 1 s GOP
(about 2x smaller than H.264 at the same quality), workers send uint8 frames that are scaled
on the device (`make_dataloader(..., device="cuda")`), and the default `shuffle="interleave"`
has every worker read many video chunks side by side and draw each sample from a random one.
Every decoded frame is used, as in a sequential read, while a batch mixes about as many
episodes as a global shuffle: on 20 ALOHA episodes (4 cameras, 480x640) it loads 16x faster
than `shuffle="global"` with 6.3 against 7.0 episodes per batch of 8. See
`benchmarks/core_speed.py`.

## Auto-labelling

```bash
uv sync --extra label                       # transformers, torch, torchvision, pillow
gripstream label data/so101_gsx             # Qwen3-VL-4B on this machine's CPU (or --device cuda)
gripstream label data/so101_gsx --model Qwen/Qwen3-VL-2B-Instruct     # about 3x faster
gripstream label data/so101_gsx --server http://localhost:11434/v1 --model qwen2.5vl:7b
gripstream labels data/so101_gsx            # table of captions, steps and success guesses
gripstream labels data/so101_gsx --select failure     # positions the model thinks failed
```

`gripstream label` looks at one camera of every episode with a local vision-language model
and writes, per episode, a one-sentence caption, named steps with start and end times, and a
success guess, to `labels.json` next to the manifest. The review dashboard shows them in a
side panel (click a step to jump there; copy the caption to notes or the steps to marks), as a
band on the timeline, in the episode search, and as an outcome filter. The file is saved after
every episode, so a stopped run resumes where it left off.

How it works: step boundaries come from the gripper signal (each open or close, found by
column name or `--gripper STREAM:DIM`), or equal steps when there is no gripper; each step is
named from a few of its frames with the caption and the earlier steps as context. The success
guess reads the model's probability of answering yes. Models run in-process with
`transformers` (any image-text-to-text model; default `Qwen/Qwen3-VL-4B-Instruct`) or on any
OpenAI-compatible server (vLLM, Ollama, llama.cpp, LM Studio). Nothing leaves the machine
unless you point `--server` elsewhere.

On `lerobot/svla_so101_pickplace` (50 episodes, 4 CPU cores, no GPU), labelling took 29
minutes (35 s per episode) with the task hint turned off (`--no-task-hint`, so the model never
saw the dataset's task text). A spot check of 10 episodes (positions 0, 5, ..., 45) against
their frames: all 10 captions name the right object (orange or red brick) and action (picked
up and put in the transparent tray with an orange border); step order and times match the
reach, grasp and place phases in all 10, though 2 merge reaching into "pick up". The success
guess is a weak signal: all 10 episodes succeed, the model said yes for 8 (38 of 50 overall).
Output: `benchmarks/results/m15_labels_svla_so101_pickplace.json`.

### Language instructions for VLA training

The loaders turn tasks and labels into one text instruction per sample (`language=`), for
vision-language-action policies such as SmolVLA and pi0:

```python
from gripstream.loader import GsxTorchDataset, LanguageConfig

lang = LanguageConfig(["{task}", "{step}"], weights=[0.5, 0.5], imperative=True)
ds = GsxTorchDataset("data/so101_gsx", chunk_len=50, language=lang)
ds[0]["language"], ds[0]["subtask"]  # the task or the current step, as a command
```

Templates use `task`, `caption`, `step` (the `labels.json` step that holds the sample's time),
`prev_step`, `next_step` and `steps`; without `weights` the first template whose fields are all
present wins (`["step", "task"]` falls back to the task where there are no labels). Draws are
seeded per frame, so they repeat across epochs and workers. Optional `paraphrases`, a
`tokenizer` (adds `language_tokens` and `language_mask`) and `embed` (adds
`language_embedding`) are computed once for every possible instruction. `imperative=True`
turns the labeller's "grasps the brick" into "grasp the brick". `LeRobotAdapter(...).dataloader(
cfg, language=lang)` hands the instruction to LeRobot policies as `task`;
`gripstream instructions data/so101_gsx -i step -i task` shows what the loader will produce.

On `lerobot/svla_so101_pickplace` (12 episodes labelled by Qwen3-VL-4B on CPU, 8 minutes):
the step instruction of every one of the 2702 frames matches the `labels.json` segment that
holds its timestamp (25 step boundaries crossed), a 50/50 task and step mix gives 49.1 percent
task instructions, and the pretrained `lerobot/smolvla_base` trains on the batches through
`LeRobotAdapter` (80 steps of 8 on 4 CPU cores, 5.2 s per step, loss 1.43 to 0.38 between the
first and last 5 steps) with all 640 instructions decoding back unchanged from the tokens that
reach the model. Script: `benchmarks/language_real.py`; output:
`benchmarks/results/m21_language_svla_so101_pickplace.json`.

## Training examples

Runnable scripts in [`examples/`](https://github.com/deepjyoti31/gripstream/tree/main/examples) train policies straight from a packed dataset:

```bash
uv sync --extra torch --extra video --extra compress && uv pip install torchvision
uv run python examples/train_diffusion.py --data gsx:data/pusht_gsx --steps 2000
uv run python examples/train_act.py --data gsx:data/so101_gsx --camera observation.images.side
```

- `train_diffusion.py`: a small Diffusion Policy (ResNet-18 with spatial softmax, a
  FiLM-conditioned 1D U-Net, 100-step DDPM, 2 observation frames, 16-step action horizon).
- `train_act.py`: an ACT-style policy (CVAE over action chunks, transformer encoder and
  decoder over ResNet-18 feature tokens, L1 plus KL loss).
- `models.py` holds both models in plain PyTorch; `data.py` reads `gsx:PATH` through
  `GsxTorchDataset` or, for comparisons, `lerobot:PATH` through LeRobot's own loader.

To train LeRobot's own policies (ACT, Diffusion, ...) on gripstream data, use the adapter. It
fills a LeRobot policy config's features from the manifest, gives LeRobot-layout normalisation
stats and builds a loader with the delta timestamps the policy asks for:

```python
from gripstream.integrations.lerobot import LeRobotAdapter
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

adapter = LeRobotAdapter("data/pusht_gsx")
cfg = adapter.configure(DiffusionConfig(device="cpu"))
policy = get_policy_class(cfg.type)(cfg)
pre, post = make_pre_post_processors(cfg, dataset_stats=adapter.stats())
for batch in adapter.dataloader(cfg, batch_size=64):
    loss, _ = policy.forward(pre(batch))
```

The adapter shuffles as `make_dataloader` does by default, so a batch spans many episodes and every
decoded frame is used. `adapter.dataloader(cfg, shuffle="global")` draws uniformly, as LeRobot's own
loader does, but is several times slower on large cameras. `device="cuda"` scales the images on the
GPU.

`examples/train_lerobot_policy.py --policy diffusion|act` is the full loop (tested with
lerobot 0.7.1). Install gripstream next to lerobot; lerobot's PyAV pin works with gripstream.

**Same loss as LeRobot's loader.** `benchmarks/m16_loss_parity.py` trains the diffusion
example on `lerobot/pusht` twice with the same seed, once from the packed dataset and once from
LeRobot's `LeRobotDataset`, side by side on 4 CPU cores (1500 steps, batch 32, 36 minutes
each). The 100-step mean loss of the two runs stays within 1.5% on average (5.7% at most)
after warm-up, well inside the 0.019 step-to-step noise of a single run, and ends at 0.071
(gripstream) vs 0.068 (LeRobot). Data wait was 1% of step time for both. Short CPU runs of the
other two scripts on packed pusht: the ACT-style example goes from loss 0.97 to 0.19 in 600
steps (8 minutes), and LeRobot's own Diffusion policy through the adapter from 0.17 to 0.14
in 200 steps.

![Diffusion policy loss on pusht, gripstream vs LeRobot loader](https://raw.githubusercontent.com/deepjyoti31/gripstream/main/benchmarks/results/m16_loss_parity.svg)

## Dataset tools

`subset`, `split` and `merge` build new datasets from packed ones by copying the compressed
segments of the chosen episodes byte for byte, so nothing is decoded or re-encoded and samples
read back bit-identical. They take seconds even for large camera datasets. Norm stats are
recomputed, and `annotations.json` and `quality.json` follow their episodes to the new
positions. Each output episode records where it came from (`origin` in the manifest).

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
every split. `merge` needs the same streams (kind, shape, dtype) in every source: rename them,
pick some with `--streams`, or keep the shared ones with `--common-streams`. Episode indices
are renumbered when they collide. The same tools are in `gripstream.tools` for Python.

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

## Sharing on the Hugging Face Hub

```bash
pip install 'gripstream[hub]'                             # token: HF_TOKEN or `hf auth login`
gripstream push data/so101_gsx you/so101-gsx --private   # one commit, unchanged files skipped
gripstream info hf://datasets/you/so101-gsx               # streams, size, commit
gripstream pull you/so101-gsx --out data/so101_gsx        # resumable, every hash checked
```

A push uploads the manifest, stats, sidecars, the shards the manifest lists and a generated
dataset card, deletes shards the manifest no longer lists, and makes no commit when nothing
changed. `--revision`, `--path-in-repo` and `--create-pr` target a branch, a folder or a pull
request. Loaders stream `hf://datasets/you/so101-gsx[@revision]` through the remote block
cache, pinned to the commit that was current when the dataset opened. See
[the Hugging Face Hub guide](https://deepjyoti31.github.io/gripstream/guide/hub/).

## Pushing to S3, MinIO, GCS or Azure

```bash
pip install 'gripstream[s3]'                                   # [gcs], [azure] or [cloud]
gripstream push data/so101_gsx s3://lab-data/so101 --endpoint http://minio:9000
gripstream pull s3://lab-data/so101 --out data/so101_gsx --endpoint http://minio:9000
```

The same commands take `s3://`, `gs://` and `az://` URLs. Only files whose SHA-256 changed are
uploaded, the manifest goes last so readers never see missing shards, large files go up in
parts, and an interrupted push resumes without re-sending what already arrived (inside a file
too). `--delete` removes shards the manifest no longer lists. Loaders stream the same URL with
`storage_options={"endpoint_url": ...}`. See
[the object storage guide](https://deepjyoti31.github.io/gripstream/guide/object-storage/).

## Live recording

```bash
source /opt/ros/jazzy/setup.bash                 # rclpy from any ROS 2 distro
gripstream record data/kitchen_gsx --task "load the dishwasher"   # space starts and stops
```

`gripstream record` subscribes to ROS 2 topics and writes episodes straight into a packed
dataset: streams, depth and intrinsics come out as `gripstream pack` would read a bag of the
same topics. Episodes start and stop on a key, a ROS service (`~/start`, `~/stop`,
`~/discard`) or data arriving and stopping (`--auto-start --idle-stop 3`); each one is encoded
and quality-checked in the background while the next records, and a crash loses at most the
open episode. From Python, `Recorder` takes samples from any teleop loop and `record_lerobot`
runs LeRobot robots and teleoperators (`examples/record_lerobot.py`). On a robot,
`record --service` runs from systemd at boot: start and stop from a ROS topic or service, a
GPIO or USB button or a small status page, unsaved takes in a size-capped ring, and a
background uploader to a lab server, object storage or the Hub that resumes after network
drops. See [the recording guide](https://deepjyoti31.github.io/gripstream/guide/recording/).

## ARM64 and NVIDIA Jetson

gripstream installs and passes its tests on aarch64, so it runs on the robot's own Jetson
board. On JetPack 5 (Python 3.8) it runs on a uv-managed Python 3.10 and leaves the system
Python and CUDA alone; `gripstream system` shows the board, JetPack, memory and extras, the
default pack memory budget fits boards whose GPU shares 8 GB, and packs of the same input
hash the same on ARM and x86. `benchmarks/jetson_check.py` checks a board against an x86
reference. `--encoder auto` on `pack` and `record` encodes cameras with the board's NVENC
(through JetPack's GStreamer), and recording then spills H.264 instead of raw frames. See [the Jetson guide](https://deepjyoti31.github.io/gripstream/guide/jetson/).

## Packing large datasets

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

## Quality checks

`gripstream check` scores every episode with rule-based checks and writes the flags to
`quality.json` next to the manifest, where the review dashboard picks them up. It also runs on
a source dataset (`--out` sets the report path), and `pack --check` runs it while packing.
Flags are for review; nothing is deleted.

| Check | Severity | Catches |
| --- | --- | --- |
| `non_finite` | fail | NaN or inf in any numeric stream |
| `too_short` | fail / warn | under `min_frames` or `min_seconds`; warn if under 25% of the median episode (aborted take) |
| `truncated_stream` | warn | a stream starts late, ends early or is empty |
| `timestamp_gap`, `dropped_frames` | warn | gaps in low-dim or camera timestamps |
| `irregular_timestamps` | warn | repeated timestamps or jittery spacing |
| `frozen_frames` | warn | camera image stops changing while the robot moves |
| `blank_frames` | warn | black, white or empty frames |
| `depth_dropout` | warn | a depth stream has fewer than 20% valid pixels for `blank_min_frames` frames or more (`depth_min_valid`) |
| `camera_desync` | warn | image motion lags or leads joint motion (cross-correlation, vs the dataset's usual lag) |
| `static_episode` | fail | the robot barely moves at all |
| `idle_period` | warn / info | long pause mid-episode (info at the start or end) |
| `velocity_spike`, `action_spike` | warn | a measured or commanded joint jumps in one step, out of line with its neighbours |
| `joint_limit` | fail | outside limits given in a config file |
| `dead_channel` | warn | a joint sensor never changes in the episode |
| `frozen_state` | warn | state readings repeat while actions keep moving |
| `gripper_never_actuates` | warn | the gripper barely opens or closes (gripper columns found by name, or `--gripper action:6`) |

Thresholds are relative to the dataset (each joint's 1st to 99th percentile range, its
typical step, the median episode), so one setting works across robots and units. Profiles:
`--profile conservative|standard|strict`; `--config my.json` overrides any threshold and adds
joint limits, for example `{"limits": {"observation.state": {"min": [...], "max": [...]}}}`.

On real data (standard profile) the clean datasets raise almost nothing: 0 flags on
`lerobot/pusht` (206 episodes), `svla_so101_pickplace` (50) and `aloha_static_coffee` (50), and
one (a first-sample jump) on `aloha_sim_transfer_cube_human` (50). Injecting known faults into
real episodes (`benchmarks/quality_fault_injection.py`, 5 episodes per fault):

| Fault injected | so101 pick-place | ALOHA coffee | ALOHA sim | pusht |
| --- | --- | --- | --- | --- |
| NaNs, too short, dropped / truncated / blank camera frames, timestamp gap, static, pause, dead joint, stalled state | 5/5 each | 5/5 each | 5/5 each | 5/5 each |
| camera frozen for 1 s | 5/5 | 5/5 | 5/5 | 5/5 |
| camera 0.4 s late | 5/5 | 5/5 | 4/5 | 0/5 |
| joint jump of 30% of its range (state / action) | 5/5, 5/5 | 4/5, 4/5 | 4/5, 3/5 | 3/5, 0/5 |
| gripper never moves | 5/5 | 5/5 | 5/5 | n/a |

Misses are by design rather than by accident: pusht is a 10 fps, 96x96 render whose mouse
teleop routinely jumps that far, so neither the delay nor the jump stands out from normal data.

## Visual search and duplicates

```bash
uv sync --extra embed
gripstream embed data/libero_gsx                       # SigLIP 2 image embeddings, CPU is fine
gripstream search data/libero_gsx "moka pot on the stove"
gripstream dedupe data/libero_gsx                      # writes duplicates.json
gripstream subset data/libero_gsx -o data/libero_dedup --drop-duplicates
```

`embed` stores a few frames per second of every camera as SigLIP 2 vectors in
`embeddings.npz` (incremental: unchanged episodes are skipped). `search` finds the best
moment of each episode for a text query, a frame (`--like 12@3.5`) or a whole episode
(`--similar 12`), and the dashboard does the same from its search box, with thumbnails, a
"similar episodes" list and "find moments like this frame". `dedupe` finds exact copies by
content hash and near-copies by trajectory: the robot state of two episodes must agree to
within 0.12 standard deviations at the best time shift, and their frames must look alike.
On LIBERO-10 and on robomimic can, square and lift it found 20 of 20 planted re-encoded and
trimmed copies with no false pairs among the originals, where image similarity alone could
not tell copies from other takes of the same task. Details in
[the search guide](https://deepjyoti31.github.io/gripstream/guide/search/) (`benchmarks/embed_real_data.py`).

## Learned quality score

```bash
gripstream score data/can_gsx                        # learn from your good/bad ratings
gripstream score data/can_gsx --select uncertain:20  # what to rate next
gripstream subset data/can_gsx -o data/can_best --min-score 0.5
```

Rule checks find broken data; they cannot tell a clean but clumsy demonstration from a good
one. `gripstream score` learns that from your own ratings: rate a few episodes good or bad in
the dashboard, and a small logistic model over motion features (duration, speed, idle time,
pauses, jerkiness, hesitations, gripper re-grasps, tracking error), the rule checks, the VLM
success guess and the embeddings writes every episode's probability of being rated good to
`scores.json`, with the features that moved it. The dashboard sorts by it (worst, best, or
most uncertain first, which are the ones worth rating next) and retrains with one click.

On robomimic's multi-human datasets, whose 300 demonstrations per task are labelled by
operator skill, the score ranks held-out "better" against "worse" demonstrations with ROC AUC
0.91 / 0.90 / 0.99 (can / square / lift) after 10 ratings and 0.97 / 0.95 / 1.00 after 80, where
the rule-based score sits at chance (0.46 / 0.50 / 0.52); rating the most uncertain episodes
first beats random picks at 40 ratings on all three. Details in
[the quality score guide](https://deepjyoti31.github.io/gripstream/guide/scoring/) (`benchmarks/score_real_data.py`).

## Team review

```bash
gripstream review-users add team/ lead --admin
gripstream review-users add team/ ann
gripstream review data/ --team team/ --host 0.0.0.0 --min-votes 2
```

`--team` turns the dashboard into a review server: logins (scrypt hashes, signed HttpOnly
cookies), one review per reviewer in `reviews.json`, blind mode (others' ratings stay hidden
until you rate), the consensus (admin final rating, else the majority) in `annotations.json`
for every existing tool, review queues that hand each reviewer the next episode that still
needs ratings, and an agreement report (Krippendorff's alpha, Cohen's kappa per pair, each
reviewer's agreement with the others, disputed episodes). Three reviewers working one queue
at the same time in a real browser kept all 24 of their ratings, and the report matched a
hand count. See [the team review guide](https://deepjyoti31.github.io/gripstream/guide/team-review/).

## Benchmarks vs LeRobot

Reproduce with one script (it downloads, packs, checks quality and parity, and times both
loaders; LeRobot runs in its own environment because it pins another PyAV):

```bash
uv venv ../lerobot-env/.venv
uv pip install --python ../lerobot-env/.venv/bin/python 'lerobot[dataset]'
uv run python benchmarks/m6_vs_lerobot.py --lerobot-python ../lerobot-env/.venv/bin/python
```

Results below: 4-core Intel Xeon 2.3 GHz cloud VM, no GPU, 4 loader workers, 300 timed batches,
gripstream 0.1.0 (H.264, CRF 23) vs LeRobot 0.7.1 (torchcodec, AV1 originals from the Hub),
2026-12-14. Both loaders return uint8 images, every stream and a 16-step action chunk. "Wait"
is the time the training loop blocks in `next()` with no model step, so it is the loader's
worst case; with a GPU step in between, waits shrink. Raw numbers:
[benchmarks/results/cloud-4core.json](https://github.com/deepjyoti31/gripstream/blob/main/benchmarks/results/cloud-4core.json).

#### lerobot/pusht

206 episodes, 25650 frames at 10 Hz; cameras: image 96x96

| | Size on disk | vs LeRobot | Camera PSNR (mean / min) | State, action | Pack time |
| --- | --- | --- | --- | --- | --- |
| LeRobot original | 7.2 MB | 1.00x | reference | reference | |
| gripstream `compact` | 4.1 MB | 1.77x smaller | 39.6 / 39.3 dB | bit-exact | 13 s |
| gripstream `random_access` | 8.0 MB | 0.90x smaller | 39.0 / 38.7 dB | bit-exact | 14 s |

| Loader | Shuffle | Samples/s | Wait p50 | Wait p95 | Episodes per batch |
| --- | --- | --- | --- | --- | --- |
| gripstream `compact` | chunk | 7271 | 0.5 ms | 37.2 ms | 36.4 |
| gripstream `compact` | block | 6555 | 0.5 ms | 51.8 ms | 8.4 |
| gripstream `compact` | global | 5499 | 0.5 ms | 58.8 ms | 54.8 |
| gripstream `random_access` | chunk | 6639 | 0.5 ms | 47.3 ms | 39.6 |
| gripstream `random_access` | block | 5476 | 0.5 ms | 52.9 ms | 8.4 |
| gripstream `random_access` | global | 5241 | 0.6 ms | 52.0 ms | 54.8 |
| lerobot | global | 3722 | 0.5 ms | 82.5 ms | 54.4 |

Sample parity on 24 items at the same (episode, frame) as LeRobot: state and 16-step action chunk bit-exact, padding masks equal, images at least 38.4 dB PSNR.

#### lerobot/aloha_static_coffee

50 episodes, 55000 frames at 50 Hz; cameras: cam_high 480x640, cam_left_wrist 480x640, cam_low 480x640, cam_right_wrist 480x640

| | Size on disk | vs LeRobot | Camera PSNR (mean / min) | State, action | Pack time |
| --- | --- | --- | --- | --- | --- |
| LeRobot original | 1.5 GB | 1.00x | reference | reference | |
| gripstream `compact` | 294.6 MB | 5.07x smaller | 38.3 / 37.9 dB | bit-exact | 462 s |
| gripstream `random_access` | 343.6 MB | 4.35x smaller | 38.3 / 37.8 dB | bit-exact | 427 s |

| Loader | Shuffle | Samples/s | Wait p50 | Wait p95 | Episodes per batch |
| --- | --- | --- | --- | --- | --- |
| gripstream `compact` | chunk | 327 | 3.0 ms | 76.9 ms | 1.0 |
| gripstream `compact` | block | 23 | 6.4 ms | 1468.2 ms | 5.3 |
| gripstream `compact` | global | 23 | 5.9 ms | 1537.3 ms | 7.4 |
| gripstream `random_access` | chunk | 414 | 3.3 ms | 76.8 ms | 5.2 |
| gripstream `random_access` | block | 127 | 5.2 ms | 259.3 ms | 5.3 |
| gripstream `random_access` | global | 116 | 7.4 ms | 263.9 ms | 7.4 |
| lerobot | global | 159 | 32.2 ms | 149.5 ms | 7.4 |

Sample parity on 24 items at the same (episode, frame) as LeRobot: state and 16-step action chunk bit-exact, padding masks equal, images at least 36.7 dB PSNR.

What the first run exposed, and what changed:

- **Random reads of small frames were slow** (pusht global shuffle 789 samples/s vs LeRobot's
  2980). Opening one MP4 per GOP chunk cost about 1 ms, and every read decoded the whole GOP.
  Shard format v1 stores raw packets that go into a long-lived decoder and decodes only up to
  the requested frame.
- **Packing 4 cameras at 480x640 was on track for an hour.** Cameras are now decoded and GOP
  chunks encoded in parallel threads: about 8 minutes for aloha_static_coffee on 4 cores.
- **Long GOPs and big frames starve a global shuffle** (23 samples/s vs LeRobot's 159). The
  `random_access` profile gets 116, and the new `chunk` shuffle 414 (2.6x LeRobot) while the
  files stay 4.3x smaller.

## Contributing

Bug reports, ideas and pull requests are welcome: see [CONTRIBUTING.md](https://github.com/deepjyoti31/gripstream/blob/main/CONTRIBUTING.md). Please
report security problems privately, as [SECURITY.md](https://github.com/deepjyoti31/gripstream/blob/main/SECURITY.md) describes. The
[changelog](https://github.com/deepjyoti31/gripstream/blob/main/CHANGELOG.md) lists what is in each release, and the [roadmap](https://deepjyoti31.github.io/gripstream/PLAN/) what
was planned and measured.

## Licence

Copyright 2026 the gripstream authors. gripstream is open source under the
[Apache License 2.0](https://github.com/deepjyoti31/gripstream/blob/main/LICENSE). Material from other projects is listed in
[THIRD_PARTY_NOTICES.md](https://github.com/deepjyoti31/gripstream/blob/main/THIRD_PARTY_NOTICES.md).
