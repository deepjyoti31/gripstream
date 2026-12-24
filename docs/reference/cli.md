# CLI reference

Generated from the command definitions by `scripts/gen_cli_docs.py`; do not edit.

| Command | What it does |
| --- | --- |
| [`version`](#version) | Print the installed version. |
| [`system`](#system) | Show the machine: CPU, memory, Jetson board and JetPack, extras and video codecs. |
| [`inspect`](#inspect) | Show what a source dataset contains (reads the first episode). |
| [`pack`](#pack) | Read a source dataset and write .gsx shards, manifest and norm stats. |
| [`check`](#check) | Run rule-based quality checks on every episode and write flags to quality.json. |
| [`label`](#label) | Caption episodes, name their steps and guess success with a local vision-language model. |
| [`labels`](#labels) | Show the labels written by `gripstream label`, or list episodes by success guess. |
| [`instructions`](#instructions) | Preview the language instructions the loaders give each frame (`language=` option). |
| [`embed`](#embed) | Embed sampled frames of every episode with SigLIP for visual search and dedupe. |
| [`search`](#search) | Search episodes by a text description, by an example moment, or for similar episodes. |
| [`dedupe`](#dedupe) | Find exact and near-duplicate episodes; writes duplicates.json for review and subset. |
| [`score`](#score) | Learn a quality score from your good and bad ratings and score every episode. |
| [`export`](#export) | Export a packed .gsx dataset or any readable source to another format. |
| [`info`](#info) | Show episodes, streams, rates and sizes of a packed dataset (local, Hub or bucket). |
| [`stats`](#stats) | Print normalisation stats (mean, std, p01, p99 per column). |
| [`verify`](#verify) | Check content hashes, then decode every stream and check lengths and timestamps. |
| [`hash`](#hash) | Add content hashes and a fingerprint to a dataset packed before they existed. |
| [`diff`](#diff) | Compare two datasets by episode content: added, removed and shared episodes. |
| [`log`](#log) | Show how a dataset was made: pack, subset, split and merge steps, oldest first. |
| [`bench`](#bench) | Measure loader throughput (samples/s) and batch wait times on this machine. |
| [`review`](#review) | Open the review dashboard: play cameras, plot streams, rate and tag episodes. |
| [`review-users`](#review-users) | Manage team-mode accounts: list, add, passwd, role, disable, enable, remove. |
| [`annotations`](#annotations) | Summarise review annotations, or list episodes for a training split. |
| [`subset`](#subset) | Copy the selected episodes into a new dataset (no re-encode). |
| [`split`](#split) | Split a dataset into train/val/test datasets by episode (no re-encode). |
| [`merge`](#merge) | Concatenate datasets with matching streams (no re-encode). |
| [`edits`](#edits) | Show the episode edits (trims, cut sections, splits) made in the review dashboard. |
| [`apply-edits`](#apply-edits) | Write a clean copy with the edits applied: each kept piece becomes an episode. Only |
| [`push`](#push) | Upload a packed dataset to a Hugging Face dataset repo or to object storage. |
| [`pull`](#pull) | Download a dataset pushed with `gripstream push` (resumes an interrupted pull). |
| [`record`](#record) | Record ROS 2 topics into episodes, encoded and checked while you record. |
| [`blur`](#blur) | Write a copy with faces (and optionally people) blurred in camera streams. Only the |
| [`serve`](#serve) | Run the on-prem server: catalog, team review, labels and recording status with single |
| [`play`](#play) | Publish episodes to ROS 2 with their original topics and message types. |
| [`influence`](#influence) | Score each episode's effect on a policy's held-out loss (lowest = most harmful). |
| [`distributed`](#distributed) | Run, follow and finish distributed packs (gripstream pack --distributed). |
| [`tokenizer`](#tokenizer) | Fit, check and list action tokenizers for VLA training (binning and FAST). |
| [`rendition`](#rendition) | Add, drop or list stored training-resolution copies of cameras and depth. |
| [`catalog`](#catalog) | Index many packed datasets into one SQLite catalog and search across them. |
| [`masks`](#masks) | Object boxes and masks per frame (OWLv2 + SAM 2). |
| [`eval`](#eval) | Record policy rollouts with the checkpoint, training data and settings behind them. |

## version

Print the installed version.

```
gripstream version [OPTIONS]
```

## system

Show the machine: CPU, memory, Jetson board and JetPack, extras and video codecs.

```
gripstream system [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `--json` |  | Print the report as JSON. |

## inspect

Show what a source dataset contains (reads the first episode).

```
gripstream inspect [OPTIONS] SOURCE
```

| Argument | Description |
| --- | --- |
| `SOURCE` | HDF5, LeRobot (folder or Hugging Face repo id), Zarr replay buffer, ROS bag/MCAP, RLDS (TFDS folder) or a folder of videos. |

| Option | Default | Description |
| --- | --- | --- |
| `--format`, `-f` | `auto` | auto, lerobot, hdf5, zarr, ros, rlds or video. |
| `--layout` | `auto` | HDF5 layout: auto, aloha, robomimic or mapping. |
| `--mapping` |  | JSON mapping: HDF5 layouts, Zarr streams or ROS topics (see docs/FORMATS.md). |
| `--fps` |  | Override the sample rate when the source has no timestamps. |

## pack

Read a source dataset and write .gsx shards, manifest and norm stats.

Packing is checkpointed after every shard: if it stops, run the same command with
--resume to carry on from the last finished shard. RLDS sources can be read straight
from a bucket or URL (gs://gresearch/robotics/<dataset>/0.1.0).

```
gripstream pack [OPTIONS] SOURCE
```

| Argument | Description |
| --- | --- |
| `SOURCE` | HDF5, LeRobot (folder or Hugging Face repo id), Zarr replay buffer, ROS bag/MCAP, RLDS (TFDS folder) or a folder of videos. |

| Option | Default | Description |
| --- | --- | --- |
| `--out`, `-o` |  | Output folder for the packed dataset. |
| `--format`, `-f` | `auto` | auto, lerobot, hdf5, zarr, ros, rlds or video. |
| `--layout` | `auto` | HDF5 layout: auto, aloha, robomimic or mapping. |
| `--mapping` |  | JSON mapping: HDF5 layouts, Zarr streams or ROS topics (see docs/FORMATS.md). |
| `--fps` |  | Override the sample rate when the source has no timestamps. |
| `--profile` |  | balanced (1 s GOP, default for av1), random_access (0.5 s) or compact (4 s, default for other codecs). |
| `--codec` |  | Camera codec: av1 (default), h264, h265 or ffv1 (lossless). |
| `--crf` |  | Video quality, lower is better (default: av1 48 or lower to hold --min-psnr, h264 23, h265 28). |
| `--min-psnr` |  | Quality floor for camera frames in dB: every chunk is checked and encoded again at a lower CRF if a frame is below it (default: 35 for av1 unless --crf is given; 0: no floor). |
| `--copy-video` |  | Store cameras that the source has as video as they are: takes seconds and loses nothing, but saves no space. Video that cannot be copied (B-frames, sparse keyframes) is encoded. |
| `--max-episodes` |  | Only pack the first N episodes. |
| `--check` |  | Also run quality checks and write quality.json. |
| `--check-profile` | `standard` | Quality profile used with --check. |
| `--append` |  | Add the episodes after those already in --out. |
| `--resume` |  | Continue an interrupted pack of the same source into --out. |
| `--workers` | `auto` | Episodes read ahead in parallel, or auto (fits --memory-budget). |
| `--memory-budget` |  | Memory to stay under with --workers auto, e.g. 6GB (default: 60% of RAM; on Jetson boards, whose GPU shares it, half of RAM or 3/4 of what is free). |
| `--shard-mb` | `256` | Close a shard (and checkpoint) once it passes this size. |
| `--depth-resolution` |  | Float depth: metres per stored step (default: lossless when the values allow, else 0.001). |
| `--depth-unit` |  | Metres per depth value when the source does not say (default: 0.001 for integers, guessed for floats). |
| `--depth-codec` |  | Depth codec: ffv1 (default, 16-bit lossless) or zstd (any dtype, larger). |
| `--audio-codec` |  | Audio codec: flac (default, lossless for int16 audio) or opus (lossy, smaller; 8, 12, 16, 24 or 48 kHz). Other audio dtypes are stored with zstd. |
| `--rendition` |  | Also store cameras and depth at this size, height x width (224x224) for loaders that train at it; repeat for more sizes. Existing datasets: gripstream rendition add. |
| `--rendition-mode` |  | How frames fit a rendition size: stretch (default), pad or crop. |
| `--encoder` | `auto` | Where H.264/H.265 cameras are encoded: auto (the Jetson's NVENC when this is a Jetson with it, else the CPU), jetson or cpu. |
| `--distributed` |  | Pack on many worker processes: local (this machine), slurm (sbatch array job plus a merge job) or ray (Ray cluster). Workers share --out; see gripstream.format.distributed. |
| `--procs` | `4` | Worker processes with --distributed. |
| `--unit-episodes` |  | Episodes per work unit with --distributed (default: about 4 per worker). |
| `--slurm-arg` |  | Extra #SBATCH line, e.g. --partition=cpu; repeatable. |
| `--no-submit` |  | With --distributed slurm: write the job scripts only. |
| `--ray-address` |  | With --distributed ray: cluster address (default: start Ray locally). |

## check

Run rule-based quality checks on every episode and write flags to quality.json.

```
gripstream check [OPTIONS] SOURCE
```

| Argument | Description |
| --- | --- |
| `SOURCE` | Packed dataset folder, or any source that `pack` accepts. |

| Option | Default | Description |
| --- | --- | --- |
| `--out`, `-o` |  | Report path. Default: quality.json inside a packed dataset; none for sources. |
| `--profile` | `standard` | conservative, standard or strict. |
| `--config` |  | JSON file with threshold overrides, gripper dims and joint limits. |
| `--gripper` |  | Gripper column as STREAM:DIM (repeatable). Default: columns named *gripper*. |
| `--video`, `--no-video` |  | Decode cameras for frame checks (--no-video skips). |
| `--max-episodes` |  | Only check the first N episodes. |
| `--top` | `10` | How many of the lowest scoring episodes to list. |
| `--fail-on` | `never` | Exit with code 1 if any episode is at this status: fail, warn or never. |
| `--format`, `-f` | `auto` | auto, lerobot, hdf5, zarr, ros, rlds or video. |
| `--layout` | `auto` | HDF5 layout: auto, aloha, robomimic or mapping. |
| `--mapping` |  | JSON mapping: HDF5 layouts, Zarr streams or ROS topics (see docs/FORMATS.md). |
| `--fps` |  | Override the sample rate when the source has no timestamps. |

## label

Caption episodes, name their steps and guess success with a local vision-language model.

Writes labels.json next to the manifest (the review dashboard shows it). Saves after every
episode, so an interrupted run continues where it stopped.

```
gripstream label [OPTIONS] PATH
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder. |

| Option | Default | Description |
| --- | --- | --- |
| `--model` |  | Hugging Face model id, or the model name on --server. Default: Qwen/Qwen3-VL-4B-Instruct (use Qwen/Qwen3-VL-2B-Instruct for speed). |
| `--server` |  | Base URL of an OpenAI-compatible server (vLLM, Ollama, llama.cpp), for example http://localhost:11434/v1. Default: run the model in this process. |
| `--camera` |  | Camera stream to look at (default: first). |
| `--episodes` |  | Positions to label, e.g. 0-9,12. |
| `--task-hint`, `--no-task-hint` |  | Tell the model the dataset's task text when writing captions. |
| `--gripper` |  | Gripper column STREAM:DIM for step boundaries (default: named *gripper*). |
| `--segment-s` | `3.0` | Step length when there is no gripper signal. |
| `--max-segments` | `8` | Most steps per episode. |
| `--caption-frames` | `4` | Frames shown for the caption. |
| `--success`, `--no-success` |  | Ask whether each episode succeeded. |
| `--device` | `cpu` | Torch device for the in-process model. |
| `--dtype` | `auto` | auto, bfloat16, float16 or float32. |
| `--max-side` | `448` | Frames are shrunk to this many pixels per side. |
| `--overwrite`, `--no-overwrite` |  | Label again episodes that this model already labelled, and replace steps that people marked in the dashboard. |

## labels

Show the labels written by `gripstream label`, or list episodes by success guess.

```
gripstream labels [OPTIONS] PATH
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder. |

| Option | Default | Description |
| --- | --- | --- |
| `--select` |  | Print matching episode positions, comma separated: success, failure or unknown. |

## instructions

Preview the language instructions the loaders give each frame (`language=` option).

Counts how many episodes have a task, a caption and steps, and how often each instruction
is drawn over every frame, so gaps show up before training.

```
gripstream instructions [OPTIONS] PATH
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder or URL. |

| Option | Default | Description |
| --- | --- | --- |
| `--instruction`, `-i` | `['task', 'caption', 'step']` | Instruction template, repeatable, in fallback order: a field (task, caption, step, prev_step, next_step, steps) or text with fields in braces, e.g. '{task}. Now {step}'. |
| `--weights` |  | Comma separated weight per template: draw among them instead of falling back. |
| `--labels` |  | labels.json (or its folder) to use instead of the dataset's own. |
| `--default` | `` | Instruction when no template applies. |
| `--imperative`, `--no-imperative` |  | Rewrite step labels and captions as commands (picks up -> pick up). |
| `--episodes` |  | Positions to count, e.g. 0-9,12. |
| `--episode`, `-e` |  | Also print the instruction timeline of this episode. |
| `--top` | `15` | How many of the most frequent instructions to print. |

## embed

Embed sampled frames of every episode with SigLIP for visual search and dedupe.

Writes embeddings.npz next to the manifest. Only new or changed episodes are embedded,
so after `pack --append` it adds just the new ones.

```
gripstream embed [OPTIONS] PATH
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder. |

| Option | Default | Description |
| --- | --- | --- |
| `--model` |  | Hugging Face SigLIP model id. Default: google/siglip2-base-patch16-224. |
| `--cameras` |  | Cameras to embed, comma separated (default: every camera). |
| `--every-s` | `1.0` | About one frame per this many seconds. |
| `--min-frames` | `4` | Fewest frames per camera and episode. |
| `--max-frames` | `16` | Most frames per camera and episode. |
| `--episodes` |  | Positions to embed, e.g. 0-9,12. |
| `--device` | `cpu` | Torch device. |
| `--batch-size` | `32` | Frames per model call. |
| `--overwrite`, `--no-overwrite` |  | Embed every episode again (needed to switch models). |

## search

Search episodes by a text description, by an example moment, or for similar episodes.

```
gripstream search [OPTIONS] PATH [QUERY]
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder with embeddings.npz. |
| `QUERY` | What to look for, in words. |

| Option | Default | Description |
| --- | --- | --- |
| `--top` | `10` | Number of results. |
| `--camera` |  | Search one camera only. |
| `--like` |  | Instead of text, find moments like episode POS at time T: POS or POS@T (no model needed). |
| `--similar` |  | Instead of text, list the episodes most like this position. |
| `--json` |  | Print JSON. |
| `--device` | `cpu` | Torch device for the text model. |

## dedupe

Find exact and near-duplicate episodes; writes duplicates.json for review and subset.

Uses embeddings.npz when present (run `gripstream embed` first), plus the robot
trajectory and the episode content hashes. `subset --drop-duplicates` keeps the first
episode of each group.

```
gripstream dedupe [OPTIONS] PATH
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder. |

| Option | Default | Description |
| --- | --- | --- |
| `--trajectory-threshold` | `0.12` | Largest RMS state difference (in standard deviations, at the best time shift) for a near-duplicate. |
| `--max-shift-s` | `1.0` | Largest time shift tried when lining up two trajectories (seconds). |
| `--visual-threshold` | `0.9` | Least mean cosine of time-aligned frames (with embeddings); a loose gate on top of the trajectory test. |
| `--visual-only-threshold` | `0.98` | Least mean cosine of time-aligned frames when there is no low-dim stream. |
| `--max-duration-ratio` | `1.2` | Largest ratio of the two durations. |
| `--camera` |  | Compare one camera only. |
| `--stream` |  | Low-dim stream for trajectories. |
| `--no-embeddings` |  | Ignore embeddings.npz (exact and trajectory only). |
| `--write`, `--no-write` |  | Write duplicates.json. |
| `--drop-list` |  | Only print the positions to drop, comma separated. |

## score

Learn a quality score from your good and bad ratings and score every episode.

Features come from the robot motion plus quality.json, labels.json and embeddings.npz
when present. Writes scores.json, which the review dashboard sorts and filters by.

```
gripstream score [OPTIONS] PATH
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder. |

| Option | Default | Description |
| --- | --- | --- |
| `--model` |  | Score with a model trained on another dataset (its scores.json) instead of training on this dataset's ratings. |
| `--min-ratings` | `4` | Fewest good and fewest bad ratings to train. |
| `--quality`, `--no-quality` |  | Use quality.json. |
| `--labels`, `--no-labels` |  | Use labels.json. |
| `--embeddings`, `--no-embeddings` |  | Use embeddings.npz. |
| `--select` |  | Only print positions, comma separated: below:P or above:P (all episodes), worst:N, best:N or uncertain:N (unrated episodes; uncertain ones are the most useful to rate next). |
| `--top` | `10` | Rows in the lowest-scoring table. |
| `--write`, `--no-write` |  | Write scores.json. |

## export

Export a packed .gsx dataset or any readable source to another format.

```
gripstream export [OPTIONS] SOURCE
```

| Argument | Description |
| --- | --- |
| `SOURCE` | HDF5, LeRobot (folder or Hugging Face repo id), Zarr replay buffer, ROS bag/MCAP, RLDS (TFDS folder) or a folder of videos. |

| Option | Default | Description |
| --- | --- | --- |
| `--out`, `-o` |  | Output folder (or .hdf5 file for robomimic). |
| `--to` | `lerobot` | Target format: lerobot (LeRobot v3.0), hdf5 (robomimic or ALOHA), zarr (Diffusion Policy replay buffer) or rlds (TFDS folder). |
| `--format`, `-f` | `auto` | auto, lerobot, hdf5, zarr, ros, rlds or video. |
| `--layout` | `auto` | HDF5 layout: auto, aloha, robomimic or mapping. |
| `--mapping` |  | JSON mapping: HDF5 layouts, Zarr streams or ROS topics (see docs/FORMATS.md). |
| `--fps` |  | Source sample rate override (as for pack). |
| `--out-fps` |  | Frame rate of the export (default: source). |
| `--codec` | `h264` | LeRobot: video codec for cameras, h264 or av1. |
| `--robot-type` |  | LeRobot: robot_type written to info.json. |
| `--hdf5-layout` | `robomimic` | HDF5: robomimic (one file) or aloha. |
| `--compression` | `gzip` | HDF5: gzip, lzf or none. |
| `--image-format` | `jpeg` | RLDS: camera images as jpeg or png. |
| `--name` |  | RLDS: dataset name (default: from --out). |
| `--max-episodes` |  | Only export the first N episodes. |
| `--edits`, `--no-edits` |  | Apply the dataset's edits.json (trims, cuts, splits). |

## info

Show episodes, streams, rates and sizes of a packed dataset (local, Hub or bucket).

```
gripstream info [OPTIONS] PATH
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder, a Hub dataset as hf://datasets/namespace/name, or an object storage URL (s3://, gs://, az://). |

| Option | Default | Description |
| --- | --- | --- |
| `--token` |  | Hub token for hf:// URLs. |
| `--endpoint` |  | Hub URL for hf:// URLs; S3-compatible server (MinIO) for s3://. |
| `--storage-option`, `-S` |  | Object storage option KEY=VALUE (repeatable). |

## stats

Print normalisation stats (mean, std, p01, p99 per column).

```
gripstream stats [OPTIONS] PATH
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder. |

## verify

Check content hashes, then decode every stream and check lengths and timestamps.

```
gripstream verify [OPTIONS] PATH
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder. |

| Option | Default | Description |
| --- | --- | --- |
| `--hash-only` |  | Only check content hashes (fast: no decoding). |

## hash

Add content hashes and a fingerprint to a dataset packed before they existed.

```
gripstream hash [OPTIONS] PATH
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder. |

## diff

Compare two datasets by episode content: added, removed and shared episodes.

```
gripstream diff [OPTIONS] A B
```

| Argument | Description |
| --- | --- |
| `A` | First packed dataset. |
| `B` | Second packed dataset. |

| Option | Default | Description |
| --- | --- | --- |
| `--json` |  | Print the full diff as JSON. |

## log

Show how a dataset was made: pack, subset, split and merge steps, oldest first.

```
gripstream log [OPTIONS] PATH
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder. |

## bench

Measure loader throughput (samples/s) and batch wait times on this machine.

```
gripstream bench [OPTIONS] PATH
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder. |

| Option | Default | Description |
| --- | --- | --- |
| `--batch-size` | `64` |  |
| `--num-workers` | `4` |  |
| `--batches` | `100` | Batches to time after warm-up. |
| `--chunk-len` | `16` | Action chunk length (0 to disable). |
| `--shuffle` | `interleave` | interleave, block, chunk, global or none. |
| `--image-size` |  | Resize cameras and depth to height x width (uses a stored rendition). |
| `--resize-mode` | `stretch` | stretch, pad or crop. |
| `--no-renditions` |  | Decode full frames and resize even if a rendition fits. |

## review

Open the review dashboard: play cameras, plot streams, rate and tag episodes.

Annotations are saved to annotations.json inside each dataset folder. With --team, every
reviewer logs in and keeps their own reviews (reviews.json); annotations.json gets the
consensus.

```
gripstream review [OPTIONS] [PATHS]...
```

| Argument | Description |
| --- | --- |
| `PATHS` | Packed dataset folders, or folders that contain them (searched 2 levels deep). With --catalog and no paths: the catalog's local datasets. |

| Option | Default | Description |
| --- | --- | --- |
| `--host` | `127.0.0.1` | Address to bind. Keep the default so only this machine can connect. |
| `--port` | `8765` | Port (0 picks a free one). |
| `--open`, `--no-open` |  | Open a browser tab. |
| `--cache-dir` |  | Keep browser-ready MP4s here between runs (default: a temp folder). |
| `--verbose`, `-v` |  | Log every request. |
| `--team` |  | Team mode: logins, one review per reviewer, queues and agreement. The folder holds accounts (add them with `gripstream review-users`). |
| `--blind`, `--no-blind` |  | Team mode: hide other reviewers' ratings of an episode until you rate it. |
| `--min-votes` | `1` | Team mode: ratings an episode needs before the majority counts. |
| `--secure-cookie`, `--no-secure-cookie` |  | Team mode: mark the login cookie Secure (when served over HTTPS). |
| `--catalog` |  | Catalog file (gripstream catalog): adds the catalog page at /catalog. |

## review-users

Manage team-mode accounts: list, add, passwd, role, disable, enable, remove.

Passwords are stored as scrypt hashes in STATE/users.json (mode 0600). Changing a password
or disabling a user ends their open sessions.

```
gripstream review-users [OPTIONS] ACTION STATE [NAME]
```

| Argument | Description |
| --- | --- |
| `ACTION` | list, add, passwd, role, disable, enable or remove. |
| `STATE` | The team folder passed to `review --team`. |
| `NAME` | User name (not for list). |

| Option | Default | Description |
| --- | --- | --- |
| `--admin` |  | add/role: make the user an admin. |
| `--display` | `` | add: name shown in the dashboard. |
| `--password-stdin`, `--no-password-stdin` |  | add/passwd: read the password from stdin instead of prompting. |

## annotations

Summarise review annotations, or list episodes for a training split.

```
gripstream annotations [OPTIONS] PATH
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder. |

| Option | Default | Description |
| --- | --- | --- |
| `--select` |  | Print matching episode positions, comma separated: good, bad, unreviewed, not-bad, or tag:<name>. |

## subset

Copy the selected episodes into a new dataset (no re-encode).

```
gripstream subset [OPTIONS] PATH
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder. |

| Option | Default | Description |
| --- | --- | --- |
| `--out`, `-o` |  | Output folder. |
| `--episodes` |  | Episode positions, e.g. 0,3,5-9. |
| `--task` |  | Keep episodes whose task matches this regex. |
| `--select` |  | Review selection: good, bad, unreviewed, not-bad or tag:<name>; join with + for AND. |
| `--quality` |  | Worst quality.json status to keep: pass, or warn (drops failures). |
| `--min-length` |  | Drop episodes shorter than N samples. |
| `--drop-duplicates` |  | Keep only the first episode of each duplicates.json group (gripstream dedupe). |
| `--min-score` |  | Keep episodes whose learned P(good) in scores.json is at least this (gripstream score). |
| `--min-influence` |  | Keep episodes whose standardised influence in influence.json is at least this; negative scores hurt the held-out loss (gripstream influence). |
| `--streams` |  | Keep only these streams (comma separated). |
| `--overwrite` |  | Replace a non-empty output folder. |

## split

Split a dataset into train/val/test datasets by episode (no re-encode).

```
gripstream split [OPTIONS] PATH
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder. |

| Option | Default | Description |
| --- | --- | --- |
| `--out`, `-o` |  | Folder that gets one dataset per split. |
| `--ratios` | `train=0.9,val=0.1` | Split names and fractions. |
| `--seed` | `0` | Shuffle seed. |
| `--stratify-task` |  | Split each task on its own. |
| `--episodes` |  | Episode positions, e.g. 0,3,5-9. |
| `--task` |  | Keep episodes whose task matches this regex. |
| `--select` |  | Review selection: good, bad, unreviewed, not-bad or tag:<name>; join with + for AND. |
| `--quality` |  | Worst quality.json status to keep: pass, or warn (drops failures). |
| `--min-length` |  | Drop episodes shorter than N samples. |
| `--drop-duplicates` |  | Keep only the first episode of each duplicates.json group (gripstream dedupe). |
| `--min-score` |  | Keep episodes whose learned P(good) in scores.json is at least this (gripstream score). |
| `--min-influence` |  | Keep episodes whose standardised influence in influence.json is at least this; negative scores hurt the held-out loss (gripstream influence). |
| `--streams` |  | Keep only these streams (comma separated). |
| `--overwrite` |  | Replace a non-empty output folder. |

## merge

Concatenate datasets with matching streams (no re-encode).

```
gripstream merge [OPTIONS] PATHS...
```

| Argument | Description |
| --- | --- |
| `PATHS` | Two or more packed dataset folders. |

| Option | Default | Description |
| --- | --- | --- |
| `--out`, `-o` |  | Output folder. |
| `--rename` |  | Rename a stream in every source: old=new (repeatable). |
| `--common-streams` |  | Keep only the streams that every source has. |
| `--streams` |  | Keep only these streams (comma separated). |
| `--renumber` |  | Number episodes 0..N-1 (automatic when indices collide). |
| `--overwrite` |  | Replace a non-empty output folder. |

## edits

Show the episode edits (trims, cut sections, splits) made in the review dashboard.

```
gripstream edits [OPTIONS] PATH
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder. |

| Option | Default | Description |
| --- | --- | --- |
| `--clear` |  | Revert the edits of these positions (for example 0,3,5-7) or 'all'. |

## apply-edits

Write a clean copy with the edits applied: each kept piece becomes an episode. Only
the video chunks a cut passes through are encoded again.

```
gripstream apply-edits [OPTIONS] PATH OUT
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder with an edits.json. |
| `OUT` | Output folder for the clean copy. |

| Option | Default | Description |
| --- | --- | --- |
| `--name` |  | Dataset name (default: the folder name). |
| `--overwrite` |  | Replace a non-empty output folder. |

## push

Upload a packed dataset to a Hugging Face dataset repo or to object storage.

Hub: one commit with the manifest, norm stats, sidecars, a dataset card and the shards the
manifest lists; unchanged files are skipped and shards the manifest no longer lists are
deleted. Object storage (s3://, gs://, az://, MinIO with --endpoint): only files whose
content hash changed are uploaded, large files go up in parts, and running the same
command after an interruption resumes without re-sending what already arrived.

```
gripstream push [OPTIONS] PATH TARGET
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder. |
| `REPO_ID` | Hub dataset repo, namespace/name (created if missing), or an object storage URL: s3://bucket/prefix (also MinIO), gs://..., az://container/prefix. |

| Option | Default | Description |
| --- | --- | --- |
| `--private`, `--public` |  | Visibility of a new repo (default: the Hub's). |
| `--revision` |  | Branch to commit to, created from main if missing. |
| `--path-in-repo` | `` | Folder inside the repo (default: its root). |
| `--message`, `-m` |  | Commit message. |
| `--card` | `auto` | Dataset card: auto (keep a README.md that gripstream did not write), always, never. A README.md in the dataset folder is uploaded as is. |
| `--create-pr`, `--no-create-pr` |  | Open a pull request instead of committing. |
| `--dry-run`, `--no-dry-run` |  | List what would change; change nothing. |
| `--delete` |  | Object storage: remove files under the prefix that the dataset no longer has (the Hub always drops stale shards). |
| `--jobs`, `-j` | `4` | Object storage: files transferred at once. |
| `--part-size` | `64` | Object storage: MiB per part of a multipart upload. |
| `--storage-option`, `-S` |  | Object storage option KEY=VALUE passed to fsspec (repeatable), e.g. profile=lab or anon=true. |
| `--token` |  | Hugging Face token (default: HF_TOKEN or the token saved by `hf auth login`). |
| `--endpoint` |  | Hub URL (default: HF_ENDPOINT or https://huggingface.co); for s3:// the server of MinIO or another S3-compatible store, e.g. http://localhost:9000. |

## pull

Download a dataset pushed with `gripstream push` (resumes an interrupted pull).

Files already in the output folder with the right size and hash are kept, so running the
same command again after an interruption downloads only what is missing.

```
gripstream pull [OPTIONS] SOURCE
```

| Argument | Description |
| --- | --- |
| `REPO_ID` | Hub dataset repo (namespace/name) or an object storage URL (s3://, gs://, az://). |

| Option | Default | Description |
| --- | --- | --- |
| `--out`, `-o` |  | Folder to download into. |
| `--revision` |  | Branch, tag or commit (default: main). |
| `--path-in-repo` | `` | Folder inside the repo (default: its root). |
| `--shards`, `--no-shards` |  | Download the shards (--no-shards: only manifest, stats and sidecars). |
| `--verify`, `--no-verify` |  | Check every episode's content hash and the fingerprint after the download. |
| `--jobs`, `-j` | `4` | Object storage: files transferred at once. |
| `--storage-option`, `-S` |  | Object storage option KEY=VALUE passed to fsspec (repeatable), e.g. profile=lab or anon=true. |
| `--token` |  | Hugging Face token (default: HF_TOKEN or the token saved by `hf auth login`). |
| `--endpoint` |  | Hub URL (default: HF_ENDPOINT or https://huggingface.co); for s3:// the server of MinIO or another S3-compatible store, e.g. http://localhost:9000. |

## record

Record ROS 2 topics into episodes, encoded and checked while you record.

Topics become streams as `gripstream pack` does for a ROS bag (same names, same mapping
file). Episodes start and stop on keys, on the node's ~/start, ~/stop and ~/discard
services (std_srvs/Trigger), or by --auto-start with --idle-stop or --max-duration. Each
closed episode is packed in the background and checkpointed; after a crash, run the same
command again and closed episodes are packed first. Needs rclpy from a ROS 2 install
(here, or in the Python that --ros-python names).

On a robot, --service runs it unattended; --systemd-unit prints the unit that starts it
at boot. Commands also arrive as text on the node's ~/command topic, and with
--status-port the node publishes its status as JSON on ~/status.

```
gripstream record [OPTIONS] OUT
```

| Argument | Description |
| --- | --- |
| `OUT` | Dataset folder (new, or one to add episodes to). |

| Option | Default | Description |
| --- | --- | --- |
| `--topic`, `-t` |  | Topic to record (repeat). Default: every published topic with a supported type. |
| `--mapping` |  | Topic mapping JSON, the same file `gripstream pack` takes. |
| `--task` |  | Task text for the episodes. |
| `--name` |  | Dataset name (default: the folder name). |
| `--auto-start` |  | Start an episode when messages start to arrive. |
| `--idle-stop` |  | Stop the episode after this many seconds without messages. |
| `--max-duration` |  | Stop each episode after this many seconds. |
| `--episodes` |  | End the session after N kept episodes. |
| `--keys`, `--no-keys` |  | Space or enter starts and stops, d discards, q quits (default: on in a terminal). |
| `--use-sim-time` |  | Stamp header-less messages with /clock (bag replays). |
| `--receive-time` |  | Stamp every message on arrival, ignoring header.stamp. |
| `--discover` | `2.0` | Seconds to wait for publishers before subscribing. |
| `--profile` |  | compact (default for h264, smallest) or random_access (faster seeks). |
| `--codec` |  | Camera codec: h264 (default when recording), h265, av1 or ffv1 (lossless). |
| `--crf` |  | Video quality, lower is better (default 23). |
| `--encoder` | `auto` | auto (the Jetson's NVENC when there is one, encoding cameras while they record), jetson or cpu (raw spill, encoded after each episode). |
| `--camera-fps` | `30.0` | Nominal camera rate for live hardware encoding (sets the GOP in frames). |
| `--quality` | `standard` | Quality profile for the per-episode checks, or none. |
| `--episodes-per-shard` | `1` | Episodes per shard; each closed shard is a checkpoint. |
| `--salvage`, `--no-salvage` |  | After a crash, also pack what the interrupted episode had recorded. |
| `--status-every` | `5.0` | Seconds between status lines while recording (0: none). |
| `--service` |  | Run unattended (robot boot): no keys, SIGTERM or SIGINT finish cleanly, uploads, buttons and the status page below. |
| `--ros-python` |  | Run the ROS 2 node in this Python (JetPack 5: python3, whose rclpy is for Python 3.8) and pass messages over a pipe. |
| `--upload` |  | Copy packed episodes here in the background, resuming after network drops (folder, sftp://, s3://, gs://, hf://datasets/<repo>, ...; repeat). |
| `--blur` |  | Blur before packing: faces, or faces+people (see `gripstream blur`). |
| `--hold-takes` |  | Keep stopped episodes as unsaved takes; save (or a long button press) keeps one. |
| `--take-budget` |  | Disk for unsaved takes before the oldest go, e.g. 20GB (with --hold-takes). |
| `--min-free` | `2GB` | Refuse new episodes below this much free disk; stop below half (none: off). |
| `--status-port` |  | Serve a status page, GET /status and POST /command on this port. |
| `--status-host` | `127.0.0.1` | Address for the status page (0.0.0.0: the whole network). |
| `--status-token` |  | Token that commands from other machines must send. |
| `--status-file` |  | Write the status as JSON to this file once a second. |
| `--gpio-button` |  | Start/stop button on a GPIO value file (/sys/class/gpio/gpioN/value, pressed reads 0). Hold 2 s: save the newest take, or discard while recording. |
| `--usb-button` |  | Start/stop button, pedal or keyboard: a /dev/input/event* device. |
| `--button-key` |  | Key code for --usb-button (default: any key; 57 space, 28 enter). |
| `--operator` |  | Serve the teleop operator app on the status page (port 8765 unless --status-port): prompts, previews, keep or discard, live warnings, operator stats. |
| `--prompts` |  | Task prompts for the operator app: a text file (one per line) or JSON. |
| `--prompt-repeats` | `1` | Kept episodes to record for each prompt. |
| `--reset-time` | `0.0` | Operator app: reset countdown after each episode, in seconds. |
| `--auto-next` |  | Operator app: start the next episode when the reset ends. |
| `--min-length` |  | Live warning for episodes shorter than this many seconds. |
| `--max-length` |  | Live warning while an episode runs longer than this many seconds. |
| `--freeze-after` | `1.0` | Live warning when a camera repeats one frame this long (0: off). |
| `--gripper-idle` | `15.0` | Live warning when no gripper column moves this long in an episode (0: off). |
| `--systemd-unit` |  | Print a systemd unit that runs this command with --service at boot, and exit. |
| `--unit-user` |  | User for --systemd-unit. |
| `--ros-setup` |  | ROS 2 setup script the unit sources (e.g. /opt/ros/humble/setup.bash). |

## blur

Write a copy with faces (and optionally people) blurred in camera streams. Only the
chunks with a detection are encoded again; everything else is copied byte for byte.

```
gripstream blur [OPTIONS] PATH OUT
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder. |
| `OUT` | Output folder for the blurred copy. |

| Option | Default | Description |
| --- | --- | --- |
| `--faces`, `--no-faces` |  | Blur faces (YuNet). |
| `--people` |  | Also blur whole people (YOLOX-S). |
| `--stream`, `-s` |  | Camera stream to blur (repeat; default: all cameras). |
| `--face-score` | `0.4` | Face detection threshold. |
| `--person-score` | `0.35` | Person detection threshold. |
| `--margin` | `0.25` | Grow boxes by this fraction on every side. |
| `--hold` | `0.25` | Also blur each box this many seconds before and after it was found. |
| `--min-side` | `1080` | Scale frames up to this shorter side before face detection. |
| `--tile`, `--no-tile` |  | Also detect on 2x2 tiles: smaller faces, about 2x slower. |
| `--method` | `gaussian` | gaussian, pixelate or fill. |
| `--face-sure` | `0.85` | Faces below this score count only if they sit on a detected person. |
| `--heads`, `--no-heads` |  | Also blur the top of each person box with no face found (profile and downward faces; about 1.3x slower). |
| `--head-score` | `0.6` | Person threshold for --heads. |
| `--face-model` |  | Local YuNet ONNX file (no download). |
| `--person-model` |  | Local YOLOX-S ONNX file (no download). |
| `--name` |  | Dataset name (default: the folder name). |
| `--overwrite` |  | Replace a non-empty output. |

## serve

Run the on-prem server: catalog, team review, labels and recording status with single
sign-on (OIDC), a role per dataset (viewer, reviewer, editor, admin) and an audit log of
every write. Accounts live in the identity provider; roles come from the config.

```
gripstream serve [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `--config`, `-c` |  | Server config (TOML or JSON): datasets, OIDC provider, roles, recordings. |
| `--host` | `0.0.0.0` | Address to bind. |
| `--port` | `8766` | Port. |
| `--check` |  | Check the config and reach the identity provider, then exit. |
| `--verbose`, `-v` |  | Log every request. |

## play

Publish episodes to ROS 2 with their original topics and message types.

Streams read from a ROS recording go back to their topic and type (Image,
CompressedImage as PNG, depth, PointCloud2, JointState, WrenchStamped, any other message
of numbers); other streams get a topic by kind (see the guide). Header stamps run on the
play clock, which /clock publishes. Run with ROS 2 sourced.

```
gripstream play [OPTIONS] DATASET
```

| Argument | Description |
| --- | --- |
| `DATASET` | Packed dataset folder or URL. |

| Option | Default | Description |
| --- | --- | --- |
| `--episodes`, `-e` |  | Positions to play, e.g. 0-9,12 (default: all). |
| `--rate` | `1.0` | Play speed: 2 is twice as fast, 0.5 half. |
| `--loop` |  | Repeat the episodes until stopped. |
| `--clock`, `--no-clock` |  | Publish /clock. |
| `--clock-hz` | `100.0` | /clock messages per second. |
| `--stream`, `-s` |  | Only this stream (repeat for more). |
| `--topics` |  | JSON file of per-stream overrides: {"<stream>": {"topic": ..., "type": ..., "frame_id": ...} or null to leave it out}. |
| `--gap` | `1.0` | Seconds of play clock between episodes. |
| `--delay` | `1.0` | Seconds between advertising the topics and the first message. |
| `--ros-python` |  | Python with rclpy that runs the ROS 2 node (default: this one if it has rclpy, else python3). On JetPack 5: python3 (3.8). |
| `--queue-depth` | `50` | QoS history depth of the publishers (fast streams keep 2 s of messages). |
| `--list` |  | Print the topics and message types, publish nothing. |
| `--stats` |  | Write timing stats as JSON here. |

## influence

Score each episode's effect on a policy's held-out loss (lowest = most harmful).

Trains a small probe policy on the dataset (or takes your model and checkpoints with
--policy), estimates from gradients at a few checkpoints how a training step on each
episode changes the loss on held-out episodes, and writes influence.json. Low scores are
the episodes to look at first; `gripstream subset --min-influence -2` leaves them out.

```
gripstream influence [OPTIONS] PATH
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder. |

| Option | Default | Description |
| --- | --- | --- |
| `--method` | `combined` | combined (half the held-out gradient similarity minus the episode's own loss, in and out of fold), tracin, cosine or loss. |
| `--heldout` |  | Held-out episode positions, e.g. 0-19 (default: 2 folds). |
| `--heldout-data` |  | A separate held-out dataset (a clean validation set). |
| `--folds` | `2` | Folds when no held-out set is given. |
| `--steps` | `1500` | Probe training steps. |
| `--camera` |  | Probe camera (default: the first). |
| `--image-size` | `32` | Probe image size; 0 trains on the state only. |
| `--horizon` | `8` | Actions the probe predicts per sample. |
| `--checkpoints` | `3` | Probe checkpoints the scores are summed over. |
| `--samples-per-episode` | `64` | Samples per episode for its gradient. |
| `--adam`, `--sgd` |  | Score Adam update directions instead of plain gradients. |
| `--confirm` | `0` | Retrain without the N lowest-scored episodes (and without random groups of N) and report the held-out losses. |
| `--policy` |  | Use your own model: FILE.py:FACTORY or MODULE:FACTORY returning an InfluenceTarget (see gripstream.influence.target). |
| `--checkpoint` |  | Checkpoints of --policy (repeatable). |
| `--policy-arg` |  | KEY=VALUE passed to the factory (repeatable). |
| `--seed` | `0` | Seed for folds, sampling and probe training. |
| `--top` | `10` | Lowest-scored episodes to list. |
| `--write`, `--no-write` |  | Write influence.json. |

## distributed

Run, follow and finish distributed packs (gripstream pack --distributed).

```
gripstream distributed [OPTIONS] COMMAND [ARGS]...
```

### distributed worker

Claim and pack work units until none are left (run on as many machines as you like).

```
gripstream distributed worker [OPTIONS] OUT
```

| Argument | Description |
| --- | --- |
| `OUT` | Output folder of a distributed pack. |

| Option | Default | Description |
| --- | --- | --- |
| `--worker-id` |  | Name shown in the event log. |

### distributed status

Show units done, running and given up on.

```
gripstream distributed status [OPTIONS] OUT
```

| Argument | Description |
| --- | --- |
| `OUT` | Output folder of a distributed pack. |

| Option | Default | Description |
| --- | --- | --- |
| `--json` |  | Print JSON. |

### distributed merge

Merge the packed units into one dataset (Slurm's merge job runs this).

```
gripstream distributed merge [OPTIONS] OUT
```

| Argument | Description |
| --- | --- |
| `OUT` | Output folder of a distributed pack. |

## tokenizer

Fit, check and list action tokenizers for VLA training (binning and FAST).

```
gripstream tokenizer [OPTIONS] COMMAND [ARGS]...
```

### tokenizer fit

Fit an action tokenizer on a dataset's action chunks and save it with the dataset.

```
gripstream tokenizer fit [OPTIONS] DATASET
```

| Argument | Description |
| --- | --- |
| `DATASET` | Packed dataset folder. |

| Option | Default | Description |
| --- | --- | --- |
| `--kind` | `fast` | fast (DCT + byte-pair) or bin (uniform bins). |
| `--horizon` | `50` | Steps per action chunk. |
| `--stream` | `action` | Action stream. |
| `--name` |  | Name to save under (default: the stream). |
| `--scale` | `10.0` | FAST: DCT coefficient scale (higher: finer). |
| `--vocab-size` | `1024` | FAST: byte-pair vocabulary size. |
| `--bins` | `256` | bin: bins per dimension. |
| `--bounds` | `quantile` | quantile (1st and 99th percentile) or minmax. |
| `--max-chunks` | `100000` | Fit on at most this many chunks. |
| `--holdout` | `0.1` | Share of episodes kept out of the fit for the report. |

### tokenizer list

Show the action tokenizers saved with a dataset.

```
gripstream tokenizer list [OPTIONS] DATASET
```

| Argument | Description |
| --- | --- |
| `DATASET` | Packed dataset folder. |

### tokenizer eval

Round-trip error and token count of a saved tokenizer.

```
gripstream tokenizer eval [OPTIONS] DATASET
```

| Argument | Description |
| --- | --- |
| `DATASET` | Packed dataset folder. |

| Option | Default | Description |
| --- | --- | --- |
| `--name` | `action` | Saved tokenizer name. |
| `--on` |  | Evaluate on this dataset instead (same action layout). |
| `--stream` | `action` | Action stream. |
| `--max-chunks` | `5000` | Chunks to evaluate. |

## rendition

Add, drop or list stored training-resolution copies of cameras and depth.

```
gripstream rendition [OPTIONS] COMMAND [ARGS]...
```

### rendition add

Encode a SIZE copy of every camera and depth stream; full-resolution data is copied
unchanged and hashes stay the same.

```
gripstream rendition add [OPTIONS] PATH SIZE
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder. |
| `SIZE` | Height x width, for example 224x224. |

| Option | Default | Description |
| --- | --- | --- |
| `--mode` | `stretch` | stretch, pad or crop. |
| `--streams` |  | Comma-separated camera or depth streams (default: all of them). |
| `--workers` |  | Encoder threads (default: CPU count). |

### rendition drop

Remove a stored rendition.

```
gripstream rendition drop [OPTIONS] PATH SIZE
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder. |
| `SIZE` | Height x width, for example 224x224. |

| Option | Default | Description |
| --- | --- | --- |
| `--streams` |  | Comma-separated streams (default: all). |

### rendition list

Show the stored renditions of each stream.

```
gripstream rendition list [OPTIONS] PATH
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder. |

## catalog

Index many packed datasets into one SQLite catalog and search across them.

```
gripstream catalog [OPTIONS] COMMAND [ARGS]...
```

### catalog add

Index datasets into the catalog (only the ones that changed are read again).

```
gripstream catalog add [OPTIONS] PATHS...
```

| Argument | Description |
| --- | --- |
| `PATHS` | Dataset folders (or folders holding them, two levels deep), s3://, gs://, az:// or https:// URLs, or hf://datasets/<repo> Hub datasets. |

| Option | Default | Description |
| --- | --- | --- |
| `--catalog`, `-c` |  | Catalog file (default: GRIPSTREAM_CATALOG or ./catalog.sqlite). |
| `--robot` |  | Robot name to record for these datasets. |
| `--storage-options` |  | JSON object passed to fsspec for URLs (endpoint, credentials). |
| `--force`, `--no-force` |  | Re-index even if nothing changed. |

### catalog update

Re-index the catalogued datasets whose manifest or sidecars changed.

```
gripstream catalog update [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `--catalog`, `-c` |  | Catalog file (default: GRIPSTREAM_CATALOG or ./catalog.sqlite). |
| `--force`, `--no-force` |  | Re-index every dataset. |

### catalog remove

Drop a dataset from the catalog (its files are not touched).

```
gripstream catalog remove [OPTIONS] LOCATION
```

| Argument | Description |
| --- | --- |
| `LOCATION` | Dataset folder or URL as catalogued. |

| Option | Default | Description |
| --- | --- | --- |
| `--catalog`, `-c` |  | Catalog file (default: GRIPSTREAM_CATALOG or ./catalog.sqlite). |

### catalog list

The catalogued datasets.

```
gripstream catalog list [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `--catalog`, `-c` |  | Catalog file (default: GRIPSTREAM_CATALOG or ./catalog.sqlite). |
| `--json` |  | Print JSON. |

### catalog search

Search every catalogued dataset; optionally save the result as a mixture or subset.

```
gripstream catalog search [OPTIONS] [TEXT]
```

| Argument | Description |
| --- | --- |
| `TEXT` | Words to find (task, caption, steps, notes). |

| Option | Default | Description |
| --- | --- | --- |
| `--catalog`, `-c` |  | Catalog file (default: GRIPSTREAM_CATALOG or ./catalog.sqlite). |
| `--task` |  | Regular expression on the task. |
| `--robot` |  | Robot name. |
| `--camera` |  | Datasets with this camera (or substring). |
| `--dataset` |  | Dataset name, or part of its location. |
| `--source-format` |  | lerobot, hdf5, zarr, ros, rlds, ... |
| `--min-length` |  | At least this many frames. |
| `--max-length` |  | At most this many frames. |
| `--select` |  | Review selection: good, bad, unreviewed, not-bad, tag:<name> (join with +). |
| `--quality` |  | pass or warn: worst quality status to keep. |
| `--min-score` |  | Learned P(good) at least this. |
| `--drop-duplicates`, `--no-drop-duplicates` |  | Keep one episode per duplicate group. |
| `--eval-run` |  | Rollouts of this evaluation run (id prefix). |
| `--checkpoint` |  | Rollouts of this checkpoint (sha256 prefix). |
| `--eval-success`, `--eval-failure` |  | Rollouts that succeeded or failed. |
| `--visual`, `--no-visual` |  | Rank by what the cameras show (embeddings) instead of matching words. |
| `--top-k` | `50` | Visual search: episodes to return. |
| `--device` |  | Visual search: torch device for the model. |
| `--json` |  | Print the hits as JSON. |
| `--mixture` |  | Write a mixture file of the result (load with gripstream.catalog.load_mixture). |
| `--weighting` | `frames` | Mixture weights: frames, episodes or equal. |
| `--subset` |  | Copy the result into a new dataset here. |
| `--overwrite`, `--no-overwrite` |  | Replace a non-empty --subset folder. |
| `--common-streams` |  | With --subset: keep only the streams every hit dataset has (else they must match). |

### catalog lineage

How the catalogued datasets were made from each other.

```
gripstream catalog lineage [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `--catalog`, `-c` |  | Catalog file (default: GRIPSTREAM_CATALOG or ./catalog.sqlite). |
| `--dot`, `--no-dot` |  | Print Graphviz DOT instead of a list. |

### catalog evals

Every evaluation run in the catalog side by side (checkpoint, training data, success).

```
gripstream catalog evals [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `--catalog`, `-c` |  | Catalog file (default: GRIPSTREAM_CATALOG or ./catalog.sqlite). |
| `--json` |  | Print JSON. |

## masks

Object boxes and masks per frame (OWLv2 + SAM 2).

```
gripstream masks [OPTIONS] COMMAND [ARGS]...
```

### masks track

Find objects by text, click or box and track them through each episode with SAM 2;
masks go to the dataset's masks/ sidecar.

```
gripstream masks track [OPTIONS] PATH
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder. |

| Option | Default | Description |
| --- | --- | --- |
| `--camera`, `-c` |  | Camera stream to track in. |
| `--text`, `-t` |  | Text prompt, "label=words to find" or "words" (repeat). |
| `--click` |  | Click prompt "label@frame:x,y;x,y" (prefix - for a negative point). |
| `--box` |  | Box prompt "label@frame:x0,y0,x1,y1". |
| `--episodes` |  | Episode positions, e.g. 0,3,5-9. |
| `--sam` | `facebook/sam2.1-hiera-tiny` | SAM 2 model (Hugging Face id). |
| `--detector` | `google/owlv2-base-patch16-ensemble` | Open-vocabulary detector for text prompts. |
| `--device` | `cpu` | cpu or cuda. |
| `--window` | `64` | Frames per tracking window (memory bound). |
| `--threshold` | `0.1` | Detector score needed for a text prompt. |

### masks list

Show which episodes, cameras and objects have masks.

```
gripstream masks list [OPTIONS] PATH
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset folder. |

| Option | Default | Description |
| --- | --- | --- |
| `--json` |  | Print the index as JSON. |

## eval

Record policy rollouts with the checkpoint, training data and settings behind them.

```
gripstream eval [OPTIONS] COMMAND [ARGS]...
```

### eval run

Run a checkpoint in a gym-style simulator and record every rollout with its outcome.

The rollouts are a packed dataset like any other (open them in `gripstream review`); each
one links to the checkpoint hash, the training dataset fingerprint and the preprocessor,
and `evals.json` holds the run's success rate and per-episode metrics.

```
gripstream eval run [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `--out`, `-o` |  | Rollout dataset (appended if it exists). |
| `--checkpoint` |  | Policy file (hashed). |
| `--policy` |  | FILE.py:FACTORY or MODULE:FACTORY. FACTORY(checkpoint, preprocessor, **args) returns policy(observation) -> action, with an optional reset(). |
| `--env` |  | Gymnasium environment id, e.g. gym_pusht/PushT-v0. |
| `--env-kwargs` | `{}` | JSON keyword arguments for gymnasium.make. |
| `--env-import` |  | Module to import first so it registers the env (gym_pusht). |
| `--preprocessor` |  | Preprocessor file (default: <checkpoint>.preprocessor.json if present). |
| `--train-data` |  | Training dataset folder (fingerprinted). |
| `--train-fingerprint` |  | Training dataset fingerprint. |
| `--episodes` | `50` | Rollouts to run. |
| `--seed` | `1000` | Episode k resets the env with seed + k. |
| `--max-steps` |  | Step limit (default: the env's). |
| `--info-metric` |  | Also keep the maximum of this env info value (repeatable). |
| `--success-key` | `is_success` | Env info key that marks success. |
| `--policy-arg` |  | KEY=VALUE passed to the factory (repeatable). |
| `--name` | `` | A name for the run. |
| `--task` |  | Task text stored on each rollout. |

### eval tag

Attach evaluation results to recorded episodes (e.g. real-robot rollouts).

Use this when rollouts were recorded with `gripstream record` rather than through
`EvalSession`: it writes each episode's link to the checkpoint and training data into the
manifest and the outcomes into `evals.json`.

```
gripstream eval tag [OPTIONS] PATH
```

| Argument | Description |
| --- | --- |
| `PATH` | Packed dataset holding the rollouts. |

| Option | Default | Description |
| --- | --- | --- |
| `--checkpoint` |  | Policy file (hashed). |
| `--episodes` |  | Positions, e.g. 0-9 (default: all). |
| `--success` |  | Outcomes in episode order: 1,0,1,... (y/n and true/false work too). |
| `--success-from` |  | ratings: success is a good rating in annotations.json, failure a bad one. |
| `--train-data` |  | Training dataset folder (fingerprinted). |
| `--train-fingerprint` |  | Training dataset fingerprint. |
| `--preprocessor` |  | Preprocessor file the policy used. |
| `--env` | `real` | Where the rollouts ran, e.g. 'so101 bench 2'. |
| `--name` | `` | A name for the run. |

### eval show

Compare evaluation runs side by side: checkpoint, training data, success rate, metrics.

```
gripstream eval show [OPTIONS] PATHS...
```

| Argument | Description |
| --- | --- |
| `PATHS` | Rollout datasets. |

| Option | Default | Description |
| --- | --- | --- |
| `--json` |  | Print JSON rows. |
| `--episodes` |  | Also list every rollout. |
