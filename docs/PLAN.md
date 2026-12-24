# gripstream build plan

Living version with diagram and comments: https://claude.ai/artifact/Q4ZpsG4HJdJ3ZcYiSnvyh7
(this file is the repo copy; keep both in sync when scope changes).

## Goal and scope

The MVP turns LeRobot and HDF5 robot datasets into compact, sharded episodes and streams them into
PyTorch training faster than the LeRobot loader. It is one pip-installable Python package with a
CLI, runs fully on the user's machines, and needs no account or licence server.

In the MVP:
- Ingest: readers for LeRobot (v2 and v3) and HDF5 (ALOHA and robomimic layouts, plus a mapping
  config for custom layouts).
- Pack: camera streams via a video codec (H.264 default, AV1 optional); state and action via zstd
  with optional delta encoding.
- Stats: per-column mean, std, min, max and 1st/99th percentiles written at pack time.
- Dataloader: PyTorch dataset with `delta_timestamps`, action chunks with padding masks, parallel
  decode workers, prefetch and global shuffle.
- CLI: `inspect`, `pack`, `info`, `stats`, `verify`, `bench` (`pack` reads the source directly,
  so there is no separate on-disk ingest step).
- Benchmark script comparing size and loader throughput against the LeRobot loader.

Next: local review dashboard (scrub video, plot state and action, flag episodes): M7.

Later: see the v0.2 (M9 to M18), v0.3 (M19 to M28), v0.4 (M29 to M38) and v0.5 (M39 to
M48) roadmaps, the core speed and compression milestones (M49 to M54) and the core reliability
and scale milestones (M55 to M61) below.

After v0.1 (done): readers for Zarr (diffusion-policy replay buffers), ROS1 bags and ROS2
MCAP/SQLite, RLDS (TFDS, without TensorFlow) and plain video folders, plus export to LeRobot
v3.0. Each was checked on real public data; see `FORMATS.md`.

## Pipeline

LeRobot or HDF5 dataset -> Ingest (one schema) -> Pack (codecs) -> `.gsx` shards + manifest +
norm stats -> Dataloader -> Training loop. The CLI drives every step. Format spec: `FORMAT.md`.

## Milestones

1. **M0 Scaffold.** Package layout, uv, ruff, mypy, pytest, CI, synthetic data generator,
   CLAUDE.md. Done when: `uv run pytest` and `gripstream --help` pass in CI. (done)
2. **M1 Core schema and HDF5 reader.** `Episode`, `Stream`, `DatasetSpec`; ALOHA and robomimic
   layouts plus a YAML mapping; rate detection. Done when: a robomimic sample and the synthetic set
   load with correct shapes and timestamps. (done)
3. **M2 LeRobot reader.** v2 and v3, local folder or Hub cache, task strings. Done when:
   `lerobot/pusht` and one ALOHA sim dataset ingest with frame counts matching the source. (code done and tested on synthetic v2.1
   and v3.0 datasets; in M6 `lerobot/pusht` and `lerobot/aloha_static_coffee` (v3.0, real ALOHA)
   ingest with frame counts matching the source)
4. **M3 Shard format v0.** Writer and reader, PyAV encoding, keyframe-aligned chunks, manifest,
   norm stats. Done when: low-dim round-trip is bit-exact, video PSNR above a set floor, size
   reported against source. (done)
5. **M4 Dataloader.** Map-style dataset, `delta_timestamps`, `chunk_len`, padding masks, workers,
   prefetch, decoded-frame cache, cross-shard shuffle. Done when: training loop runs on packed
   `pusht` and samples match the LeRobot loader for the same indices. (done; M6 checks parity
   against LeRobot 0.7.1 on real data: state and action chunks bit-exact, padding equal)
6. **M5 CLI.** Typer commands with progress output. Done when: one command goes from a LeRobot
   repo id to a packed dataset and prints a size report. (done)
7. **M6 Benchmark and v0.1.** Samples per second, GPU wait p95, disk size vs LeRobot on two public
   datasets; results in README. Done when: numbers reproduce from one script. (done:
   `benchmarks/m6_vs_lerobot.py`; the numbers led to shard format v1, parallel packing and the
   `chunk` shuffle sampler)
8. **M7 Review dashboard.** `gripstream review` serves a local web app (standard library HTTP
   server, no frontend build, no CDN, bound to 127.0.0.1): dataset and episode browser with
   filters, synced multi-camera playback, state and action plots with a shared cursor, and
   episode ratings, tags, notes and time marks saved to `annotations.json` next to the shards.
   Shows `quality.json` flags from the quality checks when present. `gripstream annotations`
   summarises reviews and prints episode selections for training splits. Done when: a packed
   real ALOHA dataset plays all four cameras in sync with the plots and an annotation made in
   the browser lands in `annotations.json` and filters a `GsxTorchDataset`. (done: four
   cameras of `lerobot/aloha_static_coffee` stay within one frame (20 ms at 50 Hz) of the
   cursor while playing)
9. **M8 Quality checks.** Rule-based per-episode checks (frames, timestamps, camera sync,
   motion, spikes, sensors, gripper) with three profiles, `gripstream check`, `pack --check`
   and a `quality.json` sidecar for the review dashboard. Done when: clean public datasets
   raise few flags and faults injected into real episodes are caught. (done:
   `benchmarks/quality_fault_injection.py`, results in README)

## Roadmap v0.2 (M9 to M18)

Agreed 2026-12-14. One PR per milestone; each branch merges `main` before its PR opens. GPU
(NVDEC) decode is deferred: the build machines have no GPU to test it on.

10. **M9 Dataset tools.** `gripstream subset`, `split` and `merge` build new datasets by copying
    compressed segments, with no re-encode: select by episode list, task, `annotations.json`
    selection or `quality.json` status; seeded train/val/test splits; merge datasets with the
    same streams (optional stream rename map). Norm stats are recomputed. Done when: a
    quality-filtered subset and a merge of two packed datasets read bit-identical samples to
    their sources and no camera chunk is re-encoded. (done: `benchmarks/tools_real_data.py` on `lerobot/svla_so101_pickplace`: subset, split and merge outputs are bit-identical, 272 of 272 chunks byte-identical)
11. **M10 Versioning and lineage.** Per-episode content hashes and a dataset fingerprint in the
    manifest, lineage (source, pack options, tool operations) recorded by every command that
    writes a dataset, `verify` checks hashes, `gripstream diff` and `gripstream log`. Done
    when: `diff` between a dataset and its subset names exactly the removed episodes, and one
    flipped byte in a shard is reported by `verify`. (done: `benchmarks/tools_real_data.py` on
    `lerobot/svla_so101_pickplace`: `diff` lists exactly the removed episodes and `verify` names
    the one corrupted camera stream)
12. **M11 Large dataset packing.** `pack --append` adds episodes to an existing dataset,
    an interrupted pack resumes where it stopped, and parallel packing keeps to a memory
    budget instead of a fixed worker count. Done when: a real ALOHA dataset packs with
    `--workers auto` under a 6 GB budget, and a pack killed halfway resumes to the same
    episodes as an uninterrupted one. (done: `benchmarks/pack_large_real_data.py` on
    `lerobot/aloha_static_coffee`, 50 episodes: 4.2 GB peak under a 6 GB budget; killed after 27
    episodes and resumed, same fingerprint as the uninterrupted pack)
13. **M12 NumPy and JAX loader.** A framework-free loader (`gripstream.loader.numpy`) with the
    same samples, samplers, workers and prefetch as the PyTorch one, plus a JAX helper that
    puts batches on device. Done when: NumPy batches equal PyTorch batches for the same
    indices and a JAX training step runs on CPU from it. (done: `GsxFrameDataset`, `NumpyLoader`,
    `gripstream.loader.jax`; `tests/test_loader_numpy.py` checks both)
14. **M13 Multi-dataset mixing.** `MixtureDataset` over several packed datasets with sampling
    weights, per-dataset key mapping, action and state padding to a common width with masks,
    and per-dataset normalisation. Done when: mixing a pusht and an ALOHA dataset at 70/30
    gives that ratio within 2 percent and each sample is normalised with its own stats. (done: `MixtureDataset`, `MixtureSampler`; real pusht + ALOHA
    sim check in `benchmarks/m13_mixture_real.py`: 69.99 percent pusht over 9600 samples)
15. **M14 Remote streaming.** Open packed datasets from `s3://`, `gs://` and `https://` with
    ranged reads (fsspec), a local on-disk chunk cache and read-ahead. Done when: a dataset
    served over HTTP range requests yields samples identical to the local copy, and with a
    warm cache loader throughput is within 1.2x of local. (done: `format/storage.py`; real pusht and
    ALOHA sim over a local range server in `benchmarks/m14_remote.py`: identical samples,
    warm cache 1.02x to 1.06x of local)
16. **M15 VLM auto-labelling.** `gripstream label` runs a vision-language model locally (a
    small Hugging Face model through `transformers`, or any OpenAI-compatible local server
    such as vLLM or Ollama) to write episode captions, subtask segments with times and a
    success guess to a `labels.json` sidecar that the review dashboard shows. Done when: every
    episode of a real dataset gets labels on a CPU-only machine and a spot check of 10
    episodes finds the right objects and actions in most captions. (done: 50 so101 episodes on
    4 CPU cores in 29 min with Qwen3-VL-4B, 10 of 10 spot-checked captions right; see README)
17. **M16 Training examples.** Runnable examples that train a small diffusion policy and an
    ACT-style policy from packed data, plus an adapter that hands gripstream batches to
    LeRobot policies. Done when: the diffusion example trains on packed pusht on CPU and its
    loss curve tracks the same run fed by the LeRobot loader. (done: 1500 CPU steps on pusht,
    smoothed loss within 1.5% on average of the LeRobot-fed run; see README)
18. **M17 Packaging and release.** Wheel and sdist build, an install smoke test in a clean
    venv in CI, a tag-triggered release workflow that attaches artifacts to a GitHub release,
    CHANGELOG and version 0.2.0. Publishing to PyPI and the licence stay Deep's call. Done
    when: a tagged build produces a wheel that installs in a clean venv and packs and loads a
    dataset end to end. (done: CI `package` job installs the wheel in a clean venv and runs
    `scripts/smoke_test.py`; `release.yml` on `v*` tags)
19. **M18 Docs site.** MkDocs site with guides (quick start, formats, packing, loaders, review,
    quality, dataset tools, labelling), a CLI reference generated from Typer and an API
    reference from docstrings, built with `--strict` in CI. Done when: the site builds strictly
    in CI and every CLI command and public class has a page entry. (done: `mkdocs build --strict` in
    CI; `tests/test_docs.py` fails if a CLI command or public name lacks a page entry)

## Roadmap v0.3 (M19 to M28)

Agreed 2026-12-15. One PR per milestone; each branch merges `main` before its PR opens. Work
runs in four parallel tracks: M19, M20 and M23 (data types and exports); M21, M22 and M24
(training inputs, sharing and recording); M25, M26 and M27 (curation and team review); M28
(GPU). Each format change bumps `FORMAT_VERSION` and is recorded in `FORMAT.md`.

20. **M19 Depth and point clouds.** New stream kinds `depth` (`(T, H, W)`, integers in sensor
    units or floats in metres or millimetres, with a `depth_unit` per stream) and `points`
    (fixed-size clouds, `(T, N, C)` with xyz first). Depth packs with FFV1 16-bit grayscale,
    every frame a keyframe: integer depth is stored as is, float depth through per-chunk value
    tables (bit-exact) or, when continuous, in steps of 1 mm or `--depth-resolution`. Points
    pack with byte-shuffle zstd. Readers: ROS `16UC1`/`32FC1` images, `PointCloud2` and
    `CameraInfo` intrinsics, RLDS, HDF5 and Zarr depth and point features. The loader returns
    depth in metres and can build fixed-size point clouds from depth and intrinsics (random,
    uniform or farthest-point sampling, optional workspace crop and camera-to-base transform);
    the review dashboard shows depth as a colour-mapped video. Shard format v2. Done when: a
    real RGB-D ROS bag and a real RLDS dataset with depth pack with uint16 depth bit-exact and
    at least 2x smaller than byte-shuffle zstd, and point clouds from the loader match a
    reference back-projection of the source depth. (done, 2x met on the ROS bag only: the TUM
    Kinect bag packs bit-exact, float32, 4.7x smaller than zstd; RLDS integer depth is
    bit-exact but 1.6x smaller on NYU Franka Play and equal on simulated ManiSkill, where zstd
    finds the repeated flat regions; continuous RoboCook depth is 4.2x smaller within 0.5 mm.
    Point clouds match on all four. See `benchmarks.md`.)
21. **M20 Training-resolution renditions.** `pack --rendition 224x224` (height x width, like
    the array shape) also stores a downscaled copy of each camera stream (area filter;
    `stretch`, `pad` or `crop` to the target shape; nearest-neighbour for depth). The loaders
    take `image_size=` and read the stored copy when one matches, else decode full frames and
    resize on the fly. The dataset tools copy renditions, and `gripstream rendition` adds or
    drops them on an existing dataset without touching the full-resolution chunks. Shard
    format v3. Done when: on packed `lerobot/aloha_static_coffee` (4 cameras, 480x640) a
    224x224 rendition makes global-shuffle loading at least 3x faster than decoding full
    frames and resizing, for at most 25 percent more bytes. (done: 5.4x faster, 389 against 72
    samples/s, for 20.7% more bytes on the first 10 episodes; see `benchmarks.md`)
22. **M21 Language conditioning.** Per-frame language instructions in loader samples from
    `labels.json` (the active step label, the episode caption) or the task string, chosen by a
    `language=` option with a fallback order; `MixtureDataset` and the LeRobot adapter pass
    them through as `task`. Done when: every sample of a labelled real dataset carries the step
    label active at its timestamp (checked against the `labels.json` segment times), and the
    LeRobot adapter feeds them to a language-conditioned policy for a CPU training run. (done:
    `benchmarks/language_real.py` on 12 `lerobot/svla_so101_pickplace` episodes labelled by
    Qwen3-VL-4B: 2702 of 2702 frames carry their active step; `lerobot/smolvla_base` trained
    80 CPU steps on adapter batches, all 640 instructions reach the model intact)
23. **M22 Hugging Face Hub.** `gripstream push <dataset> <repo>` uploads a packed dataset
    (shards, manifest, sidecars) to a Hub dataset repo, `gripstream pull` downloads it with
    resume and hash checks, and `hf://datasets/<repo>` URLs stream through the M14 remote
    layer. Needs a Hub write token from Deep. Done when: a dataset pushed to a private Hub repo
    pulls back with the same fingerprint, and streaming it over `hf://` yields samples
    identical to the local copy. (done: `benchmarks/hub_real.py` with a packed
    `lerobot/svla_so101_pickplace` (50 episodes, 11,939 frames, two 480x640 cameras, 37.7 MB)
    and a new private dataset repo: pushed in one commit, a second push uploaded nothing and
    made no commit, the pull passed every episode hash with the same fingerprint, and 400
    samples streamed over `hf://` (pinned to the commit) equal the local copy; `gripstream
    info hf://...` and `gripstream pull` work against it too)
24. **M23 Export to HDF5, Zarr and RLDS.** `gripstream export --to hdf5|zarr|rlds` from any
    packed dataset or readable source: robomimic and ALOHA HDF5 layouts, Diffusion Policy Zarr
    replay buffers, and RLDS TFDS folders written without TensorFlow; depth and point clouds
    included. Done when: each export reads back through gripstream's own readers with
    low-dim streams bit-exact, robomimic's `SequenceDataset` loads the HDF5 export, and
    `tensorflow_datasets` loads the RLDS export with the same values. (done: on ALOHA coffee,
    the TUM RGB-D bag, NYU Franka Play and ManiSkill every export reads back bit-exact except
    JPEG cameras, robomimic 0.3 and TFDS 4.9 load the exports with identical values, and
    zarr-python 2 reads the Zarr exports; see `benchmarks.md`)
25. **M24 Live recording.** `gripstream record` writes ROS 2 topics straight into shards (and a
    Python `Recorder` API for teleop loops such as LeRobot's): episodes start and stop on a key,
    a ROS service or a Python call, encoding runs while recording, quality checks run as each
    episode closes, and a crash loses at most the open episode. Done when: replaying a real ROS 2
    bag in real time through `gripstream record` gives the same episodes as packing the bag
    offline, with no dropped frames on 4 cores. (done: `benchmarks/record_ros2_replay.py` on
    two TUM RGB-D bags converted to ROS 2 MCAP, played in real time by `ros2 bag play` on
    Jazzy: all 29,228 IMU, RGB and depth messages recorded, every stream sample-for-sample and
    timestamp-for-timestamp equal and the same fingerprint as `gripstream pack` of the bags,
    with the player's default QoS too; the machine was about 15% busy; LeRobot's PushT sim
    robot records through `examples/record_lerobot.py`)
26. **M25 Embedding search and dedupe.** `gripstream embed` computes image embeddings per
    episode and per segment with a small local model (SigLIP class) into a sidecar;
    `gripstream dedupe` reports near-duplicate episodes; the dashboard gets "similar episodes"
    and text search. Done when: re-encoded copies injected into a real dataset are all found
    as duplicates with no false pairs among the originals, and a text query for an object
    ranks episodes showing it first. (done: `benchmarks/embed_real_data.py`: 20 of 20 planted
    copies found with 0 false pairs on LIBERO-10 (379 episodes, 2 cameras) and on robomimic
    can, square and lift (300 each); on LIBERO "moka pot", "microwave", "basket" and "stove"
    fill the top 10 with episodes showing them and "plate" 9 of 10, while "book in a caddy"
    gets 3 of 10)
27. **M26 Learned quality score.** Train a small model on the user's `annotations.json`
    ratings plus rule-check metrics, VLM success guesses and embeddings, then score unrated
    episodes into `quality.json` and the dashboard. Done when: on a real dataset with held-out
    ratings or injected faults, the learned score ranks bad episodes above good ones better
    (higher ROC AUC) than the rule-based score alone. (done: `benchmarks/score_real_data.py` on
    robomimic can, square and lift multi-human, 300 demonstrations each labelled by operator
    skill: held-out AUC 0.91 / 0.90 / 0.99 after 10 ratings and 0.97 / 0.95 / 1.00 after 80,
    against 0.46 / 0.50 / 0.52 for the rule-based score)
28. **M27 Multi-user review server.** `gripstream review` for a team on a shared machine:
    reviewer accounts with tokens, per-reviewer annotations merged into `annotations.json`,
    review queues (unreviewed, flagged, disputed) and reviewer agreement stats, with an
    explicit flag to bind beyond 127.0.0.1. Done when: two reviewers annotate one dataset at
    the same time with no lost writes, and the agreement report counts their disagreements
    exactly. (done: `tests/test_team.py` runs reviewers in parallel threads with no lost
    writes and checks the report against a hand count; three reviewers in a real browser on
    LIBERO-10 kept all 24 ratings and the report matched an independent computation)
29. **M28 Multi-GPU training and GPU decode.** Verify DDP across GPUs with `torchrun` (sampler
    sharding with no repeated samples per epoch) and add NVDEC decode of camera chunks. Needs a
    rented GPU machine, which is Deep's call. Done when: a 2-GPU DDP run sees every sample
    exactly once per epoch, and NVDEC decode matches CPU decode within the PSNR floor at higher
    throughput. (code done and checked on CPU: a 2-process `torchrun` run on gloo sees every
    sample exactly once per epoch with equal step counts and weights in sync, and the GPU
    decode path with a CPU stand-in for NVDEC matches worker decoding at 52 dB, FFV1
    identical; Deep chose to run the GPU part later with `benchmarks/gpu_check.py`, which
    checks both bars on real GPUs)

## Roadmap v0.4 (M29 to M38)

Agreed 2026-12-15. One PR per milestone; each branch merges `main` before its PR opens. Work
runs in four parallel tracks: M29, M35 and M38 (release, storage and catalog); M30, M31 and M32
(on the robot: ARM64 and NVIDIA Jetson); M33, M34 and M36 (training and deployment inputs);
M37 (dashboard editing). Deep has a Jetson Xavier NX dev kit; build machines cannot reach it,
so each Jetson milestone ships a check script that Deep runs on the board, and its "Done when"
is met by that script's output. Each format change bumps `FORMAT_VERSION` and is recorded in
`FORMAT.md`.

30. **M29 Release 0.3.0.** Version 0.3.0, the "Unreleased" changelog section dated, release
    notes covering format v1 to v3 compatibility, and an upgrade note for 0.2 users. Cloud
    sessions cannot push tags, so Deep pushes `v0.2.0` (main at 7e0c7de) and `v0.3.0`. Done
    when: the `v0.3.0` tag runs `release.yml` green and the built wheel installs in a clean
    environment, imports without optional extras and packs, loads and exports a synthetic
    dataset.
31. **M30 ARM64 and Jetson support.** gripstream installs and passes its tests on aarch64: a
    CI job on an ARM64 runner (QEMU emulation if hosted ARM runners are not available to the
    private repo), a JetPack 5 install guide (Ubuntu 20.04 ships Python 3.8, so gripstream runs
    on a uv-managed Python 3.10 with the system CUDA libraries left alone; JetPack 6 on Orin
    uses its own Python 3.10), a `--memory-budget` default tuned for 8 GB shared memory, and
    `benchmarks/jetson_check.py`, which reports the board, JetPack, Python, extras that import,
    and pack and load throughput. Done when: the CPU test suite passes on aarch64 in CI, and
    `jetson_check.py` on Deep's Xavier NX packs and loads a real dataset (`lerobot/pusht` and
    two ALOHA coffee episodes) with fingerprints equal to an x86 pack of the same input.
32. **M31 Hardware video on Jetson.** Use the Jetson's own video engines (NVENC for encode,
    NVDEC through `nvv4l2dec`, reached via NVIDIA's L4T FFmpeg or GStreamer, not the desktop
    CUDA path of M28) in `pack` and `record`, picked by `--encoder auto|jetson|cpu`, with
    automatic fallback to the CPU encoder. Shards stay standard H.264 (or H.265 where chosen),
    so any machine decodes them. Done when: on the Xavier NX, recording 3 cameras at 640x480
    30 fps through the hardware encoder keeps up in real time with at most 30% CPU use, its
    chunks decode on x86 within the PSNR floor, and CPU use is at least 2x lower than the x264
    path for the same input.
33. **M32 Recording service on the robot.** `gripstream record --service` runs from systemd at
    boot: episodes start and stop from a ROS topic or service, a GPIO or USB button, or the
    Python API; a disk budget with a ring buffer for unsaved takes; a status topic and a small
    status page; and a background uploader that pushes closed episodes to a lab server, the Hub
    (M22) or object storage (M35) when the network is up, resuming after drops. Done when: on
    the Xavier NX, an 8 hour soak with a ROS 2 bag replayed in a loop records every episode
    with no dropped messages, a power cut mid-episode loses only the open episode, and every
    closed episode arrives upstream with matching hashes after the network is cut and
    restored.
34. **M33 Deploy-time preprocessing.** `gripstream.deploy.Preprocessor` built from a packed
    dataset (or saved alongside a checkpoint) applies exactly the training transforms to live
    observations: normalisation stats, renditions and resizing, observation history,
    language, and action un-normalisation and chunk handling. It is NumPy only, so it runs on
    a Jetson without PyTorch, with optional torch and TensorRT-friendly array output. Done
    when: feeding recorded episodes frame by frame through the preprocessor gives inputs
    identical to the training loader's samples (bit-exact low-dim, cameras within the PSNR
    floor), and a policy trained by `examples/` runs closed-loop on the LeRobot PushT sim at
    the same success rate as with LeRobot's own preprocessing, and on the Xavier NX the
    preprocessor adds at most 5 ms per step at 3 cameras. (done except the Xavier NX timing: replayed
    PushT and SO-101 episodes give bit-exact low-dim inputs and cameras at 36.5 dB or more,
    the codec's cost; in the PushT sim LeRobot's pretrained `diffusion_pusht` gives the same
    actions bit for bit through the preprocessor as through LeRobot's own path, 5/10 successes
    each, since CPU-trained `examples/` policies do not reach a useful success rate here.
    `benchmarks/deploy_check.py` gives 3.9 ms per step for 3 cameras on the x86 build machine;
    Deep runs it on the board. See `benchmarks.md`.)
35. **M34 Real GPU check.** Run `benchmarks/gpu_check.py` from M28 on a rented 2-GPU NVIDIA
    machine (Deep's call when and where) and fix what it finds; add GPU loader numbers to
    `benchmarks.md`. Done when: `gpu_check.json` reports a 2-GPU DDP epoch that sees every
    sample exactly once and NVDEC decode within the PSNR floor at higher throughput than CPU
    workers.
36. **M35 Push to object storage.** `gripstream push` and `pull` take `s3://`, `gs://`,
    `az://` and MinIO URLs as well as the Hub, uploading only changed files (compared by
    content hash), with multipart resume and an optional `--delete` for files no longer in the
    manifest. Done when: a dataset pushed to a local MinIO server pulls back with the same
    fingerprint, a second push uploads nothing, an interrupted push resumes without re-sending
    finished files, and streaming it over `s3://` yields samples identical to the local copy.
    (done: `benchmarks/m35_object_store.py` on a local MinIO server, pusht and 10 ALOHA sim
    episodes in FFV1: byte-identical pulls with equal fingerprints, zero write requests on
    the second push, a push killed with SIGKILL resumed 40 MiB of multipart parts and sent no
    finished file again, 300 streamed samples identical. GCS and Azure tested on emulators;
    GCS in-file resume only against documented replies)
37. **M36 Common action spaces across robots.** Named action and state layouts (joint
    position, end-effector pose with a chosen rotation format, gripper, base velocity), a
    per-dataset mapping that converts each robot's columns to a shared layout with padding
    masks, rotation conversions and absolute/relative/delta actions, and `MixtureDataset`
    support so mixed robots train in one batch with correct per-robot normalisation. Done
    when: ALOHA, SO-101, robomimic and a Franka RLDS dataset mix into one shared end-effector
    layout whose converted values match each source's own forward kinematics or recorded
    end-effector pose within 1e-5, and a round trip through the mapping restores the original
    columns bit-exact. (done: ALOHA sim, SO-101, robomimic lift and OXE austin_buds (Franka)
    mix into `Layout.ee(arms=2, rotation="rot6d", joints=7)`; poses match MuJoCo, LeRobot's
    SO-101 kinematics and the recorded poses within 3.3e-8; every mapped column round-trips
    bit-exact through the mapping's float64 vectors, with robomimic quaternions coming back as
    the same rotation with w >= 0 where their sign was negative. From the float32 vectors in
    samples, scaled and converted columns can lose their last bit (94% exact on SO-101,
    90% on robomimic). austin_buds' delta-pose actions are left masked: their units are not
    documented. See `benchmarks.md`.)
38. **M37 Trim and split episodes in the dashboard.** In `gripstream review`, cut the start and
    end of an episode, drop a bad section, split an episode in two and mark subtask boundaries
    (written as `labels.json` steps). Edits are stored as a sidecar of time ranges and applied
    by the loaders and dataset tools without re-encoding (`gripstream apply-edits` makes a
    clean copy). Done when: edits made in a real browser on a real dataset are honoured by the
    loader (no sample from a cut range, split halves are separate episodes), `apply-edits`
    output matches the loader's view sample for sample, and reverting every edit gives back the
    original fingerprint.
39. **M38 Dataset catalog.** `gripstream catalog` indexes many packed datasets (local folders,
    object storage, the Hub) into one SQLite file: episodes, robots, tasks, cameras, stats,
    quality and scores, labels, embeddings and lineage (M10). A catalog page in the dashboard
    searches across datasets (text, filters, visual search from M25), shows the lineage graph,
    and builds a mixture or subset from a search result. Done when: on at least five real
    datasets a text or filter query returns the same episodes as searching each dataset on its
    own, incremental re-indexing after a dataset changes touches only that dataset, and a
    mixture built from a search result loads in training.

## Roadmap v0.5 (M39 to M48)

Agreed 2026-12-16. One PR per milestone; each branch merges `main` before its PR opens. Work
runs in four parallel tracks: M39 and M40 (closing the loop from policies back to data); M41
and M42 (training at scale: VLA inputs, then distributed packing); M43, M46 and M47 (on the
robot: operator app, new sensors, ROS 2 playback); M44, M45 and M48 (privacy, dense labels and
the on-prem server). M41 starts after M36 (common action spaces) merges. Each format change
bumps `FORMAT_VERSION` and is recorded in `FORMAT.md`.

40. **M39 Policy evaluation tracking.** `gripstream eval` records policy rollouts (sim through
    a gym-style environment, or real through the M24 recorder) as a packed dataset whose
    manifest links each episode to the checkpoint (file hash), the training dataset
    fingerprint, the M33 preprocessor and the eval settings, with success and per-episode
    metrics in an `evals.json` sidecar. The catalog (M38) and dashboard compare checkpoints
    and training datasets side by side and open any rollout like a training episode. Done
    when: two checkpoints trained by `examples/` on two versions of `lerobot/pusht` are each
    evaluated for 50 episodes on the PushT sim, the success rates in `evals.json` equal those
    the environment reports, and every rollout traces back to the exact training dataset
    fingerprint.
41. **M40 Which episodes help or hurt.** `gripstream influence` scores each training episode's
    effect on a policy's held-out loss (gradient-similarity estimates over a few checkpoints,
    with leave-group-out retraining to confirm on small sets) into `influence.json`, shown in
    the dashboard and usable by `subset --min-influence`. Done when: with corrupted episodes
    (shifted or noisy actions) planted in a real dataset, at least 80 percent of them land in
    the lowest-scored 10 percent, and retraining without the lowest-scored episodes gives a
    lower held-out loss and an equal or higher PushT sim success rate than removing the same
    number at random. Result: detection met (16 and 17 of 19 planted in the lowest 10% for
    two corruption seeds); the retraining part was not met. Clean hard demonstrations score
    low too, and removing them cancels the gain from removing the bad ones (probe policy over
    5 seeds); the CPU-trained diffusion example cannot separate the arms at all, even with
    perfect removal. See the M40 section of `docs/benchmarks.md`.
42. **M41 Training inputs for VLA models.** Action tokenizers (uniform binning and a
    FAST-style DCT plus byte-pair tokenizer, fitted per dataset or per M36 action layout and
    saved with the dataset), pre-tokenized language from M21, and `MixtureDataset` recipes for
    Open X-Embodiment-style mixes; the LeRobot adapter feeds pi0-FAST- and OpenVLA-style
    policies. Done when: on real datasets the FAST-style tokenizer's round-trip error matches
    the published reference implementation's on the same data within 5 percent at a similar
    token count, binning round-trips within half a bin, and a VLA-style policy trains on CPU
    from adapter batches of a two-robot mix with its loss going down.
    Status: done (see `docs/benchmarks.md`): on four real datasets FAST matches the reference's
    error to within 2.3 percent with 0.76x to 1.0x its tokens, binning stays within half a bin,
    and a small VLA-style model trains on CPU on an SO-101 plus ALOHA mix (loss 6.66 to 5.02).
43. **M42 Pack at Open X-Embodiment scale.** `gripstream pack --distributed ray|slurm|local`
    splits a source into episode work units, packs them on many workers (reading straight from
    object storage through M14 and M35) and merges the shards into one dataset with resumable
    progress; `benchmarks/oxe_pack.py` packs a list of OXE datasets and reports throughput and
    sizes. Done when: a distributed pack gives the same fingerprint as a single-process pack of
    the same input, 4 worker processes pack at least 3x faster than 1, killing a worker loses
    only its open work unit, and at least 10 OXE datasets pack end to end from the public
    bucket (the full OXE run is Deep's call on larger hardware).
    Status: done on a 4-core machine (see `docs/benchmarks.md`): fingerprints match on FFV1,
    4 one-core workers pack 3.13x faster than 1, a killed worker costs one unit, and 10 whole
    OXE datasets (4,814 episodes, 36.9 GB) pack from the bucket in 14 minutes.
44. **M43 Teleop operator app.** A browser screen served by `record --service` (M32) for the
    person collecting data: a queue of task prompts, live camera previews, start, stop, keep
    and discard controls, warnings from live quality checks (frozen camera, dropped topic,
    gripper idle, episode too short or long), a reset countdown and per-operator stats, on a
    phone or tablet as well as a laptop. Done when: a Playwright session against the LeRobot
    PushT sim recorder runs 10 prompted episodes that land in the dataset with their prompts as
    tasks, a planted frozen camera raises a warning within 2 seconds, and the per-operator
    stats match the recorded dataset.
45. **M44 Blur faces and people.** `gripstream blur` detects faces (and optionally whole
    people) in camera streams with a small local model and writes a derived dataset that
    re-encodes only the chunks with detections, records what was blurred in the lineage
    (M10), and can run at record time. Done when: on real robot footage with people in view,
    face recall is at least 0.95 against a hand-checked set of 200 frames, every other
    stream and every chunk without a detection stays bit-exact, and `verify` and lineage show
    the blur step. (done: DROID-100, 56 episodes with people in view: 65 of 66 visible faces
    blurred on 200 hand-checked frames (0.985; 62 of 66 without the head fallback, which
    catches faces in profile or looking down); both exterior cameras blurred with 0 of 3027
    untouched chunks and 0 of 702 untouched streams changed; `verify` passes and lineage ends
    with `blur`; `benchmarks/results/m44_blur_droid.json`)
46. **M45 Boxes and masks.** Object boxes and masks from a click or a text prompt (an
    open-vocabulary detector seeds SAM 2, which tracks through the episode), stored as an
    RLE `masks` sidecar, editable in the dashboard and returned by the loaders per frame. Done
    when: on a simulated dataset rendered with ground-truth segmentation, tracked masks reach
    a mean IoU of at least 0.8 for the prompted objects across whole episodes, and masks
    edited in a real browser come back from the loader unchanged. (done: PushT sim, 8 episodes
    of 100 frames tracked from text prompts: mean IoU 0.96 for the T block and 0.90 for the
    agent; browser edits on the tracked masks come back unchanged, 100 of 100 loader frames;
    `benchmarks/results/m45_sim_masks.json`, `m45_masks_browser.json`)
47. **M46 New sensors.** Stream kinds `wrench` (6-axis force-torque), `tactile` (image-like
    tactile sensors, lossless) and `audio` (FLAC, or Opus where chosen), with readers for ROS
    (`WrenchStamped`, audio messages), HDF5, Zarr and RLDS, loader alignment by timestamp, and
    dashboard plots and playback. Shard format v5 (v4 went to H.265 in M31). Done when: a
    real public dataset with
    force-torque and one with tactile images pack and read back bit-exact, FLAC audio
    round-trips bit-exact, and loader samples align each sensor within one sample period of
    the requested timestamp.
48. **M47 Play a dataset back into ROS 2.** `gripstream play` publishes a packed dataset's
    episodes to ROS 2 topics with their original message types (images, compressed images,
    depth, point clouds, joint states, wrench), `/clock`, rate control, loop and episode
    selection, and a Python API for hardware-in-the-loop tests. Done when: recording a play of
    a packed dataset with `gripstream record` gives back the same fingerprint, and message
    timing at 1x has a p99 error under 5 ms on 4 cores. Status: met on the TUM RGB-D bags (same
    fingerprint; publish timing p99 2.0 ms while recording); see
    `benchmarks/m47_play_record.py`.
49. **M48 On-prem server bundle.** One Docker image (and a compose file) serving the catalog,
    team review, labels and recording status together, with OIDC single sign-on, per-dataset
    roles (viewer, reviewer, editor, admin), an audit log and data kept on mounted volumes;
    plus a non-Docker install for machines without it. Done when: the stack starts with one
    command, and a Playwright run signing in through a local Keycloak as three users with
    different roles shows each user only the datasets and actions their role allows, with
    every write in the audit log. (done: `gripstream serve`, `deploy/`;
    `benchmarks/m48_sso_browser.py` against `docker compose up` from empty volumes: stack
    ready in about 30 s, alice (admin), bob (reviewer on one dataset) and carol (viewer on one,
    editor on the other) each see exactly their datasets and controls, 9 allowed writes
    succeed from the page's buttons, 7 forbidden ones get 403 or 404, 16 of 16 writes and all
    3 sign-ins are in the audit log; the same run is a CI job)

## Core speed and compression (M49 to M54)

Agreed 2026-12-16 after measuring the loader and codecs on real ALOHA frames (4 cameras,
480x640, 4 cores; research doc linked from the PRs). Done in order, one PR each, each with a
real-data benchmark in `benchmarks/`. M52 to M54 were approved on 2026-12-21 after the M49 to
M51 results.

50. **M49 uint8 images by default.** The loaders return camera frames as uint8 (HWC for NumPy
    and JAX, CHW for torch) and scale them to float on the device: `GsxTorchDataset` and
    `make_dataloader` gain `to_device()` helpers, the LeRobot adapter and `examples/` scale on
    the GPU or CPU after collation. `image_dtype="float"` stays available. Done when: on real
    ALOHA frames a worker produces at least 2x the samples per second at full resolution, the
    bytes per batch drop 4x, and the M16 pusht loss parity still holds within 1.5 percent.
51. **M50 Interleaved GOP shuffle.** A new `shuffle="interleave"` (the new default): each
    worker keeps K GOP decoders open on chunks from different episodes (K defaults to 32) and
    draws frames from them in random order through a small buffer, so every decoded frame is
    used once and a batch spans about min(K, batch) episodes. Every sample still appears once
    per epoch, deterministically per seed and rank. Done when: on real ALOHA data it is at
    least 5x faster than `global` on the compact profile at full resolution with at least
    min(K, batch) / 2 episodes per batch on average, and the M16 pusht loss parity against
    LeRobot's shuffled loader holds within 1.5 percent. Result: 16x faster than `global`
    with 6.3 episodes per batch (20 episodes); the loss gap is 4.8 percent, but the
    interleaved run is the lower curve (it learns faster from step 300 to 750) and from step
    750 on stays within 2.6 percent, so the gate as written is missed in the good direction.
52. **M51 AV1 by default, one profile.** New packs store cameras as AV1 (SVT-AV1, CRF 42,
    0.5 s GOP) and decode with dav1d; `--codec h264` stays available, and older shards keep
    reading. The `compact` and `random_access` profiles become one default (`compact` keeps
    the long GOP for whoever wants it). Done when: on real ALOHA cameras the default pack is
    at least 2x smaller than the v0.5 default compact pack at equal or higher PSNR, global
    shuffle is at least 4x faster than v0.5 compact, and packing is no more than 2x slower.
    Result: tuning moved the default to CRF 48 with a 1 s GOP (the `balanced` profile; 0.5 s
    gave only 1.6 to 1.9x). On 6 ALOHA episodes: 2.38x smaller, PSNR 38.91 vs 38.85 dB,
    packing 1.12x slower, global shuffle 2.6x faster (missed: 4x). Interleave, the default
    shuffle, runs 205 vs 228 samples/s. Recording and Jetson users keep `--codec h264`.
53. **M52 YUV output, colour conversion on the device.** `image_format="yuv420"` has workers
    hand 4:2:0 camera streams out as the decoder's raw I420 planes (`GsxDataset.read(...,
    yuv=True)`), half the bytes of RGB with no colour conversion or layout copy in the
    workers; `DeviceLoader` converts them to RGB on the device before scaling, and
    `make_dataloader` picks it by default when `device` is not the CPU. Done when: on real
    ALOHA data (AV1 default pack, 4 workers, interleave) workers deliver at least 1.5x the
    samples per second, batches carry 2x fewer bytes, and converted frames match the RGB
    path at PSNR above 45 dB.
54. **M53 Delta-coded low-dim streams.** Low-dim chunks store the first row and then
    per-column differences (exact for integers; for floats, the XOR of consecutive bit
    patterns), column-major, before zstd; a format version bump, old shards keep reading.
    Done when: low-dim bytes on real LeRobot datasets (pusht, ALOHA) shrink at least 1.5x
    against the current coding, still bit-exact, with no slower reads. Result: 1.91x on
    pusht and 1.61x on ALOHA (identical timestamps also share one segment); reads match with
    the default cache, and are about 20 percent slower only when the cache is too small to
    hold a chunk between reads.
55. **M54 Shared-memory batch ring.** Workers write each collated batch into a slot of a
    ring of preallocated shared-memory buffers and send only the slot number, so the main
    process gets batches without pickling or per-tensor file-descriptor passing. Done when:
    the loader's ceiling on a synthetic decode-free dataset at 4x480x640 uint8 frames rises
    at least 1.5x, and real ALOHA loading is no slower. Result: 1,400 to 2,870 samples/s
    (2.05x) on the synthetic set; real ALOHA interleave 349 to 451 (RGB) and 688 to 809
    (raw YUV).

## Core reliability and scale (M55 to M61)

Proposed 2026-12-22 (M55 agreed the same day) after measuring the pack and load path on real data (4 cores, no GPU,
default AV1 packs of `lerobot/pusht` and `lerobot/svla_so101_pickplace`). The figures under
"Today" come from short throwaway scripts, so treat throughput as approximate; each milestone
adds its own check to `benchmarks/` and measures its baseline again first. One PR each, in this
order: M55 and M56 are small, M57, M58 and M60 build on M56's batch planner, and M59 and M61
are independent of the rest.

56. **M55 Checked reads.** Every read verifies the bytes it uses. Shards store a CRC32 per chunk
    and timestamp segment, and one for the footer (format v7); chunks read in part (depth and
    tactile frames) are checked per packet. The CRCs sit in the footer next to the chunk table,
    outside the stored segments, so content hashes and fingerprints do not change. A mismatch
    raises an error that names the shard, episode, stream and chunk. The dataset tools add CRCs
    when they copy older shards. `docs/FORMAT.md` also gets its version line corrected (it says
    v3 and v4; the writer is at v6). Today: only `verify` checks content. Of 174 single-bit
    flips in low-dim chunks of pusht, 92 returned wrong values with no error, as did 5 of 126 in
    camera chunks. Done when: 2,000 random bit flips across low-dim, timestamp, camera and depth
    segments never return wrong samples and each error names the right chunk; interleave
    throughput stays within 3 percent; v0 to v6 shards still read; and an FFV1 re-pack keeps
    its fingerprint. (done: `benchmarks/m55_checked_reads.py`: all 2,000 flips raise an error
    that names the right episode and chunk, where 1,040 of them returned wrong samples in v6;
    checks take 0.2 percent of loading time, and throughput is 1.02x on one core and 0.99x with
    4 workers, inside the noise; packs written by the code of each version from v1 to v6 read
    back exactly, v0 has its own test; FFV1 and AV1 re-packs of pusht keep their fingerprint)
57. **M56 Large episode counts.** The cost of a sample and of starting an epoch stops growing
    with the dataset. Samples no longer copy the manifest's episode list, and samplers plan
    batches as they are needed instead of building the whole epoch first, with `len()` computed
    from episode lengths. Today: a low-dim sample costs 27 us at 200 episodes and 1,394 us at
    100,000 (24 us with the copy removed), and planning an epoch of 12.5 M frames takes 9 s and
    about 530 MB. Done when: on a 100,000-episode dataset (pusht's episodes repeated in the
    manifest) a low-dim sample costs at most 1.5x its cost at 200 episodes, the first batch is
    planned within 1 s using under 100 MB, and every sample still appears once per epoch in an
    order fixed by seed, epoch and rank. The order for a given seed may change once; the
    changelog says so. (done: `benchmarks/m56_many_episodes.py`: a cached sample costs 0.93x
    its cost at 200 episodes, 13 us; the first sample of an unread episode 1.5x, 0.49 ms, since
    there are more shards to open, which adds 2 percent per sample over an epoch. The first
    batch takes 0.01 to 0.86 s and 3 to 50 MB depending on the shuffle, and an interleaved
    epoch of 12.5 M frames uses each once. Not in the plan: workers also kept about 9 KB for
    every episode they had read, a GB at 100,000 episodes; now 2 KB over 20,000 episodes)
58. **M57 Interleaved mixtures.** `MixtureDataset` gets the default shuffle. Each worker keeps
    chunks of every source open in proportion to the weights, within one decoder memory budget,
    and sources that need no resize send raw YUV to the device as single datasets do. Today:
    mixtures fall back to `block`, where workers decode the same chunks again: about 104
    samples/s for so101 split into two sources against 576 for the same data as one dataset.
    Done when: that mixture loads at 0.8x or more of the single dataset's rate, a 70/30 mix of
    pusht and an ALOHA dataset stays within 2 percent of its weights, every sample is normalised
    with its own source's stats, and a `SharedSpaceDataset` mix (M36) gives the same samples as
    before for the same indices. (done: `benchmarks/m57_mixture_interleave.py`: 0.97x for RGB
    batches and 0.98x for raw YUV ones, 811 samples/s against 163 under `block` on the same
    machine; pusht and ALOHA sim mix at exactly 70/30 over an epoch, 7,680 states checked
    against their own dataset's stats; `SharedSpaceDataset` samples are compared in
    `tests/test_spaces.py`, where its default shuffle turned out to crash and is fixed)
59. **M58 History windows without double decoding.** An open segment covers a run of several
    consecutive chunks, aligned to the chunk grid. Today: a segment is one chunk, so a sample
    that also needs the frame before it decodes the previous chunk again: with a 2-frame history
    one core drops from 239 to 114 samples/s on so101 and decodes 1.9 frames per frame
    delivered. Episodes trimmed in the dashboard pay about 1.5x (calculated for trims that start
    mid-chunk). Runs of 4 chunks bring the history case to 1.2 by calculation, and a short
    prototype reached 174 samples/s. Done when: a 2-frame history and mid-chunk trims each
    decode at most 1.2 frames per frame delivered over an epoch, history loading is at least
    1.35x faster than today, a batch still spans at least min(K, batch) / 2 episodes on average
    (M50's bar), and the pusht loss stays as close to LeRobot's shuffled loader as in M50.
    (done except the speed, `benchmarks/m58_history_windows.py`: history decodes 1.14 frames per
    frame on SO-101 and 1.16 on pusht, mid-chunk trims 1.07 and 1.04, both together 1.22 and
    1.21. History loads 1.32x faster on one core, just short of 1.35x: decoding is no longer
    most of the cost, and keeping converted frames for the next sample would take up to 180 MB
    more per worker. Batches of 16 span 10.3 episodes. The mean loss gap to LeRobot is 4.9
    percent against 4.8 in M50, and 0.3 against 0.7 percent over the second half, one seed)
60. **M59 Quality floor for camera streams.** `pack --min-psnr` encodes a few probe chunks of
    each camera and picks the highest CRF whose worst frame stays above the floor. The choice is
    recorded per stream in the manifest and reused by append, resume and distributed packing;
    `--crf` still sets it by hand. Today: the AV1 default (CRF 48) was tuned on ALOHA only. Worst
    frame and size against H.264 CRF 23, on a few episodes:

    | Dataset | AV1 CRF 48 (default) | H.264 CRF 23 |
    | --- | --- | --- |
    | pusht, 96x96, 8 episodes | 30.3 dB, 97 kB | 37.5 dB, 170 kB |
    | so101, 480x640, 1 episode | 37.7 dB, 260 kB | 40.3 dB, 811 kB |

    On pusht, AV1 needs CRF 26 to match H.264's worst frame and is then larger (188 kB), so the
    2x saving of M51 does not hold there. Done when: with a 36 dB floor (a starting
    value) packs of pusht, so101 and ALOHA keep 200 random frames per camera, none of them
    probed, within 0.5 dB of the floor or above it; each pack is no larger than its H.264
    CRF 23 pack; packing takes at most 1.15x as long; and the default floor is chosen from
    training runs on pusht, where the held-out loss on the default pack is within 1.5 percent of
    a lossless pack over 3 seeds. M40 found that CPU-trained runs can be too noisy to separate
    arms: if CRF 48 and lossless cannot be told apart either, keep the floor and repeat on a GPU.
    (done on CPU, GPU repeat open; `benchmarks/m59_quality_floor.py` and
    `m59_quality_training.py`: the default floor is 35 dB, since at 36 up to 27 percent of the
    chunks of ALOHA's wrist cameras need a second pass, which is too slow. The worst random
    frames are 35.2, 36.8 and 35.3 dB, packs are 0.83x, 0.33x and 0.42x the size of H.264's, and
    packing takes 1.10x, 1.07x and 1.14x as long. Every chunk is checked, not only the probed
    ones: quality varies too much inside a dataset for a few probes to promise a floor. Held-out
    loss at 35 dB is 0.2 percent above lossless over 3 seeds, but CRF 48 is at 0.8 and cannot be
    told apart from lossless either, so the runs do not show that the floor is needed)
61. **M60 Resume inside an epoch.** Every loader gets `state_dict()` and `load_state_dict()`:
    seed, epoch, shuffle settings, dataset fingerprint and the number of batches handed to the
    training loop (not those prefetched). Loading refuses a different dataset, worker count or
    number of ranks. The planner skips to the saved batch without decoding the ones before it,
    and the `examples/` save the state with their checkpoints. Today: nothing records the
    position, and `examples/train_diffusion.py` restores its weights but starts its data order
    again from the first batch. Done when: for every shuffle, for a mixture and for 2 ranks, a
    run stopped mid-epoch and resumed gives the remaining batches byte for byte as an
    uninterrupted run does; the first batch after a resume comes within 2 s of a fresh start's;
    and a resumed `train_diffusion.py` run on CPU repeats the uninterrupted loss curve. (done:
    `benchmarks/m60_resume.py`: the remaining batches are the same byte for byte for all five
    shuffles, two kinds of mixture and both of 2 ranks; the first batch comes at most 0.2 s later
    than a fresh start's on SO-101; training killed with SIGKILL repeats the loss of every step,
    in one process and in two. Planning alone stays within 2 s on 12.5 M frames for a single
    dataset but takes 5 to 7 s for a mixture. The worker count is only checked where the
    batches depend on it, under "interleave" and "chunk". `examples/train_lerobot_policy.py`
    writes no checkpoints during training, so it cannot resume)
62. **M61 Long episodes in bounded memory.** Readers hand camera and depth streams out in
    windows, and the writer, renditions, quality checks and blurring work through them chunk by
    chunk, so peak memory depends on the window and not on the episode. Low-dim streams stay
    whole. LeRobot, HDF5, video folders and ROS come first; RLDS keeps reading whole episodes,
    since each one is a single record. Today: an episode is decoded into memory before it is
    packed, so 10 minutes of 4 cameras at 480x640 and 30 fps needs 66 GB. Done when: that
    episode packs from a LeRobot source under 4 GB peak, the peak for HDF5 is the same for a 1
    and a 4 minute episode, FFV1 packs of so101 and ALOHA keep the fingerprint they have when
    packed from memory, and packing them is no slower than today. (done but for 2 s once per
    dataset, `benchmarks/m61_long_episodes.py`: that episode packs with a 1.68 GB peak; HDF5
    episodes of 1 and 4 minutes both peak at 1.44 GB; FFV1 and AV1 packs keep not only their
    fingerprint but every byte. SO-101 takes 0.94x (FFV1) and 1.00x (AV1) as long, ALOHA 0.96x with
    FFV1 and 1.03x with AV1 over 6 episodes, where the chunks that choose the CRF are decoded
    twice. ALOHA peaks at 2.4 GB instead of 6.7. Zarr and RLDS episodes are still read whole)
63. **M62 Release 0.5.0.** One changelog section for everything since 0.3.0 (0.4 was not released),
    upgrade notes for 0.3 users, the guides brought up to the current defaults, and an open source
    licence (Apache-2.0). Done when: datasets packed by the 0.3.0 code read the same, and can be
    extended and copied (checked for H.264 and FFV1 packs, with depth, point clouds and renditions);
    every step of `release.yml` passes; and the `v0.5.0` tag runs it green. (done: Deep pushed the
    tags `v0.1.0`, `v0.2.0`, `v0.3.0` and `v0.5.0`, and the last three have GitHub releases)
64. **M63 PyPI.** Release 0.5.1 with a README and metadata that work on PyPI, uploaded by
    `release.yml` through trusted publishing. Done when: `pip install gripstream` installs it from
    PyPI in a clean environment. (done: 0.5.1 installs with pip and uv, and its files are those of the
    GitHub release)

Not covered: GPU decoding was not measured (M34 is still open), and `benchmarks/results/` has no
results from the Jetson board yet (M30 to M32).

## Reaching the fast path (M64)

Agreed 2026-12-24, after trying 0.5.2 as a new user would.

65. **M64 Copy the source's video.** `pack --copy-video` stores the video of a source as it is where
    every reader can decode it (`format/video_copy.py`), and encodes the other cameras, saying why.
    Today: packing `lerobot/svla_so101_pickplace` (6.6 minutes of robot time, 2 cameras) takes 109 s
    on 4 cores, nearly all of it to decode AV1 and encode it again. Done when: that dataset packs at
    least 20x faster; every copied frame decodes to the same planes as in the source; loading it
    is faster than both of LeRobot's own loaders; a source with B-frames packs with its cameras
    encoded and named; trims, renditions, `--append` and `--resume` work on copied video; and 0.5.2
    reads the result. (done: `benchmarks/m64_copy_video.py`: it packs in 1.3 s against 92 s when
    encoded, 74x faster, and 10 episodes of ALOHA coffee in 3.1 s against 249 s; all 67,878 frames
    are identical; copied packs load 1.6x to 2.1x as fast as LeRobot's loaders, and 0.66x and 0.89x
    as fast as encoded ones. 45 of 65 datasets looked at on the Hub can be copied; B-frames are
    what rules out most others. Not checked: decoding copied video on a GPU (NVDEC))

## Risks

- Video decode speed can make the loader slower than raw HDF5: short-GOP profile and decoded cache.
- Lossy video may hurt policies: lossless profile and a small ACT or Diffusion Policy comparison
  (M59 runs it for the AV1 default, which came after the earlier loss parity runs).
- Longer runs of chunks (M58) keep an episode in the shuffle for longer, so neighbouring batches
  are more alike: check the loss as well as the speed.
- LeRobot format churn: pin tested versions, keep the reader thin.
- HDF5 layouts vary: mapping config plus presets.
- Licensing undecided (Apache-2.0 or closed); codec terms differ (H.264 patents, AV1 royalty-free).
- Depth from different sensors comes in different units and invalid-value conventions: keep
  the source unit in the manifest and convert to metres only in the loader.
- Jetson Xavier NX is capped at JetPack 5 (Python 3.8, CUDA 11.4) and NVIDIA ships no
  Python 3.10 PyTorch for it: keep on-robot code NumPy only and test the board through
  check scripts Deep runs.
- Model licences for v0.5 (SAM 2, face detectors, open-vocabulary detectors) differ: pick
  permissively licensed weights and record the model in the sidecar and lineage.
- Influence estimates are noisy and costly: confirm with small retraining runs before
  trusting a score, and never delete data on a score alone.
