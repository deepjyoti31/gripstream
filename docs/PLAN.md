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

Later: VLM auto-labelling; multi-dataset mixing, multi-node and S3
streaming.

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

## Risks

- Video decode speed can make the loader slower than raw HDF5: short-GOP profile and decoded cache.
- Lossy video may hurt policies: lossless profile and a small ACT or Diffusion Policy comparison.
- LeRobot format churn: pin tested versions, keep the reader thin.
- HDF5 layouts vary: mapping config plus presets.
- Licensing undecided (Apache-2.0 or closed); codec terms differ (H.264 patents, AV1 royalty-free).
