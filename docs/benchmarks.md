# Benchmarks vs LeRobot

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

## Depth and point clouds (M19)

`benchmarks/m19_depth_real.py` packs the depth streams of four real datasets twice, as FFV1
(the default) and as byte-shuffled zstd, and checks the round trip and the loader's point
clouds (results in `benchmarks/results/m19_depth_real.json`; 4 cores, no GPU; up to 3
episodes each):

| Source | Depth | Raw | FFV1 | zstd | FFV1 vs zstd | Round trip | Read, one frame |
|---|---|---|---|---|---|---|---|
| TUM RGB-D `freiburg1_xyz` ROS1 bag (Kinect), 1 episode | 1 camera, 798 frames of 480x640 float32 m, 25% NaN | 981 MB | 32.9 MB | 153.2 MB | 4.66x | bit-exact (value tables) | 5.5 ms |
| Open X-Embodiment NYU Franka Play, 3 episodes | 2 cameras, 284 frames of 128x128 int32 mm | 37 MB | 6.0 MB | 9.9 MB | 1.64x | bit-exact | 0.9 ms |
| Open X-Embodiment ManiSkill (simulated), 3 episodes | 2 cameras, 436 frames of 256x256 uint16 mm | 114 MB | 2.9 MB | 2.9 MB | 1.01x | bit-exact | 0.9 ms |
| Open X-Embodiment Stanford RoboCook, 1 episode | 4 cameras, 48 frames of 256x256 float32 mm, continuous | 50 MB | 7.7 MB | 32.3 MB | 4.21x | within 0.5 mm (1 mm steps) | 3.5 ms |

- Kinect depth computed from disparity has a few hundred distinct values per chunk: with value
  tables the float32 metres of the TUM bag are stored bit-exact, 30x smaller than raw.
- On simulated depth (ManiSkill) zstd matches FFV1: large flat regions repeat across frames,
  which zstd finds and an intra-only codec does not. NYU's real depth is 1.6x smaller as FFV1.
- RoboCook's float depth is continuous (it looks resized), so it is stored in 1 mm steps,
  within 0.5 mm. Values below half a step (3% to 4% of pixels, down to 1e-20 mm, next to
  missing depth) and negative values (about 12%) read back as 0, which means invalid.
- Point clouds from the loader (every valid pixel, `sampling="uniform"`) match an independent
  pinhole back-projection of the source depth on every checked frame: within 2.3e-7 m
  (float32 rounding) where depth is exact, and within half a step for RoboCook. The loader
  builds about 28 samples per second per worker with a 1024-point farthest-point-sampled
  cloud at 480x640 and 43 to 60 at 128x128 and 256x256.

## Training-resolution renditions (M20)

`benchmarks/m20_renditions.py` packs the first 10 episodes of `lerobot/aloha_static_coffee`
(4 cameras at 480x640, 50 Hz, 11,000 frames) with the `random_access` profile, adds a
224x224 rendition with `gripstream rendition add`, and times the PyTorch loader (4 workers,
batch 8, uint8 images, 16-step action chunks; results in
`benchmarks/results/m20_renditions.json`; 4 cores, no GPU):

| Loader input | Global shuffle | Chunk shuffle |
|---|---|---|
| 224x224 from the stored rendition | 389 samples/s | 509 samples/s |
| 224x224 by decoding 480x640 and resizing | 72 samples/s | 149 samples/s |
| 480x640, no resize | 108 samples/s | 305 samples/s |

- The rendition is 5.4x faster than resizing on the fly under a global shuffle (3.4x under
  the chunk shuffle), for 20.7% more bytes (71.2 MB to 86.0 MB).
- Rendition frames are at least 35.8 dB PSNR against full frames resized the same way: the
  difference is the H.264 encode of the small copy.
- Adding the rendition to the packed dataset took 56 s (the pack itself 83 s).

## Live recording (M24)

`benchmarks/record_ros2_replay.py` packs a folder of ROS 2 bags offline with `gripstream pack`,
then plays each bag in real time with `ros2 bag play --clock` (ROS 2 Jazzy) while
`gripstream record --auto-start --idle-stop 3 --use-sim-time` records it, and compares the two
datasets stream by stream (results in `benchmarks/results/m24_record_tum_fr1_*.json`; 4 cores,
no GPU). The bags are TUM RGB-D `freiburg1_xyz` and `freiburg1_rpy` converted to MCAP: about
30 s each of 500 Hz IMU, 30 Hz RGB and 30 Hz 32FC1 depth with camera calibration.

| Player QoS | Messages recorded | Samples and timestamps | Fingerprint | Machine busy | Pack per episode |
|---|---|---|---|---|---|
| default | 29,228 of 29,228 | all equal (RGB 99 dB, depth and IMU bit-exact) | equal | 15.7% | 7.6 s |
| history depth 2000 | 29,228 of 29,228 | all equal | equal | 13.9% | 7.3 s |

- Intrinsics and depth units in the manifest match the offline pack: the recorder learns
  camera or depth from each `Image` topic's first message and subscribes to the `CameraInfo`
  next to it.
- The worker queue peaked at 14 to 88 messages and the slowest message took 10 to 21 ms to
  decode and spill, well inside what the subscriptions buffer (5,000 messages, 300 for
  images and point clouds: 10 s of this IMU or camera).
- For comparison, `ros2 bag record` lost 3 of 15,158 IMU messages from the same replay
  (`benchmarks/results/m24_ros2_bag_record_baseline.json`). Before the recorder moved to a
  worker queue and the C++ events executor, it lost IMU messages the same way.

## Hugging Face Hub (M22)

`benchmarks/hub_real.py` pushes a packed dataset to a new private Hub dataset repo, pushes it
again, pulls it back and streams it over `hf://` (results in
`benchmarks/results/m22_hub_so101.json`). With `lerobot/svla_so101_pickplace` packed by
gripstream (50 episodes, 11,939 frames, two 480x640 cameras, 37.7 MB in one shard):

| Step | Result |
|---|---|
| Push (5 files, one commit) | 5.8 s |
| Second push | nothing uploaded, no new commit |
| Pull with hash check | 1.5 s, all 50 episode hashes match, same fingerprint |
| Stream over `hf://` pinned to the commit, 400 samples | identical to the local copy; 35 samples/s with a cold block cache, 97 warm |

## Export to HDF5, Zarr and RLDS (M23)

`benchmarks/m23_exports.py` packs real data (the first 2 episodes of
`lerobot/aloha_static_coffee`, the TUM RGB-D `freiburg1_xyz` bag, and 2 episodes each of the
Open X-Embodiment NYU Franka Play and ManiSkill shards), exports each packed dataset to every
target, reads it back through gripstream, and loads it with the target's own tools in
separate environments: robomimic 0.3's `SequenceDataset` (default config, so `obs`,
`next_obs` and `actions`), TensorFlow Datasets 4.9 (`builder_from_directory`, TensorFlow 2.22)
and zarr-python 2.18 (the version Diffusion Policy pins), reading episodes as Diffusion
Policy's `ReplayBuffer` does. Results in `benchmarks/results/m23_exports.json`; 4 cores, no
GPU.

| Source | Streams | .gsx | robomimic | ALOHA | Zarr | RLDS (JPEG) |
|---|---|---|---|---|---|---|
| ALOHA coffee, 2 eps, 2,200 steps | 4 cameras 480x640, state, effort, action | 12.3 MB | 2.16 GB, 37 s | 2.16 GB, 36 s | 2.17 GB, 48 s | 466 MB, 19 s |
| TUM fr1_xyz, 829 steps | RGB and float32 depth 480x640, IMU | 37.9 MB | 431 MB, 11 s | no actions | 524 MB, 15 s | 136 MB, 13 s |
| ManiSkill, 2 eps, 292 steps | 2 cameras, 2 uint16 depth, 17 state streams | 1.9 MB | 10.8 MB, 1 s | 10.8 MB | 8.4 MB | 8.0 MB |
| NYU Franka Play, 2 eps, 202 steps | 2 cameras, 2 int32 depth, state, embeddings | 4.6 MB | 23.0 MB, 0.6 s | 23.0 MB | 13.4 MB | 13.6 MB |

- Read back through gripstream's readers, every low-dim, depth and point cloud stream of
  every export equals the packed data on the step grid bit for bit (float32 Kinect depth
  with its NaNs included), and so do the cameras of the HDF5 and Zarr exports.
- robomimic's `SequenceDataset` loads all four robomimic exports with the same values for
  every `obs` key, every `next_obs` key (virtual datasets) and `actions`, and batches them in
  a shuffled PyTorch `DataLoader`. On ALOHA it walks 2,200 samples with 4 cameras in 71 s.
- TensorFlow Datasets loads all four RLDS exports: every non-camera step feature
  (`is_first`, `is_last`, `is_terminal`, `reward`, `discount`, actions, state, uint16 depth
  PNGs, zlib depth tensors, language embeddings) equals the source, and the language
  instruction is the task. JPEG cameras are 40.6 to 49.3 dB against the packed frames as
  gripstream decodes them (Pillow) and 38.6 to 45.6 dB as TensorFlow decodes them (its default
  IDCT is the faster, less exact one). Use `--image-format png` for exact frames.
- zarr-python 2 opens all four Zarr exports (Zarr format 2, Blosc zstd) and every
  `data/<key>` slice of every episode equals the source.
- HDF5 and Zarr store decoded frames losslessly, so camera datasets grow from video size to
  raw-frame size (ALOHA: 12.3 MB of .gsx becomes 2.2 GB). The RLDS export is 466 MB with JPEG.
- The TUM bag has no action stream, so the ALOHA layout (which needs `action`) is skipped;
  robomimic fills the missing `actions` with zeros as it does for any dataset without them.

## Trimming and splitting in the dashboard (M37)

`benchmarks/m37_edits_browser.py` starts `gripstream review` and drives it in headless
Chromium with the keyboard: on each dataset it trims episode 1 (`[` at frame 10, `]` 14
frames before the end), cuts a section out of episode 2 (`x` twice), splits it (`s`) and marks
three subtask steps (`p`, then typed names). Real data: the first 12 episodes of
`lerobot/pusht` (96x96, 10 fps) and 6 of `lerobot/svla_so101_pickplace` (two 480x640
cameras, 30 fps), packed with `--profile random_access`.

| | pusht | SO-101 |
| --- | --- | --- |
| loader samples after edits (before) | 1645 (1684) | 1380 (1428) |
| episodes in the edited view | 14 | 8 |
| samples from a removed range | 0 | 0 |
| `apply-edits` vs loader, low-dim | bit-exact | bit-exact |
| camera frames bit-exact / re-encoded | 1631 / 14 | 2684 / 76 |
| worst PSNR of a re-encoded frame | 40.3 dB | 41.8 dB |
| `apply-edits` time | 0.1 s | 0.6 s |
| fingerprint after reverting in the browser | original | original |

Only the H.264 chunks a cut or trim passes through are decoded and encoded again; every other
chunk is copied byte for byte. Results: `benchmarks/results/m37_edits_browser.json`.

## Deploy-time preprocessing (M33)

`benchmarks/m33_deploy_replay.py` decodes source episodes as a robot would see them (camera
frames straight from the LeRobot videos, state from the parquet), feeds them step by step
through a `Preprocessor` built with the training loader's settings and compares every step
with the loader's sample for the same frame. Results in
`benchmarks/results/m33_deploy_replay.json`; 4 cores, no GPU.

| Dataset | Settings | Steps | Low-dim and pad masks | Camera PSNR (min / mean) | `prepare()` |
| --- | --- | --- | --- | --- | --- |
| lerobot/pusht, 5 eps | 2 obs steps, 96x96, min-max | 494 | 3,952 / 3,952 bit-exact | 36.5 / 39.2 dB | 0.12 ms |
| lerobot/svla_so101_pickplace, 5 eps | 2 obs steps, 2 cameras 480x640 to 224x224, mean/std | 1,261 | 7,566 / 7,566 bit-exact | 41.8 / 43.2 dB | 2.3 ms |

The camera difference is the video codec: the loader reads frames that went through H.264
once more when packed. With lossless FFV1 shards (the unit tests) cameras match bit for bit
too, with and without stored renditions.

`benchmarks/m33_pusht_sim.py` runs LeRobot's pretrained `lerobot/diffusion_pusht` closed-loop
in the PushT simulator twice per episode from the same seeds: once through LeRobot's own
evaluation path (`preprocess_observation`, the policy's saved pre- and post-processors and
`select_action` queues), once with raw observations through a `Preprocessor` built from the
packed `lerobot/pusht` (2 observation steps, min-max state and action, mean/std images with
the checkpoint's stats) and `Preprocessor.act` handling the 16-step chunk (8 actions per
query). Results in `benchmarks/results/m33_pusht_sim.json`.

| Path | Episodes | Success | Same outcome | Largest action difference |
| --- | --- | --- | --- | --- |
| LeRobot's preprocessing | 10 | 5 / 10 | | |
| gripstream `Preprocessor` | 10 | 5 / 10 | 10 / 10 | 0 over 2,430 steps |

Both paths drew the same diffusion noise, and every one of the 2,430 actions was the same
bit for bit, so the success rates are the same by construction. (The checkpoint's model card
reports 65.4% over 500 episodes; 10 episodes is a small sample. Each episode takes about 3
minutes per path on this CPU.)

The policies trained by `examples/` need far more CPU time than this machine has to reach a
useful success rate on PushT (the pretrained policy took 175,000 steps), so the closed-loop
check uses LeRobot's pretrained checkpoint; `examples/eval_pusht.py` runs the examples'
policies the same way from the `preprocessor.json` their training writes.

`benchmarks/deploy_check.py` times `prepare()` on the machine it runs on: on this x86 cloud
machine, three 480x640 cameras resized to 224x224 with mean/std, a 14-dim state and two
observation steps take 3.9 ms per step (p95 4.9 ms) with PyAV, 4.6 ms with OpenCV on 3 threads and 15.7 ms with the NumPy filter; resizing is about 85% of it. The M33 target (at most 5 ms on a
Jetson Xavier NX) is still to be measured on the board. Its ARM cores are slower than this
machine's, so CPU resizing of three 480x640 cameras will probably not fit in 5 ms there;
setting the cameras to capture at the training size (or close to it) removes most of the cost.

## Dataset catalog (M38)

`benchmarks/m38_catalog_real.py` links five packed real datasets into a scratch folder and
gives them the sidecars a team would have: `gripstream check` quality flags, review ratings
with tags, notes and marks, a few hand-written captions and steps, and on pusht a learned
score (`gripstream score`). Datasets: 12 episodes of `lerobot/pusht`, 6 each of
`lerobot/svla_so101_pickplace`, `lerobot/aloha_sim_transfer_cube_human`,
`lerobot/aloha_sim_insertion_human` and `lerobot/xarm_lift_medium` (36 episodes, 8662 frames,
4 robots).

| Check | Result |
| --- | --- |
| index 5 datasets | 11 ms |
| 17 filter queries (task, review, quality, length, score, robot) vs `select_episodes` per dataset | 17 of 17 identical |
| 15 word queries vs the dashboard search box of each dataset, typed in Chromium | 15 of 15 identical |
| catalog page counts and rows vs the API | identical |
| `catalog update` with nothing changed | 1 ms, all unchanged |
| `catalog update` after rating one SO-101 episode | 5 ms, only SO-101 re-indexed |
| mixture from `--select not-bad --quality warn` (22 episodes, 5 datasets) | 60 training steps, batch 16, 2 spawn workers, loss 0.88 to 0.47, no sample outside the result |
| subset of good ALOHA episodes | 4 episodes, lineage edges to both parents |

The policy in the training check is a small CNN on one camera resized to 96x96 plus padded
state (state and action padded to 14 dims with masks). All episodes of these datasets pass
the standard quality profile, so the quality filters are exercised on flags in the unit
tests. Results: `benchmarks/results/m38_catalog_real.json`.

## Teleop operator app (M43)

`benchmarks/m43_operator_pusht.py` records from LeRobot's PushT simulation (LeRobot 0.7.1,
`gym-pusht`, 10 Hz, the scripted sweep of `examples/record_lerobot.py` as the teleoperator)
with the operator app served as `record --operator` does, and drives the page in headless
Chromium as two people: "ana" on a 1280x860 laptop screen and "bo" on an emulated iPhone 13.
Results in `benchmarks/results/m43_operator_pusht.json` (4 cores, no GPU).

| Check | Result |
|---|---|
| Prompted episodes in the dataset | 10 of 10, tasks equal to the prompts in queue order (2 discarded takes recorded again) |
| Frozen camera planted, time until the page shows it | 1.29 s while recording, 1.28 and 1.29 s between episodes (1 s threshold plus the 250 ms poll) |
| Per-operator stats on the page | ana 5 kept, 1 discarded, 12.4 s; bo 5 kept, 1 discarded, 14.0 s: equal to the script's own log and the manifest durations |
| Record loop | 326 steps, none late, slowest 14.5 ms |

Screenshots: `benchmarks/results/m43_operator_phone.png` (end of the session) and
`m43_frozen_warning_phone.png`.

## Distributed packing at Open X-Embodiment scale (M42)

`benchmarks/oxe_pack.py` packs Open X-Embodiment datasets with `--distributed local` on this
4-core, 15 GB machine, every worker reading its episodes straight from
`gs://gresearch/robotics` (anonymous; about 158 MB/s from the container). H.264 cameras,
compact profile.

| Check | Result |
| --- | --- |
| 10 whole datasets, 4 workers (tokyo_u_lsmo, asu_table_top, ucsd_kitchen, austin_buds, columbia_cairlab_pusht_real, dlr_edan, ucsd_pick_and_place, berkeley_cable_routing, jaco_play, berkeley_fanuc) | 4,814 episodes, 348,702 frames, 36.9 GB of TFRecords to 692 MB in 846 s (43.6 MB/s read) |
| 14 datasets, first 24 episodes each (adds austin_sailor, viola, stanford_hydra, toto) | 336 episodes, 14.3 GB to 325 MB in 350 s |
| austin_buds (50 episodes), 1 worker vs 4, one encoder thread and no read-ahead each | 116.3 s vs 37.2 s: 3.13x |
| same, with one episode of read-ahead per worker | 97.9 s vs 34.4 s: 2.85x (a read-ahead worker already uses more than one core) |
| same, single-process `pack` with all threads vs 4 workers | 52.4 s vs 34.4 s: 1.52x |
| ucsd_kitchen (24 episodes, FFV1): single process vs 4 workers | same fingerprint |
| same, one worker killed with SIGKILL during a unit | 9 attempts for 8 units (1 redone), same fingerprint |

Threads inside one process scale poorly here because PyAV holds the GIL while it encodes, so
worker processes are the way to use more cores even on one machine. A real Ray 2.61 run
(local cluster, 3 workers) gives the single-process fingerprint, and a Ray worker killed
during a unit is retried by Ray and loses only that unit. Results:
`benchmarks/results/oxe_pack.json` (scaling, fingerprint, 14 datasets) and
`benchmarks/results/oxe_pack_full.json` (10 whole datasets).

## Force-torque, tactile and audio (M46)

`benchmarks/m46_sensors_real.py` packs the sensor streams of three public datasets and
reads them back (results in `benchmarks/results/m46_sensors_real.json`; 4-core container):

| Source | Streams | Stored as | Ratio vs raw | Bit-exact |
|---|---|---|---|---|
| Stanford Kuka multimodal, 5 episodes | `ee_forces_continuous`, 50 readings per 20 Hz step, unrolled to 1 kHz `wrench` (2500 x 6 per episode) | zstd | 2.4x | yes, timestamps too |
| FuSe, 6 episodes | 4 DIGIT `tactile` streams, 240x320 RGB at 5 Hz | FFV1 | 3.7 to 3.9x | yes |
| FuSe, same episodes | float32 microphone, 1 s windows every step stitched into one 44.1 kHz `audio` track | zstd | 6.5x | yes |
| LibriSpeech dummy, 20 utterances (188 s) | int16 16 kHz speech | FLAC | 1.7x | yes |
| same | same | Opus 96 kb/s | 2.3x | no: 26.7 dB median SNR (23.5 worst) |

Loader alignment (200 random frames per dataset, anchor `action`): every sensor sample is the
one nearest the frame time, worst error 0.4 microseconds against sample periods of 1 ms
(wrench), 200 ms (tactile) and 23 microseconds (audio); audio windows end on that sample.

## Play to ROS 2 (M47)

`benchmarks/m47_play_record.py` packs the TUM RGB-D `freiburg1_xyz` and `freiburg1_rpy` bags
(colour 640x480 and 32FC1 depth at 30 Hz with CameraInfo, IMU at about 480 Hz; FFV1, so
lossless), plays the dataset with `gripstream play` at 1x and records it with `gripstream
record --use-sim-time --codec ffv1` (ROS 2 Jazzy, 4-core container, results in
`benchmarks/results/m47_play_record.json`):

| | Result |
|---|---|
| Recording vs dataset played | same fingerprint; every stream the same sample count, timestamps and data (29,228 IMU messages, 1,521 colour and 1,520 depth frames) |
| Publish time vs due time, during the recording (35,310 messages) | p50 0.12 ms, p99 1.97 ms, max 5.3 ms late |
| Same, playing episode 0 with nothing else running | p50 0.11 ms, p99 1.10 ms, max 4.6 ms |
| Receive time minus stamp at a separate Python subscriber, spread around its median, play alone | IMU p99 3.2 ms; colour images p99 11.6 ms (1 MB messages, deserialized in Python) |
| Same, during the recording (the recorder encodes two 640x480 FFV1 streams at 30 Hz on the same 4 cores) | IMU p99 76 ms, colour p99 14 ms: the subscriber itself is starved of CPU, the publish times above are not affected |

Messages without a header would come back with the recorder's receive time instead; the TUM
topics all have headers.

## Shared action spaces (M36)

`benchmarks/m36_action_spaces.py` maps four robots into one end-effector layout,
`Layout.ee(arms=2, rotation="rot6d", joints=7)` (34 values), and checks the conversions
against each source's own forward kinematics or recorded pose. The mappings are saved as
`benchmarks/results/m36_mapping_*.json`; results in
`benchmarks/results/m36_action_spaces.json`.

| Dataset | Robot and source columns | Reference | Rows | Max position error | Max rotation matrix error |
| --- | --- | --- | --- | --- | --- |
| lerobot/aloha_sim_transfer_cube_human, 6 eps | 2x ViperX 300, joints (rad) | MuJoCo on gym-aloha's scene | 2,400 | 3.0e-8 m | 3.3e-8 |
| lerobot/svla_so101_pickplace, 20 eps | SO-101, joints (degrees) | LeRobot `RobotKinematics` (placo, same URDF) | 4,460 | 7.4e-9 m | 3.3e-8 |
| robomimic lift ph, 20 eps | Panda, EE position and quaternion | recorded pose | 1,042 | 0 | 3.2e-8 |
| OXE austin_buds, 1 ep | Franka, EE 4x4 matrix (column-major) | recorded pose | 640 | 0 | 0 |

The errors are float32 rounding of the stored layout values. Round trip through
`to_source(state_to_shared(x))`: every mapped column (joints, grippers, positions, rotations)
comes back bit-exact from the mapping's float64 vectors on all four datasets; 401 robomimic
quaternions with a negative scalar part come back with the other sign (the same rotation). From the
float32 vectors that samples hold, 94% of SO-101's values (scaled degrees) and 90% of
robomimic's (converted quaternions) are bit-exact; the rest differ in the last bit.

Mixed in one `MixtureDataset` (relative actions, per-robot mean/std normalisation, 8-step
chunks, 2 observation steps, cameras renamed to `observation.image` at 96x96), 40 batches of
32 drew 320 samples per robot; every robot's masked dimensions were exactly 0 and its
unmasked action dimensions had mean std 1.01 to 1.02 and mean |mean| at most 0.04. ALOHA
fills 32 of the 34 action dimensions (2 arms), SO-101 15, robomimic 10 (its OSC actions are
scaled deltas, composed onto the state at their own step) and austin_buds 1 (only the
gripper: its "end effector delta pose" has no documented units, so it stays masked).

## VLA training inputs (M41)

`benchmarks/m41_vla_real.py` fits both action tokenizers on 80 percent of the episodes of
four real datasets and checks them on the rest, with 1-second chunks. The reference is the
published FAST code (`physical-intelligence/fast`, `UniversalActionProcessor.fit`) fitted on
the same normalised chunks, scale 10 and vocabulary 1024 for both.

| Dataset | D x T | bins: tokens, worst error | FAST tokens | FAST RMSE | reference tokens | reference RMSE (decoded) | reference decode failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SO-101 pick and place (20 eps) | 6 x 30 | 180, 0.500 bin | 23.9 | 0.0179 | 26.2 | 0.0179 | 1 of 2,147 |
| ALOHA sim transfer cube (20 eps) | 14 x 50 | 700, 0.500 bin | 48.0 | 0.0122 | 48.5 | 0.0122 | 0 |
| PushT (60 eps) | 2 x 10 | 20, 0.500 bin | 3.8 | 0.0206 | 3.8 | 0.0201 | 11 of 1,546 |
| OXE austin_buds (30 eps) | 7 x 20 | 140, 0.500 bin | 16.1 | 0.0156 | 21.2 | 0.0156 | 0 |

RMSE is in the [-1, 1] units of the fitted bounds. On the chunks the reference decodes, the
error is the same to within 2.3 percent (M41 target: 5 percent) with 0.76x to 1.0x its
tokens. The reference byte-level BPE sometimes decodes to the wrong number of coefficients and
then returns all zeros, which makes its overall RMSE 1.9x (SO-101) and 3.8x (PushT) ours;
gripstream's BPE works on one character per coefficient with no byte-level pre-tokenizer, so
every sequence it encodes decodes exactly.

**Two robots, one policy.** SO-101 and ALOHA sim (20 episodes each) in one M36 end-effector
layout (34 dims), a FAST tokenizer fitted on the layout (19.7 tokens per 10-step chunk, RMSE
0.012), `VLAInputs` in the pi0-FAST format with `ByteTokenizer` (sequences of 230 tokens on
average), and a 4-layer transformer (prefix-LM over 16 image patches at 64x64 and the prompt)
trained from scratch on CPU: 400 steps of batch 16 (3,200 samples per robot) in 215 s, loss
6.66 to 5.02 (mean of the first and last 40 steps). Greedy decoding of held-out samples went
from 0.91 to 0.81 RMSE in normalised units: the model has started to learn, far from a usable
policy, which needs a pretrained vision-language backbone and a GPU.

## Policy evaluation tracking (M39)

`benchmarks/m39_pusht_eval.py` trains two diffusion checkpoints with
`examples/train_diffusion.py` (2500 steps, batch 64, CPU) on two versions of `lerobot/pusht`:
all 206 episodes, and a 100-episode subset (a different fingerprint). Each checkpoint runs 50
episodes of `gym_pusht/PushT-v0` (300 steps) through `run_env_eval`, with the env wrapped in a
counter that records `is_success` itself. Everything is then read back from disk.

| Check | Result |
| --- | --- |
| per-episode success in `evals.json` equals the env's (2 x 50 rollouts) | identical |
| run success rate equals the env's | 0% and 0% (95% CI 0% to 7%), equal |
| every rollout's manifest link names its checkpoint SHA-256 and training fingerprint | 100 of 100 |
| the two training versions have different fingerprints | yes |
| `Catalog.eval_runs()` traces each run to its catalogued training dataset | 2 of 2 |
| wall time per 50 rollouts (1 CPU thread, recording and packing included) | about 17 min |

Policies trained for 2500 steps on a CPU do not solve PushT (mean best coverage 23% and 20%),
so the success-rate comparison here is between two zero rates; the unit tests cover runs
with successes. Results: `benchmarks/results/m39_pusht_eval.json`.

## Episode influence (M40)

`benchmarks/m40_influence_real.py` holds out 20 random episodes of `lerobot/pusht` as a
clean set and plants bad actions in 19 of the other 186 (10%): a third shifted 1 s late, a
third offset by 0.6 standard deviations, a third with Gaussian noise of 0.5 standard
deviations. `gripstream influence` (probe policy, 2 cross-fitted folds, 1 CPU thread)
scores the corrupted pool.

| Check | Result |
| --- | --- |
| planted episodes in the lowest-scored 10%, default score | 16 of 19 (84%): shift 4/6, offset 6/6, noise 6/6 |
| same, another corruption seed | 17 of 19 (89%) |
| TracIn gradient similarity alone | 5 of 19 |
| scoring time (186 episodes) | about 10 min |

Retraining without the 19 lowest-scored episodes against without 19 random ones (the done-when
asks for a lower held-out loss and equal or higher PushT success):

| Held-out loss on the clean episodes | lowest-scored removed | random removed | planted removed (perfect detection) | nothing removed |
| --- | --- | --- | --- | --- |
| diffusion example, 2500 steps, 2 seeds | 0.0559 | 0.0523 | 0.0550 | |
| probe policy, 5 seeds (mean, standard error 0.001 to 0.002) | 0.1320 | 0.1305 | 0.1250 | 0.1323 |

PushT success is 0% for both diffusion arms (CPU-trained policies do not solve PushT); mean
best coverage is 27% without the lowest-scored episodes and 23% without random ones.

So the retraining part of the target is **not met**. Two findings explain it:

- The diffusion loss cannot tell the arms apart at this training budget: removing exactly the
  planted episodes does no better than removing random ones either.
- With the probe policy over 5 seeds, removing only the 16 planted episodes the score found
  lowers the held-out loss (0.1286 against 0.1323), but the 3 clean episodes that also land in
  the lowest 10% are hard, useful demonstrations: removing just those raises it (0.1333), and
  together the two cancel out. A high loss marks an episode as unusual, not as wrong.

The practical reading: use the lowest scores as a review queue in the dashboard (sort by
influence, look at the episodes, then cut), not as an automatic filter, and check any cut with
`--confirm`. Results: `benchmarks/results/m40_influence_real.json`.

## Checked reads (M55)

`benchmarks/m55_checked_reads.py` flips one stored bit at a time, reads the segment and undoes
the flip: 500 flips each in low-dim chunks, timestamps and camera chunks of `lerobot/pusht` and
`lerobot/svla_so101_pickplace` (AV1), and in a synthetic uint16 depth stream read one frame at
a time. The same flips run on copies in format v6, which has no checksums:

| 500 flips in | v7: error naming the chunk | v6: wrong samples, no error | v6: some error | v6: no effect |
| --- | --- | --- | --- | --- |
| low-dim chunks | 500 | 333 | 167 | 0 |
| timestamps | 500 | 245 | 228 | 27 |
| camera chunks | 500 | 16 | 441 | 43 |
| depth frames | 500 | 446 | 40 | 14 |

All 200 flips in the header, footer and trailer raise an error in v7 (61 in v6; the other 139
did not change the stream that was read).

Cost on SO-101 (two 480x640 cameras, interleave shuffle, 4-core VM): 0.07% more bytes, and
0.2% of one core's loading time goes to the checks. Throughput with and without them is the
same to within the noise: a ratio of 1.02 on one core and 0.99 with 4 workers (medians of 5
rounds that ranged from 0.90 to 1.08). Results: `benchmarks/results/m55_checked_reads.json`.

## Large episode counts (M56)

`benchmarks/m56_many_episodes.py` repeats the episodes of a packed `lerobot/pusht` (state and
action only, 16-step chunks) into datasets of 200 and 100,000 episodes, the larger one with 486
shard files and 12.5 M frames. "Before" is the version without M56 at 100,000 episodes. One core:

| | 200 episodes | 100,000 episodes | 100,000, before |
| --- | --- | --- | --- |
| cached sample | 13.6 us | 12.6 us | 1,162 us |
| first sample of an unread episode | 0.32 ms | 0.49 ms | 4.2 ms |
| memory per episode read (over 20,000) | | 2.2 KB | 8.9 KB |

| Until the first batch, 100,000 episodes | Time | Memory | Time, before | Memory, before |
| --- | --- | --- | --- | --- |
| `interleave` | 0.07 s | 43 MB | 8.6 s | 768 MB |
| `chunk` | 0.07 s | 43 MB | 3.9 s | 674 MB |
| `block` | 0.01 s | 3 MB | 2.2 s | 573 MB |
| `global` | 0.86 s | 50 MB | 1.2 s | 573 MB |
| in order | 0.00 s | 0 MB | 1.2 s | 475 MB |

An unread episode costs more in the larger dataset because its shard may have to be opened
first; an epoch pays that once per episode, about 2% per sample at 125 frames each. `global`
still shuffles four bytes per frame up front, so its start grows with the frame count. Planning
an interleaved epoch costs about 0.5 us per sample, spread over the epoch, and uses every sample
once. Results: `benchmarks/results/m56_many_episodes.json`.

## Interleaved mixtures (M57)

`benchmarks/m57_mixture_interleave.py` splits `lerobot/svla_so101_pickplace` (two 480x640
cameras) into even and odd episodes, mixes the halves again, and compares that with the same
data as one dataset (4 workers, batch 16, default shuffle, 4-core VM without a GPU):

| Batches from the workers | One dataset | Mixture | Ratio, median of rounds |
| --- | --- | --- | --- |
| RGB, 29.5 MB | 806 samples/s | 811 samples/s | 0.97 (3 rounds, 0.97 to 1.03) |
| raw YUV, 14.8 MB | 1,544 samples/s | 1,482 samples/s | 0.98 (2 rounds, 0.92 to 1.04) |
| RGB, `shuffle="block"` (the old default for mixtures) | | 163 samples/s | |

A 70/30 mix of `lerobot/pusht` and 20 episodes of `lerobot/aloha_sim_transfer_cube_human` gives
pusht 70.0% of an epoch, and 58 to 80% of a batch of 64. Each pusht frame is used at most once
and each ALOHA frame once or twice, as the weights ask. All 7,680 states of 120 batches equal
the stored ones normalised with their own dataset's stats. Results:
`benchmarks/results/m57_mixture_interleave.json`.

## History windows (M58)

`benchmarks/m58_history_windows.py` compares with the version before M58 under the default
interleave shuffle. Camera frames decoded per frame used, over a whole epoch:

| | pusht, 206 episodes | before | SO-101, 16 episodes, 2 cameras | before |
| --- | --- | --- | --- | --- |
| one frame per sample | 1.00 | 1.00 | 1.00 | 1.00 |
| 2-frame history (`t-1`, `t`) | 1.16 | 1.77 | 1.14 | 1.83 |
| episodes trimmed to start mid-chunk | 1.04 | 1.64 | 1.07 | 1.74 |
| both | 1.21 | 1.72 | 1.22 | 1.76 |

With the 2-frame history, one core loads 267 samples/s on SO-101 against 202 before (1.32x; the
target was 1.35x). A batch of 16 spans 10.3 episodes on average over an epoch of the 50-episode
dataset with 4 workers (10.5 before), and 7.4 in its last tenth (9.1 before), where workers run
out of new segments sooner because segments are longer.

Loss against LeRobot's shuffled loader, with `benchmarks/m16_loss_parity.py` (diffusion example
on pusht, 2-frame history, 1500 steps, batch 32, one seed; H.264 CRF 23 with 1 s chunks):

| Loader | Mean gap of the 100-step mean | Largest | Steps 751 to 1500 | Last 100 steps |
| --- | --- | --- | --- | --- |
| M58, runs of 5 chunks | 4.9% | 13.8% | +0.3% | 0.0672 |
| before M58, single chunks | 3.7% | 9.7% | -0.3% | 0.0709 |
| M50 (4 s chunks) | 4.8% | 13.3% | +0.7% | 0.0706 |
| global shuffle (M16) | 1.5% | 5.7% | +0.4% | 0.0707 |

LeRobot ends at 0.0683. As in M50 the interleaved runs learn faster between steps 300 and 800,
which is most of the gap. A 100-step mean varies by about 2.7% from batch noise alone, so one
seed cannot tell runs of 5 chunks from single ones. Results:
`benchmarks/results/m58_history_windows.json` and `m58_loss_parity.json`.

## Quality floor (M59)

`benchmarks/m59_quality_floor.py` packs three datasets with the default settings (AV1 with a
35 dB floor), with plain CRF 48 (the default before M59) and with H.264 CRF 23, then compares 200
random frames per camera with the source. None come from the first episode, which chooses the CRF.

| | pusht, 206 episodes | SO-101, 16 episodes, 2 cameras | ALOHA coffee, 4 episodes, 4 cameras |
| --- | --- | --- | --- |
| CRF chosen | 35 | 48 for both | 48 for all |
| worst random frame, 35 dB floor | 35.2 dB | 36.8 dB | 35.3 dB |
| worst random frame, CRF 48 | 30.7 dB | 36.8 dB | 35.3 dB |
| worst random frame, H.264 | 36.6 dB | 39.5 dB | 36.0 dB |
| size, 35 dB floor | 3.25 MB | 3.40 MB | 10.37 MB |
| size, CRF 48 | 2.30 MB | 3.40 MB | 10.36 MB |
| size, H.264 | 3.93 MB | 10.26 MB | 24.44 MB |
| packing time against CRF 48 | 1.10x | 1.07x | 1.14x |

All chunks are checked, not only the ones that choose the CRF. In frames larger than 256x256 pixels
that is every second frame. The plan started from 36 dB; there up to 27% of the chunks of ALOHA's
wrist cameras are encoded twice, which takes longer than the 1.15x allowed.

`benchmarks/m59_quality_training.py` trains the diffusion example on pusht packed at four quality
levels (1200 steps, batch 32, CPU, 20 episodes held out). Runs of one seed differ in their pixels
only. The held-out loss is measured on the original frames and averaged over steps 900 to 1200:

| Pack | Size | Loss against lossless, seeds 0, 1, 2 | Mean | Standard error |
| --- | --- | --- | --- | --- |
| lossless (FFV1) | 54.9 MB | | | |
| 38 dB floor | 4.5 MB | +1.5%, +0.9%, +0.5% | +1.0% | 0.3 |
| 35 dB floor (default) | 3.2 MB | +1.3%, -0.6%, -0.1% | +0.2% | 0.6 |
| CRF 48, 30.7 dB at worst | 2.3 MB | +1.2%, +1.1%, 0.0% | +0.8% | 0.4 |

The default is within the 1.5% that M59 asks for, but these runs do not show that a floor helps
training. CRF 48 is within 1.5% too, no level can be told apart from lossless with three seeds (the
95% interval of the default's mean is -2.2% to +2.7%), and 38 dB scoring worse than 35 dB is noise.
So 35 dB is a cautious choice by size and packing time, and longer runs on a GPU have to show
whether a lower floor would do. Results: `benchmarks/results/m59_quality_floor.json` and
`m59_quality_training.json`.

## Resuming inside an epoch (M60)

`benchmarks/m60_resume.py` runs every step in a process of its own, as after a crash.

**Same batches.** On 8 episodes of SO-101 (2 cameras, 2-frame history, 4 workers, batches of 16)
a run is stopped after 60% of an epoch, and another process loads its state. The remaining
batches are the same as in an unbroken epoch, byte for byte, for all five shuffles, for a 70/30
mixture under "interleave" and "block", and for both of 2 ranks, which load the state of rank 0
("interleave", "block" and the interleaved mixture; `tests/test_resume.py` has the others).

**First batch.** Seconds from starting to iterate until the first batch, workers included, for a
fresh epoch and 90% into one (median of 3), and for planning alone on 12.5 million frames in
100,000 episodes, 95% into the epoch:

| Shuffle | SO-101, fresh | resumed | 12.5 M frames, fresh | resumed |
| --- | --- | --- | --- | --- |
| interleave | 1.7 s | 1.7 s | 0.0 s | 1.8 s |
| chunk | 2.2 s | 1.9 s | 0.0 s | 0.4 s |
| block | 2.3 s | 2.3 s | 0.0 s | 0.0 s |
| global | 2.3 s | 2.3 s | 0.6 s | 0.6 s |
| none (in order) | 1.7 s | 1.7 s | 0.0 s | 0.0 s |
| mixture, interleave | 5.6 s | 5.4 s | 0.0 s | 7.1 s |
| mixture, block | 6.0 s | 6.2 s | 0.0 s | 5.4 s |

Mixtures take longest on that size because whose turn it is follows from all the turns before.

**Same training.** `examples/train_diffusion.py` on 8 episodes of pusht, killed with SIGKILL a few
steps after a checkpoint and started again, has the loss of an unbroken run at each of its 45
steps: under "interleave" and "global" in one process, and under "interleave" in two processes
with torchrun. Results: `benchmarks/results/m60_resume.json`.

## Long episodes in bounded memory (M61)

`benchmarks/m61_long_episodes.py` on 4 cores and 16 GB, with the default settings (AV1 with a 35 dB
floor) unless it says FFV1. Every pack is a process of its own; the peak is the most memory it had
resident at once.

| Episode | Decoded | Peak | Time |
| --- | --- | --- | --- |
| LeRobot, 10 minutes, 4 cameras, 480x640 at 30 fps | 66.4 GB | 1.68 GB | 222 s |
| HDF5, 1 minute, 1 camera, 480x640 at 50 fps | 2.8 GB | 1.44 GB | 10 s |
| HDF5, 4 minutes, the same | 11.1 GB | 1.44 GB | 32 s |

Before, an episode was decoded into memory as a whole, so the first one needed 66 GB. FFV1 packs of
SO-101 (16 episodes) and ALOHA coffee (2) from episodes read whole and from windows have the same
fingerprint and the same shards, byte for byte. Against the version before M61, the mean of 4 packs
each, taken in turn, with the same shards in every case:

| Pack | Time | Before | CPU time | Peak | Before |
| --- | --- | --- | --- | --- | --- |
| SO-101, 16 episodes, FFV1 | 23.1 s | 24.7 s | 1.03x | 1.8 GB | 1.8 GB |
| SO-101, 16 episodes, AV1 | 23.9 s | 23.9 s | 1.00x | 1.7 GB | 1.8 GB |
| ALOHA coffee, 6 episodes, FFV1 | 102.7 s | 106.7 s | 1.01x | 3.3 GB | 9.2 GB |
| ALOHA coffee, 6 episodes, AV1 | 96.5 s | 94.2 s | 1.06x | 2.4 GB | 6.7 GB |
| pusht, 206 episodes, FFV1 | 13.5 s | 12.4 s | 1.00x | 0.2 GB | 0.3 GB |
| pusht, 206 episodes, AV1 | 25.2 s | 25.3 s | 0.98x | 0.3 GB | 0.4 GB |

ALOHA with AV1 takes about 2 s longer however many episodes there are: the 16 chunks per camera
that choose the CRF are decoded once for that and once more with the rest of the first episode.
Results: `benchmarks/results/m61_long_episodes.json`.

## Copying the video (M64)

`benchmarks/m64_copy_video.py` packs LeRobot datasets with `--copy-video` and with the default
settings, on a 4-core VM without a GPU. The files were in memory already, so the times leave out
reading them from a disk or the network.

| | SO-101, 50 episodes, 2 cameras | ALOHA coffee, 10 episodes, 4 cameras |
| --- | --- | --- |
| pack, copied | 1.3 s | 3.1 s |
| pack, encoded | 92 s | 249 s |
| size, copied | 85.9 MB | 309.7 MB |
| size, encoded | 11.4 MB | 25.7 MB |
| frames identical to the source, copied | 23,878 of 23,878 | 44,000 of 44,000 |
| worst frame, encoded | 36.7 dB | 35.0 dB |
| load, copied | 638 samples/s | 224 samples/s |
| load, encoded | 719 samples/s | 341 samples/s |
| load, LeRobot 0.7.1 streaming | 381 samples/s | 142 samples/s |
| load, LeRobot 0.7.1 map-style | 307 samples/s | 122 samples/s |

- Every frame of the copied packs decodes to the same planes as in the source.
- The loaders took turns, three times each; the rates are medians. All of them give uint8 images and
  a 16-step action chunk, with 4 workers and gripstream's default shuffle. LeRobot's map-style
  loader draws samples uniformly, its streaming loader from a pool of episodes.
- Copied video loads at 0.89x (SO-101) and 0.66x (ALOHA) the rate of encoded video, as there is more
  of it to decode.

Which datasets can be copied: we looked at the first video of 65 datasets on the Hugging Face Hub, a
sample of LeRobot's own and of the most downloaded ones by others. For 45 of them it can be copied,
nearly always AV1 with a keyframe every second frame. 18 have B-frames (12 of them are parts of one
H.265 dataset) and 2 have keyframes more than 4 s apart: those are encoded. Results:
`benchmarks/results/m64_copy_video.json`.
