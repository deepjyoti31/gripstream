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
