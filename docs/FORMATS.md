# Source formats and export

Every reader turns its source into `gripstream.schema.Episode` objects, so `pack`, the loader and
the exporter never see source formats. `open_dataset(path)` (and every CLI command) detects the
format from the path; pass `fmt=` or `--format` to force one. Optional dependencies per format
are installed with the extra in brackets, for example `pip install 'gripstream[ros]'`.

| Format | `--format` | Extra | Episodes are |
|---|---|---|---|
| LeRobot v2.0, v2.1, v3.0 | `lerobot` | `lerobot` | LeRobot episodes |
| HDF5 (ALOHA, robomimic, mapping) | `hdf5` | `hdf5` | files or demo groups |
| Zarr replay buffer | `zarr` | `zarr` | slices between `meta/episode_ends` |
| ROS1 bag, ROS2 MCAP or SQLite | `ros` | `ros` | one recording each |
| RLDS (TFDS on disk) | `rlds` | `rlds` | one TFRecord record each |
| Folder of videos | `video` | `video` | one video, or one subfolder, each |

Low-dim streams are read bit-exact. Camera streams are decoded to `(T, H, W, 3)` uint8 RGB.
Depth images are read as `(T, H, W)` in their source dtype and point clouds as `(T, N, C)`
float32 (see [Depth and point clouds](guide/depth.md) for how each reader finds them).

## Zarr (diffusion-policy replay buffers)

Point at a `.zarr` folder or a `.zarr.zip` with `data/<key>` arrays and `meta/episode_ends`
(the layout `diffusion_policy`'s `ReplayBuffer` writes). zarr-python 2 and 3 both work.

- Every array under `data/` becomes a stream. 4-D arrays with 1, 3 or 4 channels are cameras
  (float images in [0, 1] or [0, 255] are converted to uint8); `action` is the action;
  names with `state`, `pos`, `joint`, `eef`, `gripper`, `keypoint` or `robot` are state.
- Replay buffers have no timestamps: `--fps` sets the rate (default 10, the Push-T rate).
- `--mapping` JSON picks and renames streams:

```json
{"fps": 10, "task": "push the T",
 "streams": {"action": {"key": "action", "kind": "action"},
             "observation.state": {"key": "state", "kind": "state"},
             "observation.images.top": {"key": "img", "kind": "camera"}}}
```

## ROS (ROS1 `.bag`, ROS2 `.mcap` and `.db3`, rosbag2 folders)

Built on `rosbags` (pure Python, no ROS install). Point at one recording, or at a folder of
recordings (one episode each). Message definitions come from the recording; older ROS2 bags
without them fall back to the Humble type store.

Without a mapping, topics become streams automatically:

- `sensor_msgs/Image` (rgb8, bgr8, rgba8, bgra8, mono8) and `sensor_msgs/CompressedImage`:
  cameras named `observation.images.<topic>`.
- `sensor_msgs/Image` with a depth encoding (16UC1, mono16, 32FC1): depth streams named
  `observation.depth.<topic>` without the image suffix and the word `depth`
  (`/camera/depth/image_rect_raw` becomes `observation.depth.camera`). 16-bit depth is
  millimetres and 32FC1 metres. The first `sensor_msgs/CameraInfo` in the image's namespace
  or its parent gives the intrinsics.
- `sensor_msgs/PointCloud2` with the same number of points in every message (organised
  clouds): `observation.points.<topic>`, x, y, z plus packed `rgb`/`rgba` as r, g, b in
  [0, 1]. Clouds whose size changes are skipped unless a mapping sets `num_points` (evenly
  resampled, or padded with NaN).
- `sensor_msgs/JointState`: `position`, plus `velocity` and `effort` when not empty.
- Any other message whose numeric fields have a fixed size (poses, twists, wrenches, IMU,
  `Float64MultiArray`): one flat float vector per message. Headers and covariance matrices
  are left out; `*MultiArray` uses `data` only.
- TF, markers, camera info, logs and strings are skipped.
- Topics with `action`, `cmd`, `command`, `target` or `goal` in their name are actions. A
  single action topic is named `action`, and a single `JointState` topic `observation.state`.

Each stream keeps its own timestamps (header stamp when non-zero, otherwise record time), in
seconds from the earliest message of the episode, so streams at different rates are kept as
recorded. The loader aligns them by time. A topic mapping picks, renames and slices topics
(`field` is a dotted path into the message):

```json
{"task": "open the drawer",
 "topics": {"observation.images.wrist": {"topic": "/wrist/image_raw/compressed", "kind": "camera"},
            "observation.state": {"topic": "/joint_states", "kind": "state", "field": "position"},
            "action": {"topic": "/arm/command", "kind": "action", "field": "data"}}}
```

ROS1 bags are often bz2-compressed, which makes reading CPU bound (about 47 s for the 500 MB
TUM bag below, against 1.6 s for the same data as MCAP).

## RLDS (Open X-Embodiment and other TFDS datasets)

Point at a TFDS folder holding `features.json`, `dataset_info.json` and TFRecord shards, or a
parent folder with `<name>/<version>/` inside. TensorFlow is not needed: TFRecord framing and
the `tf.train.Example` protobuf are parsed directly (checked against the reference protobuf
parser on real Open X-Embodiment data).

- `steps/observation/<image>` become cameras `observation.images.<image>`; other
  `steps/observation/*` are state, `steps/action` (or `action/*` dicts) are actions.
- 16-bit PNG image features, and image-shaped tensors or 1-channel images named like
  `depth`, become depth streams `observation.depth.<key>` (ManiSkill, NYU Franka Play and
  Stanford RoboCook in Open X-Embodiment). Tensors named like `point`, `pcd` or `cloud` with 3
  to 9 columns become `observation.points.<key>`.
- `reward` is `next.reward`, `is_terminal` is `next.done`; `is_first` and `is_last` are
  dropped. The first non-empty `language_instruction` is the episode task.
- `episode_metadata/*` scalars and strings go into `episode.metadata`.
- RLDS stores no timestamps: `--fps` sets the step rate (default 10; check the dataset card).
- `split=` picks the TFDS split (default `train`).

## Video folders

```
flat:        root/<episode>.mp4   (+ optional <episode>.npz and <episode>.txt)
per-episode: root/<episode>/<camera>.mp4   (+ optional data.npz and task.txt)
```

Frame times come from the container (`--fps` overrides them). A sidecar `.npz` holds one array
per stream, first axis time: `action` and `action.*` are actions, `state` and `observation.*`
are state (`state` is renamed `observation.state`). An optional `timestamps` array applies to
all sidecar arrays; without it they must have one row per frame of the first camera. The
`.txt` file is the task string.

## Export to LeRobot v3.0

```bash
gripstream export data/pusht_gsx --out data/pusht_lerobot          # from a packed dataset
gripstream export run1.mcap --out data/run1_lerobot --out-fps 15    # or straight from a source
```

```python
from gripstream.export import export_lerobot

export_lerobot(reader_or_gsx_dataset_or_episodes, "out", fps=None, codec="h264")
```

Writes `meta/info.json`, `meta/stats.json` (including per-channel image stats),
`meta/tasks.parquet`, `meta/episodes/`, `data/` and `videos/` in the layout LeRobot 0.4 and
later read. LeRobot needs one integer fps for all features, so each episode is put on the frame
grid of its anchor stream (first camera, else `action`, else the longest stream) and other
streams are sampled by zero-order hold. Streams already on that grid are copied unchanged. Odd
frame sizes are padded by one edge pixel (yuv420p needs even sizes). `--codec av1` matches
LeRobot's own default and is smaller; `h264` is faster to encode.

## Real-data checks

`benchmarks/formats_real_data.py` downloads public data and checks every reader and the
exporter; results in `benchmarks/results/formats_real_data.json`. Last run (4 cores, no GPU):

| Source | Data | Episodes | Packed | Low-dim | Camera PSNR min |
|---|---|---|---|---|---|
| Zarr | diffusion-policy Push-T replay buffer | 206 (30 packed) | 100.5 MB -> 1.3 MB | bit-exact | 36.7 dB |
| RLDS | Open X-Embodiment `utokyo_pr2_opening_fridge`, shard 0 | 14 | 100.3 MB -> 3.3 MB | bit-exact | 31.9 dB |
| ROS2 MCAP | TUM RGB-D `freiburg1_xyz` (640x480 RGB at 30 Hz, IMU) | 1 | 701.9 MB -> 5.0 MB | bit-exact | 30.9 dB |
| Video | `lerobot/pusht` v2.1 episode videos | 3 | 11.1 MB -> 122.9 KB | n/a | 39.4 dB |

- The ROS1 TUM bag and its MCAP conversion (`rosbags-convert`) read identically.
- The Zarr Push-T buffer has the same 206 episodes and 25,650 frames as `lerobot/pusht`.
- LeRobot export: 30 packed Push-T episodes exported to LeRobot v3.0 load with LeRobot 0.7.1's
  `LeRobotDataset`; actions are bit-exact and a sampled frame is 45.6 dB against the gsx copy.
