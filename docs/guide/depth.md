# Depth and point clouds

gripstream keeps depth images and point clouds as their own stream kinds: `depth` streams
hold one `(H, W)` image per sample, `points` streams one `(N, C)` cloud (x, y, z first, then
optional r, g, b in [0, 1]). Both pack, load, mix, review and quality-check like the other
streams.

## Reading depth from sources

| Source | Depth streams | Point clouds | Intrinsics |
|---|---|---|---|
| ROS1 bag, ROS2 MCAP or db3 | `sensor_msgs/Image` with 16UC1, mono16 or 32FC1 | `sensor_msgs/PointCloud2` of fixed size (or `num_points` in a mapping) | first `CameraInfo` in the image's namespace or its parent |
| RLDS | 16-bit PNG image features; tensors or 1-channel images named like `depth` | tensors named like `point`, `pcd`, `cloud` | none: pass them to `PointCloudSpec` |
| HDF5 (robomimic, ALOHA, mapping) | datasets named like `depth`, shaped `(T, H, W)` or `(T, H, W, 1)` | float datasets named like `point`, `pcd`, `cloud`, shaped `(T, N, 3..9)` | none |
| Zarr replay buffer | arrays named like `depth` | arrays named like `point` or `cloud` | none |

Depth streams are named `observation.depth.<name>` and point clouds
`observation.points.<name>`. Mappings (`--mapping`) can also set `"kind": "depth"` or
`"kind": "points"`.

### Intrinsics

Every episode keeps the intrinsics it came with, so one dataset can hold episodes of several
cameras. `pack` reads them for each recording, and `--append`, live recording, `merge` and the
other [dataset tools](dataset-tools.md) keep them. Point clouds, exports and `gripstream play` use
those of the episode at hand; in Python, `GsxDataset.intrinsics(ep, name)` returns them. An episode
whose source has none keeps none: it does not pass for the camera of the other episodes.

Versions up to 0.5.1 kept the intrinsics of a dataset's first episode only. In a dataset that they
merged, appended to or packed from several cameras, the point clouds of the other cameras' episodes
are wrong, and stay so: the dataset does not have the intrinsics they need. Make it again from its
sources; merging encodes nothing again.

### Units

Every depth stream has a unit, the metres per value as read, stored in the manifest as
`depth_unit`. ROS readers set it from the encoding (16-bit is millimetres, 32FC1 metres).
Elsewhere integers are taken as millimetres and floats are guessed from their values: a
median above 30 means millimetres (Stanford RoboCook stores float millimetres), else metres.
Override it with `--depth-unit` (or `PackOptions(depth_unit=...)`) when the guess is wrong.

A dataset has one unit per depth stream. `--append` and `merge` refuse episodes in another one;
keep those in a dataset of their own and train on both with `MixtureDataset`, which returns metres
for each.

## Packing

Depth is packed as 16-bit FFV1 frames, lossless and every frame a keyframe, so a random read
decodes one frame (about 1 ms at 128x128, 4 ms at 640x480). How values become 16-bit samples
depends on the data, chunk by chunk:

- integer depth in 0..65535 (RealSense, Kinect and most RGB-D cameras) is stored as is;
- float depth is stored through a value table when a chunk has at most 65535 distinct values:
  each pixel becomes its position in the sorted list of the chunk's values. This is
  bit-exact. Depth computed from disparity (Kinect, structured light, stereo) takes only a few
  hundred distinct values, so it also compresses better than the values themselves;
- continuous float depth (more than 65535 distinct values in a chunk, for example after
  resizing) is stored in steps: the coarsest of 1 cm, 1 mm, 0.5 mm, 0.25 mm, 0.2 mm, 0.125 mm
  and 0.1 mm that reproduces the first frames exactly, else 1 mm. The error is at most half a
  step and the worst error is recorded in the shard footer. `--depth-resolution 0.0005`
  forces a step in metres for all float depth;
- integer depth outside 0..65535 uses value tables when it can, else byte-shuffled zstd.

`--depth-codec zstd` stores every depth stream with byte-shuffled zstd instead (bit-exact,
larger, about the same read speed). Point cloud streams are always byte-shuffled zstd.

```bash
gripstream pack fr1_xyz.bag data/tum_gsx
gripstream pack sim.zarr data/sim_gsx --depth-unit 1.0            # float depth in metres
gripstream pack run1.mcap data/run1_gsx --depth-resolution 0.001  # 1 mm steps
```

## Loading

The loaders return depth as float32 metres with invalid pixels set to 0, `(1, H, W)` with the
default `image_layout="chw"` or `(H, W, 1)` with `"hwc"`. Point cloud streams come out as
stored, `(N, C)` float32.

`point_clouds=` builds a fixed-size cloud per sample from a depth stream, the way
DP3-style policies consume them:

```python
from gripstream.depth import PointCloudSpec
from gripstream.loader import GsxTorchDataset, make_dataloader

ds = GsxTorchDataset(
    "data/tum_gsx",
    chunk_len=16,
    point_clouds={
        "observation.pointcloud": PointCloudSpec(
            "observation.depth.camera",
            num_points=1024,
            rgb="observation.images.camera_rgb",  # registered colour camera: 6 channels
            transform=camera_to_base,  # 4x4, optional
            bounds=((-0.5, -0.5, 0.0), (0.5, 0.5, 1.2)),  # crop after the transform
            sampling="fps",  # or "random", "uniform"
        )
    },
)
loader = make_dataloader(ds, batch_size=64, num_workers=4)
# batch["observation.pointcloud"] (B, 1024, 6), batch["observation.pointcloud_valid"] (B, 1024)
```

- Each cloud is built with the [intrinsics](#intrinsics) of its episode (from ROS `CameraInfo`);
  pass `intrinsics=(fx, fy, cx, cy)`, for all episodes, when the source has none. If only some of
  the episodes have none, the loader names them: pass `intrinsics=` or leave them out with
  `episodes=`. Intrinsics are scaled if the depth image is a different size from the one they were
  measured for.
- A cloud with fewer valid points than `num_points` repeats points to fill up;
  `<name>_valid` is False for the repeats.
- Sampling is seeded by `(seed, sample index)`, so a sample is the same every epoch.
  Farthest-point sampling (`"fps"`) first draws `presample` points at random (8192 by
  default) and takes about 13 ms for 1024 points on one core; `"uniform"` (evenly spaced
  over the valid pixels) is nearly free.
- With the depth stream in `delta_timestamps`, clouds gain a time axis and `<name>_is_pad`.

`MixtureDataset` resizes depth keys with nearest-neighbour sampling when `image_size` is set,
so invalid pixels never blend into valid ones.

## Review and quality checks

The review dashboard shows depth streams next to the cameras, coloured with the Turbo colour
map between the 1st and 99th percentile of the episode (near is blue, far is red, invalid
black), with the range in metres under the video.

`gripstream check` adds `depth_dropout`: a run of at least `blank_min_frames` frames in which
fewer than 20% of pixels (`depth_min_valid`) are valid, for example a sensor that lost sync.
The metric `depth_valid_frac.<stream>` is the episode's mean valid fraction.

## Export

The LeRobot exporter leaves depth and point cloud streams out (LeRobot datasets have no depth
feature) and prints which streams it skipped.

## Real-data check

`benchmarks/m19_depth_real.py` packs real depth both ways and checks the round trip and the
point clouds; see [Benchmarks](../benchmarks.md#depth-and-point-clouds-m19).
