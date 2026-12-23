# Quick start

```bash
gripstream inspect lerobot/pusht                  # Hub repo id or local folder, LeRobot or HDF5
gripstream pack lerobot/pusht --out data/pusht_gsx
gripstream info data/pusht_gsx
gripstream verify data/pusht_gsx
gripstream bench data/pusht_gsx --shuffle interleave
gripstream check data/pusht_gsx                   # quality flags -> data/pusht_gsx/quality.json
gripstream export data/pusht_gsx --out data/pusht_lerobot   # back to LeRobot v3.0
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

Details, topic and key mappings, and real-data checks: [Source formats](../FORMATS.md).


Next: [load the packed data](loading.md) in a training loop, [review it](review.md), or [check its quality](quality.md).
