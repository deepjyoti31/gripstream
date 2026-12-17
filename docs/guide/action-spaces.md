# Shared action spaces across robots

Datasets from different robots record different things: ALOHA logs 14 joint angles in
radians, SO-101 logs 6 motor positions in degrees, robomimic logs the end-effector position
and quaternion and scaled delta actions, a Franka RLDS dataset logs a 4x4 end-effector matrix.
To train one policy on all of them, `gripstream.spaces` converts each dataset's state and
action columns into one shared layout, with masks for what each robot lacks and per-robot
normalisation, and feeds them to `MixtureDataset`.

## Layouts

```python
from gripstream.spaces import Layout

ee = Layout.ee(arms=2, rotation="rot6d", gripper=True, joints=7)
# arm0.pos (3) arm0.rot (6) arm0.gripper (1) arm0.joints (7) arm1.pos ... : 34 values
joints = Layout.joints(arms=1, dof=7)
```

| Component | Size | Meaning |
| --- | --- | --- |
| `arm<k>.pos` | 3 | end-effector position, metres, in the dataset's base or world frame |
| `arm<k>.rot` | by format | end-effector orientation |
| `arm<k>.gripper` | 1 | gripper opening, in the dataset's own units |
| `arm<k>.joints` | n | joint positions, padded to the layout's width |
| `base.vel` | 3 | mobile base velocity (vx, vy, yaw rate) |

Rotation formats: `quat_xyzw`, `quat_wxyz`, `euler_xyz` (roll, pitch, yaw about fixed axes,
as URDF's `rpy`), `axis_angle`, `rot6d` (the first two matrix columns, continuous, a good
choice for learning) and `matrix`. `gripstream.spaces.convert(x, src, dst)` converts between
them.

## Mapping a dataset

A `SpaceMapping` names, for each component a dataset fills, where its values come from:

```python
from gripstream.spaces import SpaceMapping
import math

fk = {
    "type": "fk",
    "stream": "observation.state",
    "columns": [0, 1, 2, 3, 4],
    "chain": "so101",
    "scale": math.pi / 180,
}  # SO-101 logs degrees
so101 = SpaceMapping(
    ee,
    state={
        "arm0.pos": {**fk, "part": "pos"},
        "arm0.rot": {**fk, "part": "rot"},
        "arm0.gripper": {"type": "copy", "stream": "observation.state", "columns": [5]},
        "arm0.joints": {
            "type": "copy",
            "stream": "observation.state",
            "columns": [0, 1, 2, 3, 4],
            "scale": math.pi / 180,
        },
    },
    action={...},  # the same for the action stream
    name="so101",
)
```

Source types:

- `copy`: `x * scale + offset` of the columns (positions, grippers, joints, velocities).
- `rotation`: columns holding a rotation in `format` (after `scale` and `offset`, for scaled
  axis-angle actions), converted to the layout's format.
- `fk`: joint columns through a kinematic chain (`part` "pos" or "rot"); `base` adds a 4x4
  transform in front. Built-in chains: `so101` (TheRobotStudio's URDF), `aloha_left` and
  `aloha_right` (gym-aloha's ViperX 300 MuJoCo model, in the ALOHA world frame). Others load
  with `Chain.from_urdf(path, base_link, tip_link)` or `Chain.from_mjcf(path, tip_body)`
  and go in as `chain.to_dict()`.
- `pose_matrix`: a 4x4 (or 3x4) homogeneous matrix, row- or column-major (`order="col"` for
  libfranka's `O_T_EE`).

`action_kind` says what the action columns are: `"absolute"` targets, or `"delta"` steps
from the current state (positions and joints add, rotations compose as `R_delta @ R_state`,
as robosuite's OSC controller does; grippers stay absolute). It can differ per component.
Mappings save to JSON (`mapping.save(path)`), so a dataset's mapping can live next to it.

`mapping.to_source("state", shared)` inverts copies and rotations. From the mapping's float64
vectors every mapped column comes back bit-exact (a quaternion may come back as the same
rotation with the other sign, since conversions give `w >= 0`). Samples store float32, which
can lose the last bit of scaled or converted columns.

## Training on several robots

```python
from gripstream.loader import GsxFrameDataset, MixtureDataset, NumpyLoader
from gripstream.spaces import SharedSpaceDataset


def shared(root, mapping, camera):
    src = GsxFrameDataset(
        root,
        streams=[*mapping.streams, camera],
        chunk_len=16,
        delta_timestamps={"observation.state": [-0.1, 0.0]},
    )
    return SharedSpaceDataset(
        src,
        mapping,
        action_mode="relative",
        normalize="mean_std",
        rename={camera: "observation.image"},
    )


mix = MixtureDataset(
    [
        shared("data/aloha_gsx", aloha, "observation.images.top"),
        shared("data/so101_gsx", so101, "observation.images.up"),
    ],
    weights=[0.5, 0.5],
    image_size=(224, 224),
)
```

Each sample holds `observation.state` and `action` in the layout, `observation.state_mask`
and `action_mask` (the dimensions this robot fills; others are 0), the pad masks, the renamed
cameras and `robot`. Mask the loss with `action_mask`.

- `action_mode`: `"absolute"`, `"relative"` (each chunk step relative to the current state)
  or `"delta"` (each step relative to the one before). Delta source actions are composed
  onto the state at their own step.
- `normalize`: a mode of `gripstream.normalize`, with statistics each dataset computes over
  its own episodes in the layout and action mode, so every robot is normalised by its own
  data. `dataset.norm_stats` holds them for un-normalising predictions per `dataset_index`.
- The source loader must not normalise the mapped streams itself.

`benchmarks/m36_action_spaces.py` checks the conversions on ALOHA, SO-101, robomimic and a
Franka RLDS dataset; see [Benchmarks](../benchmarks.md#shared-action-spaces-m36).
