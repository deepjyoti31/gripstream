# Running policies on the robot

A policy only works when its inputs at run time look like the samples it was trained on:
the same camera size and resize filter, channel layout and dtype, normalisation stats,
number of past observation steps, and language tokens; and its outputs need the inverse
normalisation and the same chunk handling. `gripstream.deploy.Preprocessor` records all of
that from the training loader's settings and applies it to live observations, one control
step at a time. It needs NumPy only, so it runs on a Jetson or any robot computer without
PyTorch.

## Build it from the training settings

Pass the dataset and the same keyword arguments the training loader got:

```python
from gripstream.deploy import Preprocessor

delta = {
    "observation.image": [-0.1, 0.0],  # 2 observation steps
    "observation.state": [-0.1, 0.0],
    "action": [i / 10 for i in range(-1, 15)],  # 16-step chunk from step -1
}
pre = Preprocessor.from_dataset(
    "data/pusht_gsx",
    delta_timestamps=delta,
    normalize={"observation.state": "min_max", "action": "min_max"},
    n_action_steps=8,  # run 8 actions per query
)
pre.save("checkpoints/run1")  # checkpoints/run1/preprocessor.json
```

`Preprocessor.from_loader(dataset)` does the same from a `GsxFrameDataset` or
`GsxTorchDataset` you already built. `examples/train_diffusion.py` and
`examples/train_act.py` write `<checkpoint>.preprocessor.json` next to the checkpoint when
given `--save`.

The JSON file holds everything: stream shapes, observation offsets, image size and resize
mode, dtype and layout, normalisation modes with their stats, the action chunk layout and
the language token table. The dataset is not needed on the robot.

## Use it in the control loop

```python
pre = Preprocessor.load("checkpoints/run1")  # NumPy only


def policy_fn(batch):  # inputs with a batch axis of 1
    return session.run(None, batch)[0]  # ONNX Runtime, TensorRT, torch, ...


pre.reset()  # at the start of every episode
while running:
    obs = {
        "observation.image": camera.read(),  # (H, W, 3) uint8 RGB, any size
        "observation.state": robot.joints(),  # raw units
    }
    action = pre.act(obs, policy_fn)  # robot units
    robot.command(action)
```

`act()` records the observation, calls the policy when a new chunk is due, un-normalises it
and returns this step's action. To drive the policy yourself use `prepare(obs)`, which returns
the inputs as one training sample (`observation.image` of shape `(2, 3, 96, 96)`,
`observation.image_is_pad`, ...), and `postprocess(chunk)` for the actions.

- **Cameras** are `(H, W, C)` uint8 RGB at any resolution; they are resized to the training
  `image_size` with the same area filter as packing (`resize_mode` stretch, pad or crop).
  Depth images come in sensor units (or float metres) and are converted to metres.
- **History**: streams with offsets in `delta_timestamps` are stacked from past
  observations, with `<stream>_is_pad` marking steps before the episode started (repeating
  the first observation, as training does). Offsets after the current step are not allowed
  for observations.
- **Time** is `steps / fps` unless `prepare(obs, timestamp=...)` gives it. Sensors on their
  own clock can be added one by one with `pre.add(stream, value, t)`; each input then uses
  its latest sample. Training picks the nearest sample, which for a stream slower than the
  anchor can be up to half its period later.
- **Language**: `prepare(obs, instruction="pick up the cup")` adds the instruction, its
  tokens and mask (from the table built at training time) or its embedding. For an
  instruction not seen in training, set `pre.tokenizer` to the training tokenizer.
- **Actions**: `ActionQueue` runs `n_action_steps` actions from each chunk, skipping the
  chunk's past steps (`start`), or blends overlapping chunks with ACT's temporal ensembling
  (`chunk_mode="ensemble"`, weights `exp(-coeff * k)`).

## Output formats

Inputs are C-contiguous NumPy arrays with fixed shapes. `Preprocessor.batched(item)` adds the
batch axis, `Preprocessor.as_torch(item, device)` gives tensors, and `pre.input_spec()` lists
every input's shape and dtype for building an ONNX or TensorRT engine.

## Normalisation

Loaders and the preprocessor share `gripstream.normalize`. `normalize=True` scales state and
action streams by mean and std from `norm_stats.json`; a mapping picks a mode per stream,
with LeRobot's names and formulas:

| Mode | Forward | Stats |
| --- | --- | --- |
| `mean_std` | `(x - mean) / (std + 1e-8)` | mean, std |
| `min_max` | `2 (x - min) / (max - min) - 1` | min, max |
| `quantiles` | `2 (x - p01) / (p99 - p01) - 1` | p01, p99 (LeRobot q01, q99) |
| `identity` | unchanged | |

Cameras can be normalised too (per channel, after scaling to [0, 1]) when their stats are
given in `norm_stats=`. `norm_stats` also replaces the dataset's stats for any stream, for
example with the stats a pretrained policy was trained with.

## Speed on the robot

`resize_backend` picks the camera resize filter: `"pyav"` (swscale's area filter, what
packing and the loaders use), `"opencv"` (INTER_AREA, within about 70 dB PSNR of it, often
faster on ARM) or `"numpy"` (no extra dependency, within about 60 dB, slower). `"auto"`
takes the first one installed in that order. `threads=3` converts cameras in parallel, which
helps with OpenCV (it releases the GIL).

`benchmarks/deploy_check.py` times one step on the machine it runs on (three 480x640
cameras to 224x224 by default, or your own `--spec preprocessor.json`) for every installed
backend and writes `deploy_check.json`; the M33 target is at most 5 ms per step on a Jetson
Xavier NX.

## Checking it reproduces training

`replay_inputs(pre, episode)` feeds a recorded episode through the preprocessor step by step
and returns the inputs at every frame, to compare with the loader's samples.
`benchmarks/m33_deploy_replay.py` does this on real datasets, and
`benchmarks/m33_pusht_sim.py` runs a diffusion policy closed-loop in the PushT simulator
through the preprocessor and through LeRobot's own preprocessing; see
[Benchmarks](../benchmarks.md#deploy-time-preprocessing-m33).
