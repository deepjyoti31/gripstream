# Training-resolution renditions

Policies usually train on images much smaller than the camera's: 224x224 or 96x96 against
480x640. A loader that decodes full frames and then shrinks them spends most of its time on
pixels it throws away. A rendition is a copy of every camera and depth stream stored at the
training size, so the loader decodes small frames instead.

```bash
gripstream pack lerobot/aloha_static_coffee -o data/coffee --profile random_access --rendition 224x224
gripstream rendition add data/pusht_gsx 96x96            # or add one to a packed dataset
gripstream rendition list data/coffee
gripstream rendition drop data/coffee 224x224
```

Sizes are height x width, like the array shape. `--rendition-mode` (or `--mode` for
`rendition add`) fits frames of another aspect ratio:

| Mode | What it does |
|---|---|
| `stretch` (default) | resize to the size, changing the aspect ratio |
| `pad` | resize to fit inside, pad the rest with black (0 or NaN for depth) |
| `crop` | resize to cover, keep the centre |

Cameras are resized with an area filter (the average of the source pixels each output pixel
covers) and depth with nearest-neighbour, so invalid depth never blends into valid depth.

## Loading at a size

```python
from gripstream.loader import GsxTorchDataset

ds = GsxTorchDataset("data/coffee", chunk_len=16, image_dtype="uint8", image_size=(224, 224))
```

`image_size` (and `resize_mode`) apply to every camera and depth stream. When the dataset has
a rendition of that size and mode, the loader reads it; otherwise it decodes full frames and
resizes them with the same filters, so a model sees the same kind of input either way (the
stored copy differs only by the video codec's own loss). `use_renditions=False` always
resizes, for comparisons. `LeRobotAdapter(root, image_size=...)` reports the smaller camera
shapes to the policy. Point clouds are always built from full-resolution depth.

`gripstream bench data/coffee --image-size 224x224 --shuffle global` measures the loader at a
size (`--no-renditions` for the resize path).

## What it costs

`rendition add` copies the full-resolution chunks unchanged and appends the new ones to each
shard, so stream hashes and the dataset fingerprint stay the same; each rendition gets its own
hash (`gripstream verify` checks them). `subset` and `split` copy renditions with their
episodes, and `merge` keeps the renditions every input has. `pack --append` adds them to new
episodes too.

Numbers on `lerobot/aloha_static_coffee` are in [Benchmarks](../benchmarks.md#training-resolution-renditions-m20).
