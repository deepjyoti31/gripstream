# Loading data

```python
from gripstream.loader import GsxTorchDataset, make_dataloader

ds = GsxTorchDataset("data/pusht_gsx", chunk_len=16, image_dtype="uint8")
loader = make_dataloader(ds, batch_size=64, num_workers=4)
for batch in loader:
    ...  # batch["observation.image"] uint8 (B, 3, H, W), batch["action"] (B, 16, D)
```

Without `image_dtype="uint8"`, images arrive as float32 in [0, 1]. The workers send uint8 either way,
and a background thread scales each batch after them, which still takes time and memory on the CPU:
when you train on a GPU, pass `device="cuda"` to `make_dataloader` to scale there, or take uint8 and
scale in the model.

Without PyTorch, `NumpyLoader` takes the same arguments as `make_dataloader` (same samplers,
spawn workers and prefetch) and yields dicts of numpy arrays, equal to the PyTorch batches for
the same indices. For JAX, ask for channels-last images and prefetch onto the device
(`pip install 'gripstream[jax]'`):

```python
from gripstream.loader import GsxFrameDataset, NumpyLoader
from gripstream.loader.jax import prefetch_to_device

ds = GsxFrameDataset("data/pusht_gsx", chunk_len=16, image_dtype="uint8", image_layout="hwc")
with NumpyLoader(ds, batch_size=64, num_workers=4) as loader:
    for epoch in range(10):
        loader.set_epoch(epoch)
        for batch in prefetch_to_device(loader, size=2):  # jax.Array, (B, H, W, 3) images
            params, loss = train_step(params, batch)
```

To train at a smaller size, pass `image_size=(224, 224)`: the loader reads a stored
[rendition](renditions.md) of that size when the dataset has one, else resizes full frames.

`normalize=True` scales state and action streams by the mean and std in `norm_stats.json`.
A mapping such as `normalize={"observation.state": "min_max", "observation.image":
"mean_std"}` picks LeRobot's modes per stream (cameras included, with their stats in
`norm_stats=`); see [Normalisation](deploy.md#normalisation). The same settings drive the
deploy-time `Preprocessor` that feeds the trained policy on the robot
([Running policies on the robot](deploy.md)).

For several GPUs (`torchrun`) and for decoding cameras on the GPU (NVDEC), see
[Multi-GPU and GPU decoding](multi-gpu.md).

## Choosing a profile and shuffle

The defaults suit small and large cameras: `pack` stores AV1 in chunks of 1 s (`--profile
balanced`), and `shuffle="interleave"` has every worker read many chunks side by side and draw each
sample from a random one. Every decoded frame is used, and a batch still mixes about as many
episodes as a global shuffle (6.3 against 7.0 of 8 on ALOHA, at 16x the speed). When to choose
something else:

- `shuffle="global"`: uniformly random samples, as LeRobot's loader gives. Fine for small images
  (pusht); with large cameras every sample decodes its way into a chunk, which
  `--profile random_access` (0.5 s chunks) makes about 5x cheaper than 4 s ones.
- `shuffle="chunk"`: each worker draws from a pool of short segments, which mixes less. With frames
  decoded on the GPU (`video_decode="device"`) "interleave" reads this way too.
- `--profile compact` (4 s chunks): the smallest H.264 and H.265 files.

## Frame history

`delta_timestamps={"observation.images.top": [-0.1, 0.0]}` gives every sample the frame before
its own too. The default shuffle then reads runs of several consecutive video chunks instead of
single ones, because each run has to decode the chunk before it once more. Runs are as long as
it takes to keep that under 20% of the frames: 5 chunks (5 s in a default pack) for a history of
up to one chunk, 10 for up to two. Frames stay in the shuffle for longer, but a batch still
draws from as many runs. `run_chunks=` of `make_dataloader` and `NumpyLoader` sets the length by
hand: 1 mixes most, more decodes least.

## Stopping and resuming

Every loader can stop inside an epoch and carry on from the next batch, with the batches an
unbroken run would have had, byte for byte. Save its state with your checkpoint:

```python
torch.save({"model": model.state_dict(), "loader": loader.state_dict()}, "run.pt")
```

and load it into a loader made the same way:

```python
loader.load_state_dict(torch.load("run.pt")["loader"])
for epoch in range(loader.epoch, epochs):
    loader.set_epoch(epoch)
    for batch in loader:  # the first pass has the rest of the epoch, the others are whole
        ...
```

- The state counts the batches your loop was given, not the ones workers had ready for it. It is
  small and holds only numbers and strings, so it can go into a JSON file too.
- The batches before the saved one are planned again but not read. That takes no time worth
  mentioning on most datasets, about 2 s on 12.5 million frames and 5 to 7 s on a mixture of that
  size.
- Loading refuses a loader that would give other batches, and says what differs: the dataset or
  the episodes chosen from it, the seed, batch size, shuffle settings or number of ranks. The
  number of workers has to be the same too with `shuffle="interleave"` and `"chunk"`, where it
  decides the order.
- What a sample holds is up to you: a loader with other `streams` or another `image_size` carries
  on at the same place.
- Save the random state of your training step as well (`torch.get_rng_state()`), if it draws noise.
  The loaders leave torch's global generator alone.
- With JAX, save `state_dict()` of the iterator `prefetch_to_device` returns: it leaves out the
  batches still on their way to the device. Load it into the loader.

The [training examples](training.md) do all this with `--resume-every`.

## Mixing datasets

`MixtureDataset` trains on several packed datasets at once. Each source keeps its own settings, so
`normalize=True` normalises its samples with its own stats. Keys are renamed per source (`None`
drops a key, `*` wildcards work), cameras are resized to one size, state and action are zero-padded
to the widest source with a `<key>_mask`, keys a source lacks are zero-filled with `<key>_present`
False, and every sample carries `dataset_index`. Images are in one range: if a source gives a camera
as float, the uint8 frames of the others are scaled to [0, 1] too. The sampler keeps the weights
exact over an epoch (smooth weighted round-robin); small sources repeat, large ones are subsampled.
Mixtures load about as fast as one dataset: the default shuffle reads video chunks of every source
side by side in each worker, so use the loaders below rather than a plain `DataLoader` with a
`MixtureSampler`, whose workers decode the same chunks again.

```python
from gripstream.loader import GsxFrameDataset, MixtureDataset, NumpyLoader

kw = dict(chunk_len=16, image_dtype="uint8", normalize=True)
mix = MixtureDataset(
    [GsxFrameDataset("data/pusht_gsx", **kw), GsxFrameDataset("data/aloha_gsx", **kw)],
    weights=[0.7, 0.3],
    key_maps=[{}, {"observation.images.top": "observation.image"}],
    image_size=(96, 96),
)
loader = NumpyLoader(mix, batch_size=64)  # PyTorch: make_dataloader(TorchMixtureDataset(...))
```

## Remote datasets

Every loader also opens a packed dataset by URL (`https://`, `s3://`, `gs://`; needs
`pip install 'gripstream[remote]'`, plus `s3fs` or `gcsfs` for buckets, see
[Object storage](object-storage.md) for pushing them there), or from the Hugging Face Hub as
`hf://datasets/<namespace>/<name>` (see [Sharing on the Hub](hub.md)). Shards are
read with range requests in 4 MB blocks, a couple of blocks ahead, into a sparse on-disk cache
(`~/.cache/gripstream` or `$GRIPSTREAM_CACHE`) that all workers share. With a warm cache the
loader runs at local speed (within 6 percent on pusht and ALOHA). The cache is dropped when
the remote `manifest.json` changes.

```python
ds = GsxTorchDataset(
    "s3://my-bucket/pusht_gsx",
    chunk_len=16,
    cache_dir="/nvme/gsx-cache",
    storage_options={"anon": False},
)
ds.ds.store.warm()  # optional: fetch every shard up front
```

## Language instructions

Vision-language-action policies (SmolVLA, pi0, OpenVLA, Octo) condition every sample on a text
instruction. `language=` builds one per sample from the episode's task and the caption and
timed steps that `gripstream label` writes to `labels.json`:

```python
from gripstream.loader import GsxTorchDataset, LanguageConfig

ds = GsxTorchDataset(
    "data/so101_gsx",
    chunk_len=50,
    language=LanguageConfig(
        instruction=[
            "{task}",
            "{step}",
        ],  # templates: task, caption, step, prev_step, next_step, steps
        weights=[0.5, 0.5],  # draw per sample; without weights the first that applies wins
        imperative=True,  # "grasps the brick" -> "grasp the brick"
    ),
)
item = ds[0]
item["language"], item["subtask"], item["subtask_index"], item["subtask_progress"]
```

A template applies to a sample when all of its fields are non-empty there, so
`["step", "task"]` gives the current step where the episode has labels and the task elsewhere.
`step` is the label of the step whose time span holds the sample's timestamp. Draws are a hash
of the seed, episode and frame: the same in every epoch and worker. `paraphrases=` maps an
instruction to other wordings drawn with it. With `tokenizer=` (a Hugging Face tokenizer or any
callable) each sample also gets `language_tokens` and `language_mask`, and with `embed=` (a
callable or a dict) `language_embedding`; both are computed once, for every instruction the
dataset can produce, when the dataset is built.

For LeRobot policies, `LeRobotAdapter.dataloader(cfg, language=...)` puts the instruction in
`task` (what SmolVLA and pi0 read) and keeps the original in `dataset_task`. Mixtures pass the
text through (`""` for sources without it). Check what the loader will produce before
training:

```bash
gripstream instructions data/so101_gsx -i step -i task --imperative -e 0
```
