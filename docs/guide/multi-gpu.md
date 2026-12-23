# Multi-GPU training and GPU decoding

## Several GPUs with torchrun

Start one process per GPU with `torchrun`. The loaders read the rank and world size from
`torch.distributed` (or from the environment variables torchrun sets), so each process gets
its own share of the samples without any extra argument:

```python
import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from gripstream.loader import (
    GsxTorchDataset,
    destroy_distributed,
    init_distributed,
    make_dataloader,
    set_epoch,
)

info = init_distributed()  # NCCL on GPUs, gloo on CPU; no-op in a single process
device = f"cuda:{info.local_rank}"
ds = GsxTorchDataset("data/aloha_gsx", chunk_len=50, image_dtype="uint8")
loader = make_dataloader(ds, batch_size=8, num_workers=4, device=device)
model = DDP(policy.to(device), device_ids=[info.local_rank])

for epoch in range(epochs):
    set_epoch(loader, epoch)  # same new order on every rank
    for batch in loader:  # already on `device`
        ...
destroy_distributed()
```

```bash
torchrun --nproc-per-node 8 train.py              # one machine, 8 GPUs
torchrun --nnodes 2 --nproc-per-node 8 --rdzv-backend c10d --rdzv-endpoint host0:29500 train.py
```

What the split guarantees, for every shuffle (`interleave`, `block`, `chunk`, `global`, `None`):

- Every rank yields the same number of batches. DDP hangs if one rank runs out of batches
  while the others wait for its gradients, so this matters more than it looks.
- No sample goes to two ranks in one epoch, and `set_epoch` gives every rank the same new
  order.
- With `drop_last=False` every sample is used exactly once per epoch: the last, partial round
  of batches is split as evenly as possible across ranks (the chunk sampler splits a few of
  its last batches in two instead). Only when that round has fewer samples than there are
  ranks are a few samples repeated, at most one per rank. With `drop_last=True` (the
  default) fewer than `ranks x batch_size` samples are skipped per epoch, a different few
  each time.
- `interleave` and `chunk` split whole episodes, balanced by frame count, so each rank decodes
  only its own video chunks. It needs at least one episode per rank.

`batch_size` is per process. Pass `num_replicas=1` to give every process the whole dataset
(for example for evaluation on rank 0 only), or `num_replicas` and `rank` yourself in other
launchers. With JAX on several hosts, pass `num_replicas=jax.process_count()` and
`rank=jax.process_index()` to `NumpyLoader`.

To [stop and resume](loading.md#stopping-and-resuming) inside an epoch, save the loader's
`state_dict()` on rank 0 and load it on every rank: all of them are at the same batch. The number
of ranks has to stay the same.

The training examples run the same way:

```bash
torchrun --nproc-per-node 4 examples/train_diffusion.py --data gsx:data/pusht_gsx
```

## Decoding cameras on the GPU

With large or many cameras, H.264 decoding in the loader workers can use more CPU than a
multi-GPU machine has to spare. `video_decode="device"` moves it to the GPU's video decoder
(NVDEC): the workers only read low-dim data and return frame references, and the training
process decodes the referenced chunks on the GPU, converts them to RGB there and keeps them in
a cache in GPU memory. Images arrive as CUDA tensors and never cross the PCIe bus as pixels.

```python
ds = GsxTorchDataset("data/aloha_gsx", chunk_len=50, image_dtype="uint8", video_decode="device")
loader = make_dataloader(ds, batch_size=8, shuffle="chunk", num_workers=2, device="cuda")
for batch in loader:
    batch["observation.images.top"]  # uint8 (8, 3, 480, 640), on the GPU
```

- `device=` makes `make_dataloader` return a `DeviceLoader`: a background thread decodes and
  moves the next batches while the current step trains (`device_prefetch`, default 2), with
  `decode_threads` chunks decoded at once (default 2).
- `device_cache_bytes` (default 1 GiB, per process) bounds the decoded-frame cache in GPU
  memory. With `shuffle="chunk"` it also sets how many GOPs the sampler mixes at once.
- Images match the CPU path to within YUV to RGB rounding (PSNR above 45 dB, at most 3 levels
  apart; lossless FFV1 streams are identical). Low-dim values are unchanged.
- `image_size=` works the same way: a stored [rendition](renditions.md) of that size is
  decoded on the GPU when the dataset has one, else full frames are decoded and resized on the
  GPU with the workers' filter (area average when shrinking). Depth streams and point clouds
  are still read in the workers.
- Needs PyAV 19.1 or newer (`pip install -U av`): its wheels include FFmpeg's CUDA decoder,
  so nothing else has to be installed, and an NVIDIA driver. H.264 decodes on every NVDEC
  GPU, AV1 only where NVIDIA's decoder supports it (recent GPUs). FFV1, frames below NVDEC's
  minimum size and anything the GPU refuses fall back to software decoding in the training
  process, with a warning;
  `loader.decoder.hw_fallbacks` says which streams and why.
- On a CPU device the same path runs with software decoding. That is useful for tests, but
  slower than decoding in workers, so keep `video_decode="worker"` (the default) without a
  GPU. `MixtureDataset` sources must decode in workers.

`DeviceLoader(loader, dataset, device)` wraps any loader, including `NumpyLoader`, if you
build the loader yourself; `DeviceFrameDecoder` is the decoder on its own.

## Checking a GPU machine

`benchmarks/gpu_check.py` checks a machine with NVIDIA GPUs in one command: GPU decoding
against CPU decoding, loader throughput with CPU workers and with GPU decoding, and with two or
more GPUs a two-epoch DDP run that must see every sample exactly once per epoch with the
weights in sync. It writes `gpu_check.json`.

```bash
uv sync --extra video --extra compress --extra torch
uv run python benchmarks/gpu_check.py                       # synthetic 4-camera 480x640 data
uv run python benchmarks/gpu_check.py --data data/aloha_gsx # or a packed dataset
```

The GPU path is tested in CI with a CPU stand-in for NVDEC (everything except the hardware
decode call itself) and a two-process `torchrun` run on the gloo backend; the NVDEC call and
NCCL are exercised by this script and by the `cuda` tests in `tests/test_device_decode.py`,
which run when a GPU is present.
