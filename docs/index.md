# gripstream

**Turn robot learning datasets into compact shards and stream them fast into training.**

gripstream reads LeRobot, HDF5, Zarr, ROS bag, RLDS and video datasets, packs them into small `.gsx`
files, and feeds them to PyTorch or JAX. Everything runs on your own machines, without an account.

```bash
pip install "gripstream[lerobot,video,compress,torch]"
gripstream pack lerobot/pusht --out pusht_gsx      # a Hugging Face dataset, or a local folder
```

```python
from gripstream.loader import GsxTorchDataset, make_dataloader

if __name__ == "__main__":  # the loader's workers are separate processes
    dataset = GsxTorchDataset("pusht_gsx", chunk_len=16)
    loader = make_dataloader(dataset, batch_size=64, num_workers=4)
    for batch in loader:
        images = batch["observation.image"]  # (64, 3, 96, 96), float32 in [0, 1]
        actions = batch["action"]  # (64, 16, 2): the next 16 actions
```

## Install

`pip install gripstream` alone gives only the small core. Add the extras you need in brackets:

| For | Extras |
| --- | --- |
| Reading datasets | `lerobot`, `hdf5`, `zarr`, `ros`, `rlds`, `video` |
| Packing and loading `.gsx` files | `video`, `compress` |
| Training | `torch`, `jax`, `vla` |
| Remote datasets | `remote`, `hub` (Hugging Face), `s3`, `gcs`, `azure`, `cloud` (all three) |
| Labelling, search, masks, blurring | `label`, `embed`, `masks`, `blur` |
| Everything except JAX | `all` |

It needs Python 3.10 or newer. Every [GitHub release](https://github.com/deepjyoti31/gripstream/releases) has the package as well, for
machines without internet access.

## Where to next

- [Quick start](guide/quickstart.md): pack a dataset and train from it
- [Source formats](FORMATS.md): what each reader expects
- [Loading data](guide/loading.md): PyTorch, NumPy, JAX, mixing and remote datasets
- [Multi-GPU and GPU decoding](guide/multi-gpu.md): `torchrun` and NVDEC
- [Auto-labelling](guide/labelling.md) and [training examples](guide/training.md)
- [CLI reference](reference/cli.md) and [Python API](reference/api/format.md)
- [Shard format](FORMAT.md) and [roadmap](PLAN.md)

## Contributing

See [CONTRIBUTING.md](https://github.com/deepjyoti31/gripstream/blob/main/CONTRIBUTING.md) for how to set up the code, and
[the issues](https://github.com/deepjyoti31/gripstream/issues) for bugs and ideas.

## Licence

gripstream is open source under the
[Apache License 2.0](https://github.com/deepjyoti31/gripstream/blob/main/LICENSE).
