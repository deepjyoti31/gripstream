# gripstream

On-prem data toolkit for robot learning. gripstream ingests robot datasets (LeRobot, HDF5, Zarr, ROS bag and MCAP, RLDS, video folders),
packs them into compact sharded `.gsx` files (video codec for cameras, zstd for state and
action), and streams them into PyTorch training with a fast dataloader. Everything runs on your
own machines.

## Install

Releases are built by CI: download the wheel from the GitHub release and install it with the
extras you need, for example

```bash
pip install "gripstream-0.5.0-py3-none-any.whl[lerobot,video,compress,torch]"
```

Extras: `lerobot`, `hdf5`, `zarr`, `ros`, `rlds` (sources), `video`, `compress` (packing and
reading), `torch`, `jax`, `remote` (S3, GCS, HTTP), `all`. To cut a release, bump
`__version__` in `src/gripstream/__init__.py`, add a `CHANGELOG.md` section and push a tag
`v<version>`; the release workflow builds, smoke-tests and publishes the GitHub release.

## Development

```bash
uv sync
uv run pytest -q
uv run gripstream --help
```

## Where to next

- [Quick start](guide/quickstart.md): pack a dataset and train from it
- [Source formats](FORMATS.md): what each reader expects
- [Loading data](guide/loading.md): PyTorch, NumPy, JAX, mixing and remote datasets
- [Multi-GPU and GPU decoding](guide/multi-gpu.md): `torchrun` and NVDEC
- [Auto-labelling](guide/labelling.md) and [training examples](guide/training.md)
- [CLI reference](reference/cli.md) and [Python API](reference/api/format.md)
- [Shard format](FORMAT.md) and [roadmap](PLAN.md)

## Licence

gripstream is open source under the
[Apache License 2.0](https://github.com/deepjyoti31/gripstream/blob/main/LICENSE).
