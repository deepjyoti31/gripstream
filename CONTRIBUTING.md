# Contributing to gripstream

Thank you for helping. Bug reports, ideas, documentation fixes and code are all welcome.

## Reporting a bug or asking for something

[Open an issue](https://github.com/deepjyoti31/gripstream/issues/new/choose). For a bug, the most useful things are the exact command or a
short script, the full error, and the output of `gripstream system`. If the data matters, a public
dataset that shows the problem is ideal. Security problems go through the private form in
[SECURITY.md](SECURITY.md) instead.

For a larger change, please open an issue before you write the code, so we can agree on the approach.

## Setting up the code

You need [uv](https://docs.astral.sh/uv/). The tests use most of the optional packages, so a plain
`uv sync` is not enough. This is the setup CI uses, with the CPU build of PyTorch:

```bash
git clone https://github.com/deepjyoti31/gripstream.git
cd gripstream
uv sync --python 3.13 --extra hdf5 --extra lerobot --extra video --extra compress --extra zarr --extra ros --extra rlds --extra jax --extra remote --extra hub --extra cloud --extra vla
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Run the second command again after every `uv sync`, which removes PyTorch.

## Checks

CI runs these on every pull request, on Python 3.10 and 3.13 and on ARM:

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format .
uv run mypy
```

The tests make their own small datasets and need no downloads. For documentation, start the site with:

```bash
uv run --group docs mkdocs serve
```

If you change a command's options, run `uv run python scripts/gen_cli_docs.py` as well, which
writes the CLI reference.

## Conventions

- One topic per pull request, with a test that fails without the change.
- Every reader produces a `gripstream.schema.Episode`. Nothing after it knows the source format.
- Large dependencies are optional extras and are imported inside the module that needs them, so
  `import gripstream` stays light.
- States, actions and other low-dim streams must come back bit-exact. Camera streams are checked by
  PSNR.
- A change to the files on disk updates [docs/FORMAT.md](docs/FORMAT.md) and raises the format version;
  older files must stay readable.
- A change to the order in which a sampler draws raises `ORDER_VERSION` in
  `src/gripstream/loader/sampling.py`.
- Speed claims come with a script in `benchmarks/`.
- Anything a user would notice gets an entry in [CHANGELOG.md](CHANGELOG.md).

## Releases (maintainers)

1. Set `__version__` in `src/gripstream/__init__.py`, date the section in `CHANGELOG.md` and merge.
2. Push the tag `v<version>`. `release.yml` builds and tests the package, publishes the GitHub release
   and uploads to PyPI, which is on while the repository variable `PUBLISH_PYPI` is `true`.

A version on PyPI cannot be replaced, so a mistake needs a new version number.

## Licence and conduct

Contributions are licensed under the [Apache License 2.0](LICENSE), like the rest of gripstream. If you
bring in material from another project, add it to
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Everyone taking part follows the
[code of conduct](CODE_OF_CONDUCT.md).
