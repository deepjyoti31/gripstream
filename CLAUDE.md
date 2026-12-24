# gripstream: notes for Claude Code

gripstream is an on-prem data toolkit for robot learning: ingest raw datasets, pack them into
compressed `.gsx` shards, and stream them into PyTorch training. The roadmap is `docs/PLAN.md`;
the shard format spec is `docs/FORMAT.md`.

## Commands
- Install: `uv sync` (add extras with `uv sync --all-extras`)
- Test: `uv run pytest -q`
- Lint and format: `uv run ruff check . && uv run ruff format .`
- Types: `uv run mypy`
- CLI: `uv run gripstream --help`

## Conventions
- Work one milestone at a time from `docs/PLAN.md`; its "Done when" line is the acceptance test.
- One PR per milestone; CI must be green before merge.
- Every reader produces `gripstream.schema.Episode`; nothing downstream reads source formats.
- Heavy dependencies (h5py, pyarrow, av, zstandard, torch) are optional extras and imported lazily
  inside the module that needs them, so `import gripstream` stays light.
- Tests use `gripstream.testing.make_episode` instead of downloaded data. Tests that need network
  or large public datasets are marked `@pytest.mark.slow` and skipped by default.
- Any change to the on-disk format updates `docs/FORMAT.md` and bumps the format version.
- Low-dim streams must round-trip bit-exact; camera streams are checked by PSNR.
- Never use the em dash character in code, comments or docs.
- DataLoader workers use the "spawn" start method: FFmpeg decoder threads in the parent deadlock
  forked workers. Do not switch the default to "fork".

## Layout
- `ingest/`: readers (`hdf5.py`, `lerobot.py`, `zarr.py`, `ros.py`, `rlds.py`,
  `video_folder.py`), `open_dataset()` picks one; see `docs/FORMATS.md`
- `export/`: writers back to other formats (`lerobot.py`: LeRobot v3.0)
- `format/`: `.gsx` writer, reader (`GsxDataset`), codecs, shard file layout,
  `floor.py` (quality floor of camera streams), `video_copy.py` (`pack --copy-video`), `storage.py`
  (local folder or fsspec URL with an on-disk block cache)
- `loader/`: `GsxFrameDataset` (numpy samples), `NumpyLoader`, `jax.py` helpers,
  `MixtureDataset` and `MixtureSampler` (`mixture.py`),
  `GsxTorchDataset`, `BlockShuffleSampler`, `make_dataloader`; `resume.py` (`state_dict` of
  every loader; bump `ORDER_VERSION` in `sampling.py` when a sampler's order changes)
- `integrations/lerobot.py`: `LeRobotAdapter` (features, stats, loader for LeRobot policies);
  `examples/`: diffusion and ACT-style training scripts
- `deploy/`: `Preprocessor` (training transforms for live observations, action chunks),
  `ActionQueue`; `normalize.py`: normalisation modes shared with the loaders
- `evals/`: `gripstream eval` (rollouts as datasets linked to checkpoint, training data and
  preprocessor -> `evals.json`; `EvalSession`, `run_env_eval`, `tag_episodes`)
- `spaces/`: shared action/state layouts across robots (`Layout`, `SpaceMapping`,
  `SharedSpaceDataset`), rotation formats, URDF/MJCF forward kinematics (`robots.json`)
- `influence/`: `gripstream influence` (TracIn gradient similarity minus episode loss over
  probe checkpoints, cross-fitted folds, leave-group-out check -> `influence.json`)
- `labels/`: `gripstream label` (VLM captions, steps, success guess -> `labels.json`)
- `video.py`: PyAV encode/decode; `stats.py`: norm stats; `testing/`: synthetic data
