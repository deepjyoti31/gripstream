# gripstream

On-prem data toolkit for robot learning. gripstream ingests robot datasets (LeRobot, HDF5),
packs them into compact sharded `.gsx` files (video codec for cameras, zstd for state and
action), and streams them into PyTorch training with a fast dataloader. Everything runs on your
own machines.

Status: early scaffold (milestone M0). See [docs/PLAN.md](docs/PLAN.md) for the roadmap.

## Quick start (development)

```bash
uv sync
uv run pytest -q
uv run gripstream --help
```

## Planned usage

```bash
gripstream ingest lerobot/pusht --out data/pusht_raw
gripstream pack data/pusht_raw --out data/pusht_gsx
gripstream info data/pusht_gsx
```

```python
from gripstream.loader import GsxDataset

ds = GsxDataset("data/pusht_gsx", delta_timestamps={"action": [i / 10 for i in range(16)]})
```
