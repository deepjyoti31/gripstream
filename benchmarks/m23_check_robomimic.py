"""Load an HDF5 export with robomimic's own `SequenceDataset` (run in a robomimic environment).

    python benchmarks/m23_check_robomimic.py export.hdf5

Builds the dataset as robomimic's default training config does (obs and next_obs, actions,
rewards and dones), walks every sample of every demo in order, and prints JSON with a SHA-256
of each demo's obs, next_obs and actions (dtype, per-sample shape, then each sample's
bytes), plus the shapes of one shuffled DataLoader batch. `benchmarks/m23_exports.py`
compares the digests with the source data.
Needs only robomimic, h5py, numpy and torch, not gripstream.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time

import h5py
import numpy as np


class Digest:
    """SHA-256 over per-step arrays: dtype and per-step shape, then each step's bytes."""

    def __init__(self) -> None:
        self.h: hashlib._Hash | None = None

    def add(self, a: np.ndarray) -> None:
        a = np.asarray(a)  # not ascontiguousarray: it turns 0-d scalars into shape (1,)
        if self.h is None:
            self.h = hashlib.sha256(f"{a.dtype.str}{a.shape}".encode())
        self.h.update(a.tobytes())

    def hex(self) -> str:
        return self.h.hexdigest() if self.h is not None else ""


def main() -> None:
    import robomimic.utils.obs_utils as ObsUtils
    import torch
    from robomimic.utils.dataset import SequenceDataset

    path = sys.argv[1]
    with h5py.File(path, "r") as f:
        demo0 = f["data/demo_0/obs"]
        keys = sorted(demo0.keys())
        kinds = {
            k: "rgb"
            if demo0[k].dtype == np.uint8 and demo0[k].ndim == 4 and demo0[k].shape[-1] == 3
            else "depth"
            if k.endswith("depth") and demo0[k].ndim == 4
            else "low_dim"
            for k in keys
        }
    spec = {m: [k for k in keys if kinds[k] == m] for m in ("low_dim", "rgb", "depth")}
    ObsUtils.initialize_obs_utils_with_obs_specs({"obs": spec})
    t0 = time.perf_counter()
    ds = SequenceDataset(
        hdf5_path=path,
        obs_keys=tuple(keys),
        dataset_keys=("actions", "rewards", "dones"),
        hdf5_cache_mode="low_dim",
        load_next_obs=True,
    )
    out: dict = {"num_samples": len(ds), "modalities": spec, "demos": {}}
    for demo in ds.demos:
        start = ds._demo_id_to_start_indices[demo]
        length = ds._demo_id_to_demo_length[demo]
        obs = {k: Digest() for k in keys}
        nxt = {k: Digest() for k in keys}
        act = Digest()
        for j in range(length):
            item = ds[start + j]
            for k in keys:
                obs[k].add(item["obs"][k][0])
                nxt[k].add(item["next_obs"][k][0])
            act.add(item["actions"][0])
        out["demos"][demo] = {
            "length": int(length),
            "obs": {k: d.hex() for k, d in obs.items()},
            "next_obs": {k: d.hex() for k, d in nxt.items()},
            "actions": act.hex(),
        }
    loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True, num_workers=0)
    batch = next(iter(loader))
    out["batch"] = {k: list(v.shape) for k, v in batch["obs"].items()}
    out["batch"]["actions"] = list(batch["actions"].shape)
    out["seconds"] = round(time.perf_counter() - t0, 1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
