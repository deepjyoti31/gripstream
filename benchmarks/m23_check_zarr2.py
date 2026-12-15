"""Open a Zarr export with zarr-python 2, the version Diffusion Policy pins.

    python benchmarks/m23_check_zarr2.py <export.zarr>

Run in an environment with zarr<3 and numcodecs. Reads the replay buffer the way Diffusion
Policy's `ReplayBuffer` does (`meta/episode_ends`, then `data/<key>[start:end]` per
episode) and prints JSON with the zarr version, the episode ends, each array's compressor
and chunks, and a SHA-256 of every `data/` array (dtype, per-step shape, then the bytes of
each episode's slice) for `benchmarks/m23_exports.py` to compare with the source.
"""

from __future__ import annotations

import hashlib
import json
import sys

import numpy as np


def main() -> None:
    import zarr

    root = zarr.open(sys.argv[1], mode="r")
    ends = np.asarray(root["meta"]["episode_ends"][:], dtype=np.int64)
    starts = np.concatenate([[0], ends[:-1]])
    arrays = {k: root["data"][k] for k in sorted(root["data"].array_keys())}
    hashes = {}
    for k, arr in arrays.items():
        h = hashlib.sha256(f"{arr.dtype.str}{arr.shape[1:]}".encode())
        for s, e in zip(starts, ends, strict=True):
            h.update(np.ascontiguousarray(arr[s:e]).tobytes())
        hashes[k] = h.hexdigest()
    print(
        json.dumps(
            {
                "zarr": zarr.__version__,
                "n_episodes": int(ends.size),
                "episode_ends": [int(x) for x in ends],
                "arrays": {
                    k: {"compressor": str(a.compressor), "chunks": list(a.chunks)}
                    for k, a in arrays.items()
                },
                "digests": hashes,
            }
        )
    )


if __name__ == "__main__":
    main()
