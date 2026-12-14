"""M14 check: stream packed datasets over HTTP range requests and compare with the local copy.

    uv run python benchmarks/m14_remote.py data/pusht_gsx data/aloha_gsx

Each dataset folder is served by a local Range-capable HTTP server
(`gripstream.testing.http_server`). For each one the script checks that remote samples equal
local samples, then times the PyTorch DataLoader (4 workers) over the local folder, the URL
with a cold cache, and the URL with a warm cache. Pass `--url` to time a real remote copy
instead (e.g. an S3 or GCS bucket, or an HTTP server on another machine) for the cold run.
Results go to `benchmarks/results/m14_remote.json`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.loader import GsxTorchDataset, make_dataloader
from gripstream.testing.http_server import serve_directory

HERE = Path(__file__).resolve().parent


def throughput(ds: GsxTorchDataset, batch: int, shuffle: str, batches: int) -> float:
    dl = make_dataloader(ds, batch_size=batch, num_workers=4, shuffle=shuffle, seed=0)
    it = iter(dl)
    next(it)  # worker start-up is not part of the rate
    t = time.perf_counter()
    n = 0
    for _ in range(batches):
        b = next(it, None)
        if b is None:
            break
        n += len(b["frame_index"])
    rate = n / (time.perf_counter() - t)
    del it, dl
    return rate


def same(a: dict[str, Any], b: dict[str, Any]) -> bool:
    for k, v in a.items():
        if isinstance(v, str):
            if v != b[k]:
                return False
        elif not np.array_equal(v.numpy(), b[k].numpy()):
            return False
    return set(a) == set(b)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+", type=Path)
    ap.add_argument("--batches", type=int, default=120)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()
    results = {}
    for path in args.datasets:
        path = path.resolve()
        big = any(
            s["kind"] == "camera" and s["shape"][0] >= 240
            for s in json.loads((path / "manifest.json").read_text())["streams"].values()
        )
        batch, shuffle = (8, "chunk") if big else (64, "block")
        kw: dict[str, Any] = {"chunk_len": 16, "image_dtype": "uint8"}
        cache = Path(tempfile.mkdtemp(prefix="gsx-cache-"))
        with serve_directory(path.parent) as server:
            url = f"{server.url}/{path.name}"
            local = GsxTorchDataset(path, **kw)
            remote = GsxTorchDataset(url, cache_dir=cache, **kw)
            rng = np.random.default_rng(0)
            picks = rng.choice(len(local), size=min(200, len(local)), replace=False)
            identical = all(same(local[int(i)], remote[int(i)]) for i in picks)
            shutil.rmtree(cache)
            cold = throughput(
                GsxTorchDataset(url, cache_dir=cache, **kw), batch, shuffle, args.batches
            )
            remote_requests = server.range_requests
            GsxTorchDataset(url, cache_dir=cache, **kw).ds.store.warm()
            loc, warm = [], []
            for _ in range(args.rounds):  # interleave to even out machine noise
                loc.append(throughput(local, batch, shuffle, args.batches))
                warm.append(
                    throughput(
                        GsxTorchDataset(url, cache_dir=cache, **kw), batch, shuffle, args.batches
                    )
                )
            extra = server.range_requests - remote_requests
        shutil.rmtree(cache, ignore_errors=True)
        r = {
            "batch": batch,
            "shuffle": shuffle,
            "samples_identical_200": identical,
            "local_samples_per_s": float(np.median(loc)),
            "remote_cold_samples_per_s": cold,
            "remote_warm_samples_per_s": float(np.median(warm)),
            "warm_slowdown": float(np.median(loc) / np.median(warm)),
            "range_requests_before_warm": remote_requests,
            "range_requests_warm_runs_after_warm": extra,
        }
        results[path.name] = r
        print(path.name, json.dumps(r, indent=2))
        assert identical
    out = HERE / "results" / "m14_remote.json"
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
