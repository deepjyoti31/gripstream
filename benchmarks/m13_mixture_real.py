"""M13 check on real data: mix packed pusht and ALOHA at 70/30 and verify the ratio and that
each sample is normalised with its own dataset's stats.

    uv run gripstream pack lerobot/pusht -o data/pusht_gsx --profile random_access
    uv run gripstream pack lerobot/aloha_sim_transfer_cube_human -o data/aloha_gsx \\
        --profile random_access --max-episodes 20
    uv run python benchmarks/m13_mixture_real.py data/pusht_gsx data/aloha_gsx

pusht has a 2-dim state and action and one 96x96 camera; ALOHA has 14 dims and a 480x640
top camera. Both cameras are mapped to `observation.image` and resized to 96x96, state and
action are padded to 14 with masks. Results go to `benchmarks/results/m13_mixture.json`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from gripstream.loader import GsxFrameDataset, MixtureDataset, NumpyLoader
from gripstream.normalize import EPS

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pusht", type=Path)
    ap.add_argument("aloha", type=Path)
    ap.add_argument("--batches", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    kw = {"chunk_len": 16, "image_dtype": "uint8", "normalize": True}
    sources = [GsxFrameDataset(args.pusht, **kw), GsxFrameDataset(args.aloha, **kw)]
    mix = MixtureDataset(
        sources,
        weights=[0.7, 0.3],
        key_maps=[{}, {"observation.images.top": "observation.image"}],
        image_size=(96, 96),
    )
    print(f"sources: {[len(s) for s in sources]} frames, keys: {mix.keys}")

    counts = np.zeros(2, dtype=np.int64)
    per_batch = []
    states: list[list[np.ndarray]] = [[], []]
    checked = 0
    raw = [GsxFrameDataset(p, chunk_len=16, image_dtype="uint8") for p in (args.pusht, args.aloha)]
    stats = [s.norm_stats["observation.state"] for s in sources]
    t0 = time.perf_counter()
    with NumpyLoader(mix, batch_size=args.batch_size, num_workers=args.workers) as dl:
        for b, batch in enumerate(dl):
            d = batch["dataset_index"]
            counts += np.bincount(d, minlength=2)
            per_batch.append(float((d == 0).mean()))
            for k in range(2):
                states[k].append(batch["observation.state"][d == k])
            if b < 3:  # recompute a few samples by hand with each source's own stats
                for row in range(len(d)):
                    k = int(d[row])
                    ep, fr = int(batch["episode_index"][row]), int(batch["frame_index"][row])
                    pos = next(p for p, e in enumerate(raw[k].ds.episodes) if int(e["index"]) == ep)
                    j = int(raw[k].index.starts[pos]) + fr
                    mean = np.asarray(stats[k]["mean"], dtype=np.float32)
                    std = np.asarray(stats[k]["std"], dtype=np.float32) + EPS
                    want = ((raw[k][j]["observation.state"] - mean) / std).astype(np.float32)
                    got = batch["observation.state"][row][: mean.shape[0]]
                    assert np.array_equal(got, want), (k, ep, fr)
                    checked += 1
            if b + 1 >= args.batches:
                break
    secs = time.perf_counter() - t0
    frac = float(counts[0] / counts.sum())
    out = {
        "samples": int(counts.sum()),
        "pusht_fraction": frac,
        "target": 0.7,
        "abs_error": abs(frac - 0.7),
        "batch_fraction_min": min(per_batch),
        "batch_fraction_max": max(per_batch),
        "hand_checked_samples": checked,
        "samples_per_s": counts.sum() / secs,
    }
    for k, name in enumerate(("pusht", "aloha")):
        v = np.concatenate(states[k])
        width = len(stats[k]["mean"])
        out[f"{name}_state_mean_abs_max"] = float(np.abs(v[:, :width].mean(0)).max())
        out[f"{name}_state_std_range"] = [
            float(v[:, :width].std(0).min()),
            float(v[:, :width].std(0).max()),
        ]
    print(json.dumps(out, indent=2))
    assert out["abs_error"] < 0.02
    res = HERE / "results" / "m13_mixture.json"
    res.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {res}")


if __name__ == "__main__":
    main()
