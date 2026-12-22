"""Interleaved mixtures (M57): speed against one dataset, the mix's ratio, and its samples.

    uv run gripstream pack lerobot/pusht -o data/pusht_gsx
    uv run gripstream pack lerobot/svla_so101_pickplace -o data/so101_gsx
    uv run gripstream pack lerobot/aloha_sim_transfer_cube_human -o data/aloha_gsx \\
        --max-episodes 20
    uv run python benchmarks/m57_mixture_interleave.py --speed data/so101_gsx \\
        --mix data/pusht_gsx data/aloha_gsx

- **speed**: `--speed` split into two halves (even and odd episodes) that are mixed again,
  against the same data as one dataset: samples per second with 4 workers and batch 16 under
  the default shuffle, for RGB batches and for raw YUV ones as a GPU training process receives
  them, and the mixture under `block`, which mixtures used before. Runs come in the order
  A B B A, so a machine that speeds up or slows down over a round favours neither side.
- **mix**: `--mix` A and B at 70/30, cameras resized to 96x96: the share of A over a whole
  epoch and in the batches of a 4-worker loader, how often the samples of each are repeated,
  and every state of those batches against the stored one normalised with its own dataset's
  stats.

Results go to `benchmarks/results/m57_mixture_interleave.json`.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.loader import (
    GsxFrameDataset,
    GsxTorchDataset,
    MixtureDataset,
    MixtureInterleaveSampler,
    NumpyLoader,
    TorchMixtureDataset,
)
from gripstream.normalize import EPS

HERE = Path(__file__).resolve().parent


def rate(ds: Any, fmt: str, batches: int, shuffle: str = "interleave") -> tuple[float, float]:
    """(samples per second, MB per batch) that 4 workers hand to the training process."""
    from gripstream.loader.ring import BatchRing, RingCollate, RingLoader
    from gripstream.loader.torch import _make_dataloader

    ds.set_image_format(fmt)
    ring = BatchRing.for_dataset(ds, 16, 4, 4)
    assert ring is not None
    coll = RingCollate(ring)
    dl = _make_dataloader(ds, 16, shuffle, 4, 4, False, True, 0, 8, 1, 0, "spawn", coll)
    it = iter(RingLoader(dl, ring))
    for _ in range(4):  # worker start-up and first decodes are not part of the rate
        batch = next(it)
    size = sum(v.nbytes for v in batch.values() if hasattr(v, "nbytes")) / 1e6
    t = time.perf_counter()
    for _ in range(batches):
        batch = next(it)
    return batches * 16 / (time.perf_counter() - t), size


def speed(root: Path, rounds: int, batches: int) -> dict[str, Any]:
    kw: dict[str, Any] = {"chunk_len": 16, "image_dtype": "uint8"}
    n = GsxFrameDataset(root).ds.num_episodes

    def one() -> Any:
        return GsxTorchDataset(root, **kw)

    def halves() -> Any:
        parts = [range(0, n, 2), range(1, n, 2)]
        return TorchMixtureDataset([GsxFrameDataset(root, episodes=p, **kw) for p in parts])

    res: dict[str, Any] = {}
    for fmt, count in (("rgb", rounds), ("yuv420", max(1, rounds - 1))):
        single, mixed, ratios = [], [], []
        size = 0.0
        for _ in range(count):
            m1, size = rate(halves(), fmt, batches)
            s1, s2 = (rate(one(), fmt, batches)[0] for _ in range(2))
            m2, _ = rate(halves(), fmt, batches)
            mixed += [m1, m2]
            single += [s1, s2]
            ratios.append((m1 + m2) / (s1 + s2))
        res[fmt] = {
            "one_dataset": round(statistics.median(single), 1),
            "mixture": round(statistics.median(mixed), 1),
            "ratio": round(statistics.median(ratios), 3),
            "ratio_per_round": [round(r, 3) for r in ratios],
            "mixture_mb_per_batch": round(size, 1),
        }
        print(fmt, res[fmt], flush=True)
    res["mixture_block_rgb"] = round(rate(halves(), "rgb", 12, "block")[0], 1)
    print("mixture under block:", res["mixture_block_rgb"], flush=True)
    return res


def mix_check(a: Path, b: Path, batches: int) -> dict[str, Any]:
    kw: dict[str, Any] = {"chunk_len": 16, "image_dtype": "uint8"}
    raw = [GsxFrameDataset(r, streams=["observation.state"]) for r in (a, b)]
    mix = MixtureDataset(
        [GsxFrameDataset(r, normalize=True, **kw) for r in (a, b)],
        weights=[0.7, 0.3],
        key_maps=[{}, {"observation.images.top": "observation.image"}],
        image_size=(96, 96),
    )
    ids = np.concatenate([np.asarray(x) for x in MixtureInterleaveSampler(mix, 64, 4)])
    counts = np.bincount(ids, minlength=len(mix))
    parts = [counts[mix.offsets[d] : mix.offsets[d + 1]] for d in range(2)]
    res: dict[str, Any] = {
        "epoch_samples": len(ids),
        "epoch_share_of_first": round(float((ids < mix.offsets[1]).mean()), 5),
        "times_each_sample_is_used": [
            {"mean": round(float(p.mean()), 2), "min": int(p.min()), "max": int(p.max())}
            for p in parts
        ],
    }
    where = [
        {int(e["index"]): int(s.index.starts[k]) for k, e in enumerate(s.ds.episodes)} for s in raw
    ]
    shares, checked = [], 0
    with NumpyLoader(mix, 64, num_workers=4) as dl:
        assert isinstance(dl.batch_sampler, MixtureInterleaveSampler)
        for _, batch in zip(range(batches), dl, strict=False):
            d = batch["dataset_index"]
            shares.append(float((d == 0).mean()))
            for j, k in enumerate(d.tolist()):
                i = where[k][int(batch["episode_index"][j])] + int(batch["frame_index"][j])
                s = raw[k].norm_stats["observation.state"]
                mean, std = (np.asarray(s[x], np.float32) for x in ("mean", "std"))
                want = (raw[k][i]["observation.state"] - mean) / (std + EPS)
                got = batch["observation.state"][j]
                assert np.array_equal(got[: len(mean)], want.astype(np.float32)), (k, i)
                assert not got[len(mean) :].any()
                checked += 1
    res |= {
        "loader_share_of_first": round(float(np.mean(shares)), 5),
        "batch_share_min_max": [round(min(shares), 3), round(max(shares), 3)],
        "states_checked": checked,
    }
    print(json.dumps(res), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=Path, required=True)
    ap.add_argument("--mix", type=Path, nargs=2, required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--batches", type=int, default=120)
    args = ap.parse_args()
    res = {
        "mix": mix_check(*args.mix, args.batches),
        "speed_samples_per_s": speed(args.speed, args.rounds, args.batches),
    }
    out = HERE / "results" / "m57_mixture_interleave.json"
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
