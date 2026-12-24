"""Time LeRobot's own DataLoader on a LeRobot dataset. Run with a Python that has lerobot.

Prints one JSON line. Called by `m6_vs_lerobot.py`; kept separate because lerobot and
gripstream pin different PyAV versions and live in different environments.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--chunk-len", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--batches", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--episodes", type=int, help="Only the first N episodes")
    ap.add_argument("--streaming", action="store_true", help="Time LeRobot's streaming loader")
    ap.add_argument("--dump", help="Instead of timing, save --dump-count items to this .npz")
    ap.add_argument("--dump-count", type=int, default=24)
    args = ap.parse_args()

    probe = LeRobotDataset(args.repo_id, root=args.root)
    fps = float(probe.fps)
    delta = {"action": [i / fps for i in range(args.chunk_len)]}
    kw = {"root": args.root, "delta_timestamps": delta, "return_uint8": True}
    if args.episodes:
        kw["episodes"] = list(range(args.episodes))
    if args.streaming:
        from lerobot.datasets.streaming_dataset import StreamingLeRobotDataset

        ds = StreamingLeRobotDataset(
            args.repo_id, repeat=True, max_num_shards=args.num_workers, **kw
        )
    else:
        ds = LeRobotDataset(args.repo_id, **kw)
    if args.dump:
        dump(ds, args.dump, args.dump_count)
        return
    dl = torch.utils.data.DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=None if args.streaming else True,
        num_workers=args.num_workers,
        persistent_workers=True,
        prefetch_factor=4,
        drop_last=True,
        generator=torch.Generator().manual_seed(0),
    )
    t_start = time.perf_counter()
    it = iter(dl)
    for _ in range(args.warmup):
        next(it)
    startup = time.perf_counter() - t_start
    waits = []
    distinct = []  # distinct episodes per batch: how well the shuffle mixes
    t0 = time.perf_counter()
    for _ in range(args.batches):
        t = time.perf_counter()
        batch = next(it)
        waits.append(time.perf_counter() - t)
        distinct.append(len(set(batch["episode_index"].reshape(-1).tolist())))
    total = time.perf_counter() - t0
    w = np.asarray(waits) * 1000
    print(
        json.dumps(
            {
                "loader": "lerobot",
                "shuffle": "streaming" if args.streaming else "global",
                "samples_per_s": args.batches * args.batch_size / total,
                "wait_p50_ms": float(np.percentile(w, 50)),
                "wait_p95_ms": float(np.percentile(w, 95)),
                "episodes_per_batch": float(np.mean(distinct)),
                "startup_s": startup,
                "video_backend": str(getattr(ds, "_video_backend", None)),
            }
        )
    )


def dump(ds: LeRobotDataset, path: str, count: int) -> None:
    """Save items at fixed indices, for the sample-parity check against gripstream."""
    picks = np.random.default_rng(0).choice(len(ds), size=count, replace=False)
    picks[:2] = [0, len(ds) - 1]  # include both ends, where padding happens
    out: dict[str, list[np.ndarray]] = {}
    for i in sorted(int(p) for p in picks):
        item = ds[i]
        for k, v in item.items():
            if isinstance(v, torch.Tensor):
                out.setdefault(k, []).append(v.numpy())
    np.savez_compressed(path, **{k: np.stack(v) for k, v in out.items()})
    print(json.dumps({"dumped": count}))


if __name__ == "__main__":
    main()
