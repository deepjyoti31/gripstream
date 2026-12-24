"""Large episode counts (M56): what a sample and the start of an epoch cost at 100,000 episodes.

    uv run gripstream pack lerobot/pusht -o data/pusht_gsx
    uv run python benchmarks/m56_many_episodes.py data/pusht_gsx --baseline ../old/src

Makes datasets of `--sizes` episodes whose shards are hard links to (or copies of) the packed
dataset's and whose manifest repeats its episodes, so every copy has its own shard file and
footer. For each size, in a process of its own:

- **sample**: microseconds per low-dim sample (state, action, 16-step chunks): `cached` over the
  same 1,500 frames of the first 200 episodes, read before, and `new_episode` for the first
  sample of an episode not read before, which opens its shard if needed and decodes its data
  (up to 2,000 random episodes). An epoch pays the second once per episode;
- **plan**: seconds and peak memory until each shuffle has planned its first batch, and `len()`;
- **memory**: resident memory a reader gains per episode it touches, over 20,000 episodes;
- **epoch**: that a whole interleaved epoch uses every sample exactly once, and its order is the
  same when planned again.

`--baseline` runs the same measurements at the largest size with another version of the package
(the `src` folder of a checkout). Results go to `benchmarks/results/m56_many_episodes.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
LOW_DIM = ("observation.state", "action")


def repeat_dataset(src: Path, out: Path, episodes: int) -> Path:
    """A dataset of `episodes` episodes that repeats the ones of `src`, shard files included."""
    m = json.loads((src / "manifest.json").read_text())
    (out / "shards").mkdir(parents=True)
    base, shards = m["episodes"], m["shards"]
    m["episodes"], m["shards"] = [], []
    for k in range(episodes):
        if k % len(base) == 0:
            for s in shards:
                file = f"shards/shard-{len(m['shards']):05d}.gsx"
                try:
                    os.link(src / s["file"], out / file)
                except OSError:  # another file system
                    shutil.copyfile(src / s["file"], out / file)
                m["shards"].append(dict(s, file=file))
        e = base[k % len(base)]
        m["episodes"].append(dict(e, index=k, shard=e["shard"] + len(shards) * (k // len(base))))
    m["num_episodes"] = episodes
    m["num_frames"] = sum(e["length"] for e in m["episodes"])
    (out / "manifest.json").write_text(json.dumps(m))
    stats = json.loads((src / "norm_stats.json").read_text())
    for s in stats.values():  # the same values, of as many samples as there are now
        s["count"] = m["num_frames"]
    (out / "norm_stats.json").write_text(json.dumps(stats))
    return out


def _status(field: str) -> float:
    """VmRSS or VmHWM (peak) of this process in MB."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field):
            return int(line.split()[1]) / 1024
    raise KeyError(field)


def _open(root: Path) -> Any:
    from gripstream.loader import GsxFrameDataset

    streams = json.loads((root / "manifest.json").read_text())["streams"]
    return GsxFrameDataset(root, streams=[s for s in LOW_DIM if s in streams], chunk_len=16)


def measure_sample(root: Path) -> dict[str, float]:
    ds = _open(root)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, int(ds.index.starts[200]), 1500).tolist()
    for i in idx:
        ds[i]
    cached = min(_timed(ds, idx) for _ in range(5))
    new = []
    for _ in range(3):
        ds = _open(root)
        ds[0]
        picks = 1 + rng.permutation(len(ds.index.lengths) - 1)[:2000]
        new.append(_timed(ds, ds.index.starts[picks].tolist()))
    return {"cached_us": round(cached, 1), "new_episode_us": round(min(new), 1)}


def _take(loader: Any, batches: int) -> list[list[int]]:
    ids = loader.batch_indices()
    return [b for _, b in zip(range(batches), ids, strict=False)]


def _timed(ds: Any, idx: list[int]) -> float:
    t = time.perf_counter()
    for i in idx:
        ds[i]
    return (time.perf_counter() - t) / len(idx) * 1e6


def measure_plan(root: Path, shuffle: str) -> dict[str, float]:
    from gripstream.loader import NumpyLoader

    ds = _open(root)
    # 4 lanes, as 4 workers would have; workers only start when a loader is iterated
    loader = NumpyLoader(ds, 64, shuffle or None, 4, open_segments=64)
    Path("/proc/self/clear_refs").write_text("5")  # restart the peak from here
    before = _status("VmRSS")
    t = time.perf_counter()
    next(loader.batch_indices())
    first = time.perf_counter() - t
    peak = _status("VmHWM") - before
    t = time.perf_counter()
    len(loader)
    return {
        "first_batch_s": round(first, 3),
        "peak_mb": round(peak, 1),
        "len_s": round(time.perf_counter() - t, 3),
    }


def measure_memory(root: Path) -> dict[str, float]:
    ds = _open(root)
    ds[0]
    n = min(20_000, len(ds.index.lengths))
    before = _status("VmRSS")
    for k in range(n):  # what every sample needs of an episode, without its data
        for name in ds.streams:
            ds.ds._stream(k, name)
    return {"episodes": n, "kb_per_episode": round((_status("VmRSS") - before) * 1024 / n, 2)}


def measure_epoch(root: Path) -> dict[str, Any]:
    from gripstream.loader import NumpyLoader

    ds = _open(root)
    loader = NumpyLoader(ds, 64, "interleave", 4, open_segments=64, drop_last=False)
    seen = np.zeros(len(ds), np.uint8)
    batches = 0
    t = time.perf_counter()
    for b in loader.batch_indices():
        seen[b] += 1
        batches += 1
    spent = time.perf_counter() - t
    again = _take(loader, 1000) == _take(loader, 1000)
    return {
        "frames": len(ds),
        "every_sample_once": bool((seen == 1).all()) and batches == len(loader),
        "same_order_again": again,
        "us_per_sample": round(spent / len(ds) * 1e6, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", type=Path, help="a packed dataset, such as pusht")
    ap.add_argument("--work", type=Path, default=Path("/tmp/m56"))
    ap.add_argument("--sizes", type=int, nargs="+", default=[200, 100_000])
    ap.add_argument("--baseline", type=Path, help="src folder of another version to compare")
    ap.add_argument("--measure", help=argparse.SUPPRESS)  # one measurement, in a child process
    args = ap.parse_args()
    if args.measure:
        what, _, shuffle = args.measure.partition(":")
        got: Any = {
            "sample": lambda: measure_sample(args.dataset),
            "plan": lambda: measure_plan(args.dataset, shuffle),
            "memory": lambda: measure_memory(args.dataset),
            "epoch": lambda: measure_epoch(args.dataset),
        }[what]()
        print(json.dumps(got))
        return
    if args.work.exists():
        shutil.rmtree(args.work)
    res: dict[str, Any] = {"dataset": args.dataset.name, "sizes": {}}

    def child(root: Path, what: str, src: Path | None = None) -> Any:
        env = dict(os.environ, **({"PYTHONPATH": str(src.resolve())} if src else {}))
        cmd = [sys.executable, __file__, str(root), "--measure", what]
        run = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
        return json.loads(run.stdout)

    def measure(root: Path, src: Path | None = None) -> dict[str, Any]:
        got: dict[str, Any] = {"sample": child(root, "sample", src), "plan": {}}
        for shuffle in ("interleave", "chunk", "block", "global", ""):
            got["plan"][shuffle or "in order"] = child(root, f"plan:{shuffle}", src)
        return got | {"memory": child(root, "memory", src)}

    for n in sorted(args.sizes):
        root = repeat_dataset(args.dataset, args.work / str(n), n)
        res["sizes"][str(n)] = measure(root) | {"epoch": child(root, "epoch")}
        print(n, json.dumps(res["sizes"][str(n)]), flush=True)
    a, b = (res["sizes"][str(n)]["sample"] for n in (min(args.sizes), max(args.sizes)))
    res["sample_ratio"] = {k: round(b[k] / a[k], 2) for k in a}
    print("cost of a sample, largest against smallest:", res["sample_ratio"], flush=True)
    if args.baseline:
        res["baseline"] = {"episodes": max(args.sizes), **measure(root, args.baseline)}
        print("baseline", json.dumps(res["baseline"]), flush=True)
    out = HERE / "results" / "m56_many_episodes.json"
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
