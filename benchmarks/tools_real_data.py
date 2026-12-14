"""M9 check on real data: quality-filtered subset, split and merge read bit-identical samples.

    uv run python benchmarks/tools_real_data.py --repo lerobot/svla_so101_pickplace --episodes 8

Packs the first N episodes of a LeRobot dataset twice (two halves), runs the quality checks,
then builds a quality-filtered subset, a train/val split and a merge of the two halves, and
compares every stream of every output episode with its source episode, plus the raw camera
chunk bytes (equal bytes means nothing was re-encoded).
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from gripstream.format import GsxDataset, PackOptions, pack
from gripstream.ingest import open_dataset
from gripstream.quality import QualityConfig, build_report, check_dataset, write_report
from gripstream.tools import merge, split, subset


def compare(out: Path) -> tuple[int, int]:
    """Check every episode of `out` against the dataset and position in its origin."""
    dst = GsxDataset(out, cache_bytes=0)
    roots = {}
    episodes = chunks = 0
    for pos, e in enumerate(dst.episodes):
        o = e["origin"]
        src = roots.setdefault(o["dataset"], GsxDataset(out.parent / o["dataset"], cache_bytes=0))
        for name in dst.stream_names:
            a, b = src.read(o["position"], name), dst.read(pos, name)
            assert a.shape == b.shape and np.array_equal(a, b), (out, pos, name)
            idx_a, idx_b = src._stream(o["position"], name), dst._stream(pos, name)
            sa = int(src.manifest["episodes"][o["position"]]["shard"])
            sb = int(dst.manifest["episodes"][pos]["shard"])
            for (oa, la, _, _), (ob, lb, _, _) in zip(idx_a.chunks, idx_b.chunks, strict=True):
                assert src._pread(sa, oa, la) == dst._pread(sb, ob, lb)
                chunks += 1
        episodes += 1
    return episodes, chunks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="lerobot/svla_so101_pickplace")
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--work", type=Path, default=None)
    args = ap.parse_args()
    work = args.work or Path(tempfile.mkdtemp(prefix="gs-tools-"))
    reader = open_dataset(args.repo)
    half = args.episodes // 2
    for name, rng in (("a", range(0, half)), ("b", range(half, args.episodes))):
        t0 = time.perf_counter()
        pack(
            (reader.read_episode(i) for i in rng),
            work / name,
            PackOptions(profile="random_access"),
            name=name,
        )
        print(f"packed {name}: {len(rng)} episodes in {time.perf_counter() - t0:.1f} s")
        cfg = QualityConfig()
        write_report(build_report(check_dataset(work / name, cfg), cfg, name), work / name)
    q = json.loads((work / "a" / "quality.json").read_text())["summary"]
    print(f"quality a: {q['pass']} pass, {q['warn']} warn, {q['fail']} fail")
    results = {}
    t0 = time.perf_counter()
    subset(work / "a", work / "a_clean", quality="warn")
    split(work / "a", work / "a_split", {"train": 0.75, "val": 0.25}, seed=0)
    merge([work / "a", work / "b"], work / "ab")
    print(f"tools ran in {time.perf_counter() - t0:.2f} s")
    for out in (work / "a_clean", work / "ab"):
        results[out.name] = compare(out)
    for k in ("train", "val"):
        out = work / "a_split" / k
        # split outputs live one level down; point origin lookups at the source folder
        dst = GsxDataset(out)
        src = GsxDataset(work / "a")
        for pos, e in enumerate(dst.episodes):
            for name in dst.stream_names:
                assert np.array_equal(src.read(e["origin"]["position"], name), dst.read(pos, name))
        results[f"a_split/{k}"] = (dst.num_episodes, 0)
    for k, (n, c) in results.items():
        print(f"{k}: {n} episodes bit-identical" + (f", {c} chunks byte-identical" if c else ""))


if __name__ == "__main__":
    main()
