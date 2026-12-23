"""Quality floor (M59): does it hold, and what does it cost in bytes and packing time?

    uv run python benchmarks/m59_quality_floor.py lerobot/pusht:0 \\
        lerobot/svla_so101_pickplace:16 lerobot/aloha_static_coffee:4

Every source is `<folder or Hub id>:<episodes>` (0: all). Each is packed with the default
settings (AV1, quality floor), with `--crf 48` (the same without a floor, the default before
M59) and with `--codec h264` (CRF 23). The first two run in the order A B B A for the time.
Then `--frames` random frames per camera are compared with the source, from episodes other than
the first, which is the one that chooses the CRF.

Results go to `benchmarks/results/m59_quality_floor.json`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.format import GsxDataset, PackOptions
from gripstream.format.writer import pack_reader
from gripstream.ingest import open_dataset
from gripstream.video import psnr

HERE = Path(__file__).resolve().parent
PACKS = {
    "floor": lambda: PackOptions(),
    "av1 crf 48": lambda: PackOptions(crf=48),
    "h264 crf 23": lambda: PackOptions(codec="h264"),
}


def pack(source: str, episodes: int, label: str, out: Path) -> float:
    if out.exists():
        shutil.rmtree(out)
    reader = open_dataset(source)
    n = min(episodes, reader.num_episodes) if episodes else reader.num_episodes
    t = time.perf_counter()
    pack_reader(
        reader, out, PACKS[label](), positions=range(n), memory_budget=8 * 2**30, source=source
    )
    return time.perf_counter() - t


def frames_psnr(source: str, roots: dict[str, Path], count: int) -> dict[str, dict[str, Any]]:
    """{pack: {camera: [PSNR of each random frame]}}, the same frames for every pack."""
    readers = {k: GsxDataset(r) for k, r in roots.items()}
    ds = next(iter(readers.values()))
    cams = [n for n, s in ds.manifest["streams"].items() if s["kind"] == "camera"]
    rng = np.random.default_rng(0)
    eps = np.arange(1, ds.num_episodes)
    eps = np.sort(rng.choice(eps, min(len(eps), 20), replace=False))
    src = open_dataset(source)
    out: dict[str, dict[str, Any]] = {k: {c: [] for c in cams} for k in roots}
    for i, ep in enumerate(eps.tolist()):
        episode = src.read_episode(ep)
        for cam in cams:
            want = episode.streams[cam].data
            k = count * (i + 1) // len(eps) - count * i // len(eps)
            idx = np.sort(rng.choice(len(want), min(k, len(want)), replace=False))
            for name, r in readers.items():
                got = r.read_indices(ep, cam, idx)
                out[name][cam] += [psnr(a, b) for a, b in zip(got, want[idx], strict=True)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+", help="<folder or Hub id>:<episodes, 0 for all>")
    ap.add_argument("--work", type=Path, default=Path("/tmp/m59"))
    ap.add_argument("--frames", type=int, default=200)
    args = ap.parse_args()
    out = HERE / "results" / "m59_quality_floor.json"
    res: dict[str, Any] = json.loads(out.read_text()) if out.exists() else {}
    for text in args.sources:
        source, _, count = text.rpartition(":")
        name = Path(source).name
        roots = {k: args.work / name / k.replace(" ", "_") for k in PACKS}
        times: dict[str, list[float]] = {k: [] for k in PACKS}
        for label in ("floor", "av1 crf 48", "av1 crf 48", "floor", "h264 crf 23"):
            times[label].append(pack(source, int(count), label, roots[label]))
            print(f"{name}: {label} in {times[label][-1]:.1f} s", flush=True)
        manifest = json.loads((roots["floor"] / "manifest.json").read_text())
        quality = frames_psnr(source, roots, args.frames)
        cams = [(n, s) for n, s in manifest["streams"].items() if s["kind"] == "camera"]
        res[name] = {
            "episodes": manifest["num_episodes"],
            "frames": manifest["num_frames"],
            "floor_db": manifest["pack"]["min_psnr"],
            "chosen": {n: {k: s[k] for k in ("crf", "worst_psnr")} for n, s in cams},
            "pack_time_ratio": round(sum(times["floor"]) / sum(times["av1 crf 48"]), 3),
            "pack_s": {k: [round(t, 1) for t in v] for k, v in times.items()},
            "bytes": {
                k: json.loads((r / "manifest.json").read_text())["total_bytes"]
                for k, r in roots.items()
            },
            "random_frames_db": {
                k: {
                    c: {"worst": round(min(v), 2), "mean": round(float(np.mean(v)), 2)}
                    for c, v in q.items()
                }
                for k, q in quality.items()
            },
        }
        print(json.dumps(res[name], indent=1), flush=True)
        out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
