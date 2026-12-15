"""M20 check: training-resolution renditions on lerobot/aloha_static_coffee.

    uv run python benchmarks/m20_renditions.py --source ../data/aloha --episodes 10

Packs the first `--episodes` episodes (4 cameras, 480x640, 50 Hz) with the `random_access`
profile, adds a 224x224 rendition with `gripstream.renditions.add_rendition`, and reports:

- bytes with and without the rendition (M20 target: at most 25 percent more)
- loader throughput (PyTorch DataLoader, 4 workers, batch 8, uint8 images, action chunks of
  16) under a global shuffle, at 224x224 from the stored rendition and from full frames
  decoded and resized on the fly (M20 target: the rendition at least 3x faster), plus full
  480x640 frames for reference, and the same three under the `chunk` shuffle
- PSNR of rendition frames against full frames resized the same way (what the codec costs)

`--source` is a LeRobot dataset folder (v3.0) or Hub repo id. Results go to
`benchmarks/results/m20_renditions.json`.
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
from gripstream.format.writer import DatasetWriter, human_bytes
from gripstream.ingest import open_dataset
from gripstream.loader import GsxTorchDataset, make_dataloader
from gripstream.renditions import add_rendition, resize_frames
from gripstream.video import psnr

HERE = Path(__file__).resolve().parent


def throughput(ds: GsxTorchDataset, shuffle: str, batches: int, batch: int = 8) -> float:
    dl = make_dataloader(ds, batch_size=batch, num_workers=4, shuffle=shuffle, seed=0)
    it = iter(dl)
    for _ in range(3):  # worker start-up and first decodes are not part of the rate
        next(it)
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="lerobot/aloha_static_coffee")
    ap.add_argument("--out", type=Path, default=Path("/tmp/m20_aloha"))
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--size", default="224x224")
    ap.add_argument("--batches", type=int, default=40)
    ap.add_argument("--skip-pack", action="store_true", help="reuse --out from an earlier run")
    args = ap.parse_args()
    res: dict[str, Any] = {"source": args.source, "size": args.size}

    if not args.skip_pack:
        shutil.rmtree(args.out, ignore_errors=True)
        reader = open_dataset(args.source)
        n = min(args.episodes, reader.num_episodes)
        t0 = time.perf_counter()
        w = DatasetWriter(args.out, PackOptions(profile="random_access"), reader.name)
        w.source_format = reader.format_name
        for i in range(n):
            w.add(reader.read_episode(i))
            print(f"packed episode {i + 1}/{n}", flush=True)
        full = w.close()
        res["pack_s"] = round(time.perf_counter() - t0, 1)
        t1 = time.perf_counter()
        before = int(full["total_bytes"])
        m = add_rendition(args.out, args.size)
        res["add_rendition_s"] = round(time.perf_counter() - t1, 1)
        res["bytes_full"] = before
        res["bytes_with_rendition"] = int(m["total_bytes"])
    else:
        m = json.loads((args.out / "manifest.json").read_text())
        prev = HERE / "results" / "m20_renditions.json"
        if prev.exists():  # keep the pack numbers of the earlier run
            res = json.loads(prev.read_text()) | res
    res["episodes"] = int(m["num_episodes"])
    res["frames"] = int(m["num_frames"])
    if "bytes_full" in res:
        res["extra_bytes"] = round(res["bytes_with_rendition"] / res["bytes_full"] - 1, 3)
        print(
            f"bytes: {human_bytes(res['bytes_full'])} full, "
            f"{human_bytes(res['bytes_with_rendition'])} with {args.size} "
            f"({res['extra_bytes']:+.1%})",
            flush=True,
        )

    # quality of the stored copy against resizing decoded full frames
    ds = GsxDataset(args.out)
    cams = [s for s in ds.stream_names if ds.renditions(s)]
    worst = float("inf")
    rng = np.random.default_rng(0)
    for cam in cams:
        for ep in rng.choice(ds.num_episodes, size=min(3, ds.num_episodes), replace=False):
            idx = np.sort(rng.choice(ds.episode_length(int(ep)), size=8, replace=False))
            full = ds.read_indices(int(ep), cam, idx)
            small = ds.read_indices(int(ep), f"{cam}@{args.size}", idx)
            worst = min(worst, psnr(small, resize_frames(full, args.size)))
    res["rendition_psnr_min_db"] = round(worst, 1)
    print(f"rendition vs resized full frames: PSNR >= {worst:.1f} dB", flush=True)

    kw = {"chunk_len": 16, "image_dtype": "uint8"}
    rates: dict[str, float] = {}
    for shuffle in ("global", "chunk"):
        for label, extra in (
            ("rendition", {"image_size": args.size}),
            ("resize_on_the_fly", {"image_size": args.size, "use_renditions": False}),
            ("full_480x640", {}),
        ):
            ds_t = GsxTorchDataset(args.out, **kw, **extra)  # type: ignore[arg-type]
            rate = throughput(ds_t, shuffle, args.batches)
            rates[f"{shuffle}/{label}"] = round(rate, 1)
            print(f"{shuffle:6s} {label:18s} {rate:7.1f} samples/s", flush=True)
    res["samples_per_s"] = rates
    res["speedup_global"] = round(rates["global/rendition"] / rates["global/resize_on_the_fly"], 2)
    res["speedup_chunk"] = round(rates["chunk/rendition"] / rates["chunk/resize_on_the_fly"], 2)
    print(
        f"rendition vs resize on the fly: {res['speedup_global']}x (global), "
        f"{res['speedup_chunk']}x (chunk)",
        flush=True,
    )
    out = HERE / "results" / "m20_renditions.json"
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
