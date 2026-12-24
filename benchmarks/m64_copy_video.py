"""M64 benchmark: packing LeRobot datasets with --copy-video.

For each dataset, on its first `--episodes` episodes:

- the time and the size of a pack that copies the video and of one that encodes it (the default)
- whether every frame of the copied video decodes to the same planes as the source's
- the loading rate of both packs with the default shuffle, and with `--lerobot-python` that of
  LeRobot's two loaders on the source, all with uint8 images and a 16-step action chunk. The
  loaders take turns, `--rounds` times, because the speed of a shared machine changes.

    uv run python benchmarks/m64_copy_video.py --lerobot-python ../lerobot-env/.venv/bin/python

Results go to `benchmarks/results/m64_copy_video.json`.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from m6_vs_lerobot import HERE, bench_gripstream, download

from gripstream.format import GsxDataset, PackOptions
from gripstream.format.writer import pack_reader
from gripstream.ingest.lerobot import LeRobotReader
from gripstream.video import PacketDecoder, _frames_between

# repo id -> (episodes, batch size)
DATASETS = {"lerobot/svla_so101_pickplace": (50, 16), "lerobot/aloha_static_coffee": (10, 8)}


def timed_pack(src: Path, out: Path, episodes: int, copy: bool) -> tuple[float, dict[str, Any]]:
    t0 = time.perf_counter()
    manifest = pack_reader(
        LeRobotReader(src), out, PackOptions(copy_video=copy), positions=range(episodes)
    )
    return time.perf_counter() - t0, manifest


def planes(frame: Any) -> list[np.ndarray]:
    return [
        np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[: p.height, : p.width]
        for p in frame.planes
    ]


def identical(src: Path, packed: Path, episodes: int) -> tuple[int, int]:
    """(frames whose decoded planes equal the source's, frames compared)."""
    reader, ds = LeRobotReader(src), GsxDataset(packed, cache_bytes=0)

    def camera(job: tuple[int, str]) -> tuple[int, int]:
        ep, cam = job
        data = reader.open_episode(ep).streams[cam].data
        source = _frames_between(data.path, data.start_s, data.end_s, threads=1)
        lay, decoder, same, n = ds.camera_chunks(ep, cam), PacketDecoder(), 0, 0
        for ci in range(len(lay.starts)):
            raw = ds.read_chunk(ep, cam, ci)
            for ours in decoder.decode(raw, lay.codec, lay.coded_size):
                theirs, _ = next(source)
                pairs = zip(planes(ours), planes(theirs), strict=True)
                same += all(np.array_equal(a, b) for a, b in pairs)
                n += 1
        assert n == len(data)
        return same, n

    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(camera, [(e, c) for e in range(episodes) for c in reader.video_keys]))
    return sum(s for s, _ in got), sum(n for _, n in got)


def lerobot_rate(python: str, src: Path, repo: str, episodes: int, batch: int, *more: str) -> Any:
    cmd = [python, "-I", str(HERE / "lerobot_loader.py"), "--root", str(src), "--repo-id", repo]
    cmd += ["--episodes", str(episodes), "--batch-size", str(batch), "--batches", "150", *more]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("data/m64"))
    ap.add_argument("--lerobot-python", help="Python of an environment with lerobot[dataset]")
    ap.add_argument("--dataset", action="append", help=f"default: {', '.join(DATASETS)}")
    ap.add_argument("--episodes", type=int, help="First N episodes (default: per dataset)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "m64_copy_video.json")
    args = ap.parse_args()
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    for repo in args.dataset or DATASETS:
        episodes, batch = DATASETS.get(repo, (10, 16))
        episodes = args.episodes or episodes
        src = download(repo, args.data_dir)
        copied, encoded = (args.data_dir / f"{src.name}_{k}" for k in ("copied", "encoded"))
        seconds = [timed_pack(src, copied, episodes, True)[0] for _ in range(2)]
        last, m_copied = timed_pack(src, copied, episodes, True)
        encode_s, m_encoded = timed_pack(src, encoded, episodes, False)
        same, n = identical(src, copied, episodes)
        rates: dict[str, list[dict[str, float]]] = {}
        for _ in range(args.rounds):
            for name, root in (("copied", copied), ("encoded", encoded)):
                got = bench_gripstream(root, "interleave", batch, 4, 150, 10)
                rates.setdefault(f"gripstream, {name}", []).append(got)
            if args.lerobot_python:
                for name, more in (("map-style", ()), ("streaming", ("--streaming",))):
                    got = lerobot_rate(args.lerobot_python, src, repo, episodes, batch, *more)
                    rates.setdefault(f"lerobot, {name}", []).append(got)
        floors = [s["worst_psnr"] for s in m_encoded["streams"].values() if "worst_psnr" in s]
        results[repo] = {
            "episodes": episodes,
            "frames": m_copied["num_frames"],
            "batch_size": batch,
            "copy_s": statistics.median([*seconds, last]),
            "encode_s": encode_s,
            "copied_bytes": m_copied["total_bytes"],
            "encoded_bytes": m_encoded["total_bytes"],
            "video": m_copied["lineage"][-1]["video"],
            "frames_identical": same,
            "frames_compared": n,
            "encoded_worst_psnr_db": min(floors),
            "loaders": {
                k: {
                    "samples_per_s": statistics.median(r["samples_per_s"] for r in v),
                    "rounds": [round(r["samples_per_s"]) for r in v],
                    "episodes_per_batch": statistics.median(r["episodes_per_batch"] for r in v),
                }
                for k, v in rates.items()
            },
        }
        json.dump(results[repo], sys.stdout, indent=1)
        print()
        args.out.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
