"""M6 benchmark: gripstream vs LeRobot on public Hugging Face datasets.

For each dataset this script downloads the LeRobot original, packs it into .gsx with each
profile, and measures:

- size on disk (data and videos) of the original vs the packed dataset
- camera quality of the packed copy against the original's decoded frames (PSNR), and that
  state and action round-trip bit-exact
- DataLoader throughput (samples/s), batch wait p50 and p95, and distinct episodes per batch
  (how well the shuffle mixes) for gripstream (chunk, block and global shuffle) and for
  LeRobot's own `LeRobotDataset` loader (global shuffle)

Both loaders return uint8 images, every stream, and a 16-step action chunk. Batch wait is
the time the training loop blocks in `next()`, with no model step in between, so it measures
the loader alone (the worst case for it).

Usage (two environments, because lerobot and gripstream pin different PyAV versions):

    uv venv ../lerobot-env/.venv && uv pip install --python ../lerobot-env/.venv 'lerobot[dataset]'
    uv run python benchmarks/m6_vs_lerobot.py --lerobot-python ../lerobot-env/.venv/bin/python

Results go to `benchmarks/results/<host>.json` and a Markdown table on stdout.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.format import PackOptions
from gripstream.format.reader import GsxDataset
from gripstream.format.writer import DatasetWriter, human_bytes
from gripstream.ingest.lerobot import LeRobotReader
from gripstream.schema import StreamKind
from gripstream.video import decode_time_range, psnr

HERE = Path(__file__).resolve().parent

# repo id -> batch size (64 is the Diffusion Policy default, 8 the ACT default)
DATASETS = {"lerobot/pusht": 64, "lerobot/aloha_static_coffee": 8}


def dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def download(repo_id: str, data_dir: Path) -> Path:
    from huggingface_hub import snapshot_download

    local = data_dir / repo_id.split("/")[-1]
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=local)
    return local


def pack(src: Path, out: Path, profile: str, force: bool) -> dict[str, Any]:
    """Pack once; reuse an earlier pack with the same options unless `force`."""
    log = out / "bench_pack.json"
    if log.exists() and not force:
        return dict(json.loads(log.read_text()))
    reader = LeRobotReader(src)
    t0 = time.perf_counter()
    writer = DatasetWriter(out, PackOptions(profile=profile), reader.name)
    writer.source_format = reader.format_name
    for i in range(reader.num_episodes):
        writer.add(reader.read_episode(i))
        print(f"  packed episode {i + 1}/{reader.num_episodes}", end="\r", flush=True)
    manifest = writer.close()
    info = {
        "profile": profile,
        "pack_s": time.perf_counter() - t0,
        "bytes": manifest["total_bytes"],
    }
    log.write_text(json.dumps(info))
    print()
    return info


def quality(src: Path, packed: Path, episodes: int = 3, frames: int = 200) -> dict[str, Any]:
    """PSNR of packed camera frames vs the original's decoded frames; low-dim bit-exactness."""
    reader = LeRobotReader(src)
    ds = GsxDataset(packed, cache_bytes=0)
    picks = np.linspace(0, reader.num_episodes - 1, episodes).astype(int)
    scores: list[float] = []
    exact = True
    for e in picks:
        info = reader._episodes[int(e)]
        for cam in reader.video_keys:
            path, start, end = info.videos[cam]
            n = min(frames, info.length)
            stop = start + n / reader.fps if end is None else min(end, start + n / reader.fps)
            ref, _ = decode_time_range(path, start, stop)
            got = ds.read(int(e), cam, 0, ref.shape[0])
            scores.append(psnr(got, ref))
        table = reader._read_table(info)
        for name in ("action", "observation.state"):
            if name in table.column_names:
                want = np.asarray(table.column(name).to_pylist(), dtype=np.float32)
                exact &= bool(np.array_equal(ds.read(int(e), name), want))
    return {
        "psnr_db_mean": float(np.mean(scores)) if scores else None,
        "psnr_db_min": float(np.min(scores)) if scores else None,
        "lowdim_bit_exact": exact,
    }


def bench_gripstream(
    packed: Path, shuffle: str, batch_size: int, workers: int, batches: int, warmup: int
) -> dict[str, Any]:
    from gripstream.loader import GsxTorchDataset, make_dataloader

    ds = GsxTorchDataset(packed, chunk_len=16, image_dtype="uint8")
    dl = make_dataloader(ds, batch_size=batch_size, num_workers=workers, shuffle=shuffle)
    t_start = time.perf_counter()
    it = iter(dl)
    for _ in range(warmup):
        next(it)
    startup = time.perf_counter() - t_start
    waits = []
    distinct = []  # distinct episodes per batch: how well the shuffle mixes
    t0 = time.perf_counter()
    for _ in range(batches):
        t = time.perf_counter()
        batch = next(it)
        waits.append(time.perf_counter() - t)
        distinct.append(len(set(batch["episode_index"].reshape(-1).tolist())))
    total = time.perf_counter() - t0
    del it, dl
    w = np.asarray(waits) * 1000
    return {
        "loader": "gripstream",
        "shuffle": shuffle,
        "samples_per_s": batches * batch_size / total,
        "wait_p50_ms": float(np.percentile(w, 50)),
        "wait_p95_ms": float(np.percentile(w, 95)),
        "episodes_per_batch": float(np.mean(distinct)),
        "startup_s": startup,
    }


def bench_lerobot(
    python: str, src: Path, repo_id: str, batch_size: int, workers: int, batches: int, warmup: int
) -> dict[str, Any]:
    cmd = [
        python,
        "-I",
        str(HERE / "lerobot_loader.py"),
        "--root",
        str(src),
        "--repo-id",
        repo_id,
        "--batch-size",
        str(batch_size),
        "--num-workers",
        str(workers),
        "--batches",
        str(batches),
        "--warmup",
        str(warmup),
    ]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    return dict(json.loads(out.strip().splitlines()[-1]))


def parity(python: str, src: Path, repo_id: str, packed: Path, tmp: Path) -> dict[str, Any]:
    """Compare gripstream items with LeRobot items at the same (episode, frame)."""
    from gripstream.loader import GsxTorchDataset

    dump = tmp / f"{src.name}-lerobot-items.npz"
    cmd = [python, "-I", str(HERE / "lerobot_loader.py"), "--root", str(src)]
    subprocess.run(
        [*cmd, "--repo-id", repo_id, "--dump", str(dump)], check=True, capture_output=True
    )
    ref = np.load(dump)
    ds = GsxTorchDataset(packed, chunk_len=16, image_dtype="uint8")
    assert all(int(e["index"]) == k for k, e in enumerate(ds.ds.episodes))
    lowdim_exact, pad_equal, scores = True, True, []
    for n in range(ref["episode_index"].shape[0]):
        ep, frame = int(ref["episode_index"][n]), int(ref["frame_index"][n])
        item = ds[int(ds.index.starts[ep]) + frame]
        for k in ("observation.state", "action"):
            lowdim_exact &= bool(np.array_equal(item[k].numpy(), ref[k][n]))
        pad_equal &= bool(np.array_equal(item["action_is_pad"].numpy(), ref["action_is_pad"][n]))
        for k in ds.streams:
            if ds.kinds[k] is StreamKind.CAMERA:
                scores.append(psnr(item[k].numpy(), ref[k][n]))
    return {
        "items": int(ref["episode_index"].shape[0]),
        "lowdim_exact": lowdim_exact,
        "action_is_pad_equal": pad_equal,
        "image_psnr_db_min": float(np.min(scores)) if scores else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--datasets", nargs="*", default=list(DATASETS))
    ap.add_argument("--data-dir", type=Path, default=Path("bench-data"))
    ap.add_argument("--profiles", nargs="*", default=["compact", "random_access"])
    ap.add_argument("--lerobot-python", help="Python with lerobot installed (skip if omitted)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batches", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--force-pack", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE / "results" / f"{platform.node()}.json")
    args = ap.parse_args()

    import torch

    results: dict[str, Any] = {
        "machine": {
            "cpu": platform.processor() or platform.machine(),
            "cores": __import__("os").cpu_count(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "workers": args.workers,
            "batches": args.batches,
        },
        "datasets": {},
    }
    for repo_id in args.datasets:
        bs = DATASETS.get(repo_id, 32)
        print(f"== {repo_id} (batch {bs})")
        src = download(repo_id, args.data_dir)
        src_bytes = dir_bytes(src / "data") + dir_bytes(src / "videos")
        reader = LeRobotReader(src)
        cams = [k for k, f in reader.features.items() if f.get("dtype") == "video"]
        r: dict[str, Any] = {
            "episodes": reader.num_episodes,
            "frames": int(reader.info["total_frames"]),
            "fps": reader.fps,
            "cameras": {k: reader.features[k]["shape"] for k in cams},
            "source_bytes": src_bytes,
            "source_frames": int(reader.info["total_frames"]),
            "packs": {},
            "loaders": [],
        }
        for profile in args.profiles:
            out = args.data_dir / f"{src.name}-gsx-{profile}"
            info = pack(src, out, profile, args.force_pack)
            info["ratio_vs_source"] = src_bytes / info["bytes"]
            manifest = json.loads((out / "manifest.json").read_text())
            info["frames_match_source"] = manifest["num_frames"] == r["source_frames"]
            info.update(quality(src, out))
            r["packs"][profile] = info
            print(f"  {profile}: {human_bytes(info['bytes'])}, {info['ratio_vs_source']:.2f}x")
            for shuffle in ("chunk", "block", "global"):
                res = bench_gripstream(out, shuffle, bs, args.workers, args.batches, args.warmup)
                res["profile"] = profile
                r["loaders"].append(res)
                print(f"  gripstream {profile} {shuffle}: {res['samples_per_s']:.0f} samples/s")
        if args.lerobot_python:
            res = bench_lerobot(
                args.lerobot_python, src, repo_id, bs, args.workers, args.batches, args.warmup
            )
            r["loaders"].append(res)
            print(f"  lerobot global: {res['samples_per_s']:.0f} samples/s")
            first = args.data_dir / f"{src.name}-gsx-{args.profiles[0]}"
            r["parity"] = parity(args.lerobot_python, src, repo_id, first, args.data_dir)
            print(f"  parity: {r['parity']}")
        results["datasets"][repo_id] = r

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))
    print(report(results))


def report(results: dict[str, Any]) -> str:
    lines = []
    for repo_id, r in results["datasets"].items():
        cams = ", ".join(f"{k.split('.')[-1]} {v[0]}x{v[1]}" for k, v in r["cameras"].items())
        lines += [
            f"### {repo_id}",
            "",
            f"{r['episodes']} episodes, {r['frames']} frames at {r['fps']:.0f} Hz; cameras: {cams}",
            "",
            "| | Size on disk | vs LeRobot | Camera PSNR (mean / min) | State, action "
            "| Pack time |",
            "| --- | --- | --- | --- | --- | --- |",
            f"| LeRobot original | {human_bytes(r['source_bytes'])} | 1.00x | reference "
            "| reference | |",
        ]
        for profile, p in r["packs"].items():
            q = (
                f"{p['psnr_db_mean']:.1f} / {p['psnr_db_min']:.1f} dB"
                if p["psnr_db_mean"] is not None
                else "n/a"
            )
            exact = "bit-exact" if p["lowdim_bit_exact"] else "MISMATCH"
            if not p.get("frames_match_source", True):
                exact += ", FRAME COUNT DIFFERS"
            lines.append(
                f"| gripstream `{profile}` | {human_bytes(p['bytes'])} | "
                f"{p['ratio_vs_source']:.2f}x smaller | {q} | {exact} | {p['pack_s']:.0f} s |"
            )
        lines += [
            "",
            "| Loader | Shuffle | Samples/s | Wait p50 | Wait p95 | Episodes per batch |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for res in r["loaders"]:
            name = res["loader"] + (f" `{res['profile']}`" if "profile" in res else "")
            lines.append(
                f"| {name} | {res['shuffle']} | {res['samples_per_s']:.0f} | "
                f"{res['wait_p50_ms']:.1f} ms | {res['wait_p95_ms']:.1f} ms | "
                f"{res['episodes_per_batch']:.1f} |"
            )
        if "parity" in r:
            p = r["parity"]
            lines += [
                "",
                f"Sample parity on {p['items']} items at the same (episode, frame) as LeRobot: "
                f"state and 16-step action chunk {'bit-exact' if p['lowdim_exact'] else 'DIFFER'}, "
                f"padding masks {'equal' if p['action_is_pad_equal'] else 'DIFFER'}, "
                f"images at least {p['image_psnr_db_min']:.1f} dB PSNR.",
            ]
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
