"""Check the Zarr, ROS, RLDS and video folder readers and the LeRobot exporter on real data.

Downloads small public datasets (about 600 MB in all, cached in `--data-dir`), then for each:

- reads it with gripstream and reports episodes, streams, shapes and rates
- packs it into .gsx (random_access profile), verifies every episode, and checks that low-dim
  streams round-trip bit-exact and cameras stay above a PSNR floor
- for ROS, converts the ROS1 bag to ROS2 MCAP with `rosbags-convert` and checks both readers
  return identical streams

With `--lerobot-python`, it also exports the packed Push-T data to LeRobot v3.0 and loads it
with LeRobot's own `LeRobotDataset` in that interpreter (see `m6_vs_lerobot.py` for the venv).

    uv run python benchmarks/formats_real_data.py --lerobot-python ../lerobot-env/.venv/bin/python
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.format import GsxDataset, PackOptions
from gripstream.format.writer import DatasetWriter, human_bytes
from gripstream.ingest import open_dataset
from gripstream.schema import StreamKind
from gripstream.video import psnr

PUSHT_ZARR = "https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip"
OXE = (
    "https://storage.googleapis.com/gresearch/robotics/"
    "utokyo_pr2_opening_fridge_converted_externally_to_rlds/0.1.0/"
)
OXE_FILES = [
    "dataset_info.json",
    "features.json",
    "utokyo_pr2_opening_fridge_converted_externally_to_rlds-train.tfrecord-00000-of-00004",
]
TUM_BAG = "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.bag"
PUSHT_VIDEOS = "https://huggingface.co/datasets/lerobot/pusht/resolve/v2.1/videos/chunk-000/observation.image/episode_{:06d}.mp4"
PSNR_FLOOR = 30.0


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}", flush=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    return dest


def prepare(data: Path) -> dict[str, Path]:
    z = fetch(PUSHT_ZARR, data / "pusht.zip")
    zdir = data / "pusht"
    if not zdir.exists():
        with zipfile.ZipFile(z) as f:
            f.extractall(data)
    rlds = data / "oxe_utokyo_pr2_fridge"
    for name in OXE_FILES:
        fetch(OXE + name, rlds / name)
    bag = fetch(TUM_BAG, data / "ros" / "fr1_xyz.bag")
    mcap_dir = data / "ros" / "fr1_xyz_mcap"
    if not mcap_dir.exists():
        exe = Path(sys.executable).parent / "rosbags-convert"
        subprocess.run(
            [
                str(exe),
                "--src",
                str(bag),
                "--dst",
                str(mcap_dir),
                "--dst-storage",
                "mcap",
                "--exclude-topic",
                "/camera/depth/image",
            ],
            check=True,
        )
    vids = data / "pusht_videos"
    for i in range(3):
        fetch(PUSHT_VIDEOS.format(i), vids / f"episode_{i:06d}.mp4")
    return {
        "zarr": zdir / "pusht_cchi_v7_replay.zarr",
        "rlds": rlds,
        "ros1": bag,
        "mcap": next(mcap_dir.glob("*.mcap")),
        "video": vids,
    }


def check(name: str, src: Path, out: Path, max_episodes: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    reader = open_dataset(src)
    n = min(max_episodes, reader.num_episodes)
    first = reader.read_episode(0)
    read_s = time.perf_counter() - t0
    streams = {
        k: {"kind": s.kind.value, "shape": list(s.data.shape[1:]), "rate_hz": round(s.rate_hz, 2)}
        for k, s in first.streams.items()
    }
    t1 = time.perf_counter()
    writer = DatasetWriter(out, PackOptions(profile="random_access"), reader.name)
    writer.source_format = reader.format_name
    decoded = 0
    for i in range(n):
        ep = first if i == 0 else reader.read_episode(i)
        decoded += sum(s.data.nbytes for s in ep.streams.values())
        writer.add(ep)
    manifest = writer.close()
    pack_s = time.perf_counter() - t1
    ds = GsxDataset(out, cache_bytes=0)
    exact, worst = True, float("inf")
    for k, s in first.streams.items():
        if s.kind is StreamKind.CAMERA:
            # every 8th of the first 200 frames keeps memory low on 640x480 cameras
            idx = np.arange(0, min(200, s.num_samples), 8)
            worst = min(worst, psnr(ds.read_indices(0, k, idx), s.data[idx]))
        else:
            got = ds.read(0, k)
            exact &= bool(np.array_equal(got, s.data))
            exact &= bool(np.array_equal(ds.timestamps(0, k), s.timestamps))
    del first, ep, s  # free decoded frames before decoding the rest
    for e in range(1, ds.num_episodes):
        ds.episode(e)  # every episode decodes
    result = {
        "format": reader.format_name,
        "episodes": reader.num_episodes,
        "packed_episodes": n,
        "streams": streams,
        "first_episode_read_s": round(read_s, 2),
        "pack_s": round(pack_s, 2),
        "decoded_bytes": decoded,
        "packed_bytes": manifest["total_bytes"],
        "lowdim_bit_exact": exact,
        "camera_psnr_min_db": round(float(worst), 1),
    }
    ok = bool(exact and worst >= PSNR_FLOOR)
    print(
        f"{'ok ' if ok else 'BAD'} {name}: {reader.num_episodes} episodes, packed {n} in "
        f"{pack_s:.1f} s, {human_bytes(decoded)} -> {human_bytes(manifest['total_bytes'])}, "
        f"low-dim exact {exact}, camera PSNR min {worst:.1f} dB",
        flush=True,
    )
    result["ok"] = ok
    return result


LEROBOT_CHECK = """
import json, sys, numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset(repo_id="local/export", root=sys.argv[1])
cam = ds.meta.camera_keys[0]
frame = (ds[int(sys.argv[2])][cam].numpy() * 255).round().astype("uint8").transpose(1, 2, 0)
np.save(sys.argv[3], frame)
acts = np.stack([ds[i]["action"].numpy() for i in range(len(ds))])
np.save(sys.argv[4], acts)
print(json.dumps({"episodes": ds.num_episodes, "frames": ds.num_frames, "fps": ds.fps}))
"""


def check_export(packed: Path, out: Path, lerobot_python: str) -> dict[str, Any]:
    from gripstream.export import export_lerobot

    ds = GsxDataset(packed, cache_bytes=0)
    eps = [ds.episode(i) for i in range(ds.num_episodes)]
    export_lerobot(eps, out)
    frame_i = sum(e.streams["action"].num_samples for e in eps) // 2
    res = subprocess.run(
        [
            lerobot_python,
            "-c",
            LEROBOT_CHECK,
            str(out),
            str(frame_i),
            str(out / "frame.npy"),
            str(out / "actions.npy"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    meta = json.loads(res.stdout.strip().splitlines()[-1])
    actions = np.concatenate([e.streams["action"].data for e in eps])
    cams = [k for k, s in eps[0].streams.items() if s.kind is StreamKind.CAMERA]
    frames = np.concatenate([e.streams[cams[0]].data for e in eps])
    exact = bool(np.array_equal(np.load(out / "actions.npy"), actions))
    p = psnr(np.load(out / "frame.npy"), frames[frame_i])
    print(
        f"{'ok ' if exact else 'BAD'} LeRobot export: LeRobot {meta} loads it, actions bit-exact "
        f"{exact}, frame {frame_i} PSNR vs gsx {p:.1f} dB",
        flush=True,
    )
    return {**meta, "actions_bit_exact": exact, "frame_psnr_db": round(p, 1), "ok": exact}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data/real_formats"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/real_formats_out"))
    ap.add_argument("--max-episodes", type=int, default=30)
    ap.add_argument("--lerobot-python", help="Python with lerobot installed, for the export check")
    args = ap.parse_args()

    import shutil

    shutil.rmtree(args.out_dir, ignore_errors=True)
    srcs = prepare(args.data_dir)
    results: dict[str, Any] = {}
    for name in ("zarr", "rlds", "mcap", "video"):
        results[name] = check(name, srcs[name], args.out_dir / name, args.max_episodes)

    a = open_dataset(srcs["ros1"]).read_episode(0)
    b = open_dataset(srcs["mcap"]).read_episode(0)
    # the MCAP conversion leaves the depth topic out; m19_depth_real.py checks depth
    a.streams = {k: v for k, v in a.streams.items() if v.kind is not StreamKind.DEPTH}
    same = set(a.streams) == set(b.streams) and all(
        np.array_equal(a.streams[k].data, b.streams[k].data)
        and np.array_equal(a.streams[k].timestamps, b.streams[k].timestamps)
        for k in a.streams
    )
    print(
        f"{'ok ' if same else 'BAD'} ROS1 bag and its MCAP conversion read identically", flush=True
    )
    results["ros1_vs_mcap_identical"] = bool(same)
    del a, b

    if args.lerobot_python:
        results["export_lerobot"] = check_export(
            args.out_dir / "zarr", args.out_dir / "zarr_lerobot", args.lerobot_python
        )
    out = Path(__file__).resolve().parent / "results" / "formats_real_data.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"results: {out}")


if __name__ == "__main__":
    main()
