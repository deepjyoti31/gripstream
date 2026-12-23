"""Long episodes in bounded memory (M61): peak memory, the same packs, and no slower.

    uv run python benchmarks/m61_long_episodes.py --so101 lerobot/svla_so101_pickplace \\
        --aloha lerobot/aloha_static_coffee --pusht lerobot/pusht \\
        --baseline ../old/src --work /tmp/m61

Every pack runs in a process of its own. Peak memory is the kernel's high-water mark of its
resident memory (`VmHWM`).

- **long**: one LeRobot episode of 10 minutes with 4 cameras at 480x640 and 30 fps, 66 GB of
  pixels, packed with the default settings. Its videos are SO-101 footage, repeated;
- **hdf5**: an ALOHA-style HDF5 episode, `--hdf5-cameras` raw 480x640 streams at 50 fps, of 1
  and of 4 minutes;
- **same**: SO-101 and ALOHA packed with FFV1 from episodes read whole, and from windows: the
  fingerprints, and whether the shards are the same byte for byte;
- **speed**: seconds to pack SO-101, ALOHA and pusht with FFV1 and with the default AV1, against
  `--baseline`, the `src` folder of a checkout from before M61, in the order A B B A, and the
  CPU time of each, which other programs on the machine disturb less.

Results go to `benchmarks/results/m61_long_episodes.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent


# -- in a child process ----------------------------------------------------------------------------


def child(job: dict[str, Any]) -> dict[str, Any]:
    from gripstream.format import PackOptions, pack
    from gripstream.format.writer import pack_reader
    from gripstream.ingest import open_dataset
    from gripstream.jetson import default_memory_budget

    out = Path(job["out"])
    shutil.rmtree(out, ignore_errors=True)
    reader = open_dataset(job["source"])
    n = min(job["episodes"] or reader.num_episodes, reader.num_episodes)
    opts = PackOptions(codec=job["codec"]) if job["codec"] else PackOptions()
    t = time.perf_counter()
    if job.get("whole"):
        m = pack((reader.read_episode(i) for i in range(n)), out, opts, name=reader.name)
    else:
        budget = default_memory_budget()
        m = pack_reader(reader, out, opts, positions=range(n), memory_budget=budget)
    seconds = time.perf_counter() - t
    used = resource.getrusage(resource.RUSAGE_SELF)
    shards = hashlib.sha256()
    for f in sorted((out / "shards").iterdir()):
        with f.open("rb") as fh:
            while block := fh.read(1 << 24):
                shards.update(block)
    status = Path("/proc/self/status").read_text()
    peak = next(x for x in status.splitlines() if x.startswith("VmHWM")).split()[1]
    size = m["total_bytes"]
    shutil.rmtree(out)
    return {
        "s": round(seconds, 1),
        "cpu_s": round(used.ru_utime + used.ru_stime, 1),
        "peak_gb": round(int(peak) * 1024 / 1e9, 2),
        "frames": m["num_frames"],
        "pack_mb": round(size / 1e6, 1),
        "fingerprint": m["fingerprint"],
        "shards": shards.hexdigest(),
    }


def run(src: Path | None = None, **job: Any) -> dict[str, Any]:
    env = dict(os.environ)
    if src is not None:
        env["PYTHONPATH"] = str(src)
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", json.dumps(job)]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode:
        raise SystemExit(p.stderr)
    out: dict[str, Any] = json.loads(p.stdout.splitlines()[-1])
    return out


# -- sources ---------------------------------------------------------------------------------------


def footage(so101: str, camera: int, n: int) -> Iterator[np.ndarray[Any, Any]]:
    """`n` frames of one SO-101 camera, its first episodes over and over."""
    from gripstream.ingest import open_dataset

    reader = open_dataset(so101)
    done = 0
    while done < n:
        for i in range(8):
            ep = reader.open_episode(i)
            name = sorted(s for s in ep.streams if ".images." in s)[camera]
            for frame in ep.streams[name].data:
                yield frame
                done += 1
                if done == n:
                    return


def make_lerobot(root: Path, so101: str, minutes: float) -> Path:
    """A LeRobot v2.1 dataset with one long episode of 4 cameras."""
    import av
    import pyarrow as pa
    import pyarrow.parquet as pq

    n, fps = int(minutes * 60 * 30), 30
    cams = [f"observation.images.cam{k}" for k in range(4)]
    if (root / "meta" / "tasks.jsonl").exists():
        return root

    def write(k: int) -> None:
        path = root / "videos" / "chunk-000" / cams[k] / "episode_000000.mp4"
        path.parent.mkdir(parents=True, exist_ok=True)
        with av.open(str(path), "w") as out:
            stream = out.add_stream("libx264", rate=fps)
            ctx = stream.codec_context
            ctx.width, ctx.height, ctx.pix_fmt = 640, 480, "yuv420p"
            ctx.options = {"crf": "20", "preset": "ultrafast", "g": "30"}
            for frame in footage(so101, k, n):
                out.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
            out.mux(stream.encode())

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(write, range(2)))
    for k in (2, 3):
        shutil.copytree(
            root / "videos" / "chunk-000" / cams[k - 2], root / "videos" / "chunk-000" / cams[k]
        )
    t = np.arange(n) / fps
    joints = np.sin(t[:, None] * np.arange(1, 7) / 3).astype(np.float32)
    data = root / "data" / "chunk-000" / "episode_000000.parquet"
    data.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "observation.state": pa.array(list(joints)),
                "action": pa.array(list(np.roll(joints, -1, axis=0))),
                "timestamp": t.astype(np.float32),
                "episode_index": np.zeros(n, np.int64),
                "task_index": np.zeros(n, np.int64),
            }
        ),
        data,
    )
    low = {"dtype": "float32", "shape": [6], "names": None}
    video = {"dtype": "video", "shape": [480, 640, 3], "names": ["height", "width", "channels"]}
    info = {
        "codebase_version": "v2.1",
        "fps": fps,
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}"
        ".mp4",
        "features": {"observation.state": low, "action": low, **dict.fromkeys(cams, video)},
    }
    meta = root / "meta"
    meta.mkdir(exist_ok=True)
    (meta / "info.json").write_text(json.dumps(info))
    row = {"episode_index": 0, "tasks": ["pick"], "length": n}
    (meta / "episodes.jsonl").write_text(json.dumps(row) + "\n")
    (meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": "pick"}) + "\n")
    return root


def make_hdf5(path: Path, so101: str, minutes: float, cameras: int) -> Path:
    """An episode in ALOHA's layout: one HDF5 chunk per frame, not compressed."""
    import h5py

    n = int(minutes * 60 * 50)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    clip = np.stack(list(footage(so101, 0, 500)))
    tmp = path.with_suffix(".tmp")
    with h5py.File(tmp, "w") as f:
        f.create_dataset("action", data=np.zeros((n, 14), np.float32))
        obs = f.create_group("observations")
        obs.create_dataset("qpos", data=np.zeros((n, 14), np.float32))
        for k in range(cameras):
            shape = (n, 480, 640, 3)
            ds = obs.create_dataset(f"images/cam{k}", shape, np.uint8, chunks=(1, *shape[1:]))
            for a in range(0, n, 500):
                ds[a : a + 500] = clip[: min(500, n - a)]
    tmp.rename(path)
    return path


# -- parts -----------------------------------------------------------------------------------------


def long_episode(args: argparse.Namespace) -> dict[str, Any]:
    source = make_lerobot(args.work / "long", args.so101, args.minutes)
    r = run(source=str(source), out=str(args.work / "p"), episodes=1, codec="")
    decoded = r["frames"] * 4 * 480 * 640 * 3 / 1e9
    return {"minutes": args.minutes, "cameras": 4, "decoded_gb": round(decoded, 1), **slim(r)}


def hdf5(args: argparse.Namespace) -> dict[str, Any]:
    out = {}
    for minutes in (1, 4):
        path = args.work / f"h{minutes}_{args.hdf5_cameras}" / "episode_0.hdf5"
        make_hdf5(path, args.so101, minutes, args.hdf5_cameras)
        r = run(source=str(path), out=str(args.work / "p"), episodes=1, codec="")
        out[f"{minutes} min"] = {"file_gb": round(path.stat().st_size / 1e9, 1), **slim(r)}
        path.unlink()
    return out


def same(args: argparse.Namespace) -> dict[str, Any]:
    res = {}
    for name, source, n in (("so101", args.so101, args.episodes), ("aloha", args.aloha, 2)):
        job = {"source": source, "out": str(args.work / "p"), "episodes": n, "codec": "ffv1"}
        whole, windows = run(whole=True, **job), run(**job)
        res[name] = {
            "episodes": n,
            "same_fingerprint": whole["fingerprint"] == windows["fingerprint"],
            "same_shards": whole["shards"] == windows["shards"],
            "peak_gb": {"whole": whole["peak_gb"], "windows": windows["peak_gb"]},
        }
    return res


def speed(args: argparse.Namespace) -> dict[str, Any]:
    res = {}
    for name, source, n in (
        ("so101", args.so101, args.episodes),
        ("aloha", args.aloha, 6),
        ("pusht", args.pusht, 0),
    ):
        for codec in ("ffv1", "av1"):
            job = {"source": source, "out": str(args.work / "p"), "episodes": n, "codec": codec}
            got: dict[str, list[dict[str, Any]]] = {"new": [], "before": []}
            for which in ("new", "before", "before", "new") * args.rounds:
                got[which].append(run(args.baseline if which == "before" else None, **job))
            wall = {k: statistics.mean(r["s"] for r in v) for k, v in got.items()}
            cpu = {k: statistics.mean(r["cpu_s"] for r in v) for k, v in got.items()}
            res[f"{name} {codec}"] = {
                "episodes": n or "all",
                "s": {k: [r["s"] for r in v] for k, v in got.items()},
                "cpu_s": {k: [r["cpu_s"] for r in v] for k, v in got.items()},
                "ratio": round(wall["new"] / wall["before"], 3),
                "cpu_ratio": round(cpu["new"] / cpu["before"], 3),
                "peak_gb": {k: max(r["peak_gb"] for r in v) for k, v in got.items()},
                "same_shards": len({r["shards"] for v in got.values() for r in v}) == 1,
            }
            print(name, codec, json.dumps(res[f"{name} {codec}"]), flush=True)
    return res


def slim(r: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in r.items() if k not in ("fingerprint", "shards")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so101", default="lerobot/svla_so101_pickplace")
    ap.add_argument("--aloha", default="lerobot/aloha_static_coffee")
    ap.add_argument("--pusht", default="lerobot/pusht")
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--work", type=Path, default=Path("/tmp/m61"))
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--hdf5-cameras", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=16, help="of SO-101")
    ap.add_argument("--rounds", type=int, default=2, help="of A B B A")
    ap.add_argument("--only", choices=["long", "hdf5", "same", "speed"])
    ap.add_argument("--child", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        print(json.dumps(child(json.loads(args.child))))
        return
    args.work.mkdir(parents=True, exist_ok=True)
    path = HERE / "results" / "m61_long_episodes.json"
    res = json.loads(path.read_text()) if args.only and path.exists() else {}
    parts = {"long": long_episode, "hdf5": hdf5, "same": same, "speed": speed}
    for name, part in parts.items():
        if args.only in (None, name) and (name != "speed" or args.baseline):
            res[name] = part(args)
            print(name, json.dumps(res[name], indent=1), flush=True)
    path.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
