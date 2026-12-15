"""M19 check: depth images and point clouds on real data.

    uv run python benchmarks/m19_depth_real.py --data-dir ../data

Downloads (cached in `--data-dir`, about 760 MB):

- the TUM RGB-D `freiburg1_xyz` ROS1 bag: Kinect depth as `32FC1` metres with `CameraInfo`
- one shard each of three Open X-Embodiment RLDS datasets with depth: ManiSkill (uint16 PNG
  images), NYU Franka Play (int32 tensors) and Stanford RoboCook (float32 tensors in mm)

Each source is packed twice, with depth as lossless FFV1 `gray16le` (the default) and as
byte-shuffled zstd (`--depth-codec zstd`). Only the depth streams are packed, so the timings
are about depth. For each source the script reports:

- depth bytes for each codec and the ratio (M19 target: FFV1 at least 2x smaller)
- integer depth: bit-exact; float depth: the worst error in metres against half a step
- point clouds from the loader (every pixel, `sampling="uniform"`) against an independent
  back-projection of the source depth with the same intrinsics
- random single-frame read time for each codec, and the loader rate with the default
  1024-point farthest-point-sampled cloud

Results go to `benchmarks/results/m19_depth_real.json`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.depth import Intrinsics, PointCloudSpec
from gripstream.format import GsxDataset, PackOptions
from gripstream.format.writer import pack
from gripstream.ingest import open_dataset
from gripstream.loader import GsxFrameDataset
from gripstream.schema import Episode, StreamKind

HERE = Path(__file__).resolve().parent
TUM_BAG = "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.bag"
GCS = "https://storage.googleapis.com/gresearch/robotics/{ds}/0.1.0/{file}"
OXE = {
    "maniskill": (
        "maniskill_dataset_converted_externally_to_rlds",
        "train.tfrecord-00002-of-01024",
    ),
    "nyu_franka_play": (
        "nyu_franka_play_dataset_converted_externally_to_rlds",
        "train.tfrecord-00005-of-00032",
    ),
    "stanford_robocook": (
        "stanford_robocook_converted_externally_to_rlds",
        "train.tfrecord-00001-of-00923",
    ),
}


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}", flush=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    return dest


def prepare(data: Path, only: list[str] | None) -> dict[str, Path]:
    srcs: dict[str, Path] = {}
    if not only or "tum_fr1_xyz" in only:
        srcs["tum_fr1_xyz"] = fetch(TUM_BAG, data / "ros" / "fr1_xyz.bag")
    for key, (ds, shard) in OXE.items():
        if only and key not in only:
            continue
        folder = data / "oxe" / ds
        for f in ("dataset_info.json", "features.json", f"{ds}-{shard}"):
            fetch(GCS.format(ds=ds, file=f), folder / f)
        srcs[key] = folder
    return srcs


def depth_only(ep: Episode) -> Episode:
    return Episode(
        index=ep.index,
        streams={k: s for k, s in ep.streams.items() if s.kind is StreamKind.DEPTH},
        task=ep.task,
        metadata=ep.metadata,
    )


def depth_bytes(ds: GsxDataset) -> int:
    total = 0
    for e in range(ds.num_episodes):
        for k in ds.stream_names:
            total += sum(c[1] for c in ds._stream(e, k).chunks)
    return total


def errors(src: np.ndarray, got: np.ndarray, unit: float, step: float) -> dict[str, Any]:
    """Worst error in metres over pixels valid in the source, and how validity changed.
    `tiny_px` counts valid source pixels below half a step, which stepped chunks store as
    invalid."""
    if src.dtype.kind in "iu":
        return {"bit_exact": bool(got.dtype == src.dtype and np.array_equal(got, src))}
    s = src.astype(np.float64)
    g = got.astype(np.float64)
    sv = np.isfinite(s) & (s > 0)
    gv = np.isfinite(g) & (g > 0)
    both = sv & gv
    err = float(np.abs(g[both] - s[both]).max()) * unit if both.any() else 0.0
    lost = sv & ~gv
    tiny = lost & (s < step / 2)
    return {
        "bit_exact": bool(np.array_equal(got, src, equal_nan=True)),
        "max_error_m": err,
        "tiny_px": int(tiny.sum()),
        "lost_valid_px": int((lost & ~tiny).sum()),
        "new_valid_px": int((gv & ~sv).sum()),
    }


def reference_cloud(depth_m: np.ndarray, intr: Intrinsics, floor: float = 0.0) -> np.ndarray:
    """Pinhole back-projection of every valid pixel, row-major, written independently of
    `gripstream.depth.backproject`. Depths at or below `floor` metres count as invalid."""
    rows, cols = np.nonzero(np.isfinite(depth_m) & (depth_m > floor))
    z = depth_m[rows, cols]
    return np.stack([(cols - intr.cx) * z / intr.fx, (rows - intr.cy) * z / intr.fy, z], axis=1)


def check_clouds(
    out: Path,
    eps: list[Episode],
    streams: dict[str, Any],
    frames: int,
    bound_m: dict[str, float],
    floor: dict[str, float],
) -> dict[str, Any]:
    res: dict[str, Any] = {}
    rng = np.random.default_rng(0)
    for k, meta in streams.items():
        h, w = meta["shape"][:2]
        intr = Intrinsics.from_any(
            meta.get("intrinsics") or (float(w), float(w), (w - 1) / 2, (h - 1) / 2)
        )
        unit = float(meta["depth_unit"])
        worst, mism, rate = 0.0, 0, 0.0
        for e in range(len(eps)):
            ds = GsxFrameDataset(
                out,
                streams=[k],
                anchor=k,
                episodes=[e],
                point_clouds={
                    "pc": PointCloudSpec(k, num_points=h * w, sampling="uniform", intrinsics=intr)
                },
            )
            src = eps[e].streams[k].data
            for t in rng.choice(src.shape[0], size=min(frames, src.shape[0]), replace=False):
                item = ds[int(t)]
                d = src[t].astype(np.float64) * unit
                ref = reference_cloud(d, intr, floor.get(k, 0.0))
                n = ref.shape[0]
                got_n = int(item["pc_valid"].sum())
                if got_n != n:
                    mism += 1
                    continue
                worst = max(worst, float(np.abs(item["pc"][:n] - ref).max()))
        # loader rate with the default 1024-point FPS cloud
        ds = GsxFrameDataset(
            out, streams=[k], anchor=k, point_clouds={"pc": PointCloudSpec(k, intrinsics=intr)}
        )
        idx = rng.choice(len(ds), size=min(50, len(ds)), replace=False)
        t0 = time.perf_counter()
        for i in idx:
            ds[int(i)]
        rate = len(idx) / (time.perf_counter() - t0)
        # the stored depth may differ by half a step (float sources); x and y scale with z
        lever = 1.0 + max(abs(0 - intr.cx), abs(w - 1 - intr.cx)) / intr.fx
        lever = max(lever, 1.0 + max(abs(0 - intr.cy), abs(h - 1 - intr.cy)) / intr.fy)
        bound = bound_m.get(k, 0.0) * lever + 1e-5
        res[k] = {
            "intrinsics": intr.to_dict(),
            "max_abs_diff_m": worst,
            "bound_m": bound,
            "matches": bool(mism == 0 and worst <= bound),
            "point_count_mismatches": mism,
            "fps1024_samples_per_s": round(rate, 1),
        }
    return res


def read_ms(out: Path, eps: list[Episode], n: int = 60) -> float:
    ds = GsxDataset(out, cache_bytes=0)
    rng = np.random.default_rng(1)
    names = ds.stream_names
    picks = []
    for _ in range(n):
        e = int(rng.integers(len(eps)))
        k = names[int(rng.integers(len(names)))]
        t = int(rng.integers(eps[e].streams[k].data.shape[0]))
        picks.append((e, k, t))
    t0 = time.perf_counter()
    for e, k, t in picks:
        ds.read_indices(e, k, np.array([t]))
    return (time.perf_counter() - t0) / n * 1000


def run(name: str, src: Path, work: Path, max_episodes: int) -> dict[str, Any]:
    print(f"\n== {name}", flush=True)
    t0 = time.perf_counter()
    reader = open_dataset(src)
    n = min(max_episodes, reader.num_episodes)
    eps = [depth_only(reader.read_episode(i)) for i in range(n)]
    read_s = time.perf_counter() - t0
    first = eps[0]
    if not first.streams:
        raise SystemExit(f"{name}: no depth streams found")
    raw = sum(s.data.nbytes for ep in eps for s in ep.streams.values())
    res: dict[str, Any] = {
        "source": str(src),
        "episodes": n,
        "read_s": round(read_s, 1),
        "streams": {
            k: {
                "dtype": str(s.data.dtype),
                "shape": list(s.data.shape[1:]),
                "frames": int(sum(ep.streams[k].data.shape[0] for ep in eps)),
                "rate_hz": round(s.rate_hz, 2),
                "min": float(np.nanmin(s.data)),
                "max": float(np.nanmax(s.data)),
                "nan_frac": float(np.isnan(s.data).mean()) if s.data.dtype.kind == "f" else 0.0,
            }
            for k, s in first.streams.items()
        },
        "raw_bytes": raw,
    }
    for codec in ("ffv1", "zstd"):
        out = work / f"{name}_{codec}"
        shutil.rmtree(out, ignore_errors=True)
        t1 = time.perf_counter()
        manifest = pack(eps, out, PackOptions(depth_codec=codec), name=name)
        pack_s = time.perf_counter() - t1
        ds = GsxDataset(out, cache_bytes=0)
        size = depth_bytes(ds)
        per: dict[str, Any] = {}
        for k in first.streams:
            meta = manifest["streams"][k]
            unit = float(meta["depth_unit"])
            step = float(meta.get("depth_step", 0.0))
            checks = [
                errors(ep.streams[k].data, ds.read(e, k), unit, step) for e, ep in enumerate(eps)
            ]
            chunks = tables = 0
            for e in range(n):
                sm = ds._episode_footer(e)["streams"][k]
                chunks += len(sm["chunks"])
                tables += int(sm.get("depth_tables", 0))
            entry: dict[str, Any] = {
                "depth_unit_m": unit,
                "codec": ds._episode_footer(0)["streams"][k]["codec"],
                "chunks_with_value_table": f"{tables}/{chunks}",
                "bit_exact": all(c["bit_exact"] for c in checks),
            }
            if "max_error_m" in checks[0]:
                entry |= {
                    "depth_step_m": step * unit,
                    "max_error_m": max(c["max_error_m"] for c in checks),
                    "tiny_px": sum(c["tiny_px"] for c in checks),
                    "lost_valid_px": sum(c["lost_valid_px"] for c in checks),
                    "new_valid_px": sum(c["new_valid_px"] for c in checks),
                }
                step = step * unit
                entry["within_half_step"] = bool(
                    entry["bit_exact"] or entry["max_error_m"] <= step / 2 * (1 + 1e-4) + 1e-9
                )
            per[k] = entry
        res[codec] = {
            "depth_bytes": size,
            "ratio_vs_raw": round(raw / size, 2),
            "pack_s": round(pack_s, 1),
            "random_frame_read_ms": round(read_ms(out, eps), 2),
            "streams": per,
        }
        print(
            f"{codec}: {size / 1e6:.1f} MB ({raw / size:.2f}x of raw) pack {pack_s:.1f}s "
            f"read {res[codec]['random_frame_read_ms']} ms/frame",
            flush=True,
        )
        for k, v in per.items():
            print(f"   {k}: {v}", flush=True)
    res["ffv1_vs_zstd"] = round(res["zstd"]["depth_bytes"] / res["ffv1"]["depth_bytes"], 2)
    print(f"FFV1 is {res['ffv1_vs_zstd']}x smaller than byte-shuffle zstd", flush=True)
    ffv1 = GsxDataset(work / f"{name}_ffv1").manifest["streams"]
    bound, floor = {}, {}
    for k, v in res["ffv1"]["streams"].items():
        tables, chunks = (int(x) for x in v["chunks_with_value_table"].split("/"))
        if v.get("depth_step_m") and tables < chunks:  # stepped chunks: within half a step
            bound[k] = floor[k] = float(v["depth_step_m"]) / 2
    res["point_clouds"] = check_clouds(work / f"{name}_ffv1", eps, ffv1, 5, bound, floor)
    for k, v in res["point_clouds"].items():
        print(f"   cloud {k}: {v}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/m19_depth"))
    ap.add_argument("--max-episodes", type=int, default=3)
    ap.add_argument("--only", nargs="*", help="tum_fr1_xyz, maniskill, nyu_franka_play, ...")
    args = ap.parse_args()
    srcs = prepare(args.data_dir, args.only)
    results = {name: run(name, src, args.work_dir, args.max_episodes) for name, src in srcs.items()}
    out = HERE / "results" / "m19_depth_real.json"
    if args.only and out.exists():
        results = json.loads(out.read_text()) | results
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
