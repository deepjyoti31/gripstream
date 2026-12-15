"""M23 check: HDF5, Zarr and RLDS exports of real datasets, loaded by each format's own tools.

    uv run python benchmarks/m23_exports.py --data-dir ../data \\
        --robomimic-python /path/to/robomimic-env/bin/python \\
        --tfds-python /path/to/tfds-env/bin/python \\
        --zarr2-python /path/to/zarr2-env/bin/python

Sources (the first `--episodes` episodes of each, packed to .gsx with default options):

- `lerobot/aloha_static_coffee` (`--aloha`, a LeRobot folder or Hub id): four 480x640
  cameras, 14-dim state, effort and action at 50 Hz
- the TUM RGB-D `freiburg1_xyz` ROS1 bag: RGB, float32 Kinect depth with intrinsics, IMU
- Open X-Embodiment shards: NYU Franka Play (two cameras, int32 depth, language embeddings)
  and ManiSkill (uint16 depth PNGs, poses, camera matrices); downloaded by
  `m19_depth_real.prepare` into `--data-dir` if missing

Each packed dataset is exported to robomimic HDF5, ALOHA HDF5, a Zarr replay buffer and RLDS
(JPEG cameras). For every export the script records time and size, then

- reads it back through gripstream's readers: low-dim, depth and point cloud streams must
  equal the packed data on the step grid bit for bit; cameras too for the lossless targets,
  by PSNR for JPEG;
- loads it with the target's own tools in separate environments (each optional): robomimic's
  `SequenceDataset` as its default config builds it (obs, next_obs, actions), TensorFlow
  Datasets' `builder_from_directory`, and zarr-python 2 (the version Diffusion Policy pins)
  reading episodes as Diffusion Policy's `ReplayBuffer` does. The helpers `m23_check_*.py`
  print digests of every value they load, which must equal digests of the packed data (JPEG
  camera frames are compared by PSNR).

Results go to `benchmarks/results/m23_exports.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.export import export
from gripstream.export.common import StreamPlan, episode_grid, resample_hold
from gripstream.format import GsxDataset, PackOptions
from gripstream.format.writer import pack
from gripstream.ingest import open_dataset
from gripstream.ingest.base import ExportMap
from gripstream.schema import Episode, Stream, StreamKind
from gripstream.video import psnr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
TARGETS = {
    "robomimic": ("hdf5", {"layout": "robomimic"}),
    "aloha": ("hdf5", {"layout": "aloha"}),
    "zarr": ("zarr", {}),
    "rlds": ("rlds", {"image_format": "jpeg"}),
}


def digest(arr: np.ndarray) -> str:
    """Same scheme as the helpers: dtype and per-step shape, then the steps' bytes."""
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256(f"{a.dtype.str}{a.shape[1:]}".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def du(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def pack_source(name: str, src: str | Path, work: Path, episodes: int) -> Path:
    out = work / f"{name}_gsx"
    if (out / "manifest.json").exists():
        return out
    reader = open_dataset(src)
    n = min(episodes, reader.num_episodes)
    t0 = time.perf_counter()
    pack((reader.read_episode(i) for i in range(n)), out, PackOptions())
    print(f"  packed {n} episodes in {time.perf_counter() - t0:.0f} s", flush=True)
    return out


def run_helper(python: str, script: str, *args: str) -> dict[str, Any]:
    r = subprocess.run(
        [python, str(HERE / script), *args], capture_output=True, text=True, check=False
    )
    if r.returncode != 0:
        return {"error": (r.stderr or r.stdout)[-2000:]}
    return dict(json.loads(r.stdout.strip().splitlines()[-1]))


def plan_of(ds: GsxDataset) -> StreamPlan:
    """The export's stream plan from the manifest (no episode is decoded)."""
    stubs = {
        n: Stream(
            n,
            StreamKind(sp["kind"]),
            np.empty((0, *sp["shape"]), dtype=sp["dtype"]),
            np.zeros(0),
        )
        for n, sp in ds.manifest["streams"].items()
    }
    return StreamPlan(Episode(0, stubs), lambda s, used: s.name)


def grid_streams(ds: GsxDataset, i: int, plan: StreamPlan, fps: float) -> Any:
    """Yield (name, packed samples on the export's step grid) one stream at a time, so a
    4-camera episode is never held twice."""
    stubs = {
        n: Stream(n, p.kind, np.empty((len(ts), 0)), ts)
        for n, p in plan.streams.items()
        for ts in [ds.timestamps(i, n)]
    }
    grid = episode_grid(Episode(i, stubs), fps)
    for name, p in plan.streams.items():
        data = resample_hold(stubs[name].timestamps, ds.read(i, name), grid)
        yield name, data if str(data.dtype) == p.dtype else data.astype(p.dtype)


def readback(target: str, res: dict[str, Any], ds: GsxDataset, emap: ExportMap) -> dict[str, Any]:
    """Every stream read back through gripstream equals the packed data on the step grid."""
    reader = open_dataset(res["path"])
    plan = plan_of(ds)
    out: dict[str, Any] = {"episodes": reader.num_episodes, "mismatches": [], "camera_psnr": {}}
    for i in range(ds.num_episodes):
        got = reader.read_episode(i)
        if set(got.streams) != set(plan.streams):
            diff = sorted(set(got.streams) ^ set(plan.streams))
            out["mismatches"].append(f"episode {i}: streams {diff}")
        for name, w in grid_streams(ds, i, plan, emap.fps):
            g = got.streams.pop(name).data
            if plan.streams[name].kind is StreamKind.CAMERA and target == "rlds":
                p = float(psnr(g, w))
                out["camera_psnr"][name] = min(out["camera_psnr"].get(name, 99.0), round(p, 2))
            elif (
                g.dtype != w.dtype or g.shape != w.shape or not np.array_equal(g, w, equal_nan=True)
            ):
                out["mismatches"].append(f"episode {i}: {name}")
            del g, w
        del got
    out["exact"] = not out["mismatches"]
    return out


def robomimic_check(
    python: str, res: dict[str, Any], ds: GsxDataset, emap: ExportMap
) -> dict[str, Any]:
    got = run_helper(python, "m23_check_robomimic.py", res["path"])
    if "error" in got:
        return got
    plan = plan_of(ds)
    bad = []
    for i in range(ds.num_episodes):
        demo = got["demos"][f"demo_{i}"]
        for name, arr in grid_streams(ds, i, plan, emap.fps):
            spec = emap.streams[name]
            key = str(spec["key"])
            if key == "actions":
                if demo["actions"] != digest(arr.astype(np.float32)):
                    bad.append(f"demo_{i}: actions")
                continue
            if not key.startswith("obs/"):
                continue
            k = key.removeprefix("obs/")
            if spec["kind"] == "depth":
                arr = arr[..., None]
            nxt = np.concatenate([arr[1:], arr[-1:]])
            if demo["obs"][k] != digest(arr):
                bad.append(f"demo_{i}: obs/{k}")
            if demo["next_obs"][k] != digest(nxt):
                bad.append(f"demo_{i}: next_obs/{k}")
    return {
        "samples": got["num_samples"],
        "modalities": got["modalities"],
        "batch": got["batch"],
        "seconds": got["seconds"],
        "mismatches": bad,
        "same_values": not bad,
    }


def tfds_check(
    python: str, res: dict[str, Any], ds: GsxDataset, emap: ExportMap, work: Path
) -> dict[str, Any]:
    prefix = work / "tfds_frames"
    every = 25
    got = run_helper(python, "m23_check_tfds.py", res["path"], str(prefix), str(every))
    if "error" in got:
        return got
    feats = json.loads((Path(res["path"]) / "features.json").read_text())
    plan = plan_of(ds)
    bad: list[str] = []
    psnrs: dict[str, float] = {}
    terminal_mapped = any(s["key"] == "steps/is_terminal" for s in emap.streams.values())
    for i in range(ds.num_episodes):
        task = ds.manifest["episodes"][i].get("task")
        tf_ep = got["episodes"][i]
        if tf_ep["texts"] != [task or ""]:
            bad.append(f"episode {i}: language_instruction {tf_ep['texts']}")
        n = int(tf_ep["steps"])
        first = np.zeros(n, dtype=bool)
        last = first.copy()
        first[0], last[-1] = True, True
        expect = {"is_first": first, "is_last": last}
        if not terminal_mapped:
            expect["is_terminal"] = last
        frames = np.load(f"{prefix}_{i}.npz")
        for name, arr in grid_streams(ds, i, plan, emap.fps):
            if arr.shape[0] != n:
                bad.append(f"episode {i}: {n} steps in TFDS, {arr.shape[0]} in the source")
                break
            spec = emap.streams[name]
            key = str(spec["key"]).removeprefix("steps/")
            leaf: Any = feats["featuresDict"]["features"]["steps"]["sequence"]["feature"]
            for part in key.split("/"):
                leaf = leaf["featuresDict"]["features"][part]
            if spec["kind"] == "camera":
                p = float(psnr(frames[key.replace("/", ".")], arr[::every]))
                psnrs[name] = min(psnrs.get(name, 99.0), round(p, 2))
            elif "image" in leaf:  # uint16 depth PNG
                expect[key] = arr[..., None]
            elif key == "is_terminal":
                expect[key] = arr.reshape(n) != 0
            elif not leaf["tensor"]["shape"]:
                expect[key] = arr.reshape(n)
            else:
                expect[key] = arr
        for key, arr in expect.items():
            if tf_ep["digests"].get(key) != digest(arr):
                bad.append(f"episode {i}: {key}")
    return {
        "name": got["name"],
        "num_examples": got["num_examples"],
        "seconds": got["seconds"],
        "camera_psnr_vs_source": psnrs,
        "mismatches": bad,
        "same_values": not bad,
    }


def zarr2_check(
    python: str, res: dict[str, Any], ds: GsxDataset, emap: ExportMap
) -> dict[str, Any]:
    got = run_helper(python, "m23_check_zarr2.py", res["path"])
    if "error" in got:
        return got
    plan = plan_of(ds)
    hashes: dict[str, Any] = {}
    ends = []
    total = 0
    for i in range(ds.num_episodes):
        n = 0
        for name, arr in grid_streams(ds, i, plan, emap.fps):
            n = arr.shape[0]
            key = str(emap.streams[name]["key"])
            if key not in hashes:
                a = np.ascontiguousarray(arr)
                hashes[key] = hashlib.sha256(f"{a.dtype.str}{a.shape[1:]}".encode())
            hashes[key].update(np.ascontiguousarray(arr).tobytes())
        total += n
        ends.append(total)
    bad = [k for k, h in hashes.items() if got["digests"].get(k) != h.hexdigest()]
    if got["episode_ends"] != ends:
        bad.append("episode_ends")
    return {
        "zarr": got["zarr"],
        "n_episodes": got["n_episodes"],
        "arrays": got["arrays"],
        "mismatches": bad,
        "same_values": not bad,
    }


def run(name: str, src: str | Path, args: argparse.Namespace) -> dict[str, Any]:
    print(f"\n== {name}", flush=True)
    work = args.work_dir / name
    work.mkdir(parents=True, exist_ok=True)
    gsx = pack_source(name, src, args.work_dir, args.episodes)
    ds = GsxDataset(gsx)
    result: dict[str, Any] = {
        "source": str(src),
        "episodes": ds.num_episodes,
        "gsx_bytes": du(gsx),
        "streams": {
            k: {"kind": sp["kind"], "dtype": sp["dtype"], "shape": sp["shape"]}
            for k, sp in ds.manifest["streams"].items()
        },
        "targets": {},
    }
    for target, (to, opts) in TARGETS.items():
        if target == "aloha" and "action" not in ds.stream_names:
            result["targets"][target] = {"skipped": "no action stream (ALOHA files need one)"}
            print(f"  {target}: skipped, no action stream", flush=True)
            continue
        out = work / target
        if out.exists():
            shutil.rmtree(out)
        t0 = time.perf_counter()
        res = export(ds, out, to, **({**opts, "name": name} if to == "rlds" else opts))
        secs = time.perf_counter() - t0
        path = Path(res["path"])
        if to == "hdf5" and opts["layout"] == "robomimic":
            emap = ExportMap.parse(_h5_attr(path))
        elif to == "hdf5":
            emap = ExportMap.parse(_h5_attr(path / "episode_0.hdf5"))
            res["path"] = str(path)
        elif to == "zarr":
            emap = ExportMap.parse(json.loads((path / ".zattrs").read_text())["gripstream"])
        else:
            emap = ExportMap.parse((path / "gripstream.json").read_text())
        assert emap is not None
        entry: dict[str, Any] = {
            "seconds": round(secs, 1),
            "bytes": du(out),
            "fps": res["fps"],
            "steps": res["steps"],
            "keys": res["streams"],
        }
        entry["readback"] = readback(target, res, ds, emap)
        print(
            f"  {target}: {secs:.1f} s, {entry['bytes'] / 1e6:.1f} MB, readback "
            f"{'exact' if entry['readback']['exact'] else entry['readback']['mismatches'][:5]}"
            f" {entry['readback']['camera_psnr'] or ''}",
            flush=True,
        )
        if target == "robomimic" and args.robomimic_python:
            entry["robomimic"] = robomimic_check(args.robomimic_python, res, ds, emap)
            print(f"    robomimic: {_summary(entry['robomimic'])}", flush=True)
        if target == "rlds" and args.tfds_python:
            entry["tfds"] = tfds_check(args.tfds_python, res, ds, emap, work)
            print(f"    tfds: {_summary(entry['tfds'])}", flush=True)
        if target == "zarr" and args.zarr2_python:
            entry["zarr2"] = zarr2_check(args.zarr2_python, res, ds, emap)
            print(f"    zarr-python 2: {_summary(entry['zarr2'])}", flush=True)
        result["targets"][target] = entry
        if not args.keep:
            shutil.rmtree(out, ignore_errors=True)
    return result


def _h5_attr(path: Path) -> Any:
    import h5py

    with h5py.File(path, "r") as f:
        return f.attrs["gripstream"]


def _summary(r: dict[str, Any]) -> str:
    if "error" in r:
        return "ERROR " + r["error"][-400:]
    extra = r.get("camera_psnr_vs_source") or ""
    return f"same values: {r['same_values']} {r['mismatches'][:5] or ''} {extra}"


def main() -> None:
    from m19_depth_real import prepare

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/m23_exports"))
    ap.add_argument("--aloha", default="lerobot/aloha_static_coffee")
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--only", nargs="*", help="aloha_static_coffee, tum_fr1_xyz, ...")
    ap.add_argument("--robomimic-python")
    ap.add_argument("--tfds-python")
    ap.add_argument("--zarr2-python")
    ap.add_argument("--keep", action="store_true", help="keep the exports in --work-dir")
    args = ap.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)

    sources: dict[str, str | Path] = {}
    if not args.only or "aloha_static_coffee" in args.only:
        sources["aloha_static_coffee"] = args.aloha
    oxe = [
        k
        for k in ("tum_fr1_xyz", "nyu_franka_play", "maniskill")
        if not args.only or k in args.only
    ]
    if oxe:
        sources.update(prepare(args.data_dir, oxe))
    out = HERE / "results" / "m23_exports.json"
    results: dict[str, Any] = {"episodes_per_source": args.episodes, "sources": {}}
    if args.only and out.exists():  # a partial run updates the earlier results
        results = json.loads(out.read_text())
    for name, src in sources.items():
        results["sources"][name] = run(name, src, args)
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
