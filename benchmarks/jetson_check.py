"""M30 check: gripstream on an ARM64 board (NVIDIA Jetson), compared with an x86 reference.

On the board (see docs/guide/jetson.md for the install):

    uv run --no-sync python benchmarks/jetson_check.py

Steps, each reported in the summary and in `jetson_check.json` (`--out`):

1. environment: board model, Jetson Linux (L4T) and JetPack release, CUDA, power mode, Python,
   CPUs and memory, the default `--memory-budget`, which extras import, and video codecs;
2. synthetic: episodes built with integer arithmetic only (so every CPU makes the same
   bytes) packed with lossless FFV1 cameras; their fingerprint must equal the reference;
3. real data, downloaded at pinned Hub revisions into `--work`: `lerobot/pusht` (206
   episodes, 96x96 camera) and the first two episodes of `lerobot/aloha_static_coffee` (four
   480x640 cameras, 1100 frames each). Each is packed twice with `gripstream pack`: with FFV1
   (`--codec ffv1`), whose fingerprint must equal the x86 reference, and with the default
   H.264 settings, for throughput. Reports pack time, frames/s and peak memory, then loader
   samples/s from the H.264 pack (NumPy loader, spawn workers, block shuffle);
4. compare: fingerprints and per-stream hashes against `--reference`
   (`benchmarks/results/jetson_reference.json`, made on x86 with `--write-reference`).
   Library versions that make the bytes (PyAV/FFmpeg, zstandard, numpy) are compared too.

Exit code 0 when every fingerprint matches, 1 when one differs, 2 on errors. `--synthetic-only`
skips the downloads (about 1.6 GB, mostly ALOHA video). `--lerobot-source DIR` also packs a
LeRobot folder made elsewhere (CI uses it to compare video decoding across machines: the x86
job writes the folder and its report, the ARM job packs the same folder).

Packing two ALOHA episodes needs about 4.5 GB of free memory: on an 8 GB board, close the
desktop first (`sudo systemctl isolate multi-user.target`) or add swap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "results" / "jetson_reference.json"

# Hub datasets at fixed revisions, so x86 and the board read byte-identical files.
DATASETS: dict[str, dict[str, Any]] = {
    "pusht": {
        "repo": "lerobot/pusht",
        "revision": "7628202a2180972f291ba1bc6723834921e72c19",
        "episodes": None,
    },
    "aloha_coffee": {
        "repo": "lerobot/aloha_static_coffee",
        "revision": "b144896feb1f37398a862927b22cd3abdf005a6b",
        "episodes": 2,
    },
}
VERSIONED = ("av", "numpy", "zstandard", "msgpack", "pyarrow")


def log(msg: str) -> None:
    print(msg, flush=True)


# -- environment ------------------------------------------------------------------------------


def environment() -> dict[str, Any]:
    import gripstream
    from gripstream.jetson import board_info, default_memory_budget, extras_status, video_codecs

    env = {
        "gripstream": gripstream.__version__,
        **board_info(),
        "default_memory_budget_bytes": default_memory_budget(),
        "extras": extras_status(),
        "video_codecs": video_codecs(),
        "versions": {},
    }
    from importlib import metadata

    for dist in VERSIONED:
        try:
            env["versions"][dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            env["versions"][dist] = None
    try:
        import av

        env["versions"]["ffmpeg"] = ".".join(
            str(v) for v in av.library_versions.get("libavcodec", ())
        )
    except ImportError:
        pass
    return env


# -- synthetic data, the same bytes on every CPU ----------------------------------------------


def integer_episode(index: int, frames: int = 90, size: tuple[int, int] = (96, 128)) -> Any:
    """An episode built from integer arithmetic only (no sin, exp or float RNG transforms,
    whose last bits can differ between CPUs and math libraries)."""
    from gripstream.schema import Episode, Stream, StreamKind

    rng = np.random.Generator(np.random.PCG64(1000 + index))
    steps = rng.integers(-40, 41, size=(frames, 7), dtype=np.int64)
    state = (np.cumsum(steps, axis=0) / 1024.0).astype(np.float32)  # exact: small ints / 2^10
    action = np.roll(state, -1, axis=0)
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.int64)
    noise = rng.integers(0, 24, size=(h, w), dtype=np.int64)
    cam = np.empty((frames, h, w, 3), dtype=np.uint8)
    for t in range(frames):
        cx, cy = (7 * t + 13 * index) % w, (5 * t + 3 * index) % h
        blob = ((xx - cx) ** 2 + (yy - cy) ** 2) < 144
        cam[t, ..., 0] = (xx * 2 + t * 3 + noise) % 256
        cam[t, ..., 1] = (yy * 3 + t) % 256
        cam[t, ..., 2] = np.where(blob, 250, (xx + yy) % 200)
    ts = np.arange(frames, dtype=np.int64).astype(np.float64) / 30.0
    streams = {
        "observation.state": Stream("observation.state", StreamKind.STATE, state, ts.copy()),
        "action": Stream("action", StreamKind.ACTION, action, ts.copy()),
        "observation.images.cam": Stream("observation.images.cam", StreamKind.CAMERA, cam, ts),
    }
    return Episode(index, streams, task="synthetic integer episode")


def pack_synthetic(work: Path) -> dict[str, Any]:
    from gripstream.format import PackOptions, pack

    out = work / "synthetic_gsx"
    shutil.rmtree(out, ignore_errors=True)
    t = time.perf_counter()
    manifest = pack(
        (integer_episode(i) for i in range(4)),
        out,
        PackOptions(codec="ffv1", profile="random_access"),
        name="synthetic",
    )
    return {
        "fingerprint": manifest["fingerprint"],
        "stream_hashes": [e["stream_hashes"] for e in manifest["episodes"]],
        "pack_seconds": round(time.perf_counter() - t, 2),
    }


def lerobot_source(path: Path) -> Path:
    """A small LeRobot v3.0 folder with an H.264 camera (written here if missing)."""
    if not (path / "meta" / "info.json").exists():
        from gripstream.testing.lerobot_fake import write_fake_lerobot

        write_fake_lerobot(
            path, version="v3.0", num_episodes=3, num_frames=40, image_size=(96, 128)
        )
    return path


def tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        h.update(str(p.relative_to(root)).encode())
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


# -- downloads --------------------------------------------------------------------------------


def _get(url: str, dest: Path | None = None, size: int | None = None) -> bytes:
    headers = {"User-Agent": "gripstream-jetson-check"}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if dest is None:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as r:
            return bytes(r.read())
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(6):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={**headers, "Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab") as f:
                if have and r.status != 206:  # server ignored the range: start over
                    f.truncate(0)
                shutil.copyfileobj(r, f, 1 << 20)
            if size is None or part.stat().st_size == size:
                part.replace(dest)
                return b""
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            log(f"  download error ({e}), retrying")
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"could not download {url}")


def download(name: str, work: Path) -> Path:
    spec = DATASETS[name]
    root = work / "sources" / name
    done = root / ".complete"
    if done.exists():
        return root
    base = f"https://huggingface.co/datasets/{spec['repo']}"
    listing = json.loads(
        _get(
            f"{base.replace('/datasets/', '/api/datasets/')}/tree/{spec['revision']}?recursive=true"
        )
    )
    files = [x for x in listing if x["type"] == "file" and not x["path"].startswith(".")]
    total = sum(int(x.get("size") or 0) for x in files)
    log(f"  downloading {spec['repo']} ({total / 1e6:.0f} MB) to {root}")
    for x in files:
        dest = root / x["path"]
        size = int(x.get("size") or 0) or None
        if dest.exists() and (size is None or dest.stat().st_size == size):
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        _get(f"{base}/resolve/{spec['revision']}/{x['path']}", dest, size)
    done.write_text(spec["revision"])
    return root


# -- packing and loading through the CLI ------------------------------------------------------


def run_pack(source: Path, out: Path, *args: str) -> dict[str, Any]:
    """`gripstream pack` in a child process: wall time and the child's peak memory."""
    shutil.rmtree(out, ignore_errors=True)
    exe = Path(sys.executable).with_name("gripstream")
    cmd = [str(exe), "pack", str(source), "-o", str(out), *args]
    t = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdout is not None
    output = proc.stdout.read()
    _, status, usage = os.wait4(proc.pid, 0)
    proc.returncode = os.waitstatus_to_exitcode(status)
    seconds = time.perf_counter() - t
    if proc.returncode:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{output[-3000:]}")
    manifest = json.loads((out / "manifest.json").read_text())
    frames = sum(
        int(e["length"]) * sum(1 for s in manifest["streams"].values() if s["kind"] == "camera")
        for e in manifest["episodes"]
    )
    peak = int(usage.ru_maxrss) * 1024  # kB on Linux
    return {
        "fingerprint": manifest.get("fingerprint"),
        "stream_hashes": [e["stream_hashes"] for e in manifest["episodes"]],
        "episodes": manifest["num_episodes"],
        "camera_frames": frames,
        "bytes": manifest["total_bytes"],
        "seconds": round(seconds, 2),
        "camera_frames_per_s": round(frames / seconds, 1),
        "peak_rss_bytes": peak,
    }


def load_rate(root: Path, workers: int, batches: int = 40, batch: int = 32) -> dict[str, Any]:
    from gripstream.loader import GsxFrameDataset, NumpyLoader

    ds = GsxFrameDataset(root, chunk_len=8, image_dtype="uint8")
    loader = NumpyLoader(ds, batch_size=batch, shuffle="block", num_workers=workers, seed=0)
    it = iter(loader)
    for _ in range(3):
        next(it)
    t = time.perf_counter()
    n = 0
    for _ in range(batches):
        b = next(it, None)
        if b is None:
            break
        n += batch
    rate = n / (time.perf_counter() - t)
    del it, loader
    return {"workers": workers, "batch": batch, "samples_per_s": round(rate, 1)}


# -- comparing --------------------------------------------------------------------------------


def compare(name: str, got: dict[str, Any], ref: dict[str, Any] | None) -> dict[str, Any]:
    if ref is None or ref.get("fingerprint") is None:
        return {"status": "no reference"}
    if got["fingerprint"] == ref["fingerprint"]:
        return {"status": "match"}
    differ: list[str] = []
    for i, (a, b) in enumerate(zip(got["stream_hashes"], ref["stream_hashes"], strict=False)):
        differ += [f"episode {i} {s}" for s in sorted(set(a) | set(b)) if a.get(s) != b.get(s)]
    return {"status": "differ", "streams": differ[:20]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--work", type=Path, default=Path("data/jetson_check"))
    ap.add_argument("--out", type=Path, default=Path("jetson_check.json"))
    ap.add_argument("--reference", type=Path, default=REFERENCE)
    ap.add_argument("--write-reference", action="store_true", help="save this run as reference")
    ap.add_argument("--synthetic-only", action="store_true", help="skip the Hub datasets")
    ap.add_argument(
        "--datasets",
        default=",".join(DATASETS),
        help=f"Hub datasets to check, comma separated (default: {','.join(DATASETS)})",
    )
    ap.add_argument("--lerobot-source", type=Path, help="also pack this LeRobot folder")
    ap.add_argument("--workers", type=int, default=None, help="loader workers (default: CPUs)")
    args = ap.parse_args()

    args.work.mkdir(parents=True, exist_ok=True)
    ref_all: dict[str, Any] = {}
    if args.reference.exists() and not args.write_reference:
        ref_all = json.loads(args.reference.read_text())
    report: dict[str, Any] = {"environment": environment(), "runs": {}, "compare": {}}
    env = report["environment"]
    log(
        f"{env['model'] or env['machine']}: L4T {env['l4t']}, JetPack {env['jetpack']}, "
        f"Python {env['python']}, {env['cpus']} CPUs, "
        f"{(env['memory_bytes'] or 0) / 2**30:.1f} GB, budget "
        f"{env['default_memory_budget_bytes'] / 2**30:.1f} GB"
    )
    bad = [k for k, v in env["extras"].items() if not v["ok"]]
    log(f"extras missing: {', '.join(bad) if bad else 'none'}")
    ref_versions = ref_all.get("environment", {}).get("versions", {})
    version_diff = {
        k: [v, ref_versions.get(k)]
        for k, v in env["versions"].items()
        if ref_versions and v != ref_versions.get(k)
    }
    report["version_differences"] = version_diff
    if version_diff:
        log(f"note: library versions differ from the reference: {version_diff}")

    runs = report["runs"]
    log("synthetic episodes (FFV1)")
    runs["synthetic"] = pack_synthetic(args.work)
    if args.lerobot_source:
        src = lerobot_source(args.lerobot_source)
        log(f"LeRobot folder {src} (FFV1)")
        runs["lerobot_source"] = run_pack(src, args.work / "lerobot_source_gsx", "--codec", "ffv1")
        runs["lerobot_source"]["source_hash"] = tree_hash(src)
    if not args.synthetic_only:
        for name in [d for d in args.datasets.split(",") if d]:
            if name not in DATASETS:
                ap.error(f"unknown dataset {name!r}; choose from {', '.join(DATASETS)}")
            spec = DATASETS[name]
            src = download(name, args.work)
            limit = ["--max-episodes", str(spec["episodes"])] if spec["episodes"] else []
            log(f"{name}: pack with FFV1")
            runs[f"{name}_ffv1"] = run_pack(
                src, args.work / f"{name}_ffv1", "--codec", "ffv1", *limit
            )
            log(f"{name}: pack with H.264 (default settings)")
            run = run_pack(src, args.work / f"{name}_h264", *limit)
            run.pop("stream_hashes")  # x264 is not checked to match across machines
            workers = args.workers or min(os.cpu_count() or 1, 4)
            log(f"{name}: loader throughput ({workers} workers)")
            run["load"] = load_rate(args.work / f"{name}_h264", workers)
            runs[f"{name}_h264"] = run

    ref_runs = ref_all.get("runs", {})
    for name, run in runs.items():
        if "stream_hashes" not in run:
            continue
        ref = ref_runs.get(name)
        if name == "lerobot_source" and ref and ref.get("source_hash") != run.get("source_hash"):
            report["compare"][name] = {"status": "source differs from the reference's"}
            continue
        report["compare"][name] = compare(name, run, ref)

    log("")
    for name, run in runs.items():
        parts = [f"{name:22s}"]
        if "seconds" in run:
            parts.append(
                f"pack {run['seconds']:7.1f} s, {run['camera_frames_per_s']:7.1f} frames/s"
            )
            parts.append(f"peak {run['peak_rss_bytes'] / 2**30:4.1f} GB")
        if "load" in run:
            parts.append(f"load {run['load']['samples_per_s']:7.1f} samples/s")
        cmp = report["compare"].get(name)
        if cmp:
            parts.append(f"fingerprint {cmp['status']}")
        log("  ".join(parts))

    args.out.write_text(json.dumps(report, indent=1))
    log(f"wrote {args.out}")
    if args.write_reference:
        args.reference.parent.mkdir(parents=True, exist_ok=True)
        args.reference.write_text(json.dumps(report, indent=1))
        log(f"wrote reference {args.reference}")
        return 0
    statuses = [c["status"] for c in report["compare"].values()]
    if any(s == "differ" for s in statuses):
        log("FAIL: a fingerprint differs from the x86 reference")
        return 1
    log("PASS" if statuses and all(s == "match" for s in statuses) else "done (nothing compared)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
