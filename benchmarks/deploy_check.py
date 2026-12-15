"""Time deploy-time preprocessing on the robot computer (M33 target: at most 5 ms per step at
3 cameras on a Jetson Xavier NX).

    python benchmarks/deploy_check.py                       # 3 cameras 480x640 -> 224x224
    python benchmarks/deploy_check.py --spec ckpt/preprocessor.json --steps 500

Needs NumPy and gripstream only (PyTorch is not imported). Without `--spec`
the check builds the M33 reference setup: three 480x640 RGB cameras resized to 224x224 with
ImageNet mean/std, a 14-dim state with min-max scaling, two observation steps and a 16-step
action chunk with 8 actions run per query. Frames are random noise, so nothing is cached.

Prints the board (from the device tree on Jetsons), JetPack/L4T release, Python, NumPy,
PyAV and OpenCV versions, and `prepare()` latency (mean, p50, p95, p99) for every installed
resize backend with 1 and 3 camera threads, plus action post-processing time. Writes
`deploy_check.json` and exits non-zero when the best p95 is over `--budget-ms`. On JetPack,
`sudo apt install python3-opencv` gives the system OpenCV; in a uv environment use
`uv pip install opencv-python-headless` (aarch64 wheels exist).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.deploy import Preprocessor
from gripstream.deploy.preprocess import SPEC_FORMAT, SPEC_VERSION


def reference_spec(cameras: int, height: int, width: int, size: int) -> dict[str, Any]:
    obs = [-0.1, 0.0]
    streams: dict[str, Any] = {
        f"observation.images.cam{k}": {
            "kind": "camera",
            "shape": [height, width, 3],
            "dtype": "uint8",
            "rate_hz": 10.0,
            "offsets": obs,
        }
        for k in range(cameras)
    }
    streams["observation.state"] = {
        "kind": "state",
        "shape": [14],
        "dtype": "float32",
        "rate_hz": 10.0,
        "offsets": obs,
    }
    streams["action"] = {
        "kind": "action",
        "shape": [14],
        "dtype": "float32",
        "rate_hz": 10.0,
        "offsets": [i / 10 for i in range(-1, 15)],
    }
    imagenet = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}
    lim = {"min": [-1.0] * 14, "max": [1.0] * 14}
    norm = {k: {"mode": "mean_std", "stats": imagenet} for k in streams if "images" in k}
    norm["observation.state"] = {"mode": "min_max", "stats": lim}
    norm["action"] = {"mode": "min_max", "stats": lim}
    return {
        "format": SPEC_FORMAT,
        "version": SPEC_VERSION,
        "streams": streams,
        "anchor": "action",
        "fps": 10.0,
        "tolerance": 0.05,
        "image_size": [size, size],
        "resize_mode": "stretch",
        "image_dtype": "float",
        "image_layout": "chw",
        "normalize": norm,
        "action": {"stream": "action", "start": 1, "horizon": 16, "n_action_steps": 8},
        "language": None,
    }


def board() -> dict[str, Any]:
    info: dict[str, Any] = {
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }
    for key, path in (("board", "/proc/device-tree/model"), ("l4t", "/etc/nv_tegra_release")):
        p = Path(path)
        if p.exists():
            info[key] = p.read_text(errors="replace").strip("\x00\n ").splitlines()[0]
    for key, mod in (("pyav", "av"), ("opencv", "cv2")):
        try:
            info[key] = __import__(mod).__version__
        except ImportError:
            info[key] = None
    return info


def fake_obs(pre: Preprocessor, rng: np.random.Generator) -> dict[str, Any]:
    obs = {}
    for name in pre.inputs:
        m = pre.streams[name]
        if m["kind"] == "camera":
            obs[name] = rng.integers(0, 256, size=m["shape"], dtype=np.uint8)
        elif m["kind"] == "depth":
            obs[name] = rng.integers(300, 3000, size=m["shape"][:2], dtype=np.uint16)
        else:
            obs[name] = rng.normal(size=m["shape"]).astype(m.get("dtype") or "float32")
    return obs


def time_prepare(pre: Preprocessor, steps: int) -> dict[str, Any]:
    rng = np.random.default_rng(0)
    pool = [fake_obs(pre, rng) for _ in range(8)]
    for k in range(5):  # warm up (weights, allocations, thread pool)
        pre.prepare(pool[k % len(pool)])
    pre.reset()
    times = []
    for k in range(steps):
        obs = pool[k % len(pool)]
        t = time.perf_counter()
        pre.prepare(obs)
        times.append(time.perf_counter() - t)
    ms = np.array(times) * 1e3
    return {
        "steps": steps,
        "mean": round(float(ms.mean()), 3),
        "p50": round(float(np.percentile(ms, 50)), 3),
        "p95": round(float(np.percentile(ms, 95)), 3),
        "p99": round(float(np.percentile(ms, 99)), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--spec", type=Path, help="a saved preprocessor.json (default: reference)")
    ap.add_argument("--cameras", type=int, default=3)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--size", type=int, default=224, help="training image size")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--budget-ms", type=float, default=5.0)
    ap.add_argument(
        "--backend",
        action="append",
        choices=["pyav", "opencv", "numpy"],
        help="camera resize backend(s) to time (default: every installed one)",
    )
    ap.add_argument("--threads", type=int, action="append", help="camera threads (default 1 and 3)")
    ap.add_argument("--out", type=Path, default=Path("deploy_check.json"))
    args = ap.parse_args()

    info = board()
    backends = args.backend or [
        b for b in ("pyav", "opencv", "numpy") if b == "numpy" or info[b] is not None
    ]
    runs = []
    for backend in backends:
        for threads in args.threads or [1, 3]:
            if args.spec:
                pre = Preprocessor.load(args.spec, resize_backend=backend, threads=threads)
            else:
                spec = reference_spec(args.cameras, args.height, args.width, args.size)
                pre = Preprocessor(spec, resize_backend=backend, threads=threads)
            run = time_prepare(pre, args.steps if backend != "numpy" else min(args.steps, 50))
            run.update(backend=backend, threads=threads)
            runs.append(run)
            print(
                f"{backend:7s} threads {threads}: prepare mean {run['mean']} ms, p50 "
                f"{run['p50']} ms, p95 {run['p95']} ms",
                flush=True,
            )
    best = min(runs, key=lambda r: r["p95"])
    act_dim = pre.streams.get(pre.action_stream or "", {}).get("shape", [7])[0]
    chunk = np.random.default_rng(1).uniform(-1, 1, size=(16, act_dim)).astype(np.float32)
    t = time.perf_counter()
    for _ in range(100):
        pre.postprocess(chunk)
    post_ms = (time.perf_counter() - t) / 100 * 1e3
    result = {
        **info,
        "setup": pre.describe(),
        "runs": runs,
        "best": best,
        "postprocess_ms": round(post_ms, 4),
        "budget_ms": args.budget_ms,
        "torch_imported": "torch" in sys.modules,
    }
    result["pass"] = best["p95"] <= args.budget_ms
    print(json.dumps(result, indent=1))
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    sys.exit(0 if result["pass"] else 1)


if __name__ == "__main__":
    main()
