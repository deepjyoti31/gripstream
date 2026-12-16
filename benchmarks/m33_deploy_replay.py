"""M33 check: deploy-time preprocessing reproduces the training loader's samples.

    uv run python benchmarks/m33_deploy_replay.py \\
        --case pusht:../data/pusht:../data/pusht_gsx \\
        --case so101:../data/svla_so101_pickplace:../data/so101_gsx

Each case is `name:SOURCE:PACKED`: a LeRobot dataset folder and the same dataset packed by
`gripstream pack`. For `--episodes` episodes spread over the dataset, the source episode is
decoded as a robot would see it (camera frames straight from the source videos, state from
the source parquet) and fed step by step through a `gripstream.deploy.Preprocessor` built
with the training loader's settings. Every step's inputs are compared with the loader's
sample for the same frame:

- low-dim streams and pad masks must be bit-exact
- camera inputs are compared by PSNR (the packed frames went through a video codec once more)

Settings per case mirror the training examples: PushT with 2 observation steps, a 16-step
action chunk and min-max normalisation at 96x96; SO-101 with 2 observation steps, both
480x640 cameras resized to 224x224, and mean/std normalisation. Also reports the mean time of
one `prepare()` call. Results go to `benchmarks/results/m33_deploy_replay.json`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.deploy import Preprocessor, replay_inputs
from gripstream.ingest import open_dataset
from gripstream.loader import GsxFrameDataset

HERE = Path(__file__).resolve().parent


def settings(name: str, manifest: dict[str, Any]) -> dict[str, Any]:
    fps = float(round(manifest["streams"]["action"]["rate_hz"]))
    obs = [-1 / fps, 0.0]
    act = [i / fps for i in range(-1, 15)]
    cams = [k for k, s in manifest["streams"].items() if s["kind"] == "camera"]
    delta = {**{c: obs for c in cams}, "observation.state": obs, "action": act}
    if name == "pusht":
        return {
            "delta_timestamps": delta,
            "normalize": {"observation.state": "min_max", "action": "min_max"},
        }
    return {
        "delta_timestamps": delta,
        "image_size": "224x224",
        "normalize": {"observation.state": "mean_std", "action": "mean_std"},
    }


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(1.0 / mse)  # inputs are floats in [0, 1]


def run_case(name: str, source: Path, packed: Path, episodes: int) -> dict[str, Any]:
    reader = open_dataset(str(source))
    loader_kw = settings(name, json.loads((packed / "manifest.json").read_text()))
    loader = GsxFrameDataset(packed, **loader_kw)
    pre = Preprocessor.from_dataset(packed, n_action_steps=8, **loader_kw)
    picks = np.linspace(0, len(loader.ds.episodes) - 1, episodes).astype(int).tolist()
    lowdim_values = lowdim_exact = 0
    cam_psnr: list[float] = []
    prep_s: list[float] = []
    steps = 0
    for e in picks:
        ep = reader.read_episode(e)
        src = {k: (s.timestamps, s.data) for k, s in ep.streams.items()}
        got = replay_inputs(pre, src, task=ep.task or "")
        start = loader.index.episode_range(e).start
        for j, live in enumerate(got):
            want = loader[start + j]
            for k, v in want.items():
                if k in ("episode_index", "action", "action_is_pad") or isinstance(v, str):
                    continue
                a, b = np.asarray(live[k]), np.asarray(v)
                assert a.shape == b.shape and a.dtype == b.dtype, (k, a.shape, b.shape)
                if pre.kinds.get(k) is not None and pre.kinds[k].value == "camera":
                    cam_psnr.append(psnr(a, b))
                else:
                    lowdim_values += 1
                    lowdim_exact += int(np.array_equal(a, b))
            steps += 1
        # timing: one prepare() per step, as on the robot
        pre.reset()
        n = min(100, len(got))
        frames = {k: src[k][1] for k in pre.inputs}
        t = time.perf_counter()
        for j in range(n):
            pre.prepare({k: frames[k][j] for k in pre.inputs})
        prep_s.append((time.perf_counter() - t) / n)
        print(f"  {name} episode {e}: {len(got)} steps", flush=True)
    out = {
        "source": str(source),
        "episodes": picks,
        "steps": steps,
        "loader_settings": {k: v for k, v in loader_kw.items() if k != "delta_timestamps"},
        "lowdim_values_compared": lowdim_values,
        "lowdim_bit_exact": lowdim_exact,
        "camera_inputs_compared": len(cam_psnr),
        "camera_psnr_db_min": round(min(cam_psnr), 2) if cam_psnr else None,
        "camera_psnr_db_mean": round(float(np.mean(cam_psnr)), 2) if cam_psnr else None,
        "prepare_ms_per_step": round(1e3 * float(np.mean(prep_s)), 3),
        "describe": pre.describe(),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--case", action="append", required=True, help="name:SOURCE:PACKED")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "m33_deploy_replay.json")
    args = ap.parse_args()
    results = {}
    for case in args.case:
        name, source, packed = case.split(":", 2)
        results[name] = run_case(name, Path(source), Path(packed), args.episodes)
        r = results[name]
        print(
            f"{name}: {r['steps']} steps, low-dim {r['lowdim_bit_exact']}/"
            f"{r['lowdim_values_compared']} bit-exact, camera PSNR min "
            f"{r['camera_psnr_db_min']} dB mean {r['camera_psnr_db_mean']} dB, prepare "
            f"{r['prepare_ms_per_step']} ms/step"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
