"""M45 check: track objects from a text prompt through simulated episodes, score against
ground-truth segmentation.

    python benchmarks/m45_pusht_render.py ../data/pusht_sim_v2.npz 8 256 100   # gym-pusht Python
    uv run python benchmarks/m45_sim_masks.py --sim ../data/pusht_sim_v2.npz \
        --out ../data/pusht_sim_gsx

Packs the rendered episodes (camera `observation.image`, H.264 as `gripstream pack` stores
it), runs `track_dataset` with one text prompt per object (OWLv2 picks the box, SAM 2.1 tiny
tracks it forwards and backwards through each whole episode) and compares every frame's mask
with the simulator's: per object, the mean IoU over all frames of all episodes (a frame where
the object is missing in the prediction counts as IoU 0). Done when the mean IoU of every
prompted object is at least 0.8. Results go to `benchmarks/results/m45_sim_masks.json`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from gripstream.format import PackOptions
from gripstream.format.writer import pack
from gripstream.masks import Masks, Prompt, Tracker, track_dataset
from gripstream.schema import Episode, Stream, StreamKind

HERE = Path(__file__).resolve().parent
CAM = "observation.image"
OBJECTS = {1: ("T block", "a gray T-shaped block"), 2: ("agent", "a blue circle")}


def episodes(sim: dict[str, np.ndarray]) -> list[Episode]:
    out = []
    n = len([k for k in sim if k.startswith("frames_")])
    for e in range(n):
        f = sim[f"frames_{e}"]
        ts = np.arange(len(f), dtype=np.float64) / 10.0
        out.append(
            Episode(
                index=e,
                task="push the T onto the target",
                streams={
                    CAM: Stream(CAM, StreamKind.CAMERA, f, ts),
                    "observation.state": Stream(
                        "observation.state", StreamKind.STATE, sim[f"state_{e}"], ts
                    ),
                    "action": Stream("action", StreamKind.ACTION, sim[f"action_{e}"], ts),
                },
            )
        )
    return out


def click(mask: np.ndarray) -> list[float]:
    """The object pixel nearest the object's centre (the centre of a T can be off it)."""
    ys, xs = np.nonzero(mask)
    cy, cx = ys.mean(), xs.mean()
    i = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
    return [float(xs[i]) + 0.5, float(ys[i]) + 0.5]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument(
        "--seed",
        choices=("text", "click"),
        default="text",
        help="text: one text prompt per object (OWLv2 finds it); click: one click per object "
        "on frame 0, on the object pixel nearest its centre (what a person does in the "
        "dashboard)",
    )
    args = ap.parse_args()
    sim = dict(np.load(args.sim))
    eps = episodes(sim)
    if args.out.exists():
        import shutil

        shutil.rmtree(args.out)
    pack(eps, args.out, PackOptions(profile="random_access"), name="pusht_sim")
    tracker = Tracker(window=args.window, threads=args.threads)
    t = time.time()
    done = [0]

    def progress(n: int) -> None:
        done[0] += n
        print(f"tracked {done[0]} frames, {time.time() - t:.0f} s", flush=True)

    if args.seed == "text":
        prompts = [Prompt(label, text=text) for label, text in OBJECTS.values()]
        track_dataset(args.out, CAM, prompts, tracker=tracker, progress=progress)
    else:
        for e in range(len(eps)):
            clicks = [
                Prompt(label, points=[click(sim[f"labels_{e}"][0] == k)], frame=0)
                for k, (label, _) in OBJECTS.items()
            ]
            track_dataset(args.out, CAM, clicks, episodes=[e], tracker=tracker, progress=progress)
    seconds = time.time() - t
    masks = Masks.load(args.out)
    per_obj: dict[str, list[float]] = {label: [] for label, _ in OBJECTS.values()}
    per_ep = []
    for e in range(len(eps)):
        gt = sim[f"labels_{e}"]
        ep = masks.episode(e)
        row: dict[str, float] = {}
        for k, (label, _) in OBJECTS.items():
            ious = []
            oid = None
            if ep is not None:
                oid = next(
                    (o for o, v in ep.objects.get(CAM, {}).items() if v.label == label), None
                )
            for f in range(len(gt)):
                truth = gt[f] == k
                pred = (
                    ep.mask(CAM, oid, f)
                    if oid is not None and ep is not None
                    else np.zeros_like(truth)
                )
                union = (truth | pred).sum()
                ious.append(1.0 if union == 0 else float((truth & pred).sum() / union))
            per_obj[label].extend(ious)
            row[label] = float(np.mean(ious))
        per_ep.append(row)
        print(f"episode {e}: " + ", ".join(f"{k} IoU {v:.3f}" for k, v in row.items()), flush=True)
    result = {
        "episodes": len(eps),
        "frames": int(sum(len(sim[f"labels_{e}"]) for e in range(len(eps)))),
        "size": list(sim["frames_0"].shape[1:3]),
        "seed": args.seed,
        "models": tracker.describe(),
        "seconds": round(seconds, 1),
        "seconds_per_frame": round(seconds / max(1, sum(len(e.streams[CAM].data) for e in eps)), 2),
        "mean_iou": {k: round(float(np.mean(v)), 4) for k, v in per_obj.items()},
        "min_episode_iou": {k: round(min(r[k] for r in per_ep), 4) for k in per_obj},
        "per_episode": per_ep,
    }
    result["pass"] = all(v >= 0.8 for v in result["mean_iou"].values())
    (HERE / "results").mkdir(exist_ok=True)
    name = "m45_sim_masks.json" if args.seed == "text" else "m45_sim_masks_click.json"
    (HERE / "results" / name).write_text(json.dumps(result, indent=1))
    print(
        json.dumps(
            {k: result[k] for k in ("mean_iou", "min_episode_iou", "seconds_per_frame", "pass")}
        )
    )


if __name__ == "__main__":
    main()
