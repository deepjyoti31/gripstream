"""Does camera quality matter for training? (M59, chooses the default quality floor)

    uv run python benchmarks/m59_quality_training.py --source lerobot/pusht --work /tmp/m59_train

Trains `examples/`'s diffusion policy on pusht packed four ways: lossless (FFV1), with quality
floors of 38 and 35 dB, and at AV1's plain CRF 48 (30 dB at worst). `--held-out` episodes are kept
out of training, and the loss on them is measured on their original frames, as a robot's
cameras would give them.

Runs with the same seed start from the same weights and see the same samples in the same order
with the same diffusion noise, so they differ in the pixels only, and each is compared with the
lossless run of its seed. The held-out loss uses one fixed set of samples, noise and timesteps
everywhere. `--jobs` runs train side by side, one core each.

Results go to `benchmarks/results/m59_quality_training.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = ("lossless", "floor 38", "floor 35", "crf 48")
EVERY = 150  # steps between held-out measurements


def options(arm: str) -> Any:
    from gripstream.format import PackOptions

    if arm == "lossless":
        return PackOptions(codec="ffv1", profile="balanced")
    if arm == "crf 48":
        return PackOptions(crf=48)
    return PackOptions(min_psnr=float(arm.split()[1]))


def train(work: Path, arm: str, seed: int, steps: int, held: list[int], log: Path) -> None:
    sys.path.insert(0, str(HERE.parent / "examples"))
    import torch
    from data import load
    from models import DiffusionConfig, DiffusionPolicy

    from gripstream.loader import GsxTorchDataset

    torch.set_num_threads(1)
    root = work / arm.replace(" ", "_")
    manifest = json.loads((root / "manifest.json").read_text())
    cam = next(n for n, s in manifest["streams"].items() if s["kind"] == "camera")
    fps = float(manifest["streams"][cam]["rate_hz"])
    cfg = DiffusionConfig()
    obs = [i / fps for i in range(1 - cfg.n_obs_steps, 1)]
    act = [i / fps for i in range(1 - cfg.n_obs_steps, 1 - cfg.n_obs_steps + cfg.horizon)]
    delta = {cam: obs, "observation.state": obs, "action": act}
    kept = [i for i in range(manifest["num_episodes"]) if i not in set(held)]
    batches, stats, _ = load(
        f"gsx:{root}", delta, 32, 1, seed, episodes=kept, device="cpu", shuffle="interleave"
    )
    # held-out samples from the original frames, the same for every run
    clean = GsxTorchDataset(
        work / "lossless", delta_timestamps=delta, streams=list(delta), episodes=held
    )
    pick = np.random.default_rng(0).choice(len(clean), 1024, replace=False)
    items = [clean[int(i)] for i in np.sort(pick)]
    test = {k: torch.stack([x[k] for x in items]) for k in (*delta, "action_is_pad")}
    test[cam] = test[cam].float() / 255

    def named(b: dict[str, Any]) -> dict[str, Any]:
        return {"observation.image": b[cam], **{k: b[k] for k in test if k != cam}}

    torch.manual_seed(seed)
    policy = DiffusionPolicy(stats["observation.state"], stats["action"], cfg)
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-4, betas=(0.95, 0.999), weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))

    def held_out() -> float:
        state = torch.get_rng_state()
        torch.manual_seed(1)
        policy.eval()
        with torch.no_grad():
            parts = [
                float(policy.loss(named({k: v[i : i + 64] for k, v in test.items()})))
                for i in range(0, len(items), 64)
            ]
        policy.train()
        torch.set_rng_state(state)
        return float(np.mean(parts))

    policy.train()
    rows, running = [], []
    t = time.perf_counter()
    for step in range(1, steps + 1):
        loss = policy.loss(named(next(batches)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        opt.step()
        sched.step()
        running.append(float(loss.detach()))
        if step % EVERY == 0 or step == steps:
            row = {"step": step, "train": float(np.mean(running)), "held_out": held_out()}
            rows.append(row | {"t": round(time.perf_counter() - t)})
            running = []
            log.write_text(json.dumps(rows))
    log.with_suffix(".done").touch()


def summary(work: Path, seeds: int, steps: int) -> dict[str, Any]:
    """Held-out loss averaged over the last third of training, against the lossless run of the
    same seed."""
    loss: dict[str, list[float]] = {}
    curves: dict[str, Any] = {}
    for arm in ARMS:
        for seed in range(seeds):
            rows = json.loads((work / f"{arm.replace(' ', '_')}-{seed}.json").read_text())
            late = [r["held_out"] for r in rows if r["step"] > steps * 2 / 3]
            loss.setdefault(arm, []).append(float(np.mean(late)))
            curves[f"{arm} seed {seed}"] = [[r["step"], round(r["held_out"], 5)] for r in rows]
    base = np.asarray(loss["lossless"])
    out: dict[str, Any] = {}
    for arm in ARMS:
        diff = 100 * (np.asarray(loss[arm]) / base - 1)
        out[arm] = {
            "held_out_loss": [round(v, 5) for v in loss[arm]],
            "against_lossless_percent": [round(float(d), 2) for d in diff],
            "mean_percent": round(float(diff.mean()), 2),
            "standard_error_percent": round(float(diff.std(ddof=1) / np.sqrt(seeds)), 2),
        }
    spread = 100 * float(base.std(ddof=1) / base.mean())
    return {"arms": out, "spread_between_seeds_percent": round(spread, 2), "curves": curves}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="lerobot/pusht")
    ap.add_argument("--work", type=Path, default=Path("/tmp/m59_train"))
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--held-out", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--child", nargs=2, help=argparse.SUPPRESS)
    args = ap.parse_args()
    from gripstream.format import GsxDataset
    from gripstream.format.writer import pack_reader
    from gripstream.ingest import open_dataset

    n = open_dataset(args.source).num_episodes
    held = sorted(np.random.default_rng(0).choice(n, args.held_out, replace=False).tolist())
    if args.child:
        arm, seed = args.child[0], int(args.child[1])
        log = args.work / f"{arm.replace(' ', '_')}-{seed}.json"
        train(args.work, arm, seed, args.steps, held, log)
        return
    args.work.mkdir(parents=True, exist_ok=True)
    packs = {}
    for arm in ARMS:
        root = args.work / arm.replace(" ", "_")
        if not (root / "norm_stats.json").exists():
            pack_reader(open_dataset(args.source), root, options(arm), source=args.source)
        m = GsxDataset(root).manifest
        cam = next(s for s in m["streams"].values() if s["kind"] == "camera")
        packs[arm] = {"bytes": m["total_bytes"], "worst_db": cam.get("worst_psnr")}
    todo = [
        (arm, seed)
        for seed in range(args.seeds)
        for arm in ARMS
        if not (args.work / f"{arm.replace(' ', '_')}-{seed}.done").exists()
    ]
    running: list[tuple[tuple[str, int], subprocess.Popen[bytes]]] = []
    env = dict(os.environ, OMP_NUM_THREADS="1")
    while todo or running:
        while todo and len(running) < args.jobs:
            job = todo.pop(0)
            cmd = [sys.executable, __file__, "--child", job[0], str(job[1])]
            cmd += ["--source", args.source, "--work", str(args.work)]
            cmd += ["--steps", str(args.steps), "--held-out", str(args.held_out)]
            running.append((job, subprocess.Popen(cmd, env=env)))
        time.sleep(1)
        for job, p in list(running):
            if p.poll() is not None:
                running.remove((job, p))
                if p.returncode:
                    raise SystemExit(f"{job} failed with code {p.returncode}")
                print("done", *job, flush=True)
    res = {
        "steps": args.steps,
        "seeds": args.seeds,
        "held_out_episodes": held,
        "packs": packs,
        **summary(args.work, args.seeds, args.steps),
    }
    print(json.dumps({k: v for k, v in res.items() if k != "curves"}, indent=1))
    out = HERE / "results" / "m59_quality_training.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
