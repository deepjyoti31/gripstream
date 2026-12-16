"""Train a small Diffusion Policy from a packed gripstream dataset, on CPU or GPU.

    uv run python examples/train_diffusion.py --data gsx:data/pusht_gsx --steps 2000

On several GPUs, start one process per GPU with torchrun; each takes its own share of the
data and `--batch-size` is per GPU (the "gloo" backend makes the same command work on CPU):

    torchrun --nproc-per-node 4 examples/train_diffusion.py --data gsx:data/pusht_gsx

`--decode device` decodes the camera frames on the GPU (NVDEC) instead of in loader workers,
which frees the CPU when it cannot keep up with several GPUs.

Prints the loss every `--log-every` steps and can write every step's loss to `--log` (JSON
lines) to compare runs, for example against the same run fed by LeRobot's loader
(`--data lerobot:PATH`, see benchmarks/m16_loss_parity.py). Images are renamed to
`observation.image` for the model, so any single-camera dataset works; `--camera` picks one.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import (  # noqa: E402
    LossOf,
    camera_key,
    ddp,
    load,
    probe_fps,
    rank_mean,
    save_preprocessor,
)
from models import DiffusionConfig, DiffusionPolicy  # noqa: E402

from gripstream.loader.distributed import destroy_distributed, init_distributed  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", required=True, help="gsx:PATH or lerobot:PATH")
    ap.add_argument("--camera", help="camera stream (default: first)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument(
        "--shuffle",
        default="global",
        choices=["global", "interleave", "block", "chunk"],
        help="sample order for gsx: data (global matches LeRobot)",
    )
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0: default)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--horizon", type=int, default=16)
    ap.add_argument("--n-obs-steps", type=int, default=2)
    ap.add_argument("--log", type=Path, help="write {step, loss, t} JSON lines here")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save", type=Path, help="save the trained policy here (.pt)")
    ap.add_argument(
        "--resume-every",
        type=int,
        default=0,
        help="every N steps write <save>.resume (weights, optimiser, step); a restarted run "
        "picks it up (the data order starts over)",
    )
    ap.add_argument("--device", help="default: cuda:<local rank> if CUDA is available, else cpu")
    ap.add_argument(
        "--decode",
        choices=["worker", "device"],
        default="worker",
        help="decode cameras in loader workers (CPU) or on --device (NVDEC on NVIDIA GPUs)",
    )
    args = ap.parse_args()

    info = init_distributed()  # no-op unless started by torchrun
    if args.device is None:
        args.device = f"cuda:{info.local_rank}" if torch.cuda.is_available() else "cpu"
    if args.threads:
        torch.set_num_threads(args.threads)
    random.seed(args.seed + info.rank)
    np.random.seed(args.seed + info.rank)
    torch.manual_seed(args.seed)

    cam = camera_key(args.data, args.camera)
    fps = probe_fps(args.data)
    cfg = DiffusionConfig(n_obs_steps=args.n_obs_steps, horizon=args.horizon)
    obs = [i / fps for i in range(1 - cfg.n_obs_steps, 1)]
    act = [i / fps for i in range(1 - cfg.n_obs_steps, 1 - cfg.n_obs_steps + cfg.horizon)]
    delta = {cam: obs, "observation.state": obs, "action": act}
    batches, stats, _ = load(
        args.data,
        delta,
        args.batch_size,
        args.workers,
        args.seed,
        device=args.device,
        video_decode=args.decode,
        shuffle=args.shuffle,
    )

    # Same weights for the same seed, whatever the data source (and on every rank).
    torch.manual_seed(args.seed)
    policy = DiffusionPolicy(stats["observation.state"], stats["action"], cfg).to(args.device)
    model = ddp(LossOf(policy), args.device)
    torch.manual_seed(args.seed + info.rank)  # different diffusion noise on every rank
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.95, 0.999), weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))
    n_params = sum(p.numel() for p in policy.parameters()) / 1e6
    main_rank = info.is_main
    if main_rank:
        print(
            f"diffusion policy, {n_params:.1f} M parameters, data {args.data}, camera {cam}, "
            f"{info.world_size} process(es) x batch {args.batch_size}, decode {args.decode}"
        )

    resume = args.save.with_suffix(".resume") if args.save and args.resume_every else None
    first = 1
    if resume is not None and resume.exists():
        st = torch.load(resume, map_location=args.device, weights_only=False)
        policy.load_state_dict(st["state_dict"])
        opt.load_state_dict(st["optimizer"])
        sched.load_state_dict(st["scheduler"])
        torch.set_rng_state(st["torch_rng"])
        first = st["step"] + 1
        if main_rank:
            print(f"resuming from step {st['step']} ({resume})")

    log = args.log.open("a" if first > 1 else "w") if args.log and main_rank else None
    start = time.perf_counter()
    wait = 0.0
    running = None
    policy.train()
    for step in range(first, args.steps + 1):
        t0 = time.perf_counter()
        b = next(batches)
        wait += time.perf_counter() - t0
        batch = {
            "observation.image": b[cam].to(args.device),
            "observation.state": b["observation.state"].to(args.device),
            "action": b["action"].to(args.device),
            "action_is_pad": b["action_is_pad"].to(args.device),
        }
        loss = model(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        opt.step()
        sched.step()
        val = float(loss.detach())
        running = val if running is None else 0.98 * running + 0.02 * val
        elapsed = time.perf_counter() - start
        if log:
            log.write(json.dumps({"step": step, "loss": val, "t": round(elapsed, 3)}) + "\n")
        if step % args.log_every == 0 or step == args.steps:
            smoothed = rank_mean(running, args.device)
            if main_rank:
                print(
                    f"step {step:6d}  loss {val:.4f}  smoothed {smoothed:.4f}  "
                    f"{(step - first + 1) / elapsed:.2f} steps/s  "
                    f"data wait {100 * wait / elapsed:.0f}%",
                    flush=True,
                )
        if resume is not None and main_rank and step % args.resume_every == 0:
            tmp = resume.with_suffix(".resume.tmp")
            torch.save(
                {
                    "step": step,
                    "state_dict": policy.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(),
                    "torch_rng": torch.get_rng_state(),
                },
                tmp,
            )
            tmp.replace(resume)
    if log:
        log.close()
    if args.save and main_rank:
        torch.save(
            {
                "policy": "diffusion",
                "camera": cam,
                "config": cfg.__dict__,
                "state_dict": policy.state_dict(),
            },
            args.save,
        )
        print(f"saved {args.save}")
        pre = save_preprocessor(args.data, delta, args.save, cfg.n_action_steps)
        if pre:
            print(f"saved {pre} (inputs for gripstream.deploy.Preprocessor)")
        if resume is not None:
            resume.unlink(missing_ok=True)
    destroy_distributed()


if __name__ == "__main__":
    main()
