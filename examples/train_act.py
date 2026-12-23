"""Train a small ACT-style policy (action chunking with a CVAE transformer) from packed data.

    uv run python examples/train_act.py --data gsx:data/so101_gsx --camera observation.images.side
    torchrun --nproc-per-node 4 examples/train_act.py --data gsx:data/so101_gsx --decode device

Uses one camera and the robot state; predicts `--chunk` future actions. Loss is L1 on the
normalised actions plus `kl_weight` times the KL term, as in Zhao et al. 2023.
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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import (  # noqa: E402
    LossOf,
    camera_key,
    ddp,
    load,
    load_resume,
    open_log,
    probe_fps,
    rank_mean,
    save_preprocessor,
    save_resume,
)
from models import ACTConfig, ACTPolicy  # noqa: E402

from gripstream.loader.distributed import destroy_distributed, init_distributed  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", required=True, help="gsx:PATH or lerobot:PATH")
    ap.add_argument("--camera", help="camera stream (default: first)")
    ap.add_argument("--image-size", type=int, default=0, help="resize frames to this square size")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log", type=Path)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save", type=Path)
    ap.add_argument(
        "--resume-every",
        type=int,
        default=0,
        help="every N steps write <save>.resume; a restarted run carries on from it",
    )
    ap.add_argument("--device", help="default: cuda:<local rank> if CUDA is available, else cpu")
    ap.add_argument("--decode", choices=["worker", "device"], default="worker")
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
    delta = {cam: [0.0], "observation.state": [0.0], "action": [i / fps for i in range(args.chunk)]}
    batches, stats, _ = load(
        args.data,
        delta,
        args.batch_size,
        args.workers,
        args.seed,
        device=args.device,
        video_decode=args.decode,
    )
    size = args.image_size
    cfg = ACTConfig(chunk=args.chunk, crop=int(size * 0.9) if size else 84)
    torch.manual_seed(args.seed)
    policy = ACTPolicy(stats["observation.state"], stats["action"], cfg).to(args.device)
    model = ddp(LossOf(policy), args.device)
    torch.manual_seed(args.seed + info.rank)
    backbone = [p for n, p in policy.named_parameters() if n.startswith("backbone.")]
    rest = [p for n, p in policy.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW(
        [{"params": rest}, {"params": backbone, "lr": args.lr / 10}], lr=args.lr, weight_decay=1e-4
    )
    n_params = sum(p.numel() for p in policy.parameters()) / 1e6
    if info.is_main:
        print(
            f"ACT policy, {n_params:.1f} M parameters, data {args.data}, camera {cam}, "
            f"{info.world_size} process(es) x batch {args.batch_size}"
        )

    resume = args.save.with_suffix(".resume") if args.save and args.resume_every else None
    parts = {"policy": policy, "optimizer": opt, "batches": batches}
    first = 1
    if resume is not None and resume.exists():
        first = load_resume(resume, parts) + 1
        if info.is_main:
            print(f"resuming after step {first - 1} ({resume})")

    log = open_log(args.log, first) if args.log and info.is_main else None
    start = time.perf_counter()
    running = None
    policy.train()
    for step in range(first, args.steps + 1):
        b = next(batches)
        img = b[cam][:, 0].to(args.device)
        if size:
            img = F.interpolate(img, size=(size, size), mode="bilinear", antialias=True)
        batch = {
            "observation.image": img,
            "observation.state": b["observation.state"][:, 0].to(args.device),
            "action": b["action"].to(args.device),
            "action_is_pad": b["action_is_pad"].to(args.device),
        }
        loss, terms = model(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        opt.step()
        val = float(loss.detach())
        running = val if running is None else 0.98 * running + 0.02 * val
        elapsed = time.perf_counter() - start
        if log:
            log.write(
                json.dumps({"step": step, "loss": val, **terms, "t": round(elapsed, 3)}) + "\n"
            )
        if step % args.log_every == 0 or step == args.steps:
            smoothed = rank_mean(running, args.device)
            if info.is_main:
                print(
                    f"step {step:6d}  loss {val:.4f}  l1 {terms['l1']:.4f}  "
                    f"kl {terms['kl']:.3f}  smoothed {smoothed:.4f}  "
                    f"{(step - first + 1) / elapsed:.2f} steps/s",
                    flush=True,
                )
        if resume is not None and step % args.resume_every == 0:
            if log:
                log.flush()  # the log holds every step up to the checkpoint
            save_resume(resume, step, parts)
    if log:
        log.close()
    if args.save and info.is_main:
        torch.save(
            {
                "policy": "act",
                "camera": cam,
                "image_size": size,
                "config": cfg.__dict__,
                "state_dict": policy.state_dict(),
            },
            args.save,
        )
        print(f"saved {args.save}")
        pre = save_preprocessor(args.data, delta, args.save)
        if pre:
            print(f"saved {pre} (inputs for gripstream.deploy.Preprocessor)")
        if resume is not None:
            resume.unlink(missing_ok=True)
    destroy_distributed()


if __name__ == "__main__":
    main()
