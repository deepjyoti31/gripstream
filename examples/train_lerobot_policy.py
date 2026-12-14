"""Train one of LeRobot's own policies (ACT, Diffusion, ...) on a packed gripstream dataset.

Needs `lerobot` (tested with 0.7.1) next to gripstream; LeRobot's policies read batches from
`gripstream.integrations.lerobot.LeRobotAdapter` instead of a `LeRobotDataset`:

    python examples/train_lerobot_policy.py --data data/pusht_gsx --policy diffusion --steps 2000
    python examples/train_lerobot_policy.py --data data/so101_gsx --policy act \\
        --camera observation.images.side
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from gripstream.integrations.lerobot import LeRobotAdapter


def make_config(name: str, device: str) -> object:
    if name == "diffusion":
        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig

        # Small enough for a CPU: narrower U-Net, short horizon, no pretrained backbone.
        return DiffusionConfig(
            device=device,
            horizon=16,
            n_action_steps=8,
            down_dims=(64, 128, 256),
            crop_shape=(84, 84),
            pretrained_backbone_weights=None,
        )
    if name == "act":
        from lerobot.policies.act.configuration_act import ACTConfig

        return ACTConfig(
            device=device,
            chunk_size=16,
            n_action_steps=16,
            dim_model=256,
            dim_feedforward=1024,
            n_encoder_layers=2,
            pretrained_backbone_weights=None,
        )
    raise SystemExit(f"unknown policy {name!r}: use diffusion or act")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="packed gripstream dataset")
    ap.add_argument("--policy", default="diffusion", help="diffusion or act")
    ap.add_argument("--camera", action="append", help="camera stream(s) to use (default: all)")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save", type=Path, help="folder for policy.save_pretrained()")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    torch.manual_seed(0)
    adapter = LeRobotAdapter(args.data)
    cfg = adapter.configure(make_config(args.policy, args.device), cameras=args.camera)
    policy = get_policy_class(cfg.type)(cfg).to(args.device)
    pre, post = make_pre_post_processors(cfg, dataset_stats=adapter.stats())
    loader = adapter.dataloader(cfg, batch_size=args.batch_size, num_workers=args.workers)
    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=1e-6)
    n_params = sum(p.numel() for p in policy.parameters()) / 1e6
    print(
        f"LeRobot {cfg.type} policy, {n_params:.1f} M parameters; inputs {list(cfg.input_features)}"
    )
    print(f"delta timestamps: {adapter.delta_timestamps(cfg)}")

    policy.train()
    step, start = 0, time.perf_counter()
    while step < args.steps:
        for batch in loader:
            loss, _ = policy.forward(pre(batch))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
            opt.step()
            step += 1
            if step % args.log_every == 0 or step == args.steps:
                rate = step / (time.perf_counter() - start)
                print(
                    f"step {step:6d}  loss {float(loss.detach()):.4f}  {rate:.2f} steps/s",
                    flush=True,
                )
            if step >= args.steps:
                break
    if args.save:
        policy.save_pretrained(args.save)
        pre.save_pretrained(args.save)
        post.save_pretrained(args.save)
        print(f"saved {args.save}")


if __name__ == "__main__":
    main()
