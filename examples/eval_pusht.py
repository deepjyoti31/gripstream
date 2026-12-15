"""Run a policy trained by `train_diffusion.py` or `train_act.py` in the PushT simulator, with
its inputs built by `gripstream.deploy.Preprocessor` exactly as the training loader built them.

    python examples/train_diffusion.py --data gsx:data/pusht_gsx --steps 20000 --save pusht.pt
    python examples/eval_pusht.py --checkpoint pusht.pt --episodes 50

Needs `gym-pusht` (`pip install gym-pusht`). Training with `--save` writes
`pusht.preprocessor.json` next to the checkpoint; that file is all the preprocessing needs,
so the same loop runs on a robot with the simulator swapped for camera and joint readers.
Prints the success rate (the T block placed over the target, as gym-pusht defines it).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from models import ACTConfig, ACTPolicy, DiffusionConfig, DiffusionPolicy  # noqa: E402

from gripstream.deploy import Preprocessor  # noqa: E402


def load_policy(path: Path, device: str) -> tuple[torch.nn.Module, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    sd = ckpt["state_dict"]
    zeros = lambda k: [0.0] * sd[k].numel()  # noqa: E731  (load_state_dict sets the real stats)
    stats = ((zeros("state_norm.lo"),) * 2, (zeros("action_norm.lo"),) * 2)
    policy: torch.nn.Module
    if ckpt.get("policy", "diffusion") == "act":
        policy = ACTPolicy(*stats, ACTConfig(**ckpt["config"]))
    else:
        cfg = dict(ckpt["config"])
        cfg["down_dims"] = tuple(cfg["down_dims"])
        policy = DiffusionPolicy(*stats, DiffusionConfig(**cfg))
    policy.load_state_dict(sd)
    return policy.to(device).eval(), ckpt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--preprocessor", type=Path, help="default: <checkpoint>.preprocessor.json")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    import gym_pusht  # noqa: F401
    import gymnasium as gym

    policy, ckpt = load_policy(args.checkpoint, args.device)
    pre = Preprocessor.load(args.preprocessor or args.checkpoint.with_suffix(".preprocessor.json"))
    cam = ckpt.get("camera", "observation.image")
    size = ckpt.get("image_size")
    print(pre.describe())

    def predict(batch: dict[str, Any]) -> Any:
        b = Preprocessor.as_torch(batch, args.device)
        img, state = b[cam], b["observation.state"]
        if isinstance(policy, ACTPolicy):  # trained on the current frame only
            img, state = img[:, 0], state[:, 0]
            if size:
                img = F.interpolate(img, size=(size, size), mode="bilinear", antialias=True)
            return policy.predict(img, state)
        return policy.sample(img, state)  # (1, horizon, A) in dataset units

    env = gym.make(
        "gym_pusht/PushT-v0", obs_type="pixels_agent_pos", max_episode_steps=args.max_steps
    )
    wins = []
    for k in range(args.episodes):
        torch.manual_seed(args.seed + k)
        pre.reset()
        obs, _ = env.reset(seed=args.seed + k)
        success = False
        for _ in range(args.max_steps):
            action = pre.act({cam: obs["pixels"], "observation.state": obs["agent_pos"]}, predict)
            obs, _, term, trunc, info = env.step(action)
            success = success or bool(info.get("is_success"))
            if term or trunc:
                break
        wins.append(success)
        print(f"episode {k}: {'success' if success else 'fail'}", flush=True)
    print(f"success rate {np.mean(wins):.0%} over {len(wins)} episodes")


if __name__ == "__main__":
    main()
