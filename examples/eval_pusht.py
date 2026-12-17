r"""Run a policy trained by `train_diffusion.py` or `train_act.py` in the PushT simulator, with
its inputs built by `gripstream.deploy.Preprocessor` exactly as the training loader built them.

    python examples/train_diffusion.py --data gsx:data/pusht_gsx --steps 20000 --save pusht.pt
    python examples/eval_pusht.py --checkpoint pusht.pt --episodes 50

Needs `gym-pusht` (`pip install gym-pusht`). Training with `--save` writes
`pusht.preprocessor.json` next to the checkpoint; that file is all the preprocessing needs,
so the same loop runs on a robot with the simulator swapped for camera and joint readers.
Prints the success rate (the T block placed over the target, as gym-pusht defines it).

With `--record DIR` every rollout is also recorded as a packed dataset (`gripstream eval`):
each episode links to the checkpoint hash, the training dataset fingerprint and the
preprocessor, and `DIR/evals.json` holds the success rate and per-episode metrics. The same
policy plugs into the CLI through `make_policy`:

    gripstream eval run --env gym_pusht/PushT-v0 --env-import gym_pusht \
        --env-kwargs '{"obs_type": "pixels_agent_pos"}' --info-metric coverage \
        --policy examples/eval_pusht.py:make_policy --checkpoint pusht.pt -o rollouts/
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


class PushTPolicy:
    """`policy(observation) -> action` for gym-pusht's `pixels_agent_pos` observations."""

    def __init__(
        self, checkpoint: Path, preprocessor: Path | None = None, device: str = "cpu"
    ) -> None:
        self.device = device
        self.policy, ckpt = load_policy(Path(checkpoint), device)
        self.pre = Preprocessor.load(
            preprocessor or Path(checkpoint).with_suffix(".preprocessor.json")
        )
        self.cam = ckpt.get("camera", "observation.image")
        self.size = ckpt.get("image_size")

    def predict(self, batch: dict[str, Any]) -> Any:
        b = Preprocessor.as_torch(batch, self.device)
        img, state = b[self.cam], b["observation.state"]
        if isinstance(self.policy, ACTPolicy):  # trained on the current frame only
            img, state = img[:, 0], state[:, 0]
            if self.size:
                img = F.interpolate(
                    img, size=(self.size, self.size), mode="bilinear", antialias=True
                )
            return self.policy.predict(img, state)
        return self.policy.sample(img, state)  # (1, horizon, A) in dataset units

    def reset(self) -> None:
        self.pre.reset()

    @torch.no_grad()
    def __call__(self, obs: dict[str, Any]) -> Any:
        return self.pre.act(
            {self.cam: obs["pixels"], "observation.state": obs["agent_pos"]}, self.predict
        )


def make_policy(
    checkpoint: Path, preprocessor: Path | None = None, device: str = "cpu"
) -> PushTPolicy:
    """Factory for `gripstream eval run --policy examples/eval_pusht.py:make_policy`."""
    return PushTPolicy(checkpoint, preprocessor, device)


def make_env(max_steps: int) -> Any:
    import gym_pusht  # noqa: F401
    import gymnasium as gym

    return gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", max_episode_steps=max_steps)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--preprocessor", type=Path, help="default: <checkpoint>.preprocessor.json")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--record", type=Path, help="record the rollouts here (gripstream eval)")
    ap.add_argument("--train-data", type=Path, help="training dataset (default: from preprocessor)")
    ap.add_argument("--name", default="", help="name of the evaluation run")
    args = ap.parse_args()

    pre_path = args.preprocessor or args.checkpoint.with_suffix(".preprocessor.json")
    policy = PushTPolicy(args.checkpoint, pre_path, args.device)
    print(policy.pre.describe())
    env = make_env(args.max_steps)
    if args.record is not None:
        from gripstream.evals import run_env_eval

        run = run_env_eval(
            args.record,
            env,
            policy,
            checkpoint=args.checkpoint,
            preprocessor=pre_path,
            train_data=args.train_data,
            episodes=args.episodes,
            seed=args.seed,
            max_steps=args.max_steps,
            info_metrics=("coverage",),
            env_id="gym_pusht/PushT-v0",
            env_kwargs={"obs_type": "pixels_agent_pos"},
            policy_name="examples/eval_pusht.py:make_policy",
            name=args.name,
            settings={"device": args.device},
            progress=lambda k, r: print(
                f"episode {k}: {'success' if r.success else 'fail'} "
                f"(max coverage {r.metrics.get('max_coverage', 0):.2f})",
                flush=True,
            ),
        )
        s = run.summary
        print(f"success rate {s['success_rate']:.0%} over {s['episodes']} episodes (run {run.id})")
        return
    wins = []
    for k in range(args.episodes):
        torch.manual_seed(args.seed + k)
        policy.reset()
        obs, _ = env.reset(seed=args.seed + k)
        success = False
        for _ in range(args.max_steps):
            obs, _, term, trunc, info = env.step(policy(obs))
            success = success or bool(info.get("is_success"))
            if term or trunc:
                break
        wins.append(success)
        print(f"episode {k}: {'success' if success else 'fail'}", flush=True)
    print(f"success rate {np.mean(wins):.0%} over {len(wins)} episodes")


if __name__ == "__main__":
    main()
