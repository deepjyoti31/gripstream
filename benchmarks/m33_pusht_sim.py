"""M33 check: a diffusion policy runs closed-loop in the PushT sim through
`gripstream.deploy.Preprocessor` as well as through LeRobot's own preprocessing.

    python benchmarks/m33_pusht_sim.py --policy ../data/diffusion_pusht \\
        --data ../data/pusht_gsx --episodes 50

Needs `lerobot[pusht]` (tested with 0.7.1) and gripstream in the same environment. The
policy is a LeRobot Diffusion Policy checkpoint (by default `lerobot/diffusion_pusht`).
Every episode runs twice from the same environment seed and the same torch seed:

- **lerobot**: LeRobot's evaluation path: `preprocess_observation`, the policy's saved
  pre-processor (normalisation), `select_action` (its own observation and action queues) and
  the saved post-processor (un-normalisation)
- **gripstream**: raw env observations go through a `Preprocessor` built from the packed
  PushT dataset with the loader settings that match the policy (2 observation steps, a
  16-step action chunk from step -1, min-max state and action, mean/std images with the
  checkpoint's stats); the policy's network predicts the normalised 16-step chunk and
  `Preprocessor.act` un-normalises it and runs 8 actions per query

Both paths draw the same diffusion noise in the same order, so with identical inputs they
produce identical actions. The script reports the success rate of each, how many episodes
had the same outcome, and the largest action difference between the two paths.
Results go to `benchmarks/results/m33_pusht_sim.json`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def make_env() -> Any:
    import gym_pusht  # noqa: F401  (registers the env)
    import gymnasium as gym

    return gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        visualization_width=384,
        visualization_height=384,
        max_episode_steps=300,
    )


def checkpoint_stats(path: Path) -> dict[str, dict[str, Any]]:
    """The normalisation stats saved with the policy's pre-processor."""
    from safetensors.numpy import load_file

    f = next(path.glob("policy_preprocessor_step_*_normalizer_processor.safetensors"))
    out: dict[str, dict[str, Any]] = {}
    for k, v in load_file(str(f)).items():
        key, _, stat = k.rpartition(".")
        out.setdefault(key, {})[stat] = v
    return out


def run_lerobot(env: Any, policy: Any, pre: Any, post: Any, seed: int) -> tuple[bool, list[Any]]:
    from lerobot.envs.utils import preprocess_observation

    torch.manual_seed(seed)
    policy.reset()
    pre.reset()
    post.reset()
    obs, _ = env.reset(seed=seed)
    actions, success = [], False
    for _ in range(300):
        o = preprocess_observation({k: v[None] for k, v in obs.items()})
        o["task"] = [""]
        with torch.inference_mode():
            a = post(policy.select_action(pre(o)))
        a = a.numpy()[0]
        actions.append(a)
        obs, _, term, trunc, info = env.step(a)
        if info.get("is_success"):
            success = True
        if term or trunc:
            break
    return success, actions


def run_gripstream(env: Any, policy: Any, prep: Any, seed: int) -> tuple[bool, list[Any]]:
    from gripstream.deploy import Preprocessor

    def predict(batch: dict[str, Any]) -> Any:
        b = Preprocessor.as_torch(batch)
        b["observation.images"] = b["observation.image"].unsqueeze(2)  # (B, T, cameras, C, H, W)
        with torch.inference_mode():
            cond = policy.diffusion._prepare_global_conditioning(b)
            return policy.diffusion.conditional_sample(1, global_cond=cond)  # all 16 steps

    torch.manual_seed(seed)
    prep.reset()
    obs, _ = env.reset(seed=seed)
    actions, success = [], False
    for _ in range(300):
        a = prep.act(
            {"observation.image": obs["pixels"], "observation.state": obs["agent_pos"]}, predict
        )
        actions.append(a)
        obs, _, term, trunc, info = env.step(a)
        if info.get("is_success"):
            success = True
        if term or trunc:
            break
    return success, actions


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument(
        "--policy", type=Path, required=True, help="LeRobot diffusion checkpoint folder"
    )
    ap.add_argument("--data", type=Path, required=True, help="lerobot/pusht packed by gripstream")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="skip episodes already in --out")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "m33_pusht_sim.json")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors

    from gripstream.deploy import Preprocessor

    policy = DiffusionPolicy.from_pretrained(str(args.policy))
    policy.config.device = "cpu"
    policy.to("cpu").eval()
    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=str(args.policy),
        preprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    cfg = policy.config
    fps = 10.0
    obs_t = [i / fps for i in range(1 - cfg.n_obs_steps, 1)]
    act_t = [i / fps for i in range(1 - cfg.n_obs_steps, 1 - cfg.n_obs_steps + cfg.horizon)]
    stats = checkpoint_stats(args.policy)
    prep = Preprocessor.from_dataset(
        args.data,
        streams=["observation.image", "observation.state", "action"],
        delta_timestamps={"observation.image": obs_t, "observation.state": obs_t, "action": act_t},
        normalize={
            "observation.image": "mean_std",
            "observation.state": "min_max",
            "action": "min_max",
        },
        norm_stats=stats,
        n_action_steps=cfg.n_action_steps,
    )
    print(prep.describe())
    prep.save(args.out.with_suffix(".preprocessor.json"))

    env = make_env()
    rows: list[dict[str, Any]] = []
    if args.resume and args.out.exists():  # keep finished episodes of an earlier run
        rows = json.loads(args.out.read_text())["episodes_detail"]
    done = {r["seed"] for r in rows}
    for k in range(args.episodes):
        seed = args.seed + k
        if seed in done:
            continue
        t = time.perf_counter()
        ok_l, act_l = run_lerobot(env, policy, pre, post, seed)
        t_l = time.perf_counter() - t
        t = time.perf_counter()
        ok_g, act_g = run_gripstream(env, policy, prep, seed)
        t_g = time.perf_counter() - t
        n = min(len(act_l), len(act_g))
        diff = float(np.max(np.abs(np.array(act_l[:n]) - np.array(act_g[:n])))) if n else 0.0
        rows.append(
            {
                "seed": seed,
                "lerobot_success": ok_l,
                "gripstream_success": ok_g,
                "lerobot_steps": len(act_l),
                "gripstream_steps": len(act_g),
                "max_action_diff": diff,
                "lerobot_s": round(t_l, 1),
                "gripstream_s": round(t_g, 1),
            }
        )
        print(json.dumps(rows[-1]), flush=True)
        summary = {
            "episodes": len(rows),
            "lerobot_success_rate": float(np.mean([r["lerobot_success"] for r in rows])),
            "gripstream_success_rate": float(np.mean([r["gripstream_success"] for r in rows])),
            "same_outcome": int(sum(r["lerobot_success"] == r["gripstream_success"] for r in rows)),
            "max_action_diff": max(r["max_action_diff"] for r in rows),
            "policy": str(args.policy),
            "episodes_detail": rows,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=1) + "\n")
    print(
        f"success: lerobot {summary['lerobot_success_rate']:.0%}, gripstream "
        f"{summary['gripstream_success_rate']:.0%}; same outcome {summary['same_outcome']}/"
        f"{len(rows)}; max action difference {summary['max_action_diff']:.3g}"
    )


if __name__ == "__main__":
    main()
