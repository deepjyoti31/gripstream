"""M39 check: evaluate two checkpoints, trained on two versions of PushT, in the PushT sim.

    python examples/train_diffusion.py --data gsx:../data/pusht_gsx --steps 3000 --save v1.pt
    python examples/train_diffusion.py --data gsx:../data/pusht_v2_gsx --steps 3000 --save v2.pt
    python benchmarks/m39_pusht_eval.py --checkpoint v1.pt --train-data ../data/pusht_gsx \\
        --checkpoint v2.pt --train-data ../data/pusht_v2_gsx --out ../data/pusht_evals --keep

Needs `gym-pusht`. Each checkpoint runs `--episodes` rollouts through `run_env_eval` (the
policy is `examples/eval_pusht.py`'s, inputs built by its saved preprocessor). The env is
wrapped in a counter that records `is_success` itself, apart from gripstream, and the check
then reads everything back from disk:

Rollouts go to one dataset per checkpoint under `--out`; `--keep` resumes, re-running
only checkpoints that did not finish.

1. per rollout and per run, the success in `evals.json` equals the counter's
2. every rollout's manifest link names its checkpoint's sha256 and the exact fingerprint of
   the dataset the checkpoint was trained on (and that fingerprint differs between versions)
3. after cataloguing the training datasets and the rollouts, `Catalog.eval_runs()` traces
   each run to the right training dataset

Results go to `benchmarks/results/m39_pusht_eval.json`. Non-zero exit if a check fails.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "examples"))


class SuccessCounter:
    """gymnasium wrapper: whether `info["is_success"]` was ever true, per episode."""

    def __init__(self, env: Any) -> None:
        import gymnasium as gym

        class _W(gym.Wrapper):  # type: ignore[misc]
            def __init__(w, e: Any) -> None:  # noqa: N805
                super().__init__(e)
                w.episodes: list[bool] = []

            def reset(w, **kw: Any) -> Any:  # noqa: N805
                w.episodes.append(False)
                return w.env.reset(**kw)

            def step(w, action: Any) -> Any:  # noqa: N805
                out = w.env.step(action)
                if out[4].get("is_success"):
                    w.episodes[-1] = True
                return out

        self.env = _W(env)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, action="append", required=True)
    ap.add_argument("--train-data", type=Path, action="append", required=True)
    ap.add_argument(
        "--out", type=Path, required=True, help="folder for one rollout dataset per checkpoint"
    )
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=100000)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument(
        "--keep", action="store_true", help="keep finished checkpoints in --out (resume)"
    )
    ap.add_argument("--results", type=Path, default=HERE / "results" / "m39_pusht_eval.json")
    args = ap.parse_args()
    if len(args.checkpoint) != len(args.train_data):
        ap.error("give one --train-data per --checkpoint")

    from eval_pusht import PushTPolicy, make_env

    from gripstream.catalog import Catalog
    from gripstream.evals import Evals, file_sha256, run_env_eval

    # one rollout dataset per checkpoint, so a stopped run restarts only the unfinished one
    if args.out.exists() and not args.keep:
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, Any]] = []
    for ck, train in zip(args.checkpoint, args.train_data, strict=True):
        dest = args.out / ck.stem
        done = dest / "m39_run.json"
        if done.exists():
            runs.append(json.loads(done.read_text()))
            print(f"{ck.stem}: already evaluated ({dest})", flush=True)
            continue
        if dest.exists():
            shutil.rmtree(dest)
        pre = ck.with_suffix(".preprocessor.json")
        policy = PushTPolicy(ck, pre, "cpu")
        counter = SuccessCounter(make_env(args.max_steps))
        t0 = time.time()
        run = run_env_eval(
            dest,
            counter.env,
            policy,
            checkpoint=ck,
            preprocessor=pre,
            train_data=train,
            episodes=args.episodes,
            seed=args.seed,
            max_steps=args.max_steps,
            info_metrics=("coverage",),
            env_id="gym_pusht/PushT-v0",
            env_kwargs={"obs_type": "pixels_agent_pos"},
            policy_name="examples/eval_pusht.py:make_policy",
            name=ck.stem,
            progress=lambda k, r, ck=ck: print(
                f"{ck.stem} episode {k}: {'success' if r.success else 'fail'} "
                f"coverage {r.metrics.get('max_coverage', 0):.2f}",
                flush=True,
            ),
        )
        row = {
            "run": run.id,
            "out": str(dest),
            "checkpoint": str(ck),
            "checkpoint_sha256": file_sha256(ck),
            "train_data": str(train),
            "train_fingerprint": json.loads((train / "manifest.json").read_text())["fingerprint"],
            "env_successes": counter.env.episodes,
            "seconds": round(time.time() - t0, 1),
        }
        done.write_text(json.dumps(row, indent=1))
        runs.append(row)

    # -- read everything back from disk ---------------------------------------------------------
    checks: dict[str, bool] = {}
    for r in runs:
        ev = Evals.load(r["out"])
        manifest = json.loads((Path(r["out"]) / "manifest.json").read_text())
        res = ev.results(r["run"])
        mine = [res[p].success for p in sorted(res)]
        s = ev.runs[r["run"]].summary
        env_rate = sum(r["env_successes"]) / len(r["env_successes"])
        r["success_rate"] = s["success_rate"]
        r["ci95"] = s["ci95"]
        r["env_success_rate"] = env_rate
        r["mean_max_coverage"] = s["metrics"].get("max_coverage")
        checks[f"{r['run']}: per-episode success equals the env's"] = mine == r["env_successes"]
        checks[f"{r['run']}: success rate equals the env's"] = s["success_rate"] == env_rate
        links = [manifest["episodes"][p]["eval"] for p in sorted(res)]
        checks[f"{r['run']}: every rollout names its checkpoint and training fingerprint"] = (
            all(
                lk["run"] == r["run"]
                and lk["checkpoint"] == r["checkpoint_sha256"]
                and lk["train_fingerprint"] == r["train_fingerprint"]
                for lk in links
            )
            and len(links) == args.episodes
        )
        del r["env_successes"]
    fps = {r["train_fingerprint"] for r in runs}
    checks["training dataset versions have different fingerprints"] = len(fps) == len(runs)

    with tempfile.TemporaryDirectory() as tmp:
        with Catalog(Path(tmp) / "catalog.sqlite") as cat:
            for t in args.train_data:
                cat.add(t)
            for r in runs:
                cat.add(r["out"])
            by_run = {r["run"]: r for r in cat.eval_runs()}
    for r in runs:
        row = by_run.get(r["run"]) or {}
        loc = (row.get("train_dataset") or {}).get("location")
        checks[f"{r['run']}: catalog traces it to its training dataset"] = loc == str(
            Path(r["train_data"]).resolve()
        )

    ok = all(checks.values())
    out = {"episodes": args.episodes, "seed": args.seed, "runs": runs, "checks": checks, "ok": ok}
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(out, indent=1))
    for name, good in checks.items():
        print(f"{'OK  ' if good else 'FAIL'} {name}")
    for r in runs:
        print(
            f"{Path(r['checkpoint']).stem}: success {r['success_rate']:.0%} "
            f"(env {r['env_success_rate']:.0%}), mean max coverage {r['mean_max_coverage']:.2f}"
        )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
