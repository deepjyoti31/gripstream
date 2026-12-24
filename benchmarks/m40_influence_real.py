"""M40 check: planted bad episodes in real PushT data, found by `gripstream influence`.

    python benchmarks/m40_influence_real.py --data ../data/pusht_gsx --work ../data/m40

Needs torch, gym-pusht and the training examples. Stages (each is skipped when its output
exists, so a stopped run continues where it was):

1. split: 20 random episodes of `--data` become a clean held-out set; the rest is the pool
2. corrupt: 10% of the pool get bad actions, a third each: shifted 1 s late, offset by 0.6
   standard deviations, or Gaussian noise of 0.5 standard deviations (`planted.json`)
3. influence: `score_dataset` on the corrupted pool (probe policy, 2 folds) with each method,
   plus leave-group-out confirmation for the default method
4. detection: share of planted episodes among the lowest-scored 10% (target: at least 80%)
5. retrain: the examples' diffusion policy trained on the pool without the lowest-scored
   episodes, and without the same number of random episodes (same seeds and steps);
   `--train-seeds K` trains every arm with K seeds, `--oracle` adds an arm without exactly
   the planted episodes (what perfect detection would give), `--parallel` runs at once
6. probe retrain: the same removals (and none, all planted, only the found planted, only the
   clean flagged ones) with the influence probe policy over `--probe-seeds` seeds
7. compare: held-out diffusion loss on the clean held-out set (fixed noise and timesteps,
   so the two checkpoints see identical draws) and PushT sim success over `--episodes`
   rollouts recorded with `gripstream.evals`

Results go to `benchmarks/results/m40_influence_real.json`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent / "examples"


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def split(data: Path, work: Path, n_heldout: int, seed: int) -> tuple[Path, Path]:
    from gripstream.tools import subset

    pool, held = work / "pool_gsx", work / "heldout_gsx"
    if not (held / "manifest.json").exists():
        n = json.loads((data / "manifest.json").read_text())["num_episodes"]
        rng = np.random.default_rng(seed)
        ho = sorted(int(p) for p in rng.choice(n, n_heldout, replace=False))
        subset(data, held, ho, overwrite=True)
        subset(data, pool, [p for p in range(n) if p not in set(ho)], overwrite=True)
    return pool, held


def corrupt(pool: Path, work: Path, frac: float, seed: int) -> tuple[Path, dict[int, str]]:
    from gripstream.format import PackOptions, pack
    from gripstream.format.reader import GsxDataset

    out, planted_file = work / "bad_gsx", work / "planted.json"
    if (out / "manifest.json").exists() and planted_file.exists():
        return out, {int(k): v for k, v in json.loads(planted_file.read_text()).items()}
    ds = GsxDataset(pool)
    n = ds.num_episodes
    rng = np.random.default_rng(seed)
    bad = [int(x) for x in rng.choice(n, int(round(n * frac)), replace=False)]
    kinds = ("shift", "offset", "noise")
    plan = {p: kinds[i % 3] for i, p in enumerate(bad)}
    sd = np.concatenate([ds.read(p, "action") for p in range(n)]).std(0)

    def episodes() -> Any:
        for p in range(n):
            ep = ds.episode(p)
            kind = plan.get(p)
            if kind:
                s = ep.streams["action"]
                a = s.data.astype(np.float32)
                if kind == "shift":  # 1 s late at 10 fps
                    a = np.concatenate([np.repeat(a[:1], 10, 0), a[:-10]])
                elif kind == "offset":
                    a = a + 0.6 * sd
                else:
                    a = a + rng.normal(0, 0.5, a.shape).astype(np.float32) * sd
                s.data = a.astype(s.data.dtype)
            yield ep

    pack(episodes(), out, PackOptions(), name="pusht_bad")
    planted_file.write_text(json.dumps({str(p): k for p, k in sorted(plan.items())}, indent=1))
    return out, plan


def train_cmd(data: Path, ckpt: Path, steps: int, seed: int, threads: int = 0) -> list[str]:
    return [
        sys.executable,
        str(EXAMPLES / "train_diffusion.py"),
        "--data",
        f"gsx:{data}",
        "--steps",
        str(steps),
        "--seed",
        str(seed),
        "--log-every",
        "100",
        "--save",
        str(ckpt),
        "--resume-every",
        "100",
        *(["--threads", str(threads)] if threads else []),
    ]


def train_many(jobs: list[tuple[Path, Path, int]], steps: int, threads: int, parallel: int) -> None:
    """Train (data, checkpoint, seed) jobs, `parallel` at a time; finished ones are skipped."""
    todo = [j for j in jobs if not j[1].exists()]
    running: list[tuple[subprocess.Popen[bytes], Path, Any]] = []
    while todo or running:
        while todo and len(running) < max(1, parallel):
            data, ckpt, seed = todo.pop(0)
            say(f"training {ckpt.name} on {data.name} ({steps} steps, seed {seed})")
            log = ckpt.with_suffix(".log").open("a")
            cmd = train_cmd(data, ckpt, steps, seed, threads)
            running.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), ckpt, log))
        time.sleep(5)
        for item in list(running):
            proc, ckpt, log = item
            if proc.poll() is not None:
                log.close()
                running.remove(item)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"training {ckpt.name} failed (see {ckpt.with_suffix('.log')})"
                    )


def heldout_loss(ckpt: Path, held: Path, samples: int, seed: int) -> float:
    """Mean diffusion loss over `samples` held-out frames with fixed noise and timesteps."""
    import torch

    sys.path.insert(0, str(EXAMPLES))
    from eval_pusht import load_policy

    from gripstream.loader.torch import GsxTorchDataset

    policy, ck = load_policy(ckpt, "cpu")
    cam = ck.get("camera", "observation.image")
    cfg = policy.cfg
    fps = 10.0
    delta = {
        cam: [i / fps for i in range(1 - cfg.n_obs_steps, 1)],
        "observation.state": [i / fps for i in range(1 - cfg.n_obs_steps, 1)],
        "action": [i / fps for i in range(1 - cfg.n_obs_steps, cfg.horizon + 1 - cfg.n_obs_steps)],
    }
    ds = GsxTorchDataset(held, delta_timestamps=delta, streams=list(delta))
    rng = np.random.default_rng(seed)
    idx = sorted(int(i) for i in rng.choice(len(ds), min(samples, len(ds)), replace=False))
    total, n = 0.0, 0
    policy.eval()
    with torch.no_grad():
        for i in range(0, len(idx), 32):
            items = [ds[j] for j in idx[i : i + 32]]
            batch = {
                "observation.image": torch.stack([torch.as_tensor(x[cam]) for x in items]),
                "observation.state": torch.stack(
                    [torch.as_tensor(x["observation.state"]) for x in items]
                ),
                "action": torch.stack([torch.as_tensor(x["action"]) for x in items]),
                "action_is_pad": torch.stack([torch.as_tensor(x["action_is_pad"]) for x in items]),
            }
            if batch["observation.image"].dtype == torch.uint8:
                batch["observation.image"] = batch["observation.image"].float() / 255.0
            torch.manual_seed(seed + i)  # same noise and timesteps for every checkpoint
            total += float(policy.loss(batch)) * len(items)
            n += len(items)
    return total / n


def sim_eval(ckpt: Path, out: Path, episodes: int, seed: int) -> dict[str, Any]:
    sys.path.insert(0, str(EXAMPLES))
    from eval_pusht import PushTPolicy, make_env

    from gripstream.evals import Evals, run_env_eval

    if (out / "evals.json").exists():
        ev = Evals.load(out)
        run = next(iter(ev.runs.values()))
        if run.summary.get("episodes") == episodes:
            return run.summary
    say(f"evaluating {ckpt.name}: {episodes} PushT episodes")
    pre = ckpt.with_suffix(".preprocessor.json")
    run = run_env_eval(
        out,
        make_env(300),
        PushTPolicy(ckpt, pre, "cpu"),
        checkpoint=ckpt,
        preprocessor=pre,
        episodes=episodes,
        seed=seed,
        max_steps=300,
        info_metrics=("coverage",),
        env_id="gym_pusht/PushT-v0",
        name=ckpt.stem,
    )
    return run.summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="packed lerobot/pusht")
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--heldout", type=int, default=20)
    ap.add_argument("--frac", type=float, default=0.1, help="share of the pool to corrupt")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--methods", default="combined,tracin,loss")
    ap.add_argument("--probe-steps", type=int, default=1500)
    ap.add_argument("--probe-threads", type=int, default=0, help="torch threads (0: default)")
    ap.add_argument("--train-steps", type=int, default=2500)
    ap.add_argument("--train-threads", type=int, default=0, help="torch threads for training")
    ap.add_argument("--train-seeds", type=int, default=1, help="training seeds per arm")
    ap.add_argument(
        "--probe-seeds", type=int, default=5, help="seeds for the probe-policy retraining"
    )
    ap.add_argument("--parallel", type=int, default=1, help="training runs at once")
    ap.add_argument(
        "--oracle", action="store_true", help="also retrain without exactly the planted episodes"
    )
    ap.add_argument("--episodes", type=int, default=50, help="PushT rollouts per checkpoint")
    ap.add_argument("--loss-samples", type=int, default=1024)
    ap.add_argument("--skip-retrain", action="store_true")
    ap.add_argument("--results", type=Path, default=HERE / "results" / "m40_influence_real.json")
    args = ap.parse_args()

    from gripstream.influence import ProbeConfig, score_dataset, write_influence
    from gripstream.tools import subset

    args.work.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    if args.results.exists():
        results = json.loads(args.results.read_text())

    def save() -> None:
        args.results.parent.mkdir(parents=True, exist_ok=True)
        args.results.write_text(json.dumps(results, indent=1))

    pool, held = split(args.data, args.work, args.heldout, args.seed)
    bad, planted = corrupt(pool, args.work, args.frac, args.seed)
    n = json.loads((bad / "manifest.json").read_text())["num_episodes"]
    k = int(round(n * 0.1))
    results.update(
        pool_episodes=n,
        heldout_episodes=args.heldout,
        planted={str(p): v for p, v in sorted(planted.items())},
        lowest_k=k,
    )

    # -- influence and detection ----------------------------------------------------------------
    methods = args.methods.split(",")
    det = results.setdefault("detection", {})
    reports: dict[str, Any] = {}
    for m in methods:
        f = args.work / f"influence_{m}.json"
        if f.exists():
            reports[m] = json.loads(f.read_text())
        else:
            say(f"influence ({m})")
            t0 = time.time()
            reports[m] = score_dataset(
                bad,
                ProbeConfig(steps=args.probe_steps, seed=0, threads=args.probe_threads),
                method=m,
                confirm=k if m == methods[0] else 0,
                progress=say,
            )
            reports[m]["seconds"] = round(time.time() - t0, 1)
            f.write_text(json.dumps(reports[m]))
        eps = reports[m]["episodes"]
        low = sorted(eps, key=lambda p: eps[p]["score"])[:k]
        hits = [planted[int(p)] for p in low if int(p) in planted]
        det[m] = {
            "planted_in_lowest": len(hits),
            "planted": len(planted),
            "share": len(hits) / len(planted),
            "by_kind": {kind: hits.count(kind) for kind in ("shift", "offset", "noise")},
            "seconds": reports[m].get("seconds"),
        }
        say(f"{m}: {len(hits)}/{len(planted)} planted in the lowest {k}")
    main_m = methods[0]
    results["confirmation"] = reports[main_m].get("confirmation")
    write_influence(reports[main_m], bad)
    save()
    if args.skip_retrain:
        return

    # -- retrain without the lowest-scored episodes vs without random ones ------------------------
    eps = reports[main_m]["episodes"]
    lowest = sorted((int(p) for p in eps), key=lambda p: eps[str(p)]["score"])[:k]
    rng = np.random.default_rng(args.seed + 1)
    rand = sorted(int(p) for p in rng.choice(n, k, replace=False))
    arms = {"drop_lowest": lowest, "drop_random": rand}
    results["removed"] = {a: sorted(v) for a, v in arms.items()}
    results["removed_planted"] = {a: sum(p in planted for p in v) for a, v in arms.items()}
    if args.oracle:
        arms["drop_planted"] = sorted(planted)  # reference: what perfect detection would give
    retrain = results.setdefault("retrain", {})
    seeds = list(range(args.train_seeds))

    def ckpt_of(arm: str, seed: int) -> Path:
        return args.work / (f"{arm}.pt" if seed == 0 else f"{arm}_s{seed}.pt")

    jobs = []
    for arm, gone in arms.items():
        ds = args.work / f"{arm}_gsx"
        if not (ds / "manifest.json").exists():
            subset(bad, ds, [p for p in range(n) if p not in set(gone)], overwrite=True)
        jobs += [(ds, ckpt_of(arm, sd), sd) for sd in seeds]
    train_many(jobs, args.train_steps, args.train_threads, args.parallel)
    for arm in arms:
        r = retrain.setdefault(arm, {})
        by_seed = r.setdefault("heldout_loss_by_seed", {})
        if "heldout_loss" in r and "0" not in by_seed:
            by_seed["0"] = r["heldout_loss"]  # results from before seeds were tracked
        for sd in seeds:
            if str(sd) not in by_seed:
                by_seed[str(sd)] = heldout_loss(ckpt_of(arm, sd), held, args.loss_samples, 123)
                save()
        r["heldout_loss"] = float(np.mean([by_seed[str(sd)] for sd in seeds]))
        say(f"{arm}: held-out loss {r['heldout_loss']:.5f} over {len(seeds)} seed(s)")
        save()
    for arm in ("drop_lowest", "drop_random"):
        r = retrain[arm]
        s = sim_eval(ckpt_of(arm, 0), args.work / f"{arm}_evals", args.episodes, seed=100000)
        r.update(
            success_rate=s.get("success_rate"),
            successes=s.get("successes"),
            episodes=s.get("episodes"),
            ci95=s.get("ci95"),
            mean_max_coverage=(s.get("metrics") or {}).get("max_coverage"),
        )
        save()
    # -- the same removals with the probe policy, over more seeds (cheap) ------------------------
    if args.probe_seeds:
        import torch

        from gripstream.influence.probe import ProbeConfig, load_probe_data, train_probe
        from gripstream.influence.probe import heldout_loss as probe_heldout_loss

        torch.set_num_threads(max(1, args.probe_threads))
        low, pl = set(arms["drop_lowest"]), set(planted)
        probe_arms = {
            "drop_none": set(),
            "drop_random": set(arms["drop_random"]),
            "drop_lowest": low,
            "drop_planted": pl,
            "drop_lowest_planted_only": low & pl,  # the bad episodes the score found
            "drop_lowest_clean_only": low - pl,  # the clean episodes it also flagged
        }
        pr = results.setdefault("probe_retrain", {})
        cfg0 = ProbeConfig(threads=max(1, args.probe_threads))
        pdata = load_probe_data(bad, cfg0)
        phold = load_probe_data(held, cfg0, like=pdata)
        hidx = phold.indices(sorted({int(p) for p in phold.pos}))
        for sd in range(args.probe_seeds):
            for arm, gone in probe_arms.items():
                vals = pr.setdefault(arm, [])
                if len(vals) > sd:
                    continue
                cfg = ProbeConfig(threads=cfg0.threads, seed=sd)
                keep = [p for p in range(n) if p not in gone]
                model, *_ = train_probe(pdata, pdata.indices(keep), cfg)
                vals.append(probe_heldout_loss(model, phold, hidx))
                save()
        say(
            "probe held-out loss: "
            + ", ".join(f"{a} {np.mean(v):.4f}" for a, v in pr.items() if a in probe_arms)
        )

    lo, ra = retrain["drop_lowest"], retrain["drop_random"]
    results["checks"] = {
        "at least 80% of planted episodes in the lowest 10%": det[main_m]["share"] >= 0.8,
        "lower held-out loss than dropping random episodes": lo["heldout_loss"]
        < ra["heldout_loss"],
        "equal or higher PushT success than dropping random episodes": (lo["success_rate"] or 0.0)
        >= (ra["success_rate"] or 0.0),
    }
    results["ok"] = all(results["checks"].values())
    save()
    for name, good in results["checks"].items():
        print(f"{'OK  ' if good else 'FAIL'} {name}")


if __name__ == "__main__":
    main()
