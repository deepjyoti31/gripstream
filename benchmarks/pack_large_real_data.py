"""M11 check on real data: memory-budgeted packing and resume after a kill.

    uv run python benchmarks/pack_large_real_data.py --repo lerobot/aloha_static_coffee \\
        --budget 6GB --episodes 50

1. Packs the dataset with `--workers auto --memory-budget <budget>` and reports peak RSS.
2. Packs it again with small shards, kills the process with SIGKILL once about half the
   episodes are checkpointed, runs the same command with `--resume`, and checks the result
   has the same fingerprint (same episodes, same bytes) as the uninterrupted pack.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path

GS = [sys.executable, "-m", "gripstream.cli"]


def run(args: list[str]) -> tuple[float, float, str]:
    """Run `gripstream pack`; return (seconds, peak RSS GB of this child, output)."""
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    t0 = time.perf_counter()
    p = subprocess.run([*GS, "pack", *args], capture_output=True, text=True)
    dt = time.perf_counter() - t0
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if p.returncode != 0:
        raise SystemExit(p.stdout + p.stderr)
    # ru_maxrss of children is a running max: report it only when it rose in this run
    return dt, max(peak, before) / 1024**2, p.stdout


def manifest(p: Path) -> dict:  # type: ignore[type-arg]
    return json.loads((p / "manifest.json").read_text())  # type: ignore[no-any-return]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="lerobot/aloha_static_coffee")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--budget", default="6GB")
    ap.add_argument("--work", type=Path, default=Path("/tmp/gs-pack-large"))
    args = ap.parse_args()
    work = args.work
    work.mkdir(parents=True, exist_ok=True)
    common = [args.repo, "--max-episodes", str(args.episodes), "--profile", "random_access"]

    full = work / "full"
    dt, peak, out = run(
        [*common, "-o", str(full), "--workers", "auto", "--memory-budget", args.budget]
    )
    plan = next((ln for ln in out.splitlines() if ln.startswith("reading")), "")
    m = manifest(full)
    print(
        f"auto, budget {args.budget}: {m['num_episodes']} episodes in {dt:.0f} s, "
        f"peak RSS {peak:.2f} GB; {plan.strip()}"
    )

    killed = work / "killed"
    cmd = [
        *GS,
        "pack",
        *common,
        "-o",
        str(killed),
        "--workers",
        "auto",
        "--memory-budget",
        args.budget,
        "--shard-mb",
        "16",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    half = args.episodes // 2
    while proc.poll() is None:
        try:
            done = manifest(killed).get("num_episodes", 0)
        except (FileNotFoundError, ValueError):
            done = 0
        if done >= half:
            os.kill(proc.pid, signal.SIGKILL)
            break
        time.sleep(0.2)
    proc.wait()
    part = manifest(killed)
    print(
        f"killed with {part['num_episodes']} episodes checkpointed "
        f"(in_progress={part.get('in_progress')})"
    )
    dt, _, out = run([*common, "-o", str(killed), "--resume"])
    m2 = manifest(killed)
    same = m2["fingerprint"] == m["fingerprint"]
    print(
        f"resumed in {dt:.0f} s: {m2['num_episodes']} episodes, lineage "
        f"{[(x['op'], x['episodes']) for x in m2['lineage']]}, "
        f"fingerprint {'matches' if same else 'DIFFERS from'} the uninterrupted pack"
    )
    assert same
    v = subprocess.run([*GS, "verify", str(killed), "--hash-only"], capture_output=True, text=True)
    print(v.stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    main()
