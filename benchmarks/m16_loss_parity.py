"""M16 acceptance: the diffusion example's loss on packed pusht tracks the same run fed by
LeRobot's own loader.

Runs `examples/train_diffusion.py` twice with the same seed, model and settings, once on the
packed dataset (`gsx:`) and once on the original LeRobot dataset (`lerobot:`), side by side
with half the CPU threads each, then compares the smoothed loss curves.

    uv run python benchmarks/m16_loss_parity.py --gsx data/pusht_gsx \\
        --lerobot data/lerobot_pusht --lerobot-python /path/to/lerobot-venv/bin/python

M50 reruns only the gripstream side with the interleaved shuffle against the stored LeRobot
log: `--gsx-shuffle interleave --gsx-only --lerobot-log
benchmarks/results/m16_loss_parity.lerobot.jsonl --out benchmarks/results/m50_loss_parity.json`.

The LeRobot run needs a Python with lerobot installed (it pins its own PyAV, so it usually
lives in another venv). Writes benchmarks/results/m16_loss_parity.json and a .svg chart.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BLUE, ORANGE = "#338ced", "#e76624"  # first two categorical slots of the dashboard palette


def smooth(x: np.ndarray, w: int) -> np.ndarray:
    """Trailing mean over `w` steps (shorter at the start)."""
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty_like(x)
    for i in range(len(x)):
        a = max(0, i + 1 - w)
        out[i] = (c[i + 1] - c[a]) / (i + 1 - a)
    return out


def read(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    steps = np.array([r["step"] for r in rows])
    loss = np.array([r["loss"] for r in rows], dtype=np.float64)
    return steps, loss, float(rows[-1]["t"])


def svg(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: Path, title: str) -> None:
    w, h, pl, pr, pt, pb = 720, 360, 56, 130, 36, 40
    xmax = max(float(s[-1]) for s, _ in curves.values())
    ymax = max(float(np.max(v[len(v) // 20 :])) for _, v in curves.values()) * 1.05
    ymin = 0.0

    def X(s: float) -> float:
        return pl + s / xmax * (w - pl - pr)

    def Y(v: float) -> float:
        return pt + (1 - (v - ymin) / (ymax - ymin)) * (h - pt - pb)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" font-family="system-ui, sans-serif" font-size="12">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<text x="{pl}" y="20" font-size="14" font-weight="600" fill="#1f1f1f">{title}</text>',
    ]
    for k in range(5):
        v = ymin + (ymax - ymin) * k / 4
        y = Y(v)
        parts.append(f'<line x1="{pl}" x2="{w - pr}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e6e6e6"/>')
        parts.append(
            f'<text x="{pl - 6}" y="{y + 4:.1f}" text-anchor="end" fill="#6b6b6b">{v:.2f}</text>'
        )
    for k in range(6):
        s = xmax * k / 5
        parts.append(
            f'<text x="{X(s):.1f}" y="{h - pb + 16}" text-anchor="middle" fill="#6b6b6b">'
            f"{int(s)}</text>"
        )
    parts.append(
        f'<text x="{(pl + w - pr) / 2}" y="{h - 6}" text-anchor="middle" fill="#6b6b6b">'
        "training step</text>"
    )
    ends = []
    for (name, (steps, vals)), color in zip(curves.items(), (BLUE, ORANGE), strict=False):
        pts = " ".join(
            f"{X(float(s)):.1f},{Y(float(v)):.1f}" for s, v in zip(steps, vals, strict=True)
        )
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/>')
        ends.append((Y(float(vals[-1])), name, color, float(vals[-1])))
    ends.sort()
    last = -1e9
    for y, name, color, v in ends:  # direct labels at the line ends, nudged apart
        y = max(y, last + 16)
        last = y
        parts.append(
            f'<rect x="{w - pr + 8}" y="{y - 5:.1f}" width="10" height="3" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{w - pr + 22}" y="{y + 4:.1f}" fill="#1f1f1f">{name} {v:.3f}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gsx", required=True, help="packed pusht folder")
    ap.add_argument("--lerobot", required=True, help="LeRobot v3 pusht folder")
    ap.add_argument("--python", default=sys.executable, help="Python for the gripstream run")
    ap.add_argument("--lerobot-python", default=sys.executable)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", type=int, default=100, help="smoothing window in steps")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "m16_loss_parity.json")
    ap.add_argument("--reuse", action="store_true", help="only compare existing logs")
    ap.add_argument(
        "--gsx-shuffle",
        default="global",
        help="sample order of the gripstream run (M50: interleave)",
    )
    ap.add_argument(
        "--gsx-only",
        action="store_true",
        help="run only the gripstream side and compare with the LeRobot log already there",
    )
    ap.add_argument("--lerobot-log", type=Path, help="LeRobot run log (default: next to --out)")
    args = ap.parse_args()

    logs = {
        "gripstream": args.out.with_suffix(".gsx.jsonl"),
        "LeRobot": args.lerobot_log or args.out.with_suffix(".lerobot.jsonl"),
    }
    threads = max(1, (os.cpu_count() or 2) // 2)
    common = [
        "--steps",
        str(args.steps),
        "--batch-size",
        str(args.batch_size),
        "--seed",
        str(args.seed),
        "--workers",
        "1",
        "--threads",
        str(threads - 1 or 1),
        "--log-every",
        "100",
    ]
    script = str(ROOT / "examples" / "train_diffusion.py")
    if not args.reuse:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        procs = [
            subprocess.Popen(
                [
                    args.python,
                    script,
                    "--data",
                    f"gsx:{args.gsx}",
                    "--shuffle",
                    args.gsx_shuffle,
                    "--log",
                    str(logs["gripstream"]),
                    *common,
                ]
            ),
        ]
        if not args.gsx_only:
            procs.append(
                subprocess.Popen(
                    [
                        args.lerobot_python,
                        script,
                        "--data",
                        f"lerobot:{args.lerobot}",
                        "--log",
                        str(logs["LeRobot"]),
                        *common,
                    ]
                )
            )
        codes = [p.wait() for p in procs]
        if any(codes):
            raise SystemExit(f"training runs failed: {codes}")

    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    raw: dict[str, np.ndarray] = {}
    wall: dict[str, float] = {}
    for name, path in logs.items():
        steps, loss, t = read(path)
        raw[name] = loss
        curves[name] = (steps, smooth(loss, args.window))
        wall[name] = t
    a, b = curves["gripstream"][1], curves["LeRobot"][1]
    n = min(len(a), len(b))
    skip = min(n - 1, max(args.window, n // 10))  # ignore the warm-up transient
    rel = np.abs(a[skip:n] - b[skip:n]) / np.maximum(b[skip:n], 1e-9)
    tail = slice(int(n * 0.8), n)
    # Step-to-step noise of one run, as a yardstick for the gap between runs.
    noise = float(np.std(raw["LeRobot"][tail] - smooth(raw["LeRobot"], args.window)[tail]))
    result = {
        "steps": n,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "window": args.window,
        "final_smoothed": {k: float(v[1][n - 1]) for k, v in curves.items()},
        "tail_mean": {k: float(np.mean(raw[k][tail])) for k in raw},
        "max_rel_gap_after_warmup": float(rel.max()),
        "mean_rel_gap_after_warmup": float(rel.mean()),
        "per_step_noise_std": noise,
        "wall_s": wall,
    }
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    svg(
        curves,
        args.out.with_suffix(".svg"),
        f"Diffusion policy on pusht: loss ({args.window}-step mean), same seed",
    )
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
