"""History windows without double decoding (M58): decoding, speed and mixing.

    uv run gripstream pack lerobot/pusht -o data/pusht_gsx
    uv run gripstream pack lerobot/svla_so101_pickplace -o data/so101_gsx
    uv run python benchmarks/m58_history_windows.py --so101 data/so101_gsx \\
        --pusht data/pusht_gsx --baseline ../old/src

Every measurement runs in a process of its own under the default interleave shuffle, once with
this version and once with `--baseline`, the `src` folder of a checkout from before M58:

- **decoding**: camera frames decoded per frame a sample is made for, over a whole epoch in one
  process: with one frame per sample, with a 2-frame history (`t-1`, `t`), with every episode
  trimmed to start in the middle of a video chunk, and with both. On pusht (all episodes) and
  on `--episodes` episodes of SO-101;
- **speed**: samples per second of those SO-101 epochs with the 2-frame history. Both versions
  run at once, each on its own core, and swap cores every round;
- **mixing**: distinct episodes in a batch of 16 on average over an epoch of the whole SO-101
  dataset with 4 workers and the 2-frame history, and the number of segments each keeps open.

Results go to `benchmarks/results/m58_history_windows.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent


def dataset(root: Path, case: str, episodes: int | None) -> Any:
    from gripstream.edits import Edits, EpisodeEdits
    from gripstream.loader import GsxFrameDataset

    streams = json.loads((root / "manifest.json").read_text())["streams"]
    cams = [n for n, s in streams.items() if s["kind"] == "camera"]
    fps = float(streams[cams[0]]["rate_hz"])
    kw: dict[str, Any] = {}
    if "history" in case:
        kw["delta_timestamps"] = {c: [-1 / fps, 0.0] for c in cams}
    if "trimmed" in case:
        half = GsxFrameDataset(root).video_segment()[0] // 2
        edits = Edits(root)  # kept in memory: the dataset's own edits.json is not touched
        n = json.loads((root / "manifest.json").read_text())["num_episodes"]
        for pos in range(n):
            edits.set(pos, EpisodeEdits(start=(half - 0.5) / fps), save=False)
        kw["edits"] = edits
    if episodes is not None:
        kw["episodes"] = range(episodes)
    return GsxFrameDataset(root, chunk_len=16, image_dtype="uint8", **kw)


def epoch(root: Path, case: str, episodes: int | None) -> dict[str, float]:
    from gripstream.loader import NumpyLoader
    from gripstream.video import ChunkCursor

    decoded = 0
    frame = ChunkCursor.frame

    def counted(self: Any, k: int) -> Any:
        nonlocal decoded
        before = self._decoded
        out = frame(self, k)
        decoded += self._decoded - before
        return out

    ChunkCursor.frame = counted  # type: ignore[method-assign]
    ds = dataset(root, case, episodes)
    loader = NumpyLoader(ds, 16, num_workers=0, drop_last=False)
    n = 0
    t = time.perf_counter()
    for batch in loader:
        n += len(batch["frame_index"])
    spent = time.perf_counter() - t
    assert n == len(ds)
    cams = len(ds.image_keys)
    return {"decoded_per_frame": round(decoded / n / cams, 3), "samples_per_s": round(n / spent, 1)}


def mixing(root: Path) -> dict[str, float]:
    from gripstream.loader import InterleaveBatchSampler

    ds = dataset(root, "history", None)
    s = InterleaveBatchSampler(ds, 16, 4)
    episode = np.repeat(np.arange(len(ds.index.lengths)), ds.index.lengths)
    per = [len(set(episode[b].tolist())) for b in s]
    return {
        "open_segments": s.open_segments,
        "episodes_per_batch": round(float(np.mean(per)), 2),
        "last_tenth": round(float(np.mean(per[-(len(per) // 10) :])), 2),
    }


def child(src: Path | None, core: int, *what: Any) -> subprocess.Popen[str]:
    env = dict(os.environ, OMP_NUM_THREADS="1")
    if src is not None:
        env["PYTHONPATH"] = str(src.resolve())
    cmd = [sys.executable, __file__, "--child", *(str(w) for w in what)]
    return subprocess.Popen(
        cmd,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        preexec_fn=lambda: os.sched_setaffinity(0, {core}),
    )


def result(p: subprocess.Popen[str]) -> dict[str, float]:
    out, _ = p.communicate()
    if p.returncode:
        raise SystemExit(f"measurement failed with code {p.returncode}")
    return json.loads(out)  # type: ignore[no-any-return]


def main() -> None:
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        what, root, *rest = sys.argv[2:]
        got = mixing(Path(root)) if what == "mixing" else epoch(Path(root), rest[0], _int(rest[1]))
        print(json.dumps(got))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("--so101", type=Path, required=True)
    ap.add_argument("--pusht", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=2)
    args = ap.parse_args()
    versions = {"now": None, "before": args.baseline}
    res: dict[str, Any] = {"decoded_per_frame": {}, "so101_episodes": args.episodes}
    cases = ("one frame", "history", "trimmed", "history and trimmed")
    for name, root, eps in (("pusht", args.pusht, None), ("so101", args.so101, args.episodes)):
        table: dict[str, dict[str, float]] = {c: {} for c in cases}
        for pair in (cases[:2], cases[2:]):  # four measurements at a time, a core each
            jobs = [(c, v) for c in pair for v in versions]
            procs = [child(versions[v], i, "epoch", root, c, eps) for i, (c, v) in enumerate(jobs)]
            for (c, v), p in zip(jobs, procs, strict=True):
                table[c][v] = result(p)["decoded_per_frame"]
        res["decoded_per_frame"][name] = table
        print(name, json.dumps(table), flush=True)
    rates: dict[str, list[float]] = {v: [] for v in versions}
    for k in range(args.rounds):
        order = list(versions) if k % 2 == 0 else list(versions)[::-1]
        procs = [
            child(versions[v], 2 * i, "epoch", args.so101, "history", args.episodes)
            for i, v in enumerate(order)
        ]
        for v, p in zip(order, procs, strict=True):
            rates[v].append(result(p)["samples_per_s"])
    res["history_samples_per_s_one_core"] = {
        **{v: statistics.median(r) for v, r in rates.items()},
        "speedup_per_round": [
            round(a / b, 2) for a, b in zip(rates["now"], rates["before"], strict=True)
        ],
    }
    print(res["history_samples_per_s_one_core"], flush=True)
    res["mixing"] = {v: result(child(src, 0, "mixing", args.so101)) for v, src in versions.items()}
    print(res["mixing"], flush=True)
    out = HERE / "results" / "m58_history_windows.json"
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"wrote {out}")


def _int(text: str) -> int | None:
    return None if text == "None" else int(text)


if __name__ == "__main__":
    main()
