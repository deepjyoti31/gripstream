"""Resume inside an epoch (M60): the same batches, how soon, and the same training run.

    uv run gripstream pack lerobot/pusht -o data/pusht_gsx
    uv run gripstream pack lerobot/svla_so101_pickplace -o data/so101_gsx
    uv run python benchmarks/m60_resume.py --pusht data/pusht_gsx --so101 data/so101_gsx

Every run is a process of its own, as after a crash:

- **batches**: for every shuffle, for a mixture (SO-101 cut into two sources, 70/30) and for each
  of 2 ranks, one process reads a whole epoch, one stops after 60% of it and writes its state as
  JSON, and one loads that and reads on. Compared are SHA-256 digests of every tensor of the
  remaining batches. 4 workers, batches of 16, a 2-frame camera history, `--episodes` episodes
  of SO-101;
- **first batch**: seconds from starting to iterate (loading the state included) to the first
  batch, for a fresh epoch and 90% into one, the median of `--rounds` rounds taken in turn;
- **planning**: the same without any data, for 100,000 episodes (12.5 M frames) and batches of
  64, 95% into the epoch;
- **training**: `examples/train_diffusion.py` on 8 episodes of pusht for `--steps` steps, unbroken,
  and killed with SIGKILL a few steps after its second checkpoint and started again, in one
  process and in two under torchrun. Compared is the loss of every step.

Results go to `benchmarks/results/m60_resume.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
SHUFFLES = ("interleave", "chunk", "block", "global", "none")
MIXTURES = ("mixture interleave", "mixture block")
BATCH, WORKERS = 16, 4


# -- in a child process ----------------------------------------------------------------------------


def loader(job: dict[str, Any]) -> Any:
    from gripstream.loader import (
        GsxFrameDataset,
        GsxTorchDataset,
        TorchMixtureDataset,
        make_dataloader,
    )

    meta = json.loads((Path(job["root"]) / "manifest.json").read_text())
    cams = [n for n, s in meta["streams"].items() if s["kind"] == "camera"]
    fps = float(meta["streams"][cams[0]]["rate_hz"])
    window = {c: [-1 / fps, 0.0] for c in cams} | {"action": [0.0, 1 / fps]}
    kw: dict[str, Any] = {"delta_timestamps": window, "image_dtype": "uint8"}
    n, kind = job["episodes"], job["case"]
    data: Any
    if kind.startswith("mixture"):
        parts = [range(0, n // 2), range(n // 2, n)]
        sources = [GsxFrameDataset(job["root"], episodes=list(p), **kw) for p in parts]
        data, kind = TorchMixtureDataset(sources, weights=[0.7, 0.3]), kind.split()[1]
    else:
        data = GsxTorchDataset(job["root"], episodes=list(range(n)), **kw)
    shuffle = None if kind == "none" else kind
    ranks, rank = job.get("ranks", 1), job.get("rank", 0)
    return make_dataloader(
        data, BATCH, shuffle, WORKERS, seed=1, num_replicas=ranks, rank=rank, drop_last=False
    )


def digest(batch: dict[str, Any]) -> str:
    h = hashlib.sha256()
    for k in sorted(batch):
        v = batch[k]
        h.update(k.encode())
        h.update(repr(v).encode() if isinstance(v, list) else np.ascontiguousarray(v).tobytes())
    return h.hexdigest()


def child(job: dict[str, Any]) -> Any:
    if job["do"] == "plan":
        return plan(job)
    dl = loader(job)
    n = len(dl)
    if job["do"] == "first":
        t = time.perf_counter()
        if job["state"]:
            dl.load_state_dict(job["state"])
        next(iter(dl))
        return time.perf_counter() - t
    if job["do"] == "state":  # where a run that has read `part` of the epoch stands
        state = dl.state_dict()
        return state | {"batches": int(n * job["part"])}
    if job["do"] == "whole":
        return [digest(b) for b in dl]
    if job["do"] == "stop":
        for b in itertools.islice(dl, int(n * job["part"])):
            digest(b)
        return dl.state_dict()
    dl.load_state_dict(job["state"])
    return [digest(b) for b in dl]


class _Frames:
    """An index of `n` episodes of 75 to 174 frames of pusht's size, without data."""

    cache_bytes = 512 * 2**20

    def __init__(self, n: int, seed: int) -> None:
        from gripstream.loader.sampling import FrameIndex

        self.index = FrameIndex(np.random.default_rng(seed).integers(75, 175, n).tolist())

    def __len__(self) -> int:
        return len(self.index)

    def video_segment(self) -> tuple[int, int]:
        return 40, 40 * 96 * 96 * 3

    def cursor_bytes(self) -> int:
        return 2_000_000


class _Mixture:
    def __init__(self, sources: list[_Frames]) -> None:
        self.sources, self.weights = sources, np.asarray([0.7, 0.3])
        self.offsets = np.concatenate([[0], np.cumsum([len(s) for s in sources])])

    def __len__(self) -> int:
        return int(self.offsets[-1])


def plan(job: dict[str, Any]) -> float:
    from gripstream.loader import sampling as s
    from gripstream.loader.mixture import MixtureInterleaveSampler, MixtureSampler

    kind, size, sampler = job["case"], 64, None
    data: Any = _Frames(100_000, 0)
    if kind.startswith("mixture"):
        data = _Mixture([_Frames(70_000, 0), _Frames(30_000, 1)])
        if kind.endswith("interleave"):
            sampler = MixtureInterleaveSampler(data, size, WORKERS)
        else:
            sampler = MixtureSampler(data)
    elif kind == "interleave":
        sampler = s.InterleaveBatchSampler(data, size, WORKERS)
    elif kind == "chunk":
        sampler = s.ChunkBatchSampler(data, size, WORKERS)
    else:
        make: Any = {
            "block": s.BlockSampler,
            "global": s.RandomSampler,
            "none": s.SequentialSampler,
        }
        sampler = make[kind](data)
    skip = int(len(data) // size * job["part"])
    whole_batches = isinstance(sampler, s.ChunkBatchSampler | MixtureInterleaveSampler)
    t = time.perf_counter()
    sampler.skip(skip if whole_batches else skip * size)
    it: Any = iter(sampler)
    batches = it if whole_batches else s.batched(it, size, True)
    for _ in range(4 * WORKERS):  # a loader fills its workers' queues before the first batch
        next(batches)
    return time.perf_counter() - t


# -- in the parent ---------------------------------------------------------------------------------


def run(**job: Any) -> Any:
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", json.dumps(job)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode:
        raise SystemExit(f"{job}\n{out.stderr}")
    return json.loads(out.stdout.splitlines()[-1])


def check_batches(root: Path, episodes: int) -> dict[str, Any]:
    res = {}
    cases = [(c, 1, 0) for c in (*SHUFFLES, *MIXTURES)]
    cases += [(c, 2, r) for c in ("interleave", "block", "mixture interleave") for r in (0, 1)]
    states: dict[str, Any] = {}
    for case, ranks, rank in cases:
        job = {"root": str(root), "episodes": episodes, "case": case, "ranks": ranks, "rank": rank}
        whole = run(do="whole", **job)
        if rank == 0:  # the state of rank 0 serves both
            states[case] = run(do="stop", part=0.6, **job)
        state = states[case]
        rest = run(do="go on", state=state, **job)
        name = case + (f", rank {rank} of {ranks}" if ranks > 1 else "")
        res[name] = {
            "batches": len(whole),
            "stopped_after": state["batches"],
            "remaining_identical": rest == whole[state["batches"] :] and len(rest) > 0,
        }
        print(name, res[name], flush=True)
    return res


def first_batch(root: Path, episodes: int, rounds: int) -> dict[str, Any]:
    res = {}
    for case in (*SHUFFLES, *MIXTURES):
        job = {"root": str(root), "episodes": episodes, "case": case}
        state = run(do="state", part=0.9, **job)
        times: dict[str, list[float]] = {"fresh": [], "resumed": []}
        for _ in range(rounds):
            times["fresh"].append(run(do="first", state=None, **job))
            times["resumed"].append(run(do="first", state=state, **job))
        mid = {k: statistics.median(v) for k, v in times.items()}
        res[case] = {
            "fresh_s": round(mid["fresh"], 2),
            "resumed_s": round(mid["resumed"], 2),
            "later_by_s": round(mid["resumed"] - mid["fresh"], 2),
        }
        print("first batch,", case, res[case], flush=True)
    return res


def planning() -> dict[str, Any]:
    res = {}
    for case in (*SHUFFLES, *MIXTURES):
        fresh, resumed = (run(do="plan", case=case, part=p) for p in (0.0, 0.95))
        res[case] = {"fresh_s": round(fresh, 2), "resumed_s": round(resumed, 2)}
        print("planning,", case, res[case], flush=True)
    return res


def kill_all(pid: int) -> None:
    """SIGKILL a process and everything it started. A process group is not enough: torchrun
    gives each of its processes a session of its own, and they would train on."""
    table = subprocess.run(["ps", "-eo", "pid=,ppid="], capture_output=True, text=True).stdout
    parents = [tuple(map(int, line.split())) for line in table.splitlines()]
    tree = [pid]
    for p in tree:
        tree += [child for child, parent in parents if parent == p]
    for p in tree:
        try:
            os.kill(p, signal.SIGKILL)
        except ProcessLookupError:
            pass


def train_twice(data: Path, work: Path, ranks: int, shuffle: str, steps: int) -> dict[str, Any]:
    """An unbroken run against one that is killed and started again."""
    every = steps // 3
    work.mkdir()

    def start(name: str) -> subprocess.Popen[bytes]:
        cmd = [sys.executable]
        if ranks > 1:
            cmd += ["-m", "torch.distributed.run", "--nproc-per-node", str(ranks)]
            cmd += ["--master-port", "29617"]
        cmd += [str(HERE.parent / "examples" / "train_diffusion.py"), "--data", f"gsx:{data}"]
        cmd += ["--shuffle", shuffle, "--steps", str(steps), "--resume-every", str(every)]
        cmd += ["--batch-size", "16", "--workers", "1", "--threads", "1", "--device", "cpu"]
        cmd += ["--save", str(work / f"{name}.pt"), "--log", str(work / f"{name}.jsonl")]
        out = (work / f"{name}.out").open("a")
        return subprocess.Popen(cmd, stdout=out, stderr=out)

    def finish(name: str) -> list[float]:
        if start(name).wait():
            raise SystemExit((work / f"{name}.out").read_text())
        rows = [json.loads(x) for x in (work / f"{name}.jsonl").read_text().splitlines()]
        assert [r["step"] for r in rows] == list(range(1, steps + 1))
        return [r["loss"] for r in rows]

    whole = finish("whole")
    cut = start("cut")
    log = work / "cut.jsonl"  # written out at every checkpoint
    while not log.exists() or len(log.read_text().splitlines()) < 2 * every:
        if cut.poll() is not None:
            raise SystemExit((work / "cut.out").read_text())
        time.sleep(0.2)
    time.sleep(3)
    assert cut.poll() is None, "the run ended before it was killed; use more --steps"
    kill_all(cut.pid)
    cut.wait()
    again = finish("cut")
    assert f"resuming after step {2 * every}" in (work / "cut.out").read_text()
    return {"steps": steps, "resumed_after_step": 2 * every, "identical_losses": again == whole}


def training(pusht: Path, steps: int) -> dict[str, Any]:
    from gripstream.tools import subset

    cases = {
        "interleave, 1 process": (1, "interleave"),
        "global, 1 process": (1, "global"),
        "interleave, 2 processes": (2, "interleave"),
    }
    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(len(cases)) as pool:
        data = Path(d) / "data"
        subset(pusht, data, list(range(8)))
        jobs = {
            name: pool.submit(train_twice, data, Path(d) / str(i), *case, steps)
            for i, (name, case) in enumerate(cases.items())
        }
        res = {name: job.result() for name, job in jobs.items()}
    for name, r in res.items():
        print("training,", name, r, flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pusht", type=Path)
    ap.add_argument("--so101", type=Path)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=45)
    ap.add_argument("--only", choices=["batches", "first_batch", "planning", "training"])
    ap.add_argument("--child", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        print(json.dumps(child(json.loads(args.child))))
        return
    parts: dict[str, Any] = {
        "batches": lambda: check_batches(args.so101, args.episodes),
        "first_batch": lambda: first_batch(args.so101, args.episodes, args.rounds),
        "planning": planning,
        "training": lambda: training(args.pusht, args.steps),
    }
    out = HERE / "results" / "m60_resume.json"
    res = json.loads(out.read_text()) if args.only and out.exists() else {}
    for name, part in parts.items():
        if args.only in (None, name):
            res[name] = part()
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
