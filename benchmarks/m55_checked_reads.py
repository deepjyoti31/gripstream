"""Checked reads (M55): what a flipped bit in a shard does, and what checking costs.

    uv run gripstream pack lerobot/pusht -o data/pusht_gsx
    uv run gripstream pack lerobot/svla_so101_pickplace -o data/so101_gsx
    uv run python benchmarks/m55_checked_reads.py data/pusht_gsx data/so101_gsx

- **flips**: `--flips` single-bit flips, a quarter each in low-dim chunks, timestamps, camera
  chunks (of the given datasets, in turn) and depth chunks (a synthetic uint16 depth stream,
  one frame read at a time). Each is undone after the read. An outcome is `named` (an error that
  names the right episode and chunk), `other_error`, `harmless` (the same samples) or `silent`
  (wrong samples, no error). The same flips run on copies in format v6, which has no checksums.
- **footer**: `--footer-flips` flips anywhere in the header, footer and trailer.
- **cost**: extra bytes, the share of loading time spent in the checks, and samples per second
  of the interleave shuffle on the last dataset with checks on and off (one core), and with 4
  workers on the v7 and v6 copies.

Results go to `benchmarks/results/m55_checked_reads.json`; `--only` updates its part of it.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from gripstream.format import CorruptShardError, GsxDataset, PackOptions, pack
from gripstream.format.shard import _HEADER, _TRAILER, BlockSums
from gripstream.loader import GsxFrameDataset, GsxTorchDataset, NumpyLoader, make_dataloader
from gripstream.schema import Stream, StreamKind
from gripstream.testing import make_episode
from gripstream.testing.old_shards import downgrade_to_v6

HERE = Path(__file__).resolve().parent
DEPTH = "observation.depth.cam0"


def depth_dataset(out: Path) -> Path:
    """A few episodes with a smooth, noisy uint16 depth stream (one keyframe per frame)."""
    rng = np.random.default_rng(0)
    eps = []
    for i in range(3):
        ep = make_episode(i, num_frames=60, fps=30.0, image_size=(32, 48))
        ramp = np.linspace(600, 2500, 160)[None, None, :] + np.arange(120)[None, :, None]
        depth = (ramp + rng.normal(0, 4, (60, 120, 160))).astype(np.uint16)
        ts = ep.streams["action"].timestamps
        ep.streams[DEPTH] = Stream(DEPTH, StreamKind.DEPTH, depth, ts)
        eps.append(ep)
    pack(eps, out, PackOptions())
    return out


class Target:
    """One dataset under test: its stored segments, and how to read and compare one."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.ds = GsxDataset(root, cache_bytes=0)
        self.ref = GsxDataset(root, cache_bytes=1 << 30)
        self.fds = [os.open(root / s["file"], os.O_RDWR) for s in self.ds.manifest["shards"]]
        self.streams: dict[str, list[str]] = {"low-dim": [], "camera": [], "depth": []}
        for name, m in self.ds.manifest["streams"].items():
            kind = m["kind"] if m["kind"] in ("camera", "depth") else "low-dim"
            self.streams[kind].append(name)
        self.streams["timestamps"] = list(self.ds.stream_names)

    def read(self, ds: GsxDataset, what: str, ep: int, name: str, ci: int, k: int) -> Any:
        if what == "timestamps":
            return ds.timestamps(ep, name)
        _, _, start, count = ds._stream(ep, name).chunks[ci]
        if what == "depth":
            return ds.read(ep, name, start + k, start + k + 1)
        return ds.read(ep, name, start, start + count)

    def flip(self, what: str, rng: np.random.Generator) -> str:
        """Flip one bit of a random `what` segment, read it, undo the flip: the outcome."""
        ep = int(rng.integers(self.ds.num_episodes))
        name = str(rng.choice(self.streams[what]))
        idx = self.ds._stream(ep, name)
        ci, k = int(rng.integers(len(idx.chunks))), 0
        off, ln = idx.timestamps if what == "timestamps" else idx.chunks[ci][:2]
        shard = int(self.ds.manifest["episodes"][ep]["shard"])
        if what == "depth":  # a bit that reading frame k uses: the chunk header or its packet
            k = int(rng.integers(idx.chunks[ci][3]))
            head = 4096 // 8  # no table here: extradata and packet sizes come first
            raw = os.pread(self.fds[shard], head, off)
            extra = int.from_bytes(raw[4:8], "little")
            sizes = np.frombuffer(raw, "<u4", idx.chunks[ci][3], 12 + extra)
            first = 12 + extra + 4 * len(sizes)
            if rng.random() < 0.9:
                off, ln = off + first + int(sizes[:k].sum()), int(sizes[k])
            else:
                ln = first
        want = self.read(self.ref, what, ep, name, ci, k)
        pos = off + int(rng.integers(ln))
        old = os.pread(self.fds[shard], 1, pos)
        os.pwrite(self.fds[shard], bytes([old[0] ^ (1 << int(rng.integers(8)))]), pos)
        try:
            got = self.read(self.ds, what, ep, name, ci, k)
        except CorruptShardError as e:
            part = "timestamps;" if what == "timestamps" else f"stream {name!r}, chunk {ci};"
            named = f"episode {ep}," in str(e) and part in str(e)
            return "named" if named else "other_error"
        except Exception:  # noqa: BLE001  whatever a decoder makes of damaged bytes
            return "other_error"
        finally:
            os.pwrite(self.fds[shard], old, pos)
        same = got.shape == want.shape and got.tobytes() == want.tobytes()
        return "harmless" if same else "silent"


def flips(real: list[Path], depth: Path, n: int) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    targets, deep = [Target(r) for r in real], Target(depth)
    for what in ("low-dim", "timestamps", "camera", "depth"):
        rng = np.random.default_rng(0)
        pick = [deep] if what == "depth" else targets
        got = Counter(pick[i % len(pick)].flip(what, rng) for i in range(n // 4))
        out[what] = dict(sorted(got.items()))
        print(f"  {what:10s} {out[what]}", flush=True)
    return out


def footer_flips(root: Path, n: int) -> dict[str, int]:
    """Flips in the header, footer and trailer, each read by a dataset opened afresh."""
    path = root / GsxDataset(root).manifest["shards"][0]["file"]
    raw = path.read_bytes()
    offset = _TRAILER.unpack(raw[-_TRAILER.size :])[0]
    spots = [*range(_HEADER.size), *range(offset, len(raw))]
    rng = np.random.default_rng(0)
    want = GsxDataset(root).read(0, "action")
    got: Counter[str] = Counter()
    with open(path, "r+b") as f:
        for pos in rng.choice(spots, n):
            pos = int(pos)
            os.pwrite(f.fileno(), bytes([raw[pos] ^ (1 << int(rng.integers(8)))]), pos)
            try:
                same = np.array_equal(GsxDataset(root).read(0, "action"), want)
                got["harmless" if same else "silent"] += 1
            except Exception:  # noqa: BLE001
                got["error"] += 1
            os.pwrite(f.fileno(), raw[pos : pos + 1], pos)
    return dict(got)


def one_core(root: Path, batches: int) -> float:
    ds = GsxFrameDataset(root, chunk_len=16, image_dtype="uint8")
    it = iter(NumpyLoader(ds, 16, "interleave", 0, open_segments=16))
    for _ in range(4):
        next(it)
    t = time.perf_counter()
    for _ in range(batches):
        next(it)
    return batches * 16 / (time.perf_counter() - t)


def four_workers(root: Path, batches: int) -> float:
    ds = GsxTorchDataset(root, chunk_len=16, image_dtype="uint8")
    it = iter(make_dataloader(ds, batch_size=16, num_workers=4, pin_memory=False))
    for _ in range(4):
        next(it)
    t = time.perf_counter()
    for _ in range(batches):
        next(it)
    return batches * 16 / (time.perf_counter() - t)


def check_share(root: Path, batches: int) -> float:
    """Share of a one-core interleaved run spent inside the checks."""
    spent = 0.0
    matches = BlockSums.matches

    def timed(self: BlockSums, offset: int, length: int, data: bytes) -> bool:
        nonlocal spent
        t = time.perf_counter()
        ok = matches(self, offset, length, data)
        spent += time.perf_counter() - t
        return ok

    with patch.object(BlockSums, "matches", timed):
        t = time.perf_counter()
        one_core(root, batches)
        return spent / (time.perf_counter() - t)


def unchecked(root: Path, batches: int) -> float:
    with patch.object(BlockSums, "matches", lambda *a: True):
        return one_core(root, batches)


def cost(v7: Path, v6: Path, rounds: int) -> dict[str, Any]:
    """Runs come in the order A B B A, so a machine that speeds up or slows down over a round
    favours neither side; the spread over the rounds says how far to trust the ratio."""
    size = {r: sum(p.stat().st_size for p in (r / "shards").iterdir()) for r in (v7, v6)}
    res: dict[str, Any] = {
        "extra_bytes_percent": round(100 * (size[v7] / size[v6] - 1), 3),
        "one_core_time_in_checks_percent": round(100 * check_share(v7, 60), 3),
    }
    for label, a, b in (
        ("one_core", lambda: one_core(v7, 30), lambda: unchecked(v7, 30)),
        ("four_workers", lambda: four_workers(v7, 120), lambda: four_workers(v6, 120)),
    ):
        a(), b()  # warm up
        on, off, ratios = [], [], []
        for _ in range(rounds):
            a1, b1, b2, a2 = a(), b(), b(), a()
            on += [a1, a2]
            off += [b1, b2]
            ratios.append((a1 + a2) / (b1 + b2))
        res[label] = {
            "checked_samples_per_s": round(statistics.median(on), 1),
            "unchecked_samples_per_s": round(statistics.median(off), 1),
            "ratio": round(statistics.median(ratios), 3),
            "ratio_per_round": [round(r, 3) for r in ratios],
        }
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+", type=Path, help="packed datasets (format v7)")
    ap.add_argument("--work", type=Path, default=Path("/tmp/m55"))
    ap.add_argument("--flips", type=int, default=2000)
    ap.add_argument("--footer-flips", type=int, default=200)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--only", choices=["flips", "cost"], help="run one part")
    args = ap.parse_args()
    if args.work.exists():
        shutil.rmtree(args.work)
    args.work.mkdir(parents=True)
    new = [args.work / f"{r.name}_v7" for r in args.datasets]
    for src, dst in zip(args.datasets, new, strict=True):
        shutil.copytree(src, dst)
    new.append(depth_dataset(args.work / "depth_v7"))
    old = [r.with_name(r.name.replace("_v7", "_v6")) for r in new]
    for src, dst in zip(new, old, strict=True):
        shutil.copytree(src, dst)
        downgrade_to_v6(dst)
    out = HERE / "results" / "m55_checked_reads.json"
    res: dict[str, Any] = json.loads(out.read_text()) if args.only and out.exists() else {}
    res["datasets"] = [r.name for r in args.datasets]
    if args.only != "cost":
        for label, roots in (("v7", new), ("v6", old)):
            print(f"{args.flips} bit flips, format {label}", flush=True)
            res[f"flips_{label}"] = flips(roots[:-1], roots[-1], args.flips)
        res["footer_flips_v7"] = footer_flips(new[0], args.footer_flips)
        res["footer_flips_v6"] = footer_flips(old[0], args.footer_flips)
        print("footer v7", res["footer_flips_v7"], "v6", res["footer_flips_v6"], flush=True)
    if args.only != "flips":
        res["cost"] = cost(new[-2], old[-2], args.rounds)
        print(json.dumps(res["cost"], indent=1), flush=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
