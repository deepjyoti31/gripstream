"""Core speed checks (M49 to M51) on lerobot/aloha_static_coffee.

    uv run python benchmarks/core_speed.py --source ../data/aloha_full --episodes 6 --check m49

Packs the first `--episodes` episodes (4 cameras, 480x640, 50 Hz) once per pack setting into
`--work` (reused on later runs) and measures, with action chunks of 16:

- `m49`: worker cost of a sample with float images (the v0.5 default) and with uint8 images
  (the M49 default), read in order and in a global shuffle on one core; the bytes a batch
  moves from the workers; and DataLoader throughput (4 workers, batch 8) with float images
  made in the workers against uint8 batches, which is what reaches the device when
  `make_dataloader(device=...)` scales there (this machine has no GPU to scale on).

- `m50`: DataLoader throughput (4 workers, batch 8, uint8 batches) on the compact pack under
  every shuffle, with the average number of distinct episodes per batch, plus the memory an
  interleaved reader holds (resident memory added by one process reading 32 chunks of each
  camera side by side).
- `m51`: the M51 default pack (AV1, 1 s GOP) against the v0.5 default (H.264, 4 s GOP):
  bytes, pack time, PSNR against the source frames (60 frames per camera of the first two
  episodes), and loader throughput under `global` and `interleave` shuffles.

`--source` is a LeRobot dataset folder (v3.0) or Hub repo id. Results go to
`benchmarks/results/core_speed_<check>.json`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.format import PackOptions
from gripstream.format.writer import DatasetWriter
from gripstream.ingest import open_dataset
from gripstream.loader import GsxFrameDataset, GsxTorchDataset, make_dataloader

HERE = Path(__file__).resolve().parent
CHUNK = 16
V05_DEFAULT = PackOptions(codec="h264", profile="compact")  # what v0.5 packed by default


def packed(args: argparse.Namespace, label: str, opts: PackOptions) -> tuple[Path, dict[str, Any]]:
    """Pack the first episodes with `opts` into work/label once; later runs reuse it."""
    out = args.work / label
    done = out / "pack.json"
    if done.exists():
        return out, json.loads(done.read_text())
    reader = open_dataset(args.source)
    n = min(args.episodes, reader.num_episodes)
    t0 = time.perf_counter()
    w = DatasetWriter(out, opts, reader.name)
    w.source_format = reader.format_name
    for i in range(n):
        w.add(reader.read_episode(i))
        print(f"[{label}] packed episode {i + 1}/{n}", flush=True)
    m = w.close()
    info = {
        "pack_s": round(time.perf_counter() - t0, 1),
        "bytes": int(m["total_bytes"]),
        "episodes": int(m["num_episodes"]),
        "frames": int(m["num_frames"]),
    }
    done.write_text(json.dumps(info))
    return out, info


def per_core(ds: GsxFrameDataset, order: str, n: int) -> float:
    """Samples per second of `ds[i]` in this process (one core), after one warm-up read."""
    rng = np.random.default_rng(0)
    if order == "global":
        idx = rng.permutation(len(ds))[:n]
    else:
        start = int(rng.integers(0, max(1, len(ds) - n)))
        idx = np.arange(start, start + n)
    ds[int(idx[0])]
    t = time.perf_counter()
    for i in idx:
        ds[int(i)]
    return n / (time.perf_counter() - t)


def batch_bytes(batch: dict[str, Any]) -> int:
    return sum(int(v.nbytes) for v in batch.values() if hasattr(v, "nbytes"))


def loader_run(
    ds: Any, shuffle: str, batches: int, batch: int = 8, **kw: Any
) -> tuple[float, float]:
    """(samples/s, mean distinct episodes per batch) over `batches` batches after warm-up."""
    dl = make_dataloader(
        ds, batch_size=batch, num_workers=4, shuffle=shuffle, seed=0, pin_memory=False, **kw
    )
    it = iter(dl)
    for _ in range(3):  # worker start-up and first decodes are not part of the rate
        next(it)
    t = time.perf_counter()
    n = 0
    eps: list[int] = []
    for _ in range(batches):
        b = next(it, None)
        if b is None:
            break
        n += len(b["frame_index"])
        eps.append(len(set(b["episode_index"].tolist())))
    rate = n / (time.perf_counter() - t)
    del it, dl
    return rate, float(np.mean(eps))


def loader_rate(ds: Any, shuffle: str, batches: int, batch: int = 8, **kw: Any) -> float:
    return loader_run(ds, shuffle, batches, batch, **kw)[0]


def check_m49(args: argparse.Namespace) -> dict[str, Any]:
    root, info = packed(args, "h264_compact", V05_DEFAULT)
    res: dict[str, Any] = {"pack": info}
    one: dict[str, float] = {}
    for dtype in ("float", None):
        name = "float" if dtype else "uint8"
        ds = GsxFrameDataset(root, chunk_len=CHUNK, image_dtype=dtype)
        for order, n in (("sequential", args.samples), ("global", max(20, args.samples // 10))):
            rate = per_core(ds, order, n)
            one[f"{order}/{name}"] = round(rate, 1)
            print(f"1 core {order:10s} {name:5s} {rate:7.1f} samples/s", flush=True)
    res["per_core_samples_per_s"] = one
    res["per_core_speedup_sequential"] = round(one["sequential/uint8"] / one["sequential/float"], 2)
    # bytes that cross from the workers per batch of 8
    sizes = {}
    for dtype in ("float", None):
        ds_t = GsxTorchDataset(root, chunk_len=CHUNK, image_dtype=dtype)
        item = ds_t[0]
        sizes["float" if dtype else "uint8"] = 8 * batch_bytes(item)
    res["worker_bytes_per_batch"] = sizes
    res["bytes_ratio"] = round(sizes["float"] / sizes["uint8"], 2)
    print(f"bytes per batch from the workers: {sizes} ({res['bytes_ratio']}x)", flush=True)
    rates: dict[str, float] = {}
    for shuffle in ("chunk", "global"):
        for dtype in ("float", "uint8"):
            name = f"{dtype}_batches"
            ds_t = GsxTorchDataset(root, chunk_len=CHUNK, image_dtype=dtype)
            rate = loader_rate(ds_t, shuffle, args.batches)
            rates[f"{shuffle}/{name}"] = round(rate, 1)
            print(f"4 workers {shuffle:6s} {name:20s} {rate:7.1f} samples/s", flush=True)
    res["loader_samples_per_s"] = rates
    speedup = rates["chunk/uint8_batches"] / rates["chunk/float_batches"]
    res["loader_speedup_chunk"] = round(speedup, 2)
    return res


def check_m50(args: argparse.Namespace) -> dict[str, Any]:
    from gripstream.loader import InterleaveBatchSampler, NumpyLoader

    root, info = packed(args, "h264_compact", V05_DEFAULT)
    res: dict[str, Any] = {"pack": info}
    rates: dict[str, float] = {}
    mixing: dict[str, float] = {}
    runs: list[tuple[str, str, dict[str, Any]]] = [
        ("global", "global", {}),
        ("block", "block", {}),
        ("chunk", "chunk", {}),
        ("interleave_k16", "interleave", {"open_segments": 16}),
        ("interleave_k32", "interleave", {"open_segments": 32}),
    ]
    for label, shuffle, extra in runs:
        ds = GsxTorchDataset(root, chunk_len=CHUNK, image_dtype="uint8")
        n = max(20, args.batches // 3) if shuffle == "global" else args.batches
        rate, eps = loader_run(ds, shuffle, n, **extra)
        rates[label] = round(rate, 1)
        mixing[label] = round(eps, 2)
        print(f"4 workers {label:15s} {rate:7.1f} samples/s  {eps:4.2f} episodes/batch", flush=True)
    res["loader_samples_per_s"] = rates
    res["episodes_per_batch"] = mixing
    res["speedup_vs_global"] = round(rates["interleave_k32"] / rates["global"], 1)
    res["speedup_vs_chunk"] = round(rates["interleave_k32"] / rates["chunk"], 2)

    # memory of one reader with 32 chunks of each camera open
    def rss_mb() -> float:
        return int(Path("/proc/self/statm").read_text().split()[1]) * 4096 / 2**20

    ds_np = GsxFrameDataset(root, chunk_len=CHUNK, image_dtype="uint8")
    dl = NumpyLoader(ds_np, 8, "interleave", 0, open_segments=32)
    assert isinstance(dl.batch_sampler, InterleaveBatchSampler)
    before = rss_mb()
    t = time.perf_counter()
    got = 0
    for i, _ in enumerate(dl):
        got += 8
        if i >= args.samples // 8:
            break
    one = got / (time.perf_counter() - t)
    grew = rss_mb() - before
    res["one_core_interleave_samples_per_s"] = round(one, 1)
    res["interleave_reader_rss_mb"] = round(grew, 1)
    res["interleave_open_decoders"] = len(ds_np.ds._cursors)
    print(f"1 core interleave {one:.1f} samples/s, +{grew:.0f} MB resident", flush=True)
    return res


def check_m51(args: argparse.Namespace) -> dict[str, Any]:
    from gripstream.format import GsxDataset
    from gripstream.video import psnr

    packs = {
        "h264_compact": V05_DEFAULT,
        "av1_default": PackOptions(),
    }
    res: dict[str, Any] = {"packs": {}}
    roots: dict[str, Path] = {}
    for label, opts in packs.items():
        roots[label], info = packed(args, label, opts)
        info |= {"codec": opts.codec, "profile": opts.profile, "crf": opts.crf}
        res["packs"][label] = info
    a, b = res["packs"]["h264_compact"], res["packs"]["av1_default"]
    res["bytes_ratio"] = round(a["bytes"] / b["bytes"], 2)
    res["pack_time_ratio"] = round(b["pack_s"] / a["pack_s"], 2)
    print(f"bytes {a['bytes']} -> {b['bytes']} ({res['bytes_ratio']}x smaller)", flush=True)
    print(f"pack {a['pack_s']} s -> {b['pack_s']} s ({res['pack_time_ratio']}x)", flush=True)
    # quality against the source frames
    reader = open_dataset(args.source)
    rng = np.random.default_rng(0)
    worst: dict[str, float] = {k: float("inf") for k in packs}
    mean: dict[str, list[float]] = {k: [] for k in packs}
    readers = {k: GsxDataset(r) for k, r in roots.items()}
    for ep in range(min(2, args.episodes)):
        src = reader.read_episode(ep)
        for name, stream in src.streams.items():
            if stream.kind.value != "camera":
                continue
            idx = np.sort(rng.choice(stream.num_samples, size=60, replace=False))
            ref = stream.data[idx]
            for k, ds in readers.items():
                p = psnr(ds.read_indices(ep, name, idx), ref)
                worst[k] = min(worst[k], p)
                mean[k].append(p)
        del src
    res["psnr_db_min"] = {k: round(v, 2) for k, v in worst.items()}
    res["psnr_db_mean"] = {k: round(float(np.mean(v)), 2) for k, v in mean.items()}
    print(f"PSNR mean {res['psnr_db_mean']} min {res['psnr_db_min']}", flush=True)
    rates: dict[str, float] = {}
    for label, root in roots.items():
        for shuffle in ("global", "interleave"):
            ds = GsxTorchDataset(root, chunk_len=CHUNK, image_dtype="uint8")
            n = max(20, args.batches // 3) if shuffle == "global" else args.batches
            rate, _ = loader_run(ds, shuffle, n)
            rates[f"{label}/{shuffle}"] = round(rate, 1)
            print(f"4 workers {label:13s} {shuffle:10s} {rate:7.1f} samples/s", flush=True)
    res["loader_samples_per_s"] = rates
    res["global_speedup"] = round(rates["av1_default/global"] / rates["h264_compact/global"], 1)
    return res


def raw_loader_rate(ds: Any, shuffle: str, batches: int, batch: int = 8) -> tuple[float, int]:
    """(samples/s, bytes per batch) of a plain 4-worker loader that collates the dataset's
    items as they are (I420 planes stay planes: what a GPU training process receives)."""
    from gripstream.loader.torch import _make_dataloader

    dl = _make_dataloader(ds, batch, shuffle, 4, 2, False, True, 0, 8, 1, 0, "spawn")
    it = iter(dl)
    for _ in range(3):
        next(it)
    t = time.perf_counter()
    n, nbytes = 0, 0
    for _ in range(batches):
        b = next(it, None)
        if b is None:
            break
        n += len(b["frame_index"])
        nbytes = batch_bytes(b)
    rate = n / (time.perf_counter() - t)
    del it, dl
    return rate, nbytes


def check_m52(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    from gripstream.loader.device import convert_yuv

    root, info = packed(args, "av1_default", PackOptions())
    res: dict[str, Any] = {"pack": info}
    one: dict[str, float] = {}
    for fmt in ("rgb", "yuv420"):
        ds = GsxTorchDataset(root, chunk_len=CHUNK, image_dtype="uint8", image_format=fmt)
        rate = per_core(ds, "sequential", args.samples)
        one[fmt] = round(rate, 1)
        print(f"1 core sequential {fmt:6s} {rate:7.1f} samples/s", flush=True)
    res["per_core_samples_per_s"] = one
    res["per_core_speedup"] = round(one["yuv420"] / one["rgb"], 2)
    rates: dict[str, float] = {}
    sizes: dict[str, int] = {}
    for fmt in ("rgb", "yuv420"):
        ds = GsxTorchDataset(root, chunk_len=CHUNK, image_dtype="uint8", image_format=fmt)
        rate, nbytes = raw_loader_rate(ds, "interleave", args.batches)
        rates[fmt], sizes[fmt] = round(rate, 1), nbytes
        print(f"4 workers interleave {fmt:6s} {rate:7.1f} samples/s {nbytes} B/batch", flush=True)
    res["loader_samples_per_s"] = rates
    res["bytes_per_batch"] = sizes
    res["bytes_ratio"] = round(sizes["rgb"] / sizes["yuv420"], 2)
    # the conversion a GPU would run, timed here on one CPU core for scale
    ds = GsxTorchDataset(root, chunk_len=CHUNK, image_dtype="uint8", image_format="yuv420")
    items = [ds[i] for i in range(8)]
    batch = {k: torch.stack([it[k] for it in items]) for k in ds.yuv_streams}
    torch.set_num_threads(1)
    convert_yuv(dict(batch), ds.yuv_streams)
    t = time.perf_counter()
    for _ in range(5):
        convert_yuv(dict(batch), ds.yuv_streams)
    res["cpu_convert_ms_per_sample"] = round((time.perf_counter() - t) / 5 / 8 * 1000, 2)
    print(f"torch CPU conversion {res['cpu_convert_ms_per_sample']} ms per sample", flush=True)
    return res


def check_m53(args: argparse.Namespace) -> dict[str, Any]:
    """Low-dim and timestamp bytes of packed datasets (format v5 or older) under the old
    byte-shuffle coding against the v6 coding the writer now picks, re-encoding every stored
    segment the way the writer would (bit-exact decode checked), plus decode time."""
    import zstandard

    from gripstream.format import GsxDataset
    from gripstream.format.codecs import decode_array, encode_array

    def legacy(a: Any) -> bytes:
        b = np.ascontiguousarray(a).reshape(-1).view(np.uint8)
        k = a.dtype.itemsize
        data = b.reshape(-1, k).T.tobytes() if k > 1 and b.size else b.tobytes()
        return bytes(zstandard.ZstdCompressor(level=9).compress(data))

    res: dict[str, Any] = {}
    for root in args.datasets:
        ds = GsxDataset(root)
        old = new = 0
        t_old = t_new = 0.0
        per_stream: dict[str, list[int]] = {}
        for ep in range(ds.num_episodes):
            seen: set[bytes] = set()
            for name, m in ds.manifest["streams"].items():
                idx = ds._stream(ep, name)
                ts = ds.timestamps(ep, name)
                o, n = len(legacy(ts)), 0
                enc = encode_array(ts)
                if enc not in seen:
                    seen.add(enc)
                    n = len(enc)
                old, new = old + o, new + n
                if m["kind"] in ("camera", "depth") or idx.framed:
                    continue
                for _, _, start, count in idx.chunks:
                    a = ds.read(ep, name, start, start + count)
                    lo, en = legacy(a), encode_array(a)
                    t = time.perf_counter()
                    decode_array(lo, str(a.dtype), a.shape)
                    t_old += time.perf_counter() - t
                    t = time.perf_counter()
                    back = decode_array(en, str(a.dtype), a.shape)
                    t_new += time.perf_counter() - t
                    assert back.tobytes() == a.tobytes(), (root, ep, name)
                    old, new = old + len(lo), new + len(en)
                    acc = per_stream.setdefault(name, [0, 0])
                    acc[0] += len(lo)
                    acc[1] += len(en)
        name = Path(root).name
        res[name] = {
            "episodes": ds.num_episodes,
            "lowdim_and_timestamp_bytes": {"v5": old, "v6": new},
            "ratio": round(old / new, 2),
            "per_stream_ratio": {k: round(v[0] / v[1], 2) for k, v in per_stream.items()},
            "decode_ms": {"v5": round(t_old * 1000, 1), "v6": round(t_new * 1000, 1)},
        }
        print(name, res[name], flush=True)
    return res


class SyntheticFrames:
    """Decode-free samples shaped like ALOHA's (4 cameras 3x480x640 uint8 and a state), to
    measure what the worker-to-trainer path alone can carry."""

    def __init__(self, n: int = 100_000) -> None:
        self.n = n
        self.img = np.random.default_rng(0).integers(0, 255, (3, 480, 640), dtype=np.uint8)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict[str, Any]:
        import torch

        item = {f"cam{c}": torch.from_numpy(self.img) for c in range(4)}
        return item | {"state": torch.zeros(14), "frame_index": torch.tensor(i)}


def ring_rate(ds: Any, ring: bool, batches: int, shuffle: str | None, batch: int = 8) -> float:
    if getattr(ds, "yuv_streams", None):
        # raw I420 batches, as a GPU training process receives them (no conversion here)
        from gripstream.loader.ring import BatchRing, RingCollate, RingLoader
        from gripstream.loader.torch import _make_dataloader

        r = BatchRing.for_dataset(ds, batch, 4, 2) if ring else None
        coll = RingCollate(r) if r is not None else None
        dl: Any = _make_dataloader(ds, batch, shuffle, 4, 2, False, True, 0, 8, 1, 0, "spawn", coll)
        if r is not None:
            dl = RingLoader(dl, r)
    else:
        dl = make_dataloader(
            ds, batch_size=batch, num_workers=4, shuffle=shuffle, seed=0, shm_ring=ring
        )
    it = iter(dl)
    for _ in range(3):
        next(it)
    t = time.perf_counter()
    n = 0
    for _ in range(batches):
        b = next(it, None)
        if b is None:
            break
        n += len(b["frame_index"])
        del b
    rate = n / (time.perf_counter() - t)
    del it, dl
    return rate


def check_m54(args: argparse.Namespace) -> dict[str, Any]:
    res: dict[str, Any] = {}
    syn: dict[str, float] = {}
    for ring in (False, True, False, True):
        rate = ring_rate(SyntheticFrames(), ring, 4 * args.batches, None)
        key = "ring" if ring else "torch"
        syn[key] = max(syn.get(key, 0.0), round(rate, 1))
        print(f"synthetic 4x3x480x640 uint8, {key:5s} {rate:7.1f} samples/s", flush=True)
    res["synthetic_samples_per_s"] = syn
    res["synthetic_speedup"] = round(syn["ring"] / syn["torch"], 2)
    root, info = packed(args, "av1_default", PackOptions())
    real: dict[str, float] = {}
    for fmt in ("rgb", "yuv420"):
        for ring in (False, True):
            ds = GsxTorchDataset(root, chunk_len=CHUNK, image_dtype="uint8", image_format=fmt)
            rate = ring_rate(ds, ring, args.batches, "interleave")
            key = f"{fmt}/{'ring' if ring else 'torch'}" + ("_raw" if fmt == "yuv420" else "")
            real[key] = round(rate, 1)
            print(f"ALOHA interleave {key:12s} {rate:7.1f} samples/s", flush=True)
    res["aloha_samples_per_s"] = real
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="lerobot/aloha_static_coffee")
    ap.add_argument("--work", type=Path, default=Path("/tmp/core_speed"))
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--samples", type=int, default=600, help="per-core samples per measurement")
    ap.add_argument("--batches", type=int, default=60)
    ap.add_argument("--check", choices=["m49", "m50", "m51", "m52", "m53", "m54"], default="m49")
    ap.add_argument("--datasets", nargs="*", default=[], help="packed roots for --check m53")
    args = ap.parse_args()
    res = {"source": args.source, "episodes": args.episodes, "check": args.check}
    checks = {
        "m49": check_m49,
        "m50": check_m50,
        "m51": check_m51,
        "m52": check_m52,
        "m53": check_m53,
        "m54": check_m54,
    }
    res |= checks[args.check](args)
    out = HERE / "results" / f"core_speed_{args.check}.json"
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
