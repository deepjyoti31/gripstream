"""Check NVDEC decoding and multi-GPU training on a machine with NVIDIA GPUs.

    uv sync --extra video --extra compress --extra torch
    uv run python benchmarks/gpu_check.py                 # synthetic ALOHA-sized data
    uv run python benchmarks/gpu_check.py --data data/aloha_gsx

Needs PyAV >= 19.1 (its wheels include FFmpeg's CUDA decoder) and a CUDA build of PyTorch
(the default `pip install torch` on Linux). Steps:

1. environment: GPUs, driver, PyTorch and PyAV versions, whether FFmpeg can decode on CUDA;
2. correctness: 64 random samples decoded on the GPU match the CPU worker path (PSNR, max
   difference), every camera was decoded by NVDEC (no software fallback), images are on the
   GPU; then the same at `image_size=(224, 224)` (frames resized on the GPU);
3. throughput: loader samples/s with cameras decoded in CPU workers vs on the GPU, for the
   same batches (`shuffle="chunk"`, the fast setting for large cameras);
4. multi-GPU: with 2 or more GPUs, a 2-epoch DDP run under torchrun (NCCL, GPU decode,
   chunk shuffle, `drop_last=False`): every rank takes the same number of steps, every
   sample is seen exactly once per epoch, and the weights stay in sync.

Prints a summary and writes `gpu_check.json` (pass `--out` to change). `--device cpu` runs
the same code on CPU, without NVDEC, to check the script itself.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import default_collate

from gripstream.format import PackOptions, pack
from gripstream.loader import DeviceFrameDecoder, GsxTorchDataset, make_dataloader
from gripstream.schema import Episode, Stream, StreamKind
from gripstream.video import cuda_decode_support, psnr


def textured_episode(
    index: int, frames: int, fps: float, size: tuple[int, int], cameras: int
) -> Episode:
    """Camera frames with texture and motion (a panning noise background and a moving
    block), so H.264 bitrates and decode cost look like real footage, not flat colour."""
    rng = np.random.default_rng(index)
    h, w = size
    t = np.arange(frames, dtype=np.float64) / fps
    state = np.sin(t[:, None] * rng.uniform(0.2, 1.0, 14)).astype(np.float32)
    streams = {
        "observation.state": Stream("observation.state", StreamKind.STATE, state, t.copy()),
        "action": Stream("action", StreamKind.ACTION, np.roll(state, -1, 0), t.copy()),
    }
    for c in range(cameras):
        coarse = rng.integers(0, 256, (h // 8 + 2, w // 8 + 2, 3), dtype=np.uint8)
        bg = np.repeat(np.repeat(coarse, 8, 0), 8, 1)
        bg = (bg.astype(np.int16) + rng.integers(-12, 12, bg.shape)).clip(0, 255).astype(np.uint8)
        video = np.empty((frames, h, w, 3), dtype=np.uint8)
        for i in range(frames):
            dx, dy = int(3 * i) % 16, int(2 * i) % 16
            video[i] = bg[dy : dy + h, dx : dx + w]
            y0 = int((h - 60) * (0.5 + 0.4 * np.sin(0.7 * t[i] + c)))
            x0 = int((w - 60) * (0.5 + 0.4 * np.cos(0.5 * t[i] + c)))
            video[i, y0 : y0 + 60, x0 : x0 + 60] = (200, 60, 40)
        name = f"observation.images.cam{c}"
        streams[name] = Stream(name, StreamKind.CAMERA, video, t.copy())
    return Episode(index=index, streams=streams, task="synthetic")


def environment(device: str) -> dict[str, Any]:
    import av

    env: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "av": av.__version__,
        "cuda_available": torch.cuda.is_available(),
        "pyav_cuda_decode": cuda_decode_support() or "ok",
        "device": device,
    }
    if torch.cuda.is_available():
        env["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        try:
            smi = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
            env["driver"] = subprocess.run(smi, capture_output=True, text=True).stdout.strip()
        except OSError:
            pass
    return env


def correctness(
    root: Path, device: str, samples: int = 64, image_size: Any = None
) -> dict[str, Any]:
    kw: dict[str, Any] = dict(chunk_len=8, image_dtype="uint8", image_size=image_size)
    worker = GsxTorchDataset(root, **kw)
    on_device = GsxTorchDataset(root, video_decode="device", **kw)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(worker))[:samples].tolist()
    bw = default_collate([worker[i] for i in idx])
    bd = default_collate([on_device[i] for i in idx])
    dec = DeviceFrameDecoder(on_device, device)
    t = time.perf_counter()
    out = dec(bd)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    ms = 1000 * (time.perf_counter() - t)
    result: dict[str, Any] = {"decode_ms_first_batch": round(ms, 1), "cameras": {}}
    ok = True
    for name in dec.cameras:
        a, b = bw[name].numpy(), out[name].cpu().numpy()
        p = psnr(a, b)
        diff = int(np.abs(a.astype(int) - b.astype(int)).max())
        good = p > 45 and diff <= 3 and str(out[name].device).startswith(device.split(":")[0])
        ok &= good
        result["cameras"][name] = {"psnr_db": round(p, 2), "max_diff": diff, "ok": good}
    for k, v in bw.items():
        if isinstance(v, torch.Tensor) and k not in dec.cameras:
            ok &= bool(torch.equal(v, out[k].cpu()))
    result["hw_fallbacks"] = dec.hw_fallbacks
    if device.startswith("cuda"):
        ok &= not dec.hw_fallbacks
    result["ok"] = ok
    dec.close()
    return result


def throughput(
    root: Path, device: str, decode: str, batch: int, workers: int, batches: int
) -> dict[str, Any]:
    ds = GsxTorchDataset(root, chunk_len=16, image_dtype="uint8", video_decode=decode)
    loader = make_dataloader(
        ds, batch_size=batch, shuffle="chunk", num_workers=workers, device=device, seed=0
    )
    it = iter(loader)
    next(it)  # worker start-up and decoder set-up are not part of the rate
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    n = 0
    for _ in range(batches):
        b = next(it, None)
        if b is None:
            break
        n += len(b["frame_index"])
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t
    result = {
        "decode": decode,
        "workers": workers,
        "samples": n,
        "samples_per_s": round(n / elapsed, 1),
    }
    if device.startswith("cuda"):
        result["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    if getattr(loader, "decoder", None) is not None:
        result["hw_fallbacks"] = loader.decoder.hw_fallbacks  # type: ignore[union-attr]
    del it
    loader.close()  # type: ignore[union-attr]
    return result


DDP_SCRIPT = textwrap.dedent(
    """
    import hashlib, json, sys
    import torch
    from torch.nn.parallel import DistributedDataParallel as DDP
    from gripstream.loader import (
        GsxTorchDataset, destroy_distributed, init_distributed, make_dataloader, set_epoch,
    )


    def main():
        root, out, epochs = sys.argv[1], sys.argv[2], int(sys.argv[3])
        info = init_distributed(timeout_s=120)
        dev = f"cuda:{info.local_rank}" if torch.cuda.is_available() else "cpu"
        ds = GsxTorchDataset(root, chunk_len=8, image_dtype="uint8", video_decode="device")
        loader = make_dataloader(
            ds, batch_size=8, shuffle="chunk", num_workers=2, device=dev, drop_last=False
        )
        cams = [k for k in ds.streams if k.startswith("observation.images")]
        torch.manual_seed(0)
        state_dim = ds.ds.manifest["streams"]["observation.state"]["shape"][-1]
        action_dim = ds.ds.manifest["streams"]["action"]["shape"][-1]
        net = torch.nn.Linear(state_dim + len(cams), action_dim * 8).to(dev)
        model = DDP(net, device_ids=[info.local_rank] if dev.startswith("cuda") else None)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        seen, n = [], 0
        for epoch in range(epochs):
            set_epoch(loader, epoch)
            for b in loader:
                img = torch.stack([b[c].float().mean(dim=(1, 2, 3)) / 255 for c in cams], 1)
                x = torch.cat([b["observation.state"], img], 1)
                loss = ((model(x) - b["action"].flatten(1)) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                n += 1
                seen += [f"{epoch}:{e}:{f}" for e, f in zip(b["episode_index"].tolist(),
                                                            b["frame_index"].tolist())]
        digest = hashlib.sha256()
        for t in net.state_dict().values():
            digest.update(t.detach().cpu().numpy().tobytes())
        with open(f"{out}/rank{info.rank}.json", "w") as f:
            json.dump({"steps": n, "seen": seen, "params": digest.hexdigest(),
                       "fallbacks": loader.decoder.hw_fallbacks}, f)
        loader.close()
        destroy_distributed()


    if __name__ == "__main__":  # loader workers are spawned and re-import this file
        main()
    """
)


def multi_gpu(root: Path, nproc: int, epochs: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "ddp_check.py"
        script.write_text(DDP_SCRIPT)
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone"]
        cmd += ["--nproc-per-node", str(nproc), str(script), str(root), tmp, str(epochs)]
        t = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
        elapsed = time.perf_counter() - t
        if r.returncode != 0:
            return {"ok": False, "error": (r.stdout + r.stderr)[-4000:]}
        ranks = [json.loads((Path(tmp) / f"rank{i}.json").read_text()) for i in range(nproc)]
    total = len(GsxTorchDataset(root))
    once = True
    for epoch in range(epochs):
        seen = [s for x in ranks for s in x["seen"] if s.startswith(f"{epoch}:")]
        once &= len(seen) == len(set(seen)) == total
    same_steps = len({x["steps"] for x in ranks}) == 1
    same_params = len({x["params"] for x in ranks}) == 1
    return {
        "ok": once and same_steps and same_params,
        "processes": nproc,
        "epochs": epochs,
        "steps_per_rank": [x["steps"] for x in ranks],
        "every_sample_once_per_epoch": once,
        "weights_in_sync": same_params,
        "hw_fallbacks": [x["fallbacks"] for x in ranks],
        "seconds": round(elapsed, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, help="a packed dataset (default: make a synthetic one)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--episodes", type=int, default=6)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--cameras", type=int, default=4)
    ap.add_argument("--size", default="480x640", help="HxW of the synthetic cameras")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--batches", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4, help="loader workers for the CPU path")
    ap.add_argument("--ddp-epochs", type=int, default=2)
    ap.add_argument("--out", type=Path, default=Path("gpu_check.json"))
    args = ap.parse_args()

    report: dict[str, Any] = {"environment": environment(args.device)}
    print(json.dumps(report["environment"], indent=2), flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = args.data
        if root is None:
            h, w = (int(x) for x in args.size.lower().split("x"))
            root = Path(tmp) / "synthetic_gsx"
            print(f"packing {args.episodes} synthetic episodes ({args.cameras} x {h}x{w})...")
            eps = (
                textured_episode(i, args.frames, 50.0, (h, w), args.cameras)
                for i in range(args.episodes)
            )
            pack(eps, root, PackOptions(profile="random_access"))
        report["dataset"] = str(args.data or "synthetic")

        print("checking GPU decode against CPU decode...", flush=True)
        report["correctness"] = correctness(root, args.device)
        print(json.dumps(report["correctness"], indent=2), flush=True)
        print("checking GPU decode + resize to 224x224 against the workers...", flush=True)
        report["correctness_resized"] = correctness(root, args.device, image_size=(224, 224))
        print(json.dumps(report["correctness_resized"], indent=2), flush=True)

        print("timing the loader...", flush=True)
        runs = [
            ("cpu_workers", "worker", args.workers),
            ("device_decode", "device", 2),
            ("device_decode_1_worker", "device", 1),
        ]
        report["throughput"] = {}
        for label, decode, workers in runs:
            r = throughput(root, args.device, decode, args.batch_size, workers, args.batches)
            report["throughput"][label] = r
            print(f"  {label:24s} {r['samples_per_s']:8.1f} samples/s  ({workers} workers)")

        n = torch.cuda.device_count() if args.device.startswith("cuda") else 2
        if n >= 2:
            print(f"DDP run on {min(n, 8)} processes...", flush=True)
            report["multi_gpu"] = multi_gpu(root, min(n, 8), args.ddp_epochs)
            print(json.dumps({k: v for k, v in report["multi_gpu"].items()}, indent=2))
        else:
            report["multi_gpu"] = {"skipped": "needs 2 or more GPUs"}

    checks = [
        report["correctness"]["ok"],
        report["correctness_resized"]["ok"],
        report["multi_gpu"].get("ok", True),
    ]
    report["ok"] = all(checks)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\n{'ALL CHECKS PASSED' if report['ok'] else 'SOME CHECKS FAILED'}; wrote {args.out}")
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
