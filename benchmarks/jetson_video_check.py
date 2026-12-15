"""M31 check: recording cameras through the Jetson's hardware encoder, on the board.

On the board (JetPack's GStreamer must have nvv4l2h264enc; see docs/guide/jetson.md):

    uv run --no-sync python benchmarks/jetson_video_check.py

Records `--cameras` (3) synthetic 640x480 cameras at `--fps` (30) plus a 100 Hz state stream
for `--seconds` (60, in episodes of `--episode-seconds` 20) with `gripstream.record.Recorder`,
paced in real time by one publisher thread per camera, twice:

1. `encoder="jetson"`: cameras are encoded live by NVENC; the spill files hold H.264.
2. `encoder="cpu"`: raw frames are spilled and x264 encodes each closed episode.

For each run it measures whole-board CPU use (from /proc/stat, all cores) while recording and
until the last episode is packed, the process's own CPU time (with its encoder children),
frames that arrived late, frames encoded live, and how long packing lagged behind. Then it
checks the recorded data: every camera decodes (FFmpeg's software decoder, which gives the
same pixels on x86 and ARM) within the 30 dB PSNR floor of the frames that went in, and
NVDEC (`nvv4l2decoder`) decodes the hardware chunks to exactly the same planes as FFmpeg.

Pass conditions (the M31 "Done when"): the hardware run keeps up in real time (no late
frames beyond 1%, every frame encoded live, packing done within one episode length of the
last stop) at no more than 30% whole-board CPU while recording, PSNR >= 30 dB, and whole-board
CPU time at least 2x lower than the x264 run's for the same recording.

Frames come from integer arithmetic, so another machine regenerates them exactly:
`--keep DIR` keeps the hardware run's dataset, and on x86

    uv run python benchmarks/jetson_video_check.py --verify DIR

decodes it there and checks the same PSNR floor and the decoded-frame hashes the board wrote
into DIR/jetson_video_check.json. Results go to `jetson_video_check.json` (`--out`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

PSNR_FLOOR = 30.0
CYCLE = 60  # distinct frames per camera, repeated


def log(msg: str) -> None:
    print(msg, flush=True)


# -- frames that every machine makes the same way ---------------------------------------------


def camera_cycle(cam: int, h: int, w: int) -> np.ndarray:
    """CYCLE frames of camera `cam`: a panning textured background and a moving block."""
    rng = np.random.Generator(np.random.PCG64(4242 + cam))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.int64)

    def tri(v: np.ndarray, period: int) -> np.ndarray:  # smooth ramp up and down, no wrap
        return np.abs(v % (2 * period) - period)

    base = np.stack(
        [tri(xx * 2 + yy, 160) + 50, tri(yy * 2 + 7 * cam, 150) + 60, tri(xx + 2 * yy, 140) + 60],
        -1,
    )
    base = base + rng.integers(-3, 4, size=(h, w, 3))  # sensor-like noise
    out = np.empty((CYCLE, h, w, 3), np.uint8)
    for t in range(CYCLE):
        frame = np.roll(base, shift=(t * 2, t * 3), axis=(0, 1))
        bx, by = (t * 9 + cam * 50) % (w - 80), (t * 5 + cam * 30) % (h - 80)
        frame[by : by + 80, bx : bx + 80] = (230, 60 + 40 * cam, 40)
        out[t] = np.clip(frame, 0, 255)
    return out


# -- CPU accounting ---------------------------------------------------------------------------


def _stat() -> tuple[int, int]:
    with open("/proc/stat") as f:
        parts = [int(x) for x in f.readline().split()[1:]]
    idle = parts[3] + (parts[4] if len(parts) > 4 else 0)  # idle + iowait
    return sum(parts[:8]), idle


class CpuMeter:
    """Whole-machine busy share between `start` and `stop`, and this process's CPU seconds
    (with its waited-for children: the GStreamer encoders)."""

    def __init__(self) -> None:
        self.t0 = self.idle0 = 0
        self.wall0 = self.proc0 = 0.0

    @staticmethod
    def _proc() -> float:
        s = resource.getrusage(resource.RUSAGE_SELF)
        c = resource.getrusage(resource.RUSAGE_CHILDREN)
        return s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime

    def start(self) -> CpuMeter:
        self.t0, self.idle0 = _stat()
        self.wall0 = time.perf_counter()
        self.proc0 = self._proc()
        return self

    def stop(self) -> dict[str, float]:
        t1, idle1 = _stat()
        total, idle = t1 - self.t0, idle1 - self.idle0
        wall = time.perf_counter() - self.wall0
        cpus = os.cpu_count() or 1
        busy = (total - idle) / total if total else 0.0
        return {
            "wall_s": round(wall, 2),
            "machine_busy_pct": round(100 * busy, 1),
            "machine_cpu_s": round(busy * wall * cpus, 1),
            "process_cpu_s": round(self._proc() - self.proc0, 1),
        }


# -- one recording run ------------------------------------------------------------------------


def record_run(
    out: Path,
    encoder: str,
    cycles: list[np.ndarray],
    fps: float,
    seconds: float,
    episode_seconds: float,
    crf: int,
) -> dict[str, Any]:
    from gripstream.format import PackOptions
    from gripstream.record import Recorder

    shutil.rmtree(out, ignore_errors=True)
    rec = Recorder(
        out,
        options=PackOptions(profile="random_access", crf=crf, encoder=encoder),
        camera_fps=fps,
        source=f"jetson_video_check ({encoder})",
    )
    names = [f"observation.images.cam{c}" for c in range(len(cycles))]
    stop = threading.Event()
    late = [0] * len(cycles)
    sent = [0] * len(cycles)
    blocked = [0.0] * len(cycles)
    t_start = time.monotonic_ns()

    def camera(c: int) -> None:
        period = 1.0 / fps
        k = 0
        next_t = time.perf_counter()
        while not stop.is_set():
            now = time.perf_counter()
            if now < next_t:
                time.sleep(next_t - now)
            elif now - next_t > period:
                late[c] += 1
            t0 = time.perf_counter()
            rec.add(names[c], cycles[c][k % CYCLE], t_ns=t_start + int(k * 1e9 / fps))
            blocked[c] = max(blocked[c], time.perf_counter() - t0)
            sent[c] += 1
            k += 1
            next_t += period

    def state() -> None:
        k = 0
        while not stop.is_set():
            rec.add("observation.state", np.full(14, k % 1000, np.float32))
            k += 1
            time.sleep(0.01)

    meter = CpuMeter().start()
    threads = [threading.Thread(target=camera, args=(c,), daemon=True) for c in range(len(cycles))]
    threads.append(threading.Thread(target=state, daemon=True))
    n_eps = max(1, round(seconds / episode_seconds))
    rec.start_episode()
    for t in threads:
        t.start()
    stops: list[float] = []
    for e in range(n_eps):
        time.sleep(episode_seconds)
        if e + 1 < n_eps:
            rec.start_episode()  # stops the current one first
        stops.append(time.perf_counter())
    stop.set()
    for t in threads:
        t.join()
    rec.stop_episode()
    recording = meter.stop()
    meter2 = CpuMeter().start()
    t_last = time.perf_counter()
    manifest = rec.close()
    packing = meter2.stop()
    lag = time.perf_counter() - t_last
    total = CpuMeter()
    total.t0 = meter.t0
    total.idle0 = meter.idle0
    total.wall0 = meter.wall0
    total.proc0 = meter.proc0
    whole = total.stop()
    frames = sum(sent)
    events = [e for e in rec.events if e.status == "packed"]
    return {
        "encoder": encoder,
        "live_encoder": rec.live_encoder,
        "episodes": manifest["num_episodes"],
        "camera_frames_sent": frames,
        "late_frames": sum(late),
        "late_pct": round(100 * sum(late) / max(1, frames), 2),
        "max_add_seconds": round(max(blocked), 4),
        "encoder_errors": rec.encoder_errors,
        "recording": recording,
        "packing_after_stop": packing,
        "packing_lag_s": round(lag, 2),
        "whole": whole,
        "pack_seconds": [e.pack_seconds for e in events],
        "bytes": manifest["total_bytes"],
    }


# -- checking the recorded data ---------------------------------------------------------------


def check_dataset(path: Path, cycles: list[np.ndarray], hw_decode: bool) -> dict[str, Any]:
    from gripstream.format import GsxDataset
    from gripstream.video import psnr

    ds = GsxDataset(path)
    out: dict[str, Any] = {"psnr_db": {}, "frame_hashes": {}}
    worst = float("inf")
    for name in ds.stream_names:
        if not name.startswith("observation.images."):
            continue
        cam = int(name.rsplit("cam", 1)[1])
        h = hashlib.sha256()
        vals = []
        for ep in range(ds.num_episodes):
            got = ds.read(ep, name)
            # Frames are cycle[k % CYCLE] for k counted from the run's first frame; episodes
            # cut that count, so match each episode's first frame to its cycle position.
            first = _match(got[0], cycles[cam])
            idx = (first + np.arange(len(got))) % CYCLE
            vals.append(psnr(got, cycles[cam][idx]))
            h.update(got.tobytes())
        out["psnr_db"][name] = round(min(vals), 2)
        out["frame_hashes"][name] = h.hexdigest()
        worst = min(worst, min(vals))
    out["min_psnr_db"] = round(worst, 2)
    if hw_decode:
        out["nvdec"] = nvdec_check(ds)
    ds.close()
    return out


def _match(frame: np.ndarray, cycle: np.ndarray) -> int:
    diffs = [float(np.mean(np.abs(frame.astype(np.int16) - c.astype(np.int16)))) for c in cycle]
    return int(np.argmin(diffs))


def nvdec_check(ds: Any) -> dict[str, Any]:
    """Decode every chunk of the first episode with NVDEC and with FFmpeg: same planes?"""
    from gripstream.hwvideo import decode_chunk, hw_decode_support
    from gripstream.video import PacketDecoder

    why = hw_decode_support("h264", "jetson")
    if why is not None:
        return {"status": f"skipped: {why}"}
    same = True
    frames = 0
    t_hw = t_sw = 0.0
    for name in ds.stream_names:
        if not name.startswith("observation.images."):
            continue
        for ci in range(len(ds._episode_footer(0)["streams"][name]["chunks"])):
            chunk = ds.read_chunk(0, name, ci)
            size = tuple(ds.manifest["streams"][name]["shape"][:2])
            t = time.perf_counter()
            hw = decode_chunk(chunk, "h264", size, "jetson", rgb=False)
            t_hw += time.perf_counter() - t
            t = time.perf_counter()
            sw = PacketDecoder().decode(chunk, "h264", size)
            t_sw += time.perf_counter() - t
            for a, f in zip(hw, sw, strict=True):
                b = b"".join(
                    np.frombuffer(bytes(p), np.uint8)
                    .reshape(-1, p.line_size)[: p.height, : p.width]
                    .tobytes()
                    for p in f.planes
                )
                same = same and a == b
            frames += len(sw)
    return {
        "status": "match" if same else "differ",
        "frames": frames,
        "nvdec_fps": round(frames / t_hw, 1) if t_hw else None,
        "ffmpeg_fps": round(frames / t_sw, 1) if t_sw else None,
    }


# -- main -------------------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cameras", type=int, default=3)
    ap.add_argument("--size", default="480x640", help="height x width")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--episode-seconds", type=float, default=20.0)
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--encoder", default="jetson", help="the hardware run's encoder")
    ap.add_argument("--skip-cpu", action="store_true", help="skip the x264 comparison run")
    ap.add_argument("--work", type=Path, default=None, help="where to record (default: temp)")
    ap.add_argument("--keep", type=Path, default=None, help="copy the hardware run's dataset here")
    ap.add_argument("--out", type=Path, default=Path("jetson_video_check.json"))
    ap.add_argument("--verify", type=Path, default=None, help="check a kept dataset (on x86)")
    args = ap.parse_args()

    h, w = (int(x) for x in args.size.lower().split("x"))
    log(f"making {args.cameras} camera cycles of {CYCLE} frames at {h}x{w}")
    cycles = [camera_cycle(c, h, w) for c in range(args.cameras)]

    if args.verify:
        board = json.loads((args.verify / "jetson_video_check.json").read_text())
        res = check_dataset(args.verify, cycles, hw_decode=False)
        want = board["checks"]["hardware"]["frame_hashes"]
        same = {k: res["frame_hashes"].get(k) == v for k, v in want.items()}
        ok = res["min_psnr_db"] >= PSNR_FLOOR and all(same.values())
        log(f"PSNR per camera: {res['psnr_db']} (floor {PSNR_FLOOR} dB)")
        log(f"decoded frames identical to the board's decode: {same}")
        log("PASS" if ok else "FAIL")
        return 0 if ok else 1

    from gripstream.hwvideo import has_element, resolve_encoder
    from gripstream.jetson import board_info

    report: dict[str, Any] = {
        "environment": {
            **board_info(),
            "gstreamer_elements": {
                e: has_element(e)
                for e in ("nvvidconv", "nvv4l2h264enc", "nvv4l2h265enc", "nvv4l2decoder")
            },
        },
        "settings": {**{k: str(v) for k, v in vars(args).items()}, "psnr_floor": PSNR_FLOOR},
        "runs": {},
        "checks": {},
    }
    env = report["environment"]
    log(f"{env['model'] or env['machine']}, JetPack {env['jetpack']}, {env['cpus']} CPUs")
    log(f"GStreamer elements: {env['gstreamer_elements']}")
    try:
        resolve_encoder(args.encoder, "h264")
    except Exception as e:  # noqa: BLE001
        log(f"FAIL: {e}")
        args.out.write_text(json.dumps({**report, "error": str(e)}, indent=1))
        return 2

    work = args.work or Path(tempfile.mkdtemp(prefix="gsx-video-check-"))
    work.mkdir(parents=True, exist_ok=True)
    runs = report["runs"]
    common = dict(
        cycles=cycles,
        fps=args.fps,
        seconds=args.seconds,
        episode_seconds=args.episode_seconds,
        crf=args.crf,
    )
    log(f"recording {args.seconds:.0f} s through the hardware encoder ({args.encoder})")
    runs["hardware"] = record_run(work / "hw_gsx", args.encoder, **common)  # type: ignore[arg-type]
    log(f"  {runs['hardware']['recording']}")
    log("checking the hardware run's data")
    report["checks"]["hardware"] = check_dataset(work / "hw_gsx", cycles, hw_decode=True)
    if not args.skip_cpu:
        log(f"recording {args.seconds:.0f} s with x264 on the CPU")
        runs["cpu"] = record_run(work / "cpu_gsx", "cpu", **common)  # type: ignore[arg-type]
        log(f"  {runs['cpu']['recording']}")
        report["checks"]["cpu"] = check_dataset(work / "cpu_gsx", cycles, hw_decode=False)

    hw = runs["hardware"]
    chk = report["checks"]["hardware"]
    verdict: dict[str, bool] = {
        "every_frame_encoded_live": hw["live_encoder"] is not None and not hw["encoder_errors"],
        "real_time": hw["late_pct"] <= 1.0 and hw["packing_lag_s"] <= args.episode_seconds,
        "cpu_at_most_30pct": hw["recording"]["machine_busy_pct"] <= 30.0,
        "psnr_floor": chk["min_psnr_db"] >= PSNR_FLOOR,
        "nvdec_matches_ffmpeg": chk.get("nvdec", {}).get("status") == "match",
    }
    if "cpu" in runs:
        ratio = runs["cpu"]["whole"]["machine_cpu_s"] / max(0.1, hw["whole"]["machine_cpu_s"])
        report["cpu_ratio_x264_over_hardware"] = round(ratio, 2)
        verdict["cpu_2x_lower_than_x264"] = ratio >= 2.0
    report["verdict"] = verdict

    log("")
    for name, run in runs.items():
        r = run["recording"]
        log(
            f"{name:9s} recording: board {r['machine_busy_pct']:5.1f}% busy, "
            f"late {run['late_pct']}%, pack lag {run['packing_lag_s']} s, "
            f"whole run {run['whole']['machine_cpu_s']} CPU-s"
        )
    for name, c in report["checks"].items():
        log(f"{name:9s} PSNR {c['psnr_db']}  NVDEC {c.get('nvdec', {}).get('status', '-')}")
    if "cpu_ratio_x264_over_hardware" in report:
        log(f"x264 used {report['cpu_ratio_x264_over_hardware']}x the CPU time of the hardware run")
    for k, v in verdict.items():
        log(f"  {'ok  ' if v else 'FAIL'} {k}")

    args.out.write_text(json.dumps(report, indent=1))
    log(f"wrote {args.out}")
    if args.keep:
        shutil.rmtree(args.keep, ignore_errors=True)
        shutil.copytree(work / "hw_gsx", args.keep)
        (args.keep / "jetson_video_check.json").write_text(json.dumps(report, indent=1))
        log(f"kept the hardware run's dataset in {args.keep} (copy it to x86 and run --verify)")
    if args.work is None:
        shutil.rmtree(work, ignore_errors=True)
    ok = all(verdict.values())
    log("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
