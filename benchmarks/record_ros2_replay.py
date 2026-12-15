"""M24 check: replay ROS 2 bags in real time through `gripstream record`, compare with `pack`.

    source /opt/ros/jazzy/setup.bash
    python benchmarks/record_ros2_replay.py /data/ros2_bags --work /tmp/m24

`/data/ros2_bags` holds rosbag2 folders (convert ROS1 bags with `rosbags-convert --src x.bag
--dst x_ros2 --dst-storage mcap`). The script

1. packs the folder offline with `gripstream pack` (one episode per bag);
2. starts `gripstream record --auto-start --idle-stop 3 --episodes N --use-sim-time`, then plays
   each bag with `ros2 bag play --clock` at real-time rate (started paused, so the recorder
   subscribes first, then resumed through the player's service), one after the other;
3. compares the two datasets episode by episode: the same streams, the same number of samples
   (no dropped frames), identical timestamps, bit-exact low-dim data, and identical (FFV1) or
   near-identical (h264, PSNR) camera frames;
4. records the recorder's CPU use and how long each episode took to pack after it closed.

Results go to `benchmarks/results/m24_record_<name>.json`. Needs rclpy (a ROS 2 install) in
the Python that runs it, with gripstream installed (`--system-site-packages` venv).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROS2 = [sys.executable, shutil.which("ros2") or "/opt/ros/jazzy/bin/ros2"]


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else float(10 * np.log10(255.0**2 / mse))


def cpu_seconds(pid: int) -> float:
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def cpu_ticks() -> tuple[int, int]:
    """(busy, total) jiffies over all cores, from /proc/stat."""
    vals = [int(x) for x in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:]]
    idle = vals[3] + vals[4]
    return sum(vals) - idle, sum(vals)


def wait_for(pattern: str, log: Path, timeout: float) -> str:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        text = log.read_text() if log.exists() else ""
        m = re.search(pattern, text)
        if m:
            return m.group(0)
        time.sleep(0.2)
    raise TimeoutError(f"no {pattern!r} in {log} after {timeout} s:\n{log.read_text()[-3000:]}")


PLAY_ARGS: list[str] = []  # extra `ros2 bag play` arguments (QoS overrides)


def qos_overrides(bags: list[Path], depth: int, path: Path) -> Path:
    """A `--qos-profile-overrides-path` file giving every topic a deeper publisher history."""
    from rosbags.highlevel import AnyReader

    topics: set[str] = set()
    for bag in bags:
        with AnyReader([bag]) as r:
            topics |= {c.topic for c in r.connections}
    lines = []
    for t in sorted(topics):
        lines += [
            f"{t}:",
            "  history: keep_last",
            f"  depth: {depth}",
            "  reliability: reliable",
            "  durability: volatile",
        ]
    path.write_text("\n".join(lines) + "\n")
    return path


def play(bag: Path, log: Path) -> float:
    """Play one bag at real-time rate; returns the wall time it took."""
    with open(log, "a") as f:
        p = subprocess.Popen(
            [*ROS2, "bag", "play", str(bag), "--start-paused", "--clock", *PLAY_ARGS],
            stdout=f,
            stderr=subprocess.STDOUT,
        )
        time.sleep(3.0)  # publishers advertised, subscriptions matched
        t = time.perf_counter()
        subprocess.run(
            [*ROS2, "service", "call", "/rosbag2_player/resume", "rosbag2_interfaces/srv/Resume"],
            check=True,
            capture_output=True,
            timeout=30,
        )
        p.wait(timeout=3600)
        return time.perf_counter() - t


def compare(offline: Path, live: Path, lossless: bool) -> dict[str, Any]:
    from gripstream.format import GsxDataset

    a, b = GsxDataset(offline), GsxDataset(live)
    out: dict[str, Any] = {
        "episodes": [a.num_episodes, b.num_episodes],
        "same_streams": a.manifest["streams"].keys() == b.manifest["streams"].keys(),
        # kinds, shapes, dtypes, intrinsics, depth units, codecs
        "same_stream_specs": a.manifest["streams"] == b.manifest["streams"],
        "fingerprint_equal": a.manifest.get("fingerprint") == b.manifest.get("fingerprint"),
        "per_episode": [],
    }
    for ep in range(min(a.num_episodes, b.num_episodes)):
        row: dict[str, Any] = {}
        for name, spec in a.manifest["streams"].items():
            ta, tb = a.timestamps(ep, name), b.timestamps(ep, name)
            r: dict[str, Any] = {
                "samples": [int(ta.size), int(tb.size)],
                "timestamps_equal": bool(ta.shape == tb.shape and np.array_equal(ta, tb)),
            }
            if ta.shape == tb.shape and not r["timestamps_equal"]:  # receive-time stamps
                r["max_time_diff_ms"] = round(float(np.max(np.abs(ta - tb))) * 1000, 3)
            if ta.shape == tb.shape:
                if spec["kind"] == "camera":
                    worst = 99.0
                    for s in range(0, ta.size, 64):
                        x = a.read(ep, name, s, s + 64)
                        y = b.read(ep, name, s, s + 64)
                        worst = min(worst, min(psnr(x[i], y[i]) for i in range(len(x))))
                    r["min_psnr_db"] = round(worst, 2)
                    if lossless:
                        r["bit_exact"] = worst == 99.0
                else:  # low-dim, depth and points: in slices, NaN (no reading) equals NaN
                    same = True
                    for s in range(0, ta.size, 64):
                        x = a.read(ep, name, s, s + 64)
                        y = b.read(ep, name, s, s + 64)
                        same = same and bool(np.array_equal(x, y, equal_nan=x.dtype.kind == "f"))
                    r["bit_exact"] = same
            row[name] = r
        out["per_episode"].append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bags", type=Path, help="folder of rosbag2 folders, played in name order")
    ap.add_argument("--work", type=Path, default=Path("/tmp/m24"))
    ap.add_argument("--codec", default="h264", help="h264 (lossy) or ffv1 (bit-exact check)")
    ap.add_argument("--profile", default="random_access")
    ap.add_argument("--name", default=None)
    ap.add_argument(
        "--player-depth",
        type=int,
        default=0,
        help="publisher history depth for every replayed topic (0: the player's default)",
    )
    args = ap.parse_args()
    bags = sorted(p for p in args.bags.iterdir() if p.is_dir())
    args.work.mkdir(parents=True, exist_ok=True)
    offline, live = args.work / "offline", args.work / "live"
    for d in (offline, live):
        shutil.rmtree(d, ignore_errors=True)
    if args.player_depth:
        qos = qos_overrides(bags, args.player_depth, args.work / "player_qos.yaml")
        PLAY_ARGS[:] = ["--qos-profile-overrides-path", str(qos)]
    gs = [str(Path(sys.executable).parent / "gripstream")]
    res: dict[str, Any] = {
        "player_history_depth": args.player_depth or "default",
        "bags": [b.name for b in bags],
        "codec": args.codec,
        "cores": os.cpu_count(),
    }

    t = time.perf_counter()
    subprocess.run(
        [
            *gs,
            "pack",
            str(args.bags),
            "--out",
            str(offline),
            "--format",
            "ros",
            "--profile",
            args.profile,
            "--codec",
            args.codec,
        ],
        check=True,
    )
    res["offline_pack_s"] = round(time.perf_counter() - t, 1)

    log = args.work / "record.log"
    log.unlink(missing_ok=True)
    play_log = args.work / "play.log"
    play_log.unlink(missing_ok=True)
    # the first bag is advertised (paused) before the recorder starts, so it finds the topics
    first = subprocess.Popen(
        [*ROS2, "bag", "play", str(bags[0]), "--start-paused", "--clock", *PLAY_ARGS],
        stdout=open(play_log, "a"),  # noqa: SIM115
        stderr=subprocess.STDOUT,
    )
    time.sleep(3.0)
    env = {**os.environ, "COLUMNS": "200"}
    rec = subprocess.Popen(
        [
            *gs,
            "record",
            str(live),
            "--auto-start",
            "--idle-stop",
            "3",
            "--episodes",
            str(len(bags)),
            "--no-keys",
            "--use-sim-time",
            "--discover",
            "5",
            "--profile",
            args.profile,
            "--codec",
            args.codec,
            "--status-every",
            "5",
        ],
        stdout=open(log, "w"),  # noqa: SIM115
        stderr=subprocess.STDOUT,
        env=env,
    )
    wait_for(r"recording \d+ streams from \d+ topics", log, 60)
    time.sleep(1.0)
    plays = []
    busy0, total0 = cpu_ticks()
    t = time.perf_counter()
    subprocess.run(
        [*ROS2, "service", "call", "/rosbag2_player/resume", "rosbag2_interfaces/srv/Resume"],
        check=True,
        capture_output=True,
        timeout=30,
    )
    first.wait(timeout=3600)
    plays.append(time.perf_counter() - t)
    for bag in bags[1:]:
        wait_for(rf"episode {len(plays) - 1} stopped", log, 60)
        plays.append(play(bag, play_log))
    cpu_mid = cpu_seconds(rec.pid)
    busy1, total1 = cpu_ticks()
    res["machine_cpu_busy_during_replay"] = round((busy1 - busy0) / (total1 - total0), 3)
    t = time.perf_counter()
    rec.wait(timeout=3600)
    res["record_exit_code"] = rec.returncode
    res["after_last_bag_s"] = round(time.perf_counter() - t, 1)
    res["play_wall_s"] = [round(p, 1) for p in plays]
    res["recorder_cpu_s_until_last_bag"] = round(cpu_mid, 1)
    text = log.read_text()
    res["pack_seconds"] = [float(x) for x in re.findall(r"packed in ([\d.]+) s", text)]
    res["quality"] = re.findall(r"packed in [\d.]+ s, quality (\w+)", text)
    res["record_log_tail"] = text.splitlines()[-12:]
    res["compare"] = compare(offline, live, lossless=args.codec == "ffv1")
    name = args.name or args.bags.name
    path = HERE / "results" / f"m24_record_{name}_{args.codec}.json"
    path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "compare"}, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
