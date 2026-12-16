"""M47 check: `gripstream play` a packed dataset into ROS 2 and record it back.

    python benchmarks/m47_play_record.py --data-dir ../data/m47 --ros-python python3.12

Needs a ROS 2 install (`/opt/ros/<distro>/setup.bash`, default Jazzy) with rclpy for
`--ros-python`. Downloads (cached in `--data-dir`, about 900 MB) the TUM RGB-D
`freiburg1_xyz` and `freiburg1_rpy` ROS1 bags (Kinect colour 640x480 at 30 Hz, 32FC1 depth with
CameraInfo, IMU at 100 Hz) and converts them to MCAP with `rosbags-convert`. Then:

1. packs both bags offline (`gripstream pack --codec ffv1`, lossless and reproducible);
2. starts `gripstream play` on the packed dataset (1x, `/clock`, episodes 10 s apart) and
   `gripstream record --use-sim-time --auto-start --idle-stop 3 --codec ffv1`, which finds
   the play's topics and records one episode per played episode;
3. compares the recording with the packed dataset: the fingerprint, and per stream the
   sample counts, timestamps and data;
4. reports message timing at 1x: how late the play node published each message against its
   due time (p50, p99, max over every message), and, from a separate Python subscriber, the
   spread of receive time minus header stamp on the IMU and colour topics (transport and the
   subscriber's own scheduling included), during the recording and again for a play of
   episode 0 with nothing else running.

Results go to `benchmarks/results/m47_play_record.json`.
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
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
TUM = "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_{}.bag"
BAGS = ("xyz", "rpy")

PROBE = r"""
import json, sys, time
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Imu, Image
topics = {"/imu": Imu, "/camera/rgb/image_color": Image}
out = {t: [] for t in topics}
rclpy.init()
node = rclpy.create_node("m47_probe")
qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=50,
                 reliability=ReliabilityPolicy.RELIABLE)
def cb(topic):
    def f(msg):
        now = time.time_ns()
        st = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        out[topic].append(now - st)
    return f
for t, cls in topics.items():
    node.create_subscription(cls, t, cb(t), qos)
end = time.monotonic() + float(sys.argv[2])
try:
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
finally:
    with open(sys.argv[1], "w") as f:
        json.dump(out, f)
"""


def fetch(url: str, out: Path) -> Path:
    if out.exists() and out.stat().st_size > 0:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    print(f"downloading {url}")
    with urllib.request.urlopen(url) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.replace(out)
    return out


def ros_env(setup: str) -> dict[str, str]:
    raw = subprocess.run(
        ["bash", "-c", f"source {setup} && env -0"], capture_output=True, check=True
    ).stdout
    env = dict(kv.split("=", 1) for kv in raw.decode().split("\0") if "=" in kv)
    env["ROS_DOMAIN_ID"] = env.get("ROS_DOMAIN_ID", "47")
    env["COLUMNS"] = "200"
    return env


def wait_for(pattern: str, log: Path, timeout: float) -> str:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        text = log.read_text() if log.exists() else ""
        m = re.search(pattern, text)
        if m:
            return m.group(0)
        time.sleep(0.2)
    raise TimeoutError(f"no {pattern!r} in {log} after {timeout} s:\n{log.read_text()[-3000:]}")


def compare(a_path: Path, b_path: Path) -> dict[str, Any]:
    from gripstream.format import GsxDataset

    a, b = GsxDataset(a_path), GsxDataset(b_path)
    out: dict[str, Any] = {
        "episodes": [a.num_episodes, b.num_episodes],
        "fingerprints": [a.manifest.get("fingerprint"), b.manifest.get("fingerprint")],
        "fingerprint_equal": a.manifest.get("fingerprint") == b.manifest.get("fingerprint"),
        "same_streams": sorted(a.manifest["streams"]) == sorted(b.manifest["streams"]),
        "per_episode": [],
    }
    for ep in range(min(a.num_episodes, b.num_episodes)):
        row: dict[str, Any] = {}
        for name in a.manifest["streams"]:
            if name not in b.manifest["streams"]:
                row[name] = {"missing": True}
                continue
            ta, tb = a.timestamps(ep, name), b.timestamps(ep, name)
            r: dict[str, Any] = {
                "samples": [int(ta.size), int(tb.size)],
                "timestamps_equal": bool(ta.shape == tb.shape and np.array_equal(ta, tb)),
            }
            if ta.shape == tb.shape:
                same = True
                for s in range(0, ta.size, 64):
                    x, y = a.read(ep, name, s, s + 64), b.read(ep, name, s, s + 64)
                    same = same and bool(np.array_equal(x, y, equal_nan=x.dtype.kind == "f"))
                r["bit_exact"] = same
            row[name] = r
        out["per_episode"].append(row)
    return out


def spread_ms(values: list[int]) -> dict[str, float]:
    if not values:
        return {}
    v = np.asarray(values, dtype=np.float64)
    dev = np.abs(v - np.median(v)) / 1e6
    return {
        "messages": int(v.size),
        "p50_ms": round(float(np.percentile(dev, 50)), 3),
        "p99_ms": round(float(np.percentile(dev, 99)), 3),
        "max_ms": round(float(dev.max()), 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=Path("../data/m47"))
    ap.add_argument("--work", type=Path, default=Path("/tmp/m47"))
    ap.add_argument("--ros-python", default="python3.12")
    ap.add_argument("--ros-setup", default="/opt/ros/jazzy/setup.bash")
    args = ap.parse_args()
    bin_dir = Path(sys.executable).parent
    gs = [str(bin_dir / "gripstream")]
    env = ros_env(args.ros_setup)
    bags = args.data_dir / "ros2"
    for b in BAGS:
        ros1 = fetch(TUM.format(b), args.data_dir / "ros1" / f"rgbd_dataset_freiburg1_{b}.bag")
        dst = bags / f"fr1_{b}"
        if not dst.exists():
            subprocess.run(
                [str(bin_dir / "rosbags-convert"), "--src", str(ros1), "--dst", str(dst)]
                + ["--dst-storage", "mcap"],
                check=True,
            )
    args.work.mkdir(parents=True, exist_ok=True)
    packed, recorded = args.work / "packed.gsx", args.work / "recorded.gsx"
    for d in (packed, recorded):
        shutil.rmtree(d, ignore_errors=True)
    res: dict[str, Any] = {"bags": [f"fr1_{b}" for b in BAGS], "cores": os.cpu_count()}
    t = time.perf_counter()
    subprocess.run(
        [*gs, "pack", str(bags), "--out", str(packed), "--format", "ros", "--codec", "ffv1"],
        check=True,
    )
    res["pack_s"] = round(time.perf_counter() - t, 1)

    play_log, rec_log = args.work / "play.log", args.work / "record.log"
    stats_path = args.work / "play_stats.json"
    probe_path = args.work / "probe.json"
    stats_path.unlink(missing_ok=True)
    player = subprocess.Popen(
        [*gs, "play", str(packed), "--ros-python", args.ros_python, "--delay", "12"]
        + ["--gap", "10", "--stats", str(stats_path)],
        stdout=open(play_log, "w"),  # noqa: SIM115
        stderr=subprocess.STDOUT,
        env=env,
    )
    time.sleep(2.0)  # topics advertised
    rec = subprocess.Popen(
        [*gs, "record", str(recorded), "--auto-start", "--idle-stop", "3", "--episodes", "2"]
        + ["--no-keys", "--use-sim-time", "--discover", "4", "--codec", "ffv1"]
        + ["--ros-python", args.ros_python, "--status-every", "5"],
        stdout=open(rec_log, "w"),  # noqa: SIM115
        stderr=subprocess.STDOUT,
        env=env,
    )
    wait_for(r"recording \d+ streams from \d+ topics", rec_log, 60)
    probe = subprocess.Popen([args.ros_python, "-c", PROBE, str(probe_path), "120"], env=env)
    t = time.perf_counter()
    player.wait(timeout=3600)
    res["play_exit_code"] = player.returncode
    res["play_wall_s"] = round(time.perf_counter() - t, 1)
    rec.wait(timeout=600)
    res["record_exit_code"] = rec.returncode
    probe.terminate()
    probe.wait(30)
    res["play_log_tail"] = play_log.read_text().splitlines()[-6:]
    res["record_log_tail"] = rec_log.read_text().splitlines()[-8:]
    res["play_timing"] = json.loads(stats_path.read_text()) if stats_path.exists() else None
    if probe_path.exists():
        got = json.loads(probe_path.read_text())
        res["receive_spread"] = {t: spread_ms(v) for t, v in got.items()}
    res["compare"] = compare(packed, recorded)

    # timing alone: play episode 0 with only the probe subscribed (no recorder load)
    solo_stats, solo_probe = args.work / "solo_stats.json", args.work / "solo_probe.json"
    probe = subprocess.Popen([args.ros_python, "-c", PROBE, str(solo_probe), "45"], env=env)
    time.sleep(2.0)
    subprocess.run(
        [*gs, "play", str(packed), "-e", "0", "--ros-python", args.ros_python, "--delay", "3"]
        + ["--stats", str(solo_stats)],
        check=True,
        env=env,
        capture_output=True,
    )
    probe.terminate()
    probe.wait(30)
    res["solo_play_timing"] = json.loads(solo_stats.read_text())
    if solo_probe.exists():
        got = json.loads(solo_probe.read_text())
        res["solo_receive_spread"] = {t: spread_ms(v) for t, v in got.items()}
    timing = res["play_timing"] or {}
    res["passed"] = bool(
        res["compare"]["fingerprint_equal"] and timing.get("late_ms_p99", 99.0) < 5.0
    )
    out = HERE / "results" / "m47_play_record.json"
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "compare"}, indent=1))
    print("fingerprint equal:", res["compare"]["fingerprint_equal"])
    if not res["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
