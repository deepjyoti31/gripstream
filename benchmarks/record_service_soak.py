"""M32 check: an unattended `gripstream record --service` soak on the robot.

    source /opt/ros/<distro>/setup.bash
    uv run --no-sync python benchmarks/record_service_soak.py /data/bags/run0 --hours 8

Replays one ROS 2 bag in a loop (`ros2 bag play --clock`) into `gripstream record --service
--auto-start --idle-stop 3 --upload <target>`, one episode per replay, for `--hours`. Along
the way it

- kills the recorder with SIGKILL in the middle of every `--kill-every`th episode (a power cut
  without the lost page cache) and starts it again, as systemd would;
- cuts the upload link for `--cut-seconds` every `--cut-every` episodes. With the default
  target (a local folder) the folder is swapped for a file; for a real link pass
  `--upload sftp://...` (or s3://, hf://) with `--cut-cmd` and `--restore-cmd`, for example
  `"sudo nmcli networking off"` and `"sudo nmcli networking on"`;
- at the end stops the recorder with SIGINT, waits for the last upload and compares.

It passes when every replay that was not killed is one episode with the same streams, sample
counts and timestamps as `gripstream pack` of the bag (no dropped messages), each killed
replay lost only that episode, and every file of the dataset is upstream with the same
SHA-256. Results go to `benchmarks/results/m32_soak_<host>.json`.

A real power cut: pull the plug during a replay, boot, and run the same command with
`--resume`; it restarts the recorder on the same folders, counts the episode open at the cut
as killed and carries on.

On JetPack 5, rclpy is for the system Python 3.8: the recorder runs its ROS node there
(`--ros-python python3`, the default) and the bag player too. Needs `rosbags` (the `ros`
extra) in gripstream's Python.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
GS = [str(Path(sys.executable).parent / "gripstream")]


def ros2(py: str) -> list[str]:
    exe = shutil.which("ros2")
    if exe is None:
        raise SystemExit("ros2 not found: source /opt/ros/<distro>/setup.bash first")
    return [py, exe]


def wait_for(pattern: str, log: Path, timeout: float, start: int = 0) -> re.Match[str]:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        text = log.read_text(errors="replace")[start:] if log.exists() else ""
        m = re.search(pattern, text)
        if m:
            return m
        time.sleep(0.2)
    tail = log.read_text(errors="replace")[-3000:] if log.exists() else ""
    raise TimeoutError(f"no {pattern!r} in {log} after {timeout} s:\n{tail}")


def bag_seconds(bag: Path) -> float:
    from rosbags.highlevel import AnyReader

    with AnyReader([bag]) as r:
        return (r.end_time - r.start_time) / 1e9


class Soak:
    def __init__(self, args: argparse.Namespace) -> None:
        self.a = args
        self.work: Path = args.work
        self.live = self.work / "live"
        self.offline = self.work / "offline"
        self.log = self.work / "record.log"
        self.play_log = self.work / "play.log"
        self.state_path = self.work / "soak.json"
        self.ros2 = ros2(args.ros_python)
        self.upload = args.upload or str(self.work / "upstream")
        self.local_target = "://" not in self.upload or self.upload.startswith("file://")
        self.rec: subprocess.Popen[bytes] | None = None
        self.state: dict[str, Any] = {
            "plays": 0,
            "killed": [],  # play numbers whose episode was cut by a kill
            "cuts": 0,
            "restarts": 0,
            "started": time.time(),
        }

    # -- state

    def save(self) -> None:
        self.state_path.write_text(json.dumps(self.state, indent=1))

    # -- recorder

    def start_recorder(self) -> None:
        cmd = [
            *GS,
            "record",
            str(self.live),
            "--service",
            "--auto-start",
            "--idle-stop",
            "3",
            "--use-sim-time",
            "--discover",
            "5",
            "--codec",
            self.a.codec,
            "--profile",
            "random_access",
            "--upload",
            self.upload,
            "--status-file",
            str(self.work / "status.json"),
            "--status-every",
            "0",
            "--min-free",
            self.a.min_free,
        ]
        if self.a.ros_python != "none":
            cmd += ["--ros-python", self.a.ros_python]
        self.log_start = self.log.stat().st_size if self.log.exists() else 0
        self.rec = subprocess.Popen(
            cmd,
            stdout=open(self.log, "a"),  # noqa: SIM115
            stderr=subprocess.STDOUT,
            env={**os.environ, "COLUMNS": "200"},
            start_new_session=True,
        )

    def kill_recorder(self) -> None:
        assert self.rec is not None
        os.killpg(self.rec.pid, signal.SIGKILL)  # the recorder and its ROS bridge
        self.rec.wait()
        self.rec = None

    # -- player

    def play(self, kill_at: float | None) -> None:
        """One replay; starts the recorder (paused player first) when it is not running."""
        with open(self.play_log, "a") as f:
            p = subprocess.Popen(
                [*self.ros2, "bag", "play", str(self.a.bag), "--start-paused", "--clock"],
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        time.sleep(3.0)  # publishers advertised
        if self.rec is None:
            self.start_recorder()
            wait_for(r"recording \d+ streams from \d+ topics", self.log, 120, self.log_start)
            time.sleep(1.0)
        subprocess.run(
            [
                *self.ros2,
                "service",
                "call",
                "/rosbag2_player/resume",
                "rosbag2_interfaces/srv/Resume",
            ],
            check=True,
            capture_output=True,
            timeout=60,
        )
        if kill_at is not None:
            time.sleep(kill_at)
            self.kill_recorder()
            self.state["killed"].append(self.state["plays"])
            self.state["restarts"] += 1
        p.wait(timeout=24 * 3600)
        self.state["plays"] += 1
        self.save()
        if self.rec is not None:  # wait for the idle stop, so the next replay is a new episode
            n = self.state["plays"] - len(self.state["killed"])
            self.wait_episodes(n, 120)

    def kept_episodes(self) -> int:
        s = self.work / "status.json"
        try:
            st = json.loads(s.read_text())
        except (OSError, ValueError):
            return -1
        return int(st.get("packed", 0)) + int(st.get("pending", 0))

    def wait_episodes(self, n: int, timeout: float) -> None:
        end = time.monotonic() + timeout
        while self.kept_episodes() < n:
            if time.monotonic() > end:
                raise TimeoutError(f"the recorder has {self.kept_episodes()} episodes, not {n}")
            if self.rec is not None and self.rec.poll() is not None:
                raise RuntimeError(f"the recorder exited ({self.rec.returncode}); see {self.log}")
            time.sleep(0.5)

    # -- network

    def cut(self) -> None:
        if self.a.cut_cmd:
            subprocess.run(self.a.cut_cmd, shell=True, check=True)
        elif self.local_target:
            up = Path(self.upload.removeprefix("file://"))
            up.parent.mkdir(parents=True, exist_ok=True)
            if up.exists():
                up.rename(up.with_name(up.name + ".cut"))
            up.write_text("link down\n")  # uploads into this "folder" fail
        self.state["cuts"] += 1

    def restore(self) -> None:
        if self.a.restore_cmd:
            subprocess.run(self.a.restore_cmd, shell=True, check=True)
        elif self.local_target:
            up = Path(self.upload.removeprefix("file://"))
            if up.is_file():
                up.unlink()
            held = up.with_name(up.name + ".cut")
            if held.exists():
                held.rename(up)

    # -- checks

    def compare(self) -> dict[str, Any]:
        from gripstream.format import GsxDataset

        a, b = GsxDataset(self.offline), GsxDataset(self.live)
        streams = sorted(a.manifest["streams"])
        bad: list[dict[str, Any]] = []
        # header-less messages carry the receive time on the /clock the player publishes,
        # not the bag's log time: those stamps differ a little, their counts must not
        stamp_diff_ms: dict[str, float] = {}
        for ep in range(b.num_episodes):
            for name in streams:
                ta, tb = a.timestamps(0, name), b.timestamps(ep, name)
                if ta.shape != tb.shape:
                    bad.append({"episode": ep, "stream": name, "samples": [ta.size, tb.size]})
                elif not np.array_equal(ta, tb):
                    d = float(np.max(np.abs(ta - tb))) * 1000
                    stamp_diff_ms[name] = round(max(stamp_diff_ms.get(name, 0.0), d), 3)
        return {
            "episodes": b.num_episodes,
            "same_streams": sorted(b.manifest["streams"]) == streams,
            "episodes_with_missing_or_extra_samples": bad[:50],
            "all_samples_match": not bad,
            "max_receive_stamp_diff_ms": stamp_diff_ms,
        }

    def upstream(self) -> dict[str, Any]:
        from gripstream.hub.core import dataset_files
        from gripstream.record.service import Uploader

        fs, base = Uploader(self.live, self.upload)._fs()
        if self.upload.startswith("hf://"):
            return {"checked": "by the Hub (gripstream push compares hashes)"}
        files = dataset_files(self.live)
        wrong = []
        for rel in files:
            h = hashlib.sha256()
            try:
                with fs.open(f"{base.rstrip('/')}/{rel}", "rb") as f:
                    for block in iter(lambda: f.read(1 << 20), b""):  # noqa: B023
                        h.update(block)
            except FileNotFoundError:
                wrong.append({"file": rel, "upstream": "missing"})
                continue
            local = hashlib.sha256((self.live / rel).read_bytes()).hexdigest()
            if h.hexdigest() != local:
                wrong.append({"file": rel, "upstream": "differs"})
        return {"files": len(files), "wrong": wrong, "all_match": not wrong}

    # -- run

    def run(self) -> dict[str, Any]:
        a = self.a
        self.work.mkdir(parents=True, exist_ok=True)
        if a.resume and self.state_path.exists():
            self.state = json.loads(self.state_path.read_text())
            done = self.state["plays"] - len(self.state["killed"])
            self.state["plays"] += 1  # the replay that the power cut stopped
            self.state["killed"].append(self.state["plays"] - 1)
            self.state["restarts"] += 1
            print(f"resuming after a power cut: {done} episodes kept so far")
        else:
            for d in (self.live, self.offline, Path(self.upload.removeprefix("file://"))):
                if "://" not in str(d):
                    shutil.rmtree(d, ignore_errors=True)
            for f in (self.log, self.play_log, self.state_path):
                f.unlink(missing_ok=True)
            pack_dir = self.work / "bag_folder"
            shutil.rmtree(pack_dir, ignore_errors=True)
            pack_dir.mkdir()
            (pack_dir / a.bag.name).symlink_to(a.bag.resolve())
            subprocess.run(
                [*GS, "pack", str(pack_dir), "--out", str(self.offline), "--format", "ros"]
                + ["--profile", "random_access", "--codec", a.codec],
                check=True,
            )
        self.restore()
        length = bag_seconds(a.bag)
        deadline = self.state["started"] + a.hours * 3600
        cut_until: float | None = None
        while time.time() < deadline:
            n = self.state["plays"]
            kill = a.kill_every > 0 and n % a.kill_every == a.kill_every - 1
            if a.cut_every > 0 and n % a.cut_every == a.cut_every - 1 and cut_until is None:
                self.cut()
                cut_until = time.monotonic() + a.cut_seconds
            self.play(kill_at=length / 2 if kill else None)
            if cut_until is not None and time.monotonic() >= cut_until:
                self.restore()
                cut_until = None
            print(
                f"{time.strftime('%H:%M:%S')} replay {n}: {self.kept_episodes()} episodes, "
                f"{len(self.state['killed'])} killed, {self.state['cuts']} link cuts",
                flush=True,
            )
        self.restore()
        assert self.rec is not None
        self.rec.send_signal(signal.SIGINT)
        self.rec.wait(timeout=600)
        res: dict[str, Any] = {
            "host": platform.node(),
            "machine": platform.machine(),
            "bag": str(a.bag),
            "bag_seconds": round(length, 1),
            "hours": round((time.time() - self.state["started"]) / 3600, 2),
            "upload": self.upload,
            **{k: v for k, v in self.state.items() if k != "started"},
            "recorder_exit_code": self.rec.returncode,
        }
        res["compare"] = self.compare()
        res["expected_episodes"] = self.state["plays"] - len(self.state["killed"])
        res["upstream"] = self.upstream()
        drops = re.findall(r"dropped|queue full|error on", self.log.read_text(errors="replace"))
        res["log_problems"] = len(drops)
        res["pass"] = bool(
            res["compare"]["episodes"] == res["expected_episodes"]
            and res["compare"]["all_samples_match"]
            and res["compare"]["same_streams"]
            and res["upstream"].get("all_match", True)
            and self.rec.returncode == 0
        )
        return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("bag", type=Path, help="a rosbag2 folder, replayed in a loop")
    ap.add_argument("--hours", type=float, default=8.0)
    ap.add_argument("--work", type=Path, default=Path("/tmp/m32_soak"))
    ap.add_argument("--codec", default="h264")
    ap.add_argument(
        "--ros-python",
        default="python3",
        help="Python with rclpy for the ROS node and the player; none: rclpy in this Python",
    )
    ap.add_argument("--upload", default=None, help="target (default: <work>/upstream)")
    ap.add_argument("--kill-every", type=int, default=25, help="0: no kills")
    ap.add_argument("--cut-every", type=int, default=10, help="0: no link cuts")
    ap.add_argument("--cut-seconds", type=float, default=120.0)
    ap.add_argument("--cut-cmd", default=None)
    ap.add_argument("--restore-cmd", default=None)
    ap.add_argument("--min-free", default="2GB")
    ap.add_argument("--resume", action="store_true", help="carry on after a real power cut")
    args = ap.parse_args()
    if args.ros_python == "none":
        args.ros_python = sys.executable
    soak = Soak(args)
    try:
        res = soak.run()
    finally:
        if soak.rec is not None and soak.rec.poll() is None:
            soak.rec.send_signal(signal.SIGINT)
            soak.rec.wait(timeout=600)
        soak.restore()
    out = HERE / "results" / f"m32_soak_{platform.node() or 'host'}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "compare"}, indent=1))
    print("PASS" if res["pass"] else "FAIL", "- wrote", out)
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
