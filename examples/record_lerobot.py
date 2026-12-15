"""Record LeRobot episodes straight into a gripstream dataset (no LeRobot dataset in between).

A real SO-101 arm driven by a leader arm, with one OpenCV camera:

    python examples/record_lerobot.py data/so101_gsx --robot-port /dev/ttyACM0 \\
        --teleop-port /dev/ttyACM1 --camera front=0 --episodes 20 \\
        --task "put the cube in the bowl"

LeRobot's PushT simulation as the robot and a scripted sweep as the policy (no hardware; needs
`pip install gym-pusht`):

    python examples/record_lerobot.py data/pusht_live_gsx --sim pusht --episodes 3 \\
        --episode-time 10 --reset-time 0

In a terminal, space starts and stops an episode, `d` discards the current one and `q` ends the
session. Each episode is encoded and quality-checked in the background while the next one
records; `gripstream info` and `gripstream review` work on the folder afterwards.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Callable, Mapping
from typing import Any

from gripstream.record import EpisodeControl, KeyControl, Recorder, record_lerobot


def make_sim(env: str) -> tuple[Any, Callable[[Mapping[str, Any]], dict[str, float]]]:
    """A LeRobot sim robot and a scripted policy that sweeps the agent around the table."""
    from lerobot.envs.configs import PushtEnvConfig
    from lerobot.robots import make_robot_from_config
    from lerobot.robots.sim_robot import SimRobotConfig

    if env != "pusht":
        raise SystemExit(f"this example scripts a policy for pusht only, not {env!r}")
    robot = make_robot_from_config(SimRobotConfig(env=PushtEnvConfig()))
    step = {"n": 0}

    def policy(_obs: Mapping[str, Any]) -> dict[str, float]:
        step["n"] += 1
        a = step["n"] / 40.0
        return {"agent.x": 256 + 150 * math.cos(a), "agent.y": 256 + 150 * math.sin(1.5 * a)}

    return robot, policy


def make_so101(args: argparse.Namespace) -> tuple[Any, Any]:
    """An SO-101 follower arm with OpenCV cameras and its leader arm."""
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.robots import make_robot_from_config
    from lerobot.robots.so_follower import SO101FollowerConfig
    from lerobot.teleoperators import make_teleoperator_from_config
    from lerobot.teleoperators.so_leader import SO101LeaderConfig

    cameras = {}
    for spec in args.camera:
        name, _, index = spec.partition("=")
        source: int | str = int(index) if index.isdigit() else index
        cameras[name] = OpenCVCameraConfig(
            index_or_path=source, fps=args.fps, width=args.width, height=args.height
        )
    robot = make_robot_from_config(
        SO101FollowerConfig(port=args.robot_port, id=args.robot_id, cameras=cameras)
    )
    teleop = make_teleoperator_from_config(
        SO101LeaderConfig(port=args.teleop_port, id=args.teleop_id)
    )
    return robot, teleop


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("out", help="dataset folder (appended to if it exists)")
    ap.add_argument("--sim", help="record a LeRobot sim env instead of an arm (pusht)")
    ap.add_argument("--robot-port", help="follower arm serial port")
    ap.add_argument("--robot-id", default="follower")
    ap.add_argument("--teleop-port", help="leader arm serial port")
    ap.add_argument("--teleop-id", default="leader")
    ap.add_argument("--camera", action="append", default=[], help="name=index or name=path")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--episode-time", type=float, default=60.0, help="seconds per episode")
    ap.add_argument("--reset-time", type=float, default=10.0, help="seconds between episodes")
    ap.add_argument("--task", default=None, help="task text stored with every episode")
    args = ap.parse_args()

    teleop: Any = None
    policy = None
    if args.sim:
        robot, policy = make_sim(args.sim)
        task = args.task or f"{args.sim} scripted sweep"
    else:
        if not (args.robot_port and args.teleop_port):
            ap.error("give --robot-port and --teleop-port, or --sim pusht")
        robot, teleop = make_so101(args)
        task = args.task
    robot.connect()
    if teleop is not None:
        teleop.connect()

    def show(info: Any) -> None:
        if info.status == "packed":
            flags = f" ({', '.join(info.flags)})" if info.flags else ""
            print(f"episode {info.index} packed in {info.pack_seconds:.1f} s{flags}")
        elif info.status in ("rejected", "failed"):
            print(f"episode {info.index} {info.status}: {info.error}")

    try:
        with Recorder(args.out, task=task, on_event=show) as rec:
            control = EpisodeControl(rec, max_episodes=args.episodes, task=task)
            keys = KeyControl(control)
            if keys.available():
                keys.start()
                print("space: start or stop an episode, d: discard it, q: quit")
            stats = record_lerobot(
                robot,
                rec,
                teleop=teleop,
                policy=policy,
                fps=args.fps,
                episode_time_s=args.episode_time,
                reset_time_s=args.reset_time,
                control=control,
            )
            keys.stop()
            print("finishing: packing the last episodes")
        print(
            f"{stats['episodes']} episodes, {stats['steps']} steps, {stats['late_steps']} late "
            f"(slowest step {stats['max_step_ms']:.1f} ms); dataset in {args.out}"
        )
    finally:
        if teleop is not None:
            teleop.disconnect()
        robot.disconnect()


if __name__ == "__main__":
    main()
