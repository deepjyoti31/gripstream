# Live recording

`gripstream record` writes ROS 2 topics straight into a packed dataset, and the `Recorder`
Python API does the same for any teleop loop, LeRobot's included. There is no separate pack
step: each episode is encoded, hashed and quality-checked in the background as soon as it
closes, while the next one records.

## How it works

- While an episode records, samples go to raw spill files in `<dataset>/.recording/` (one data
  file and one timestamp file per stream). That costs a memory copy and a buffered write per
  sample, so a camera at 30 Hz or joints at 500 Hz never wait on the video encoder.
- When the episode stops, its spill files are synced to disk and a background thread packs it
  with the same writer as `gripstream pack` (codec, profile, hashes, norm stats). Encoding
  leaves one CPU core free for recording.
- After each packed episode the shard is closed and the manifest checkpointed, then the spill
  files are deleted. A crash loses at most the episode being recorded: run the same command
  (or create the `Recorder`) again and closed episodes that were not packed yet are packed
  first. `--salvage` (`salvage=True`) also keeps what the interrupted episode had recorded.
- Quality checks run on each packed episode and `quality.json` is rewritten at every
  checkpoint, so the review dashboard shows flags while you record.
- Recording into an existing dataset appends to it with its pack settings.

The first packed episode fixes the dataset's streams. A later episode in which one of them got
no samples (a camera that stopped publishing, say) is not packed: it moves to
`.recording/rejected/` with the reason, and recording carries on.

## ROS 2 topics

```bash
source /opt/ros/jazzy/setup.bash        # any ROS 2 distro; gripstream needs rclpy from it
gripstream record data/kitchen_gsx --task "load the dishwasher"
```

Topics become streams the way `gripstream pack` reads a ROS bag (see
[source formats](../FORMATS.md)): every published topic with a supported type by default,
`--topic /a --topic /b` to pick some, or `--mapping topics.json` (the file `pack` takes).
Sample times are `header.stamp` when it is set, otherwise the arrival time on the node's
clock. `--receive-time` uses arrival times for everything.

Starting and stopping episodes:

| Way | How |
| --- | --- |
| Keys (in a terminal) | space or enter starts and stops, `d` discards, `q` quits |
| ROS services | `~/start`, `~/stop`, `~/discard` (`std_srvs/srv/Trigger`) on node `gripstream_recorder` |
| Automatic | `--auto-start` (when messages arrive), `--idle-stop S`, `--max-duration S` |
| Session length | `--episodes N` ends the session after N kept episodes |

```bash
ros2 service call /gripstream_recorder/start std_srvs/srv/Trigger
ros2 service call /gripstream_recorder/stop std_srvs/srv/Trigger
```

rclpy comes with the ROS 2 install, for the Python version that ROS 2 distro uses (3.12 for
Jazzy). Install gripstream into an environment that can import it, for example
`python3.12 -m venv --system-site-packages ~/gsx && ~/gsx/bin/pip install 'gripstream[ros,video,compress]'`
after sourcing the ROS setup file.

### Replaying a bag

Replaying a bag through `gripstream record` gives the same episodes as packing the bag
offline. Topics with a header keep their exact times. Topics without one get arrival times,
so use the bag's clock for those:

```bash
ros2 bag play run1 --clock --start-paused &
gripstream record data/run1_gsx --auto-start --idle-stop 3 --episodes 1 --use-sim-time
ros2 service call /rosbag2_player/resume rosbag2_interfaces/srv/Resume
```

Starting the player paused lets the recorder find the topics and subscribe before the first
message. `benchmarks/record_ros2_replay.py` runs this check end to end.

## Python: `Recorder`

```python
from gripstream.record import Recorder

with Recorder("data/teleop_gsx", task="pick up the cube", names={"action": joint_names}) as rec:
    for _ in range(20):
        rec.start_episode()
        while not done():
            rec.add_frame(
                {
                    "observation.state": robot.joint_positions(),  # float32 vector
                    "observation.images.wrist": wrist_camera.read(),  # (H, W, 3) uint8
                    "action": command,
                }
            )
        rec.stop_episode()  # packed in the background
```

`add(stream, value, t=...)` adds one sample to one stream (for sources that run on their own
threads), and `add_frame` adds several at the same time. Times are seconds (`t=`) or integer
nanoseconds (`t_ns=`) on any clock that is consistent within an episode; without one,
`time.monotonic_ns()` is used. Stream kinds come from the data: `(H, W, 3)` uint8 is a camera,
names starting with `action` are actions, everything else is state (`kinds=` overrides it).
`discard_episode()` drops the current episode, `status()` reports samples so far and the
packing queue, and `on_event` gets an `EpisodeInfo` whenever an episode is packed (with its
quality status and flags), rejected or fails.

## LeRobot teleoperation

```python
from gripstream.record import KeyControl, EpisodeControl, Recorder, record_lerobot
from lerobot.robots import make_robot_from_config
from lerobot.teleoperators import make_teleoperator_from_config

robot = make_robot_from_config(robot_cfg)
teleop = make_teleoperator_from_config(teleop_cfg)
robot.connect()
teleop.connect()
with Recorder("data/so101_gsx", task="put the cube in the bowl") as rec:
    control = EpisodeControl(rec, max_episodes=20)
    keys = KeyControl(control).start()
    record_lerobot(
        robot, rec, teleop=teleop, fps=30, episode_time_s=30, reset_time_s=10, control=control
    )
```

It runs LeRobot's record loop: observation, teleop action, `send_action`, one frame per step at
`fps`, then a reset period in which the robot follows the teleoperator without recording. The
dataset uses LeRobot's stream names (`observation.state`, `action`,
`observation.images.<camera>`) with the robot's feature names, so `LeRobotAdapter` and
`gripstream export` treat it like any LeRobot dataset. LeRobot sim robots are reset at the
start of each episode and end it when the simulator does. `policy=` records rollouts of a
policy instead of a teleoperator. `examples/record_lerobot.py` is a command-line version that
takes LeRobot's own `--robot.*` and `--teleop.*` arguments.
