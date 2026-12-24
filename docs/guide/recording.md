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
- On a Jetson, `--encoder auto` encodes cameras with the board's NVENC while they record, so
  spill files hold H.264 rather than raw frames; see
  [hardware video](jetson.md#hardware-video-nvenc-and-nvdec).

The first packed episode fixes the dataset's streams. A later episode in which one of them got
no samples (a camera that stopped publishing, say) is not packed: it moves to
`.recording/rejected/` with the reason, and recording carries on. The recorder never deletes what is
there, and later episodes do not reuse its numbers.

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

Depth images (`16UC1`, `mono16`, `32FC1`) become depth streams and `PointCloud2` topics become
point streams, as in `pack`: an `Image` topic is a camera or depth stream depending on the
encoding of its first message, and the `CameraInfo` in an image topic's namespace gives the
stream's intrinsics (the recorder subscribes to it even when `--topic` lists only the images),
for each episode those of the camera it was recorded with.
Point clouds whose size changes need `num_points` in a mapping file, as they do offline.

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
message. `benchmarks/record_ros2_replay.py` runs this check end to end. On two TUM RGB-D bags
(30 s each: 500 Hz IMU, 30 Hz RGB and 32FC1 depth with camera calibration) replayed in real
time on 4 cores, the live dataset had every message (29,228 frames) and the same fingerprint
as the offline pack, with intrinsics and depth units equal; the whole machine (player
included) was about 15% busy and each 30 s episode was packed in about 7 s.

Callbacks only queue the serialized message, and one worker thread decodes and writes it, so a
slow write never holds up DDS. Where the distro has it (Jazzy and later), the C++ events
executor takes the messages, which is several times faster than rclpy's default one.

## Running on the robot: `record --service`

`--service` runs the recorder unattended, for a robot that records whenever someone works
with it and sends the episodes to the lab on its own:

```bash
gripstream record /data/robot_gsx --service --auto-start --idle-stop 5 \
    --upload sftp://lab-server/datasets/robot_gsx --hold-takes --take-budget 20GB \
    --status-port 8765 --gpio-button /sys/class/gpio/gpio17/value
```

- **No keys**: SIGTERM and SIGINT (systemd's stop) stop the open episode, pack it, try a last
  upload for up to 60 s and exit 0. A power cut loses only the open episode: closed episodes
  are on disk and the next start packs them first.
- **Commands** come from the node's `~/start`, `~/stop` and `~/discard` services, text on the
  `~/command` topic (`std_msgs/String`: `start`, `stop`, `toggle`, `discard`, `save`, `drop`),
  `POST /command` on the status page, a button, or Python (`gripstream.record.run_command`).
  `ros2 topic pub --once /gripstream_recorder/command std_msgs/msg/String "{data: save}"`.
- **Buttons**: `--gpio-button` polls a GPIO `value` file (a button to ground with a pull-up
  reads 0 when pressed), `--usb-button /dev/input/eventN` reads a USB button, foot pedal or
  keyboard (`--button-key 57` for space only; the user needs the `input` group). A short
  press starts or stops an episode. Holding it for 2 s saves the newest take when idle, or
  discards the episode being recorded.
- **Unsaved takes** (`--hold-takes`): stopped episodes wait in `.recording/takes/` until
  `save` packs the newest one (or `drop` deletes it). With `--take-budget` the oldest takes go
  once they pass that size, so the robot can record all day and keep only what someone saved.
  Takes survive restarts.
- **Disk**: below `--min-free` (default 2 GB) new episodes are refused, and below half of it
  the open episode is stopped and packed.
- **Status**: with `--status-port`, `http://<robot>:8765/` shows the state with start, stop, discard
  and save buttons, and `GET /status` returns JSON (episode, samples, packing queue, takes, disk,
  encoder, uploads). The node publishes the same JSON on `~/status` once a second. `--status-file`
  writes it to a file. The page listens on 127.0.0.1 unless `--status-host 0.0.0.0`; commands from
  another machine then need `--status-token` (or `GRIPSTREAM_STATUS_TOKEN`) sent as `{"command":
  "save", "token": "..."}`. Without a token, commands are taken from this page and from scripts on
  the robot, not from other web pages open in a browser there.
- **Uploads** (`--upload`, repeatable): a folder or mounted share, `file://`, `sftp://` and other
  fsspec URLs, object storage (`s3://`, `gs://`, `az://`) or a Hub dataset repo
  (`hf://datasets/<owner>/<repo>`, through `gripstream push`). Each shard goes up as
  `<name>.part`, is read back and compared by SHA-256, then renamed; the manifest goes last,
  so a reader of the copy never sees a shard that is not there yet. What is up is recorded in
  `.recording/upload-<hash>.json`, so a restart or a dropped link resumes where it stopped.
  Failures retry after 5 s, doubling up to 5 minutes.

### Teleop operator app

`--operator` serves a page for the person collecting data on the status port (8765 unless
`--status-port`), sized for a phone or tablet as well as a laptop:

```bash
gripstream record /data/robot_gsx --service --operator --prompts prompts.txt \
    --prompt-repeats 5 --reset-time 10 --min-length 3 --max-length 60 \
    --status-host 0.0.0.0 --status-token SECRET
```

Open `http://<robot>:8765/?token=SECRET` and type your name. The page shows:

- the prompt queue: the current task prompt (it becomes the episode's task), the next ones,
  skip, and a box to add a prompt. `--prompts` is a text file, one prompt per line, or JSON
  (`["...", ...]`, `{"prompts": [...], "repeats": N}`, or `[{"task": ..., "repeats": N}]`).
  The queue moves on only when an episode is kept and survives a restart
  (`.recording/prompts.json`). Once every prompt has a kept episode the session ends.
- start, stop, keep and discard (keys on a laptop: space, `k`, `d`). A stopped episode waits
  as an unsaved take until it is kept or discarded; starting the next episode keeps it.
- live camera previews, about 3 frames a second at up to 320 pixels.
- live warnings within a poll (4 a second): a camera that repeats one frame
  (`--freeze-after`, 1 s), a stream that stopped while others still arrive, a gripper column
  that has not moved for `--gripper-idle` seconds while recording, and episodes shorter or
  longer than `--min-length` and `--max-length`. Each kept episode remembers the warnings it
  had.
- a reset countdown after each episode (`--reset-time`); `--auto-next` starts the next episode
  when it ends.
- per-operator stats: kept and discarded episodes, kept time, mean length and episodes with
  warnings.

Who recorded what goes into `operators.json` next to the manifest (see
[format](../FORMAT.md#sidecar-files)), so the stats survive restarts and travel with uploads.
A button or `~/command` "save" keeps the waiting take and "drop" discards it. Simulated scenes
that stand still trip the frozen-camera warning; real cameras have sensor noise.

The same app runs around LeRobot's record loop: `examples/record_lerobot.py --operator-port
8765 --prompts prompts.txt` (`record_lerobot(..., wait_for_start=True)` keeps the robot
following the teleop between episodes and feeds the previews).
`benchmarks/m43_operator_pusht.py` drives it in headless Chromium against the PushT sim, as
two operators on a laptop and a phone (see [benchmarks](../benchmarks.md)).

### Start at boot

`--systemd-unit` prints a unit for the same command:

```bash
gripstream record /data/robot_gsx --auto-start --idle-stop 5 --upload sftp://lab/robot_gsx \
    --ros-python python3 --ros-setup /opt/ros/foxy/setup.bash --unit-user robot \
    --systemd-unit | sudo tee /etc/systemd/system/gripstream-record.service
sudo systemctl enable --now gripstream-record
journalctl -u gripstream-record -f
```

The unit sources the ROS setup file, adds `--service`, restarts the recorder if it exits and
stops it with SIGINT (120 s to finish packing).

### ROS 2 in another Python (JetPack 5)

On JetPack 5, ROS 2 (Foxy or Humble) is built for the system Python 3.8, and gripstream
needs 3.10 or newer, so `import rclpy` fails in gripstream's Python. `--ros-python python3`
runs the ROS node in that Python (`gripstream/record/ros_bridge.py` imports nothing from
gripstream and runs on 3.8), and serialized messages come over a pipe. Decoding and recording
stay in gripstream's process, and the message definitions come from the sourced ROS install
as before. The services and topics are the same.

### Soak check

`benchmarks/record_service_soak.py` replays a bag in a loop through `record --service` for
8 hours, kills the recorder with SIGKILL in the middle of every 25th episode, cuts the upload
link every 10 episodes, and then checks that every episode that was not killed has every
message of the bag, and that every file is upstream with the same hash:

```bash
source /opt/ros/foxy/setup.bash
uv run --no-sync python benchmarks/record_service_soak.py /data/bags/run0 --hours 8
```

For a real power cut, pull the plug during a replay, boot, and run the same command with
`--resume`. For a real network cut, pass `--upload sftp://...` with `--cut-cmd "sudo nmcli
networking off"` and `--restore-cmd "sudo nmcli networking on"`.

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
policy instead of a teleoperator.

`examples/record_lerobot.py` is a command-line version for an SO-101 arm with a leader arm
(`--robot-port`, `--teleop-port`, `--camera front=0`), or for LeRobot's PushT simulation with a
scripted policy (`--sim pusht`), which needs no hardware:

```bash
pip install gym-pusht
python examples/record_lerobot.py data/pusht_live_gsx --sim pusht --episodes 3 \
    --episode-time 10 --reset-time 0
```
