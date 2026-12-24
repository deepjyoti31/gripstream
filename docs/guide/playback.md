# Play to ROS 2

`gripstream play` publishes a packed dataset's episodes to ROS 2 topics, on time, the way
`ros2 bag play` replays a bag: to test a policy node against recorded data, feed a
perception stack, or check that a robot setup still sees what it used to (hardware in the
loop).

```bash
source /opt/ros/jazzy/setup.bash
gripstream play pick.gsx                       # every episode, once, at 1x, with /clock
gripstream play pick.gsx -e 3-5 --rate 0.5 --loop
gripstream play pick.gsx --list                # topics and types, publishes nothing
```

## Topics and message types

Streams packed from a ROS recording go back to the topic and message type they came from:
`gripstream pack` keeps each stream's origin in the manifest (`"ros"`: topic, type, frame id,
image encoding or compressed format, joint names, and the sizes of the message's arrays).

| Stream | Published as |
|---|---|
| camera | `sensor_msgs/Image` in its original encoding (rgb8, bgr8, mono8), or `CompressedImage` as PNG (lossless, so a recorder decodes the stored frames) |
| depth | `Image`: `16UC1` for 16-bit millimetres, else `32FC1` in metres (NaN where nothing was measured); depth packed from ROS messages with the values it came in with; plus `CameraInfo` on `<namespace>/camera_info` with the episode's intrinsics, if it has any |
| points | `PointCloud2` with x, y, z (float32) and packed `rgb` when the cloud has colour |
| JointState streams | one `JointState` per message, with position, velocity and effort from their streams and the original joint names |
| wrench | `WrenchStamped` (or `Wrench`) |
| tactile | `Image` |
| audio | `audio_common_msgs/AudioDataStamped` in 0.1 s blocks of S16LE PCM, plus `AudioInfo` |
| anything else | its original type, filled from the stored vector in field order (`Imu`, `Odometry`, `TwistStamped`, `Float64MultiArray`, ...) |

Streams from other sources (LeRobot, HDF5, RLDS, Zarr) get a topic by kind:
`observation.images.X` on `/X/image_raw`, `observation.depth.X` on `/X/depth/image_raw`,
`observation.points.X` on `/X/points`, `observation.wrench.X` on `/X/wrench`,
`observation.state` on `/joint_states` (JointState) and other streams on their name as a
path as `Float64MultiArray` (`action` on `/action`). Change any of them with a JSON file:

```json
{"action": {"topic": "/arm/command", "type": "std_msgs/Float32MultiArray"},
 "observation.images.wrist": {"topic": "/wrist/image_raw", "frame_id": "wrist_cam"},
 "next.reward": null}
```

```bash
gripstream play pick.gsx --topics topics.json
```

## Time

Header stamps run on the play clock: the first message of a play is stamped with the wall
time it goes out, the rest keep their spacing from the dataset, and `/clock` (100 Hz by
default, `--no-clock` to leave it out) publishes the same clock, so nodes with
`use_sim_time` follow the play, pauses and rate included. Episodes follow each other
`--gap` seconds apart on the play clock.

Messages are read and serialized ahead of time and streamed to a small ROS 2 node that owns
the timing: it sleeps until shortly before a message is due, waits out the last 0.2 ms and
publishes. Decoding never delays a message. On a 4-core machine, playing the TUM RGB-D bags
(640x480 colour and depth at 30 Hz, IMU at about 480 Hz) at 1x while `gripstream record`
recorded them, messages went out a median 0.12 ms and at the 99th percentile 2.0 ms after
their due time (see [benchmarks](../benchmarks.md#play-to-ros-2-m47)). Fast streams get a
publisher history of two seconds of messages, so a briefly busy subscriber loses nothing.

## Recording a play

`gripstream record --use-sim-time` turns a play back into a dataset. When the dataset came
from ROS and the cameras are stored losslessly (`--codec ffv1` for both `pack` and
`record`), the recording has the same fingerprint as the dataset played:

```bash
gripstream play pick.gsx --delay 10 --gap 10 &
gripstream record again.gsx --use-sim-time --auto-start --idle-stop 3 --codec ffv1
gripstream diff pick.gsx again.gsx
```

Messages without a header (`Float64MultiArray`) are stamped by the recorder with its clock
when they arrive, so they come back within a millisecond or two rather than bit-exact.

## Python API for hardware-in-the-loop tests

```python
from gripstream.play import Player

with Player("pick.gsx", rate=1.0, delay=2.0) as player:
    stats = player.play([0])  # blocks until episode 0 is out
    assert stats.late_ms(99) < 5
    player.play([1, 2], wait=False)  # in the background
    ...  # check what the robot or node did
    player.pause()
    player.resume()
    player.set_rate(2.0)
    player.wait()
```

`Player.messages(pos)` yields an episode's messages (stamp, topic, type, CDR bytes) without
ROS, for unit tests or to write them into a bag with `rosbags`.

The ROS 2 node runs under the Python that has `rclpy`: this one if it has it, else
`python3`, or `--ros-python` (`python3.12` on Jazzy when gripstream runs on another Python;
`python3` on a Jetson with JetPack 5, as for `gripstream record`).
