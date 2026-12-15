"""Live recording into packed datasets: `Recorder`, ROS 2 topics and LeRobot teleop loops.

- `Recorder` (`recorder.py`): start, add samples, stop; episodes are packed in the background.
- `ros2.py`: `gripstream record`, ROS 2 topics into episodes (`run_ros2` needs `rclpy` from a
  ROS 2 install; `RosTopicRecorder` only needs `rosbags`).
- `lerobot.py`: `record_lerobot`, a teleop or policy loop for LeRobot robots.
- `control.py`: starting and stopping episodes from keys, timers and idle detection.

Nothing here imports ROS, LeRobot or the encoders until it is used.
"""

from __future__ import annotations

from gripstream.record.control import EpisodeControl, KeyControl
from gripstream.record.lerobot import LeRobotFrames, record_lerobot
from gripstream.record.recorder import EpisodeInfo, Recorder, infer_kind, load_spilled
from gripstream.record.ros2 import RosTopicRecorder, run_ros2, topic_plans

__all__ = [
    "EpisodeControl",
    "EpisodeInfo",
    "KeyControl",
    "LeRobotFrames",
    "Recorder",
    "RosTopicRecorder",
    "infer_kind",
    "load_spilled",
    "record_lerobot",
    "run_ros2",
    "topic_plans",
]
