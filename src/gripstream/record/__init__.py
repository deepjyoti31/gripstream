"""Live recording into packed datasets: `Recorder`, ROS 2 topics and LeRobot teleop loops.

- `Recorder` (`recorder.py`): start, add samples, stop; episodes are packed in the background.
- `ros2.py`: `gripstream record`, ROS 2 topics into episodes (`run_ros2` needs `rclpy` from a
  ROS 2 install; `RosTopicRecorder` only needs `rosbags`).
- `lerobot.py`: `record_lerobot`, a teleop or policy loop for LeRobot robots.
- `control.py`: starting and stopping episodes from keys, timers and idle detection.
- `live.py`: `LiveMonitor`, live warnings (frozen camera, dropped stream, idle gripper,
  episode length) and camera previews; `operator.py`: `OperatorApp`, the teleop operator app
  (prompts, keep or discard, per-operator stats in `operators.json`).
- `service.py`: `record --service` on a robot: uploads, buttons, disk guard, status page, and
  the systemd unit; `ros_bridge.py` runs the ROS node in another Python (JetPack 5).

Nothing here imports ROS, LeRobot or the encoders until it is used.
"""

from __future__ import annotations

from gripstream.record.control import EpisodeControl, KeyControl
from gripstream.record.lerobot import LeRobotFrames, record_lerobot
from gripstream.record.live import LiveChecks, LiveMonitor
from gripstream.record.operator import (
    OperatorApp,
    PromptQueue,
    load_prompts,
    operator_stats,
    read_operators,
)
from gripstream.record.recorder import EpisodeInfo, Recorder, infer_kind, load_spilled
from gripstream.record.ros2 import RosTopicRecorder, run_ros2, run_ros_bridge, topic_plans
from gripstream.record.service import (
    Button,
    ButtonPoller,
    DiskGuard,
    InputButton,
    RecordService,
    StatusServer,
    Uploader,
    run_command,
    systemd_unit,
)

__all__ = [
    "Button",
    "ButtonPoller",
    "DiskGuard",
    "EpisodeControl",
    "EpisodeInfo",
    "InputButton",
    "KeyControl",
    "LeRobotFrames",
    "LiveChecks",
    "LiveMonitor",
    "OperatorApp",
    "PromptQueue",
    "RecordService",
    "Recorder",
    "RosTopicRecorder",
    "StatusServer",
    "Uploader",
    "infer_kind",
    "load_prompts",
    "load_spilled",
    "operator_stats",
    "read_operators",
    "record_lerobot",
    "run_command",
    "run_ros2",
    "run_ros_bridge",
    "systemd_unit",
    "topic_plans",
]
