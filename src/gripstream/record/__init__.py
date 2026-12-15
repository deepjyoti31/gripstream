"""Live recording into packed datasets: `Recorder`, ROS 2 topics and LeRobot teleop loops.

- `Recorder` (`recorder.py`): start, add samples, stop; episodes are packed in the background.
- `ros2.py`: `gripstream record`, ROS 2 topics into episodes (needs `rclpy` from a ROS 2 install).
- `lerobot.py`: `record_lerobot`, a teleop loop for LeRobot robots and teleoperators.
- `control.py`: starting and stopping episodes from keys, timers and idle detection.
"""

from __future__ import annotations

from typing import Any

from gripstream.record.recorder import EpisodeInfo, Recorder, infer_kind, load_spilled

__all__ = [
    "EpisodeInfo",
    "Recorder",
    "infer_kind",
    "load_spilled",
]


def __getattr__(name: str) -> Any:  # heavier parts load on first use
    if name in ("RosTopicRecorder", "topic_plans"):
        from gripstream.record import ros2

        return getattr(ros2, name)
    if name in ("record_lerobot", "LeRobotFrames"):
        from gripstream.record import lerobot

        return getattr(lerobot, name)
    if name in ("EpisodeControl", "KeyControl"):
        from gripstream.record import control

        return getattr(control, name)
    raise AttributeError(name)
