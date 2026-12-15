"""Record LeRobot teleoperation straight into a packed dataset.

    from gripstream.record import Recorder, record_lerobot

    robot = make_robot_from_config(...)       # any lerobot.robots.Robot, connected
    teleop = make_teleoperator_from_config(...)
    with Recorder("data/so101_gsx", task="pick up the cube") as rec:
        record_lerobot(robot, rec, teleop=teleop, fps=30, episode_time_s=30, num_episodes=20)

Streams use LeRobot's names, so `gripstream export` and `LeRobotAdapter` see what LeRobot's
own recorder would write: `observation.state` (every scalar observation feature, in the
robot's order, with names), `action` (the teleoperator's action, with the robot's action
feature names) and `observation.images.<camera>` for each camera. Each step is stamped with the
time the observation was read.

Between episodes the robot keeps following the teleoperator for `reset_time_s` without
recording, as in `lerobot-record`. Robots with LeRobot's episode hooks (sim robots) are reset
with `start_episode()` before each episode, and an episode ends when `episode_ended` is set.
With an `EpisodeControl` (for example driven by `KeyControl`), space ends an episode early or
starts the next one during the reset, `d` discards the current episode and records it again,
and `q` ends the session.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from gripstream.record.control import EpisodeControl
from gripstream.record.recorder import Recorder


class LeRobotFrames:
    """Maps a LeRobot robot's observation and action dicts to gripstream streams."""

    def __init__(self, robot: Any) -> None:
        obs = dict(robot.observation_features)
        self.state_names = [k for k, v in obs.items() if not isinstance(v, tuple)]
        self.cameras = [k for k, v in obs.items() if isinstance(v, tuple)]
        self.action_names = list(dict(robot.action_features))

    @property
    def names(self) -> dict[str, list[str]]:
        out = {"action": self.action_names}
        if self.state_names:
            out["observation.state"] = self.state_names
        return out

    def frame(self, observation: Mapping[str, Any], action: Mapping[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.state_names:
            out["observation.state"] = np.array(
                [float(observation[k]) for k in self.state_names], dtype=np.float32
            )
        out["action"] = np.array([float(action[k]) for k in self.action_names], dtype=np.float32)
        for cam in self.cameras:
            out[f"observation.images.{cam}"] = np.asarray(observation[cam], dtype=np.uint8)
        return out


def _sleep_until(t: float) -> None:
    while True:
        left = t - time.perf_counter()
        if left <= 0:
            return
        time.sleep(left - 0.002 if left > 0.004 else 0)  # sleep, then spin the last ms


def record_lerobot(
    robot: Any,
    recorder: Recorder,
    *,
    teleop: Any = None,
    policy: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    fps: float = 30.0,
    episode_time_s: float = 60.0,
    reset_time_s: float = 10.0,
    num_episodes: int = 1,
    task: str | None = None,
    control: EpisodeControl | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run a LeRobot-style record loop; returns timing stats.

    teleop: a LeRobot teleoperator (`get_action()`), or `policy`: a function from observation
        to action dict (for recording policy rollouts). One of them is needed.
    control: episode rules and key handling; one with `max_episodes=num_episodes` is made if
        not given.
    Every step reads the observation, gets the action, sends it to the robot and adds one frame;
    steps that overrun 1/fps are counted as `late_steps`.
    """
    if teleop is None and policy is None:
        raise ValueError("record_lerobot needs a teleop or a policy")
    frames = LeRobotFrames(robot)
    for k, v in frames.names.items():
        recorder.names.setdefault(k, v)
    control = control or EpisodeControl(recorder, max_episodes=num_episodes, task=task)
    if control.max_episodes is None:
        control.max_episodes = num_episodes
    if control.task is None:
        control.task = task
    period = 1.0 / fps
    stats = {"steps": 0, "late_steps": 0, "episodes": 0, "max_step_ms": 0.0}

    def act(obs: Mapping[str, Any]) -> Mapping[str, Any]:
        action = teleop.get_action() if teleop is not None else policy(obs)  # type: ignore[misc]
        robot.send_action(action)
        return action

    def run(seconds: float, record: bool) -> None:
        start = time.perf_counter()
        nxt = start
        while not control.done and time.perf_counter() - start < seconds:
            if record and not recorder.recording:  # stopped or discarded by a key
                return
            if record and getattr(robot, "episode_ended", False):  # a sim robot's episode ended
                return
            if not record and recorder.recording:  # started early during the reset
                return
            t0 = time.perf_counter()
            t_ns = time.perf_counter_ns()
            obs = robot.get_observation()
            action = act(obs)
            if record:
                recorder.add_frame(frames.frame(obs, action), t_ns=t_ns)
                stats["steps"] += 1
                took = (time.perf_counter() - t0) * 1000
                stats["max_step_ms"] = max(stats["max_step_ms"], round(took, 2))
                if took > period * 1000:
                    stats["late_steps"] += 1
            nxt += period
            if nxt < time.perf_counter():  # fell behind: do not try to catch up
                nxt = time.perf_counter()
            _sleep_until(nxt)

    while not control.done:
        if not recorder.recording:
            if callable(getattr(robot, "start_episode", None)):  # LeRobot sim robots reset here
                robot.start_episode()
            idx = control.start()
            if idx is None:
                break
            log(f"recording episode {idx}")
        run(episode_time_s, record=True)
        if recorder.recording:
            control.stop()
        if control.done:
            break
        if reset_time_s > 0:
            log(f"reset for {reset_time_s:.0f} s (space starts the next episode)")
            run(reset_time_s, record=False)
    stats["episodes"] = control.stopped
    return stats
