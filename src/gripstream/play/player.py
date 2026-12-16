"""`Player`: publish packed episodes to ROS 2 (`gripstream play`), also from Python tests.

The player reads and serializes messages in this process and streams them, ahead of time,
to a small ROS 2 node (`play_bridge.py`, started with the Python that has `rclpy`), which
publishes each one when the play clock reaches its stamp and publishes `/clock`. Decoding
therefore never delays a message; only the bridge's timing does.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.play.messages import (
    MessageBuilder,
    TopicSpec,
    episode_messages,
    extra_topics,
    plan_topics,
)

HEADER = struct.Struct("<BI")
MSG_HEADER = struct.Struct("<HQ")
KIND_JSON = 1
KIND_MESSAGE = 2


@dataclass
class PlayStats:
    """What a play sent: per episode message counts, and how late messages went out against
    their due time on the play clock (the bridge's own measurement)."""

    episodes: list[int] = field(default_factory=list)
    messages: int = 0
    published: int = 0
    late_ns: list[int] = field(default_factory=list)
    seconds: float = 0.0

    def late_ms(self, q: float) -> float:
        """Percentile `q` (0 to 100) of lateness in milliseconds."""
        if not self.late_ns:
            return 0.0
        return float(np.percentile(np.asarray(self.late_ns, dtype=np.float64), q) / 1e6)

    def summary(self) -> dict[str, Any]:
        return {
            "episodes": self.episodes,
            "messages": self.messages,
            "published": self.published,
            "seconds": round(self.seconds, 3),
            "late_ms_p50": round(self.late_ms(50), 3),
            "late_ms_p99": round(self.late_ms(99), 3),
            "late_ms_max": round(self.late_ms(100), 3),
        }


def find_ros_python(explicit: str | None = None) -> str:
    """The Python to run the bridge with: `explicit`, else this one if it has rclpy, else
    `python3`."""
    if explicit:
        return explicit
    try:
        import importlib.util

        if importlib.util.find_spec("rclpy") is not None:
            return sys.executable
    except (ImportError, ValueError):
        pass
    return shutil.which("python3") or "python3"


class Player:
    """Publish a packed dataset's episodes to ROS 2 topics.

        with Player("pick.gsx", rate=1.0) as p:
            stats = p.play([0, 1])          # blocks until both episodes are out
            p.play([2], wait=False)          # or in the background
            p.pause(); p.resume(); p.set_rate(0.5)
            p.wait()

    dataset: path or URL of a packed dataset (or an open `GsxDataset`).
    streams: only these streams; overrides: per stream topic, type, frame_id, encoding or
        format (see `plan_topics`), or None to leave a stream out.
    rate: play speed (2.0 is twice as fast). clock: publish `/clock` at `clock_hz`.
    gap: seconds of play clock between episodes. delay: seconds between advertising the
        topics and the first message (lets subscribers connect; a recorder needs its discovery
        time). start_ns: play clock time of the first message (default: now), so header
        stamps look like a live recording.
    ros_python: Python with rclpy for the bridge (default: this one if it has rclpy, else
        `python3`). queue_depth: QoS history depth of the publishers (streams faster than
        `queue_depth / 2` Hz keep two seconds of messages).
    """

    def __init__(
        self,
        dataset: Any,
        *,
        streams: Sequence[str] | None = None,
        overrides: Mapping[str, Mapping[str, Any] | None] | None = None,
        rate: float = 1.0,
        clock: bool = True,
        clock_hz: float = 100.0,
        gap: float = 1.0,
        delay: float = 1.0,
        start_ns: int | None = None,
        ros_python: str | None = None,
        node_name: str = "gripstream_player",
        queue_depth: int = 50,
        env: Mapping[str, str] | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> None:
        from gripstream.format import GsxDataset

        self.ds = dataset if isinstance(dataset, GsxDataset) else GsxDataset(dataset)
        self.specs: list[TopicSpec] = plan_topics(self.ds.manifest, streams, overrides)
        if not self.specs:
            raise ValueError("no streams to publish")
        self.extras = extra_topics(self.specs)
        self.rate = float(rate)
        if self.rate <= 0:
            raise ValueError("rate must be positive")
        self.clock_hz = float(clock_hz) if clock else 0.0
        self.gap_ns = int(gap * 1e9)
        self.delay = float(delay)
        self.start_ns = start_ns
        self.ros_python = find_ros_python(ros_python)
        self.node_name = node_name
        self.queue_depth = int(queue_depth)
        self.env = dict(env) if env is not None else None
        self.on_log = on_log or (lambda m: print(m, file=sys.stderr))
        self.builder = MessageBuilder()
        self._proc: subprocess.Popen[bytes] | None = None
        self._write_lock = threading.Lock()
        self._events: list[dict[str, Any]] = []
        self._cond = threading.Condition()
        self._feeder: threading.Thread | None = None
        self._stop = threading.Event()
        self._next_ns: int | None = None  # play clock time of the next episode's start
        self._stats = PlayStats()
        self._error: BaseException | None = None
        self._late_seen = 0

    # -- topics ------------------------------------------------------------------------------

    def topics(self) -> list[tuple[str, str, str | None]]:
        """(topic, message type, stream) for everything this player publishes."""
        out: list[tuple[str, str, str | None]] = [
            (s.topic, s.msgtype, s.stream) for s in self.specs
        ]
        out += [(t, m, None) for t, m in self.extras]
        return out

    def messages(self, pos: int, base_ns: int = 0) -> Iterable[tuple[int, str, str, bytes]]:
        """Episode `pos` as (stamp ns, topic, message type, CDR bytes), without ROS."""
        tops = self.topics()
        for stamp, k, data in episode_messages(self.ds, pos, self.specs, base_ns, self.builder):
            yield stamp, tops[k][0], tops[k][1], data

    # -- bridge ------------------------------------------------------------------------------

    def start(self) -> None:
        """Start the bridge node and advertise the topics (the first `play` does it too)."""
        if self._proc is not None:
            return
        script = Path(__file__).with_name("play_bridge.py")
        env = dict(os.environ if self.env is None else self.env)
        self._proc = subprocess.Popen(
            [self.ros_python, str(script), "--node-name", self.node_name],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )
        threading.Thread(target=self._read_events, name="play-events", daemon=True).start()
        topics = [[t, m, self._depth(stream)] for t, m, stream in self.topics()]
        self._send_json(op="advertise", topics=topics)
        ev = self._wait_event("advertised", 30.0)
        for (t, _, _), got in zip(self.topics(), ev.get("topics", []), strict=False):
            if got is None:
                self.on_log(f"play: {t} is not published (its message type is not installed)")
        self._advertised_at = time.monotonic()

    def _depth(self, stream: str | None) -> int:
        """Publisher history: `queue_depth`, or two seconds of messages for faster streams
        (a reliable publisher overwrites what a busy subscriber has not taken yet)."""
        if stream is None:
            return self.queue_depth
        rate = float(self.ds.manifest["streams"][stream].get("rate_hz") or 0.0)
        return max(self.queue_depth, int(np.ceil(2.0 * rate)))

    def _send(self, kind: int, payload: bytes) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise RuntimeError("the player is not running")
        with self._write_lock:
            try:
                proc.stdin.write(HEADER.pack(kind, len(payload)) + payload)
                proc.stdin.flush()
            except (BrokenPipeError, OSError) as e:
                raise RuntimeError(f"the ROS 2 bridge exited ({proc.poll()})") from e

    def _send_json(self, **obj: Any) -> None:
        self._send(KIND_JSON, json.dumps(obj).encode())

    def _read_events(self) -> None:
        proc = self._proc
        assert proc is not None and proc.stdout is not None
        f = proc.stdout
        while True:
            head = f.read(HEADER.size)
            if len(head) < HEADER.size:
                break
            _, n = HEADER.unpack(head)
            payload = f.read(n)
            try:
                ev = json.loads(payload.decode())
            except ValueError:
                continue
            if ev.get("op") == "log":
                self.on_log(f"play: {ev.get('message')}")
                continue
            with self._cond:
                self._events.append(ev)
                self._cond.notify_all()
        with self._cond:
            self._events.append({"op": "exit", "code": proc.wait()})
            self._cond.notify_all()

    def _wait_event(self, op: str, timeout: float | None) -> dict[str, Any]:
        end = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while True:
                for i, ev in enumerate(self._events):
                    if ev.get("op") == op:
                        return self._events.pop(i)
                    if ev.get("op") == "exit":
                        raise RuntimeError(
                            f"the ROS 2 bridge exited with code {ev.get('code')}; is rclpy "
                            f"importable by {self.ros_python} (source the ROS setup file, or "
                            "pass --ros-python)?"
                        )
                left = None if end is None else end - time.monotonic()
                if left is not None and left <= 0:
                    raise TimeoutError(f"no {op!r} from the ROS 2 bridge")
                self._cond.wait(0.5 if left is None else min(left, 0.5))

    # -- playing -----------------------------------------------------------------------------

    def play(
        self,
        episodes: Sequence[int] | None = None,
        *,
        loop: bool = False,
        wait: bool = True,
        on_episode: Callable[[int], None] | None = None,
    ) -> PlayStats | None:
        """Publish these episodes (positions, default all) in order; `loop` repeats them
        until `stop()`. Returns the stats when `wait`, else returns at once (see `wait()`)."""
        if self._feeder is not None and self._feeder.is_alive():
            raise RuntimeError("already playing; wait() or stop() first")
        n = self.ds.num_episodes
        eps = list(range(n)) if episodes is None else [int(e) for e in episodes]
        bad = [e for e in eps if not 0 <= e < n]
        if bad:
            raise IndexError(f"episodes {bad} out of range (dataset has {n})")
        self.start()
        self._stop.clear()
        self._stats = PlayStats()
        self._error = None
        self._feeder = threading.Thread(
            target=self._feed, args=(eps, loop, on_episode), name="play-feed", daemon=True
        )
        self._feeder.start()
        if wait:
            return self.wait()
        return None

    def _feed(self, eps: list[int], loop: bool, on_episode: Callable[[int], None] | None) -> None:
        t0 = time.monotonic()
        try:
            first = True
            while not self._stop.is_set():
                for pos in eps:
                    if self._stop.is_set():
                        break
                    if self._next_ns is None:
                        self._next_ns = (
                            self.start_ns if self.start_ns is not None else time.time_ns()
                        )
                    base = self._next_ns
                    last = base
                    for stamp, k, data in episode_messages(
                        self.ds, pos, self.specs, base, self.builder
                    ):
                        if first:
                            lead = max(0.0, self.delay - (time.monotonic() - self._advertised_at))
                            self._send_json(
                                op="start",
                                sim_ns=int(stamp),
                                lead=lead,
                                rate=self.rate,
                                clock_hz=self.clock_hz,
                            )
                            first = False
                        if self._stop.is_set():
                            break
                        self._send(KIND_MESSAGE, MSG_HEADER.pack(k, int(stamp)) + data)
                        self._stats.messages += 1
                        last = max(last, int(stamp))
                    self._stats.episodes.append(pos)
                    self._next_ns = last + self.gap_ns
                    if on_episode is not None:
                        on_episode(pos)
                if not loop:
                    break
            self._send_json(op="end")
            done = self._wait_event("done", None)
            late = list(done.get("late_ns", []))
            self._stats.published = int(done.get("published", 0))
            self._stats.late_ns = late[self._late_seen :] if len(late) > self._late_seen else late
            self._late_seen = len(late)
        except BaseException as e:  # noqa: BLE001  reported by wait()
            self._error = e
        self._stats.seconds = time.monotonic() - t0

    def wait(self, timeout: float | None = None) -> PlayStats:
        """Block until the current play is published; re-raises its error."""
        if self._feeder is not None:
            self._feeder.join(timeout)
            if self._feeder.is_alive():
                raise TimeoutError("still playing")
        if self._error is not None:
            raise self._error
        return self._stats

    def stop(self) -> None:
        """Stop feeding new messages (those already queued in the bridge still go out)."""
        self._stop.set()

    def pause(self) -> None:
        self._send_json(op="pause")

    def resume(self) -> None:
        self._send_json(op="resume")

    def set_rate(self, rate: float) -> None:
        if rate <= 0:
            raise ValueError("rate must be positive")
        self.rate = float(rate)
        self._send_json(op="rate", rate=self.rate)

    def close(self) -> None:
        """Stop and shut the bridge node down."""
        self._stop.set()
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            with self._write_lock:
                if proc.stdin is not None:
                    payload = json.dumps({"op": "quit"}).encode()
                    proc.stdin.write(HEADER.pack(KIND_JSON, len(payload)) + payload)
                    proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(5)

    def __enter__(self) -> Player:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
