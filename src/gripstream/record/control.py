"""Start and stop episodes from data arrival, timers and terminal keys.

`EpisodeControl` wraps a `Recorder` with the rules a live session needs: start an episode when
data starts flowing (`auto_start`), stop it when data stops (`idle_stop_s`) or after a fixed
length (`max_duration_s`), and finish the session after `max_episodes`. A source calls
`on_data()` for every message and `tick()` a few times a second; people and services call
`start()`, `stop()` and `discard()`.

`KeyControl` reads single keys from a terminal: space or enter starts and stops an episode,
`d` (or backspace) discards the current one, `q` (or escape) ends the session.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

from gripstream.record.recorder import EpisodeInfo, Recorder


class EpisodeControl:
    """Episode start and stop rules around a `Recorder` (thread safe)."""

    def __init__(
        self,
        recorder: Recorder,
        *,
        auto_start: bool = False,
        idle_stop_s: float | None = None,
        max_duration_s: float | None = None,
        max_episodes: int | None = None,
        task: str | None = None,
        clock: Callable[[], float] = time.monotonic,
        start_guard: Callable[[], bool] | None = None,
    ) -> None:
        self.recorder = recorder
        self.start_guard = start_guard  # returns False to refuse a start (e.g. disk low)
        self.refused = 0
        self.operator_app: Any = None  # an OperatorApp takes over commands when set
        self.auto_start = auto_start
        self.idle_stop_s = idle_stop_s
        self.max_duration_s = max_duration_s
        self.max_episodes = max_episodes
        self.task = task
        self.clock = clock
        self.stopped = 0  # episodes stopped (kept), not discarded
        self.quit = threading.Event()
        self._lock = threading.RLock()
        self._last_data: float | None = None
        self._started: float | None = None

    @property
    def done(self) -> bool:
        return self.quit.is_set()

    def touch(self) -> None:
        """Note that data arrived, without starting anything (for the idle limit)."""
        with self._lock:
            self._last_data = self.clock()

    def on_data(self) -> bool:
        """Note that data arrived; starts an episode with `auto_start`. True while recording."""
        with self._lock:
            self._last_data = self.clock()
            if not self.recorder.recording and self.auto_start and not self.done:
                self.start()
            return self.recorder.recording

    def tick(self) -> None:
        """Apply the idle and duration limits; call it a few times a second."""
        with self._lock:
            if not self.recorder.recording:
                return
            now = self.clock()
            idle = self._last_data is not None and self.idle_stop_s is not None
            if idle and now - self._last_data > self.idle_stop_s:  # type: ignore[operator]
                self.stop()
            elif self.max_duration_s is not None and self._started is not None:
                if now - self._started >= self.max_duration_s:
                    self.stop()

    def start(self, task: str | None = None, metadata: dict[str, Any] | None = None) -> int | None:
        with self._lock:
            if self.done:
                return None
            if self.recorder.recording:
                self.stop()
                if self.done:
                    return None
            if self.start_guard is not None and not self.start_guard():
                self.refused += 1
                return None
            self._started = self.clock()
            self._last_data = self._started
            return self.recorder.start_episode(
                task=task if task is not None else self.task, metadata=metadata
            )

    def stop(self) -> EpisodeInfo | None:
        with self._lock:
            info = self.recorder.stop_episode()
            if info is not None and info.status != "discarded":
                self.stopped += 1
                if self.max_episodes is not None and self.stopped >= self.max_episodes:
                    self.quit.set()
            return info

    def toggle(self) -> None:
        with self._lock:
            if self.recorder.recording:
                self.stop()
            else:
                self.start()

    def discard(self) -> EpisodeInfo | None:
        with self._lock:
            return self.recorder.discard_episode()

    def finish(self) -> None:
        self.quit.set()


class KeyControl:
    """Read keys from the terminal in a background thread and drive an `EpisodeControl`."""

    def __init__(self, control: EpisodeControl, stream: Any = None) -> None:
        self.control = control
        self.stream = stream if stream is not None else sys.stdin
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    @staticmethod
    def available(stream: Any = None) -> bool:
        s = stream if stream is not None else sys.stdin
        return bool(hasattr(s, "isatty") and s.isatty() and os.name == "posix")

    def handle(self, key: str) -> None:
        if key in (" ", "\n", "\r"):
            self.control.toggle()
        elif key in ("d", "D", "\x7f", "\b"):
            self.control.discard()
        elif key in ("q", "Q", "\x1b", "\x03"):
            self.control.finish()

    def start(self) -> KeyControl:
        self._thread = threading.Thread(target=self._run, name="gsx-keys", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        import select
        import termios
        import tty

        fd = self.stream.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            while not self._stop.is_set() and not self.control.done:
                ready, _, _ = select.select([fd], [], [], 0.1)
                if ready:
                    self.handle(os.read(fd, 1).decode(errors="ignore"))
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
