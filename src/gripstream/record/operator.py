"""The teleop operator app: prompts, previews, keep or discard, live warnings, operator stats.

`OperatorApp` sits on a `Recorder` and its `EpisodeControl` and is served by the status
server of `record --service` (`--operator`), or by any script that runs `StatusServer` with
it (see `examples/record_lerobot.py --operator-port`). The page at `/` works on a phone,
tablet or laptop:

- a queue of task prompts (`PromptQueue`); the current one becomes the episode's task, and the
  queue moves on only when an episode for it is kept
- live camera previews (`GET /preview/<stream>`)
- start, stop, keep and discard: a stopped episode waits as an unsaved take until the operator
  keeps or discards it (starting the next episode keeps it)
- warnings from `LiveMonitor` (frozen camera, dropped stream, gripper idle, episode too short
  or too long), also remembered per episode
- a reset countdown after each episode (`reset_s`; with `auto_next` the next episode starts
  when it ends)
- per-operator stats, from `operators.json` next to the manifest

`operators.json` (a sidecar, keyed by manifest position like the others):

    {"version": 1,
     "episodes": {"<position>": {"index", "operator", "task", "duration_s", "warnings",
                                 "recorded_at"}},
     "discarded": [{"index", "operator", "task", "duration_s", "warnings", "at"}],
     "failed": [{"index", "operator", "task", "status", "error", "at"}]}
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gripstream.record.control import EpisodeControl
from gripstream.record.live import LiveMonitor
from gripstream.record.recorder import EpisodeInfo, Recorder

OPERATORS_FILE = "operators.json"
OPERATOR_COMMANDS = ("start", "stop", "toggle", "keep", "discard", "skip", "add", "operator")


def load_prompts(path: str | Path) -> list[tuple[str, int]]:
    """Read prompts: a text file (one per line, `#` comments) or JSON.

    JSON forms: `["task", ...]`, `{"prompts": [...], "repeats": N}`, or a list of
    `{"task": str, "repeats": N}`. Returns (task, repeats) pairs.
    """
    p = Path(path)
    text = p.read_text()
    if p.suffix.lower() != ".json":
        rows = [ln.strip() for ln in text.splitlines()]
        return [(r, 1) for r in rows if r and not r.startswith("#")]
    data = json.loads(text)
    repeats = 1
    if isinstance(data, dict):
        repeats = int(data.get("repeats", 1))
        data = data.get("prompts", [])
    out: list[tuple[str, int]] = []
    for item in data:
        if isinstance(item, str):
            out.append((item, repeats))
        else:
            out.append((str(item["task"]), int(item.get("repeats", repeats))))
    return out


class PromptQueue:
    """Task prompts in order; each repeated `repeats` times. Kept in `state_path` if given.

    `current` is the prompt to record next; `advance()` (an episode was kept) and `skip()` move
    on, and `add()` appends a prompt at the end.
    """

    def __init__(
        self,
        prompts: list[tuple[str, int]] | list[str] | None = None,
        state_path: str | Path | None = None,
    ) -> None:
        self.state_path = Path(state_path) if state_path else None
        slots: list[str] = []
        for p in prompts or []:
            task, n = (p, 1) if isinstance(p, str) else p
            slots += [task] * max(1, int(n))
        self.slots = slots
        self.pos = 0
        self.kept = 0
        self.skipped = 0
        if self.state_path is not None and self.state_path.exists():
            try:
                st = json.loads(self.state_path.read_text())
            except ValueError:
                st = {}
            old = st.get("slots") or []
            if old and old[: len(slots)] == slots:  # same prompts, maybe with some added
                self.slots = [str(x) for x in old]
                self.pos = int(st.get("pos", 0))
                self.kept = int(st.get("kept", 0))
                self.skipped = int(st.get("skipped", 0))

    @property
    def active(self) -> bool:
        return bool(self.slots)

    @property
    def done(self) -> bool:
        return self.active and self.pos >= len(self.slots)

    @property
    def current(self) -> str | None:
        return self.slots[self.pos] if self.pos < len(self.slots) else None

    def advance(self) -> None:
        if self.pos < len(self.slots):
            self.pos += 1
            self.kept += 1
            self._save()

    def skip(self) -> None:
        if self.pos < len(self.slots):
            self.pos += 1
            self.skipped += 1
            self._save()

    def add(self, task: str, repeats: int = 1) -> None:
        task = task.strip()
        if task:
            self.slots += [task] * max(1, repeats)
            self._save()

    def info(self) -> dict[str, Any]:
        return {
            "current": self.current,
            "position": min(self.pos + 1, len(self.slots)),
            "total": len(self.slots),
            "next": self.slots[self.pos + 1 : self.pos + 4],
            "kept": self.kept,
            "skipped": self.skipped,
            "done": self.done,
        }

    def _save(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {"slots": self.slots, "pos": self.pos, "kept": self.kept, "skipped": self.skipped}
            )
        )
        os.replace(tmp, self.state_path)


def operator_stats(log: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per operator from an `operators.json` dict: kept, kept_s, mean_s, discarded, failed,
    with_warnings (kept episodes that had a live warning) and keep_rate."""
    out: dict[str, dict[str, Any]] = {}

    def row(name: str | None) -> dict[str, Any]:
        return out.setdefault(
            name or "unnamed",
            {
                "kept": 0,
                "kept_s": 0.0,
                "discarded": 0,
                "discarded_s": 0.0,
                "failed": 0,
                "with_warnings": 0,
            },
        )

    for e in log.get("episodes", {}).values():
        r = row(e.get("operator"))
        r["kept"] += 1
        r["kept_s"] += float(e.get("duration_s") or 0.0)
        r["with_warnings"] += 1 if e.get("warnings") else 0
    for e in log.get("discarded", []):
        r = row(e.get("operator"))
        r["discarded"] += 1
        r["discarded_s"] += float(e.get("duration_s") or 0.0)
    for e in log.get("failed", []):
        row(e.get("operator"))["failed"] += 1
    for r in out.values():
        r["kept_s"] = round(r["kept_s"], 3)
        r["discarded_s"] = round(r["discarded_s"], 3)
        r["mean_s"] = round(r["kept_s"] / r["kept"], 3) if r["kept"] else None
        done = r["kept"] + r["discarded"]
        r["keep_rate"] = round(r["kept"] / done, 3) if done else None
    return dict(sorted(out.items()))


def read_operators(root: str | Path) -> dict[str, Any]:
    """`operators.json` of a dataset (an empty log if there is none)."""
    p = Path(root) / OPERATORS_FILE
    if p.exists():
        try:
            data = json.loads(p.read_text())
            data.setdefault("episodes", {})
            data.setdefault("discarded", [])
            data.setdefault("failed", [])
            return dict(data)
        except ValueError:
            pass
    return {"version": 1, "episodes": {}, "discarded": [], "failed": []}


class OperatorApp:
    """Operator workflow around a recorder: see the module docstring.

    prompts: a `PromptQueue` (or None: episodes use the control's task).
    reset_s: reset countdown after each episode, in seconds.
    auto_next: start the next episode when the countdown ends (keeping a waiting take).
    finish_when_done: end the session once every prompt has a kept episode.
    """

    def __init__(
        self,
        recorder: Recorder,
        control: EpisodeControl,
        *,
        monitor: LiveMonitor | None = None,
        prompts: PromptQueue | None = None,
        reset_s: float = 0.0,
        auto_next: bool = False,
        finish_when_done: bool = True,
        operator: str | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.recorder = recorder
        self.control = control
        self.monitor = monitor or LiveMonitor(names=recorder.names)
        if not self.monitor.names:
            self.monitor.names = recorder.names
        recorder.monitor = self.monitor
        recorder.hold_takes = True  # a stopped episode waits for keep or discard
        control.operator_app = self
        self.prompts = prompts or PromptQueue(
            state_path=recorder.spill / "prompts.json" if prompts is None else None
        )
        self.reset_s = float(reset_s)
        self.auto_next = auto_next
        self.finish_when_done = finish_when_done
        self.operator = operator
        self.clock = clock
        self.log = read_operators(recorder.out)
        self._lock = threading.RLock()
        self._events: queue.SimpleQueue[EpisodeInfo] = queue.SimpleQueue()
        self._episodes: dict[int, dict[str, Any]] = {}  # recorded this session, by index
        self._pending: int | None = None  # take waiting for keep or discard
        self._reset_until: float | None = None
        self._dirty = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        prev = recorder.on_event

        def on_event(info: EpisodeInfo) -> None:
            if info.status in ("packed", "rejected", "failed"):
                # from the packing thread, which holds no recorder lock: log it now, so the
                # log is complete once the recorder closes
                with self._lock:
                    self._drain()
                    self._on_event(info)
                    self._write_log_if_dirty()
            else:  # may come with the recorder's locks held: handled by the app's thread
                self._events.put(info)
            if prev is not None:
                prev(info)

        recorder.on_event = on_event
        self._load_takes()

    def _load_takes(self) -> None:
        """Takes left unsaved by an earlier run wait for a decision again (newest first)."""
        takes = self.recorder.takes()
        if takes:
            t = takes[-1]
            self._pending = int(t["index"])
            self._episodes[self._pending] = {
                "operator": None,
                "task": t.get("task"),
                "warnings": set(),
                "duration_s": None,
            }

    # -- lifecycle ----------------------------------------------------------------------------

    def start(self) -> OperatorApp:
        self._thread = threading.Thread(target=self._loop, name="gsx-operator", daemon=True)
        self._thread.start()
        return self

    def close(self, keep_pending: bool = True) -> None:
        """Stop the app; a take still waiting for a decision is kept (or dropped). Call it
        before closing the recorder."""
        if self._stop.is_set():
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2)
        with self._lock:
            self._drain()
            if self.recorder.recording:
                self.control.stop()
                self._drain()
            if self._pending is not None:
                if keep_pending:
                    self._keep()
                else:
                    self._discard_take()
            self._drain()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception:  # noqa: BLE001, S110
                pass  # the app must never stop the recorder
            self._stop.wait(0.2)

    def tick(self) -> None:
        """Collect warnings, run the countdown and the session end (5 times a second)."""
        with self._lock:
            self._drain()
            self._note_warnings()
            now = self.clock()
            if self._reset_until is not None and now >= self._reset_until:
                self._reset_until = None
                if self.auto_next and not self.recorder.recording and not self.prompts.done:
                    self._start(None)
            if (
                self.finish_when_done
                and self.prompts.done
                and not self.recorder.recording
                and self._pending is None
                and not self.control.done
            ):
                self.control.finish()
            self._write_log_if_dirty()

    # -- commands -----------------------------------------------------------------------------

    def command(self, body: dict[str, Any]) -> dict[str, Any]:
        """Run one command: {"command": ..., "operator": name, "text": prompt to add}."""
        cmd = str(body.get("command", "")).strip().lower()
        who = body.get("operator")
        with self._lock:
            self._drain()
            if isinstance(who, str) and who.strip():
                self.operator = who.strip()[:64]
            if cmd == "operator":
                return {"ok": bool(self.operator), "message": f"operator {self.operator}"}
            if cmd == "toggle":
                cmd = "stop" if self.recorder.recording else "start"
            if cmd == "start":
                if self.control.done:
                    return {"ok": False, "message": "the session has ended"}
                if self.prompts.done:
                    return {"ok": False, "message": "every prompt is recorded"}
                idx = self._start(who)
                if idx is None:
                    return {"ok": False, "message": "could not start (disk low?)"}
                return {"ok": True, "message": f"episode {idx} started"}
            if cmd == "stop":
                if not self.recorder.recording:
                    return {"ok": False, "message": "not recording"}
                info = self.control.stop()
                self._drain()
                if info is not None and info.status == "discarded":
                    return {"ok": False, "message": f"episode {info.index}: no samples"}
                return {"ok": True, "message": "stopped: keep or discard"}
            if cmd == "keep":
                if self.recorder.recording:
                    self.control.stop()
                    self._drain()
                if self._pending is None:
                    return {"ok": False, "message": "nothing to keep"}
                idx = self._keep()
                return {"ok": True, "message": f"episode {idx} kept"}
            if cmd == "discard":
                if self.recorder.recording:
                    info = self.control.discard()
                    self._drain()
                    return {"ok": info is not None, "message": "episode discarded"}
                if self._pending is None:
                    return {"ok": False, "message": "nothing to discard"}
                idx = self._discard_take()
                return {"ok": True, "message": f"episode {idx} discarded"}
            if cmd == "skip":
                if self.recorder.recording:
                    return {"ok": False, "message": "stop the episode first"}
                self.prompts.skip()
                return {"ok": True, "message": "prompt skipped"}
            if cmd == "add":
                text = str(body.get("text", "")).strip()
                if not text:
                    return {"ok": False, "message": "no prompt text"}
                self.prompts.add(text[:500])
                return {"ok": True, "message": "prompt added"}
        return {"ok": False, "message": f"unknown command {cmd!r}"}

    def _start(self, who: Any) -> int | None:
        if self._pending is not None:
            self._keep()
        task = self.prompts.current
        operator = self.operator
        meta = {"operator": operator} if operator else None
        idx = self.control.start(task=task, metadata=meta)
        if idx is not None:
            self._reset_until = None
            self._episodes[idx] = {
                "operator": operator,
                "task": task if task is not None else self.control.task,
                "warnings": set(),
                "duration_s": None,
            }
        return idx

    def _keep(self) -> int | None:
        idx = self._pending
        if idx is None:
            return None
        info = self.recorder.save_take(idx)
        self._pending = None
        if info is not None:
            ep = self._episodes.setdefault(idx, {"warnings": set()})
            ep["kept"] = True
            if self.prompts.current is not None and ep.get("task") == self.prompts.current:
                self.prompts.advance()
        return idx

    def _discard_take(self) -> int | None:
        idx = self._pending
        if idx is None:
            return None
        self.recorder.drop_take(idx)
        self._pending = None
        self._drain()
        return idx

    # -- events -------------------------------------------------------------------------------

    def _drain(self) -> None:
        while True:
            try:
                info = self._events.get_nowait()
            except queue.Empty:
                return
            self._on_event(info)

    def _on_event(self, info: EpisodeInfo) -> None:
        ep = self._episodes.get(info.index)
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        if info.status == "held":
            if ep is not None:
                ep["duration_s"] = info.duration_s
                lo = self.monitor.checks.min_episode_s
                if lo is not None and info.duration_s < lo:
                    ep["warnings"].add("episode_too_short")
            self._pending = info.index
            if self.reset_s > 0:
                self._reset_until = self.clock() + self.reset_s
        elif info.status in ("discarded", "evicted"):
            if ep is None or ep.get("logged"):
                return
            if info.status == "discarded" and info.duration_s:
                ep["duration_s"] = info.duration_s
            if self._pending == info.index:
                self._pending = None
            if info.error == "no samples":
                ep["logged"] = True
                return
            if self.reset_s > 0 and self._reset_until is None and not self.recorder.recording:
                self._reset_until = self.clock() + self.reset_s
            self.log["discarded"].append(
                {
                    "index": info.index,
                    "operator": ep.get("operator"),
                    "task": ep.get("task"),
                    "duration_s": round(float(ep.get("duration_s") or 0.0), 3),
                    "warnings": sorted(ep.get("warnings") or ()),
                    "at": now_iso,
                }
            )
            ep["logged"] = True
            self._dirty = True
        elif info.status == "packed" and info.position is not None:
            ep = ep or {}
            self.log["episodes"][str(info.position)] = {
                "index": info.index,
                "operator": ep.get("operator"),
                "task": info.task,
                "duration_s": round(float(info.duration_s), 6),
                "warnings": sorted(ep.get("warnings") or ()),
                "recorded_at": now_iso,
            }
            ep["logged"] = True
            self._dirty = True
        elif info.status in ("rejected", "failed"):
            ep = ep or {}
            self.log["failed"].append(
                {
                    "index": info.index,
                    "operator": ep.get("operator"),
                    "task": info.task,
                    "status": info.status,
                    "error": info.error,
                    "at": now_iso,
                }
            )
            self._dirty = True

    def _write_log_if_dirty(self) -> None:
        if not self._dirty:
            return
        self._dirty = False
        path = self.recorder.out / OPERATORS_FILE
        tmp = self.recorder.out / (OPERATORS_FILE + ".tmp")
        tmp.write_text(json.dumps(self.log, indent=1))
        os.replace(tmp, path)

    def _note_warnings(self) -> list[dict[str, Any]]:
        warns = self.monitor.warnings()
        idx = self.recorder.episode_index
        if idx is not None and idx in self._episodes:
            self._episodes[idx]["warnings"].update(w["check"] for w in warns if w["in_episode"])
        return warns

    # -- status -------------------------------------------------------------------------------

    def state(self) -> str:
        if self.control.done:
            return "done"
        if self.recorder.recording:
            return "recording"
        if self._pending is not None:
            return "review"
        if self.prompts.done:
            return "done"
        if self._reset_until is not None:
            return "reset"
        return "idle"

    def status(self) -> dict[str, Any]:
        with self._lock:
            self._drain()
            warns = self._note_warnings()
            self._write_log_if_dirty()
            now = self.clock()
            pending = None
            if self._pending is not None:
                ep = self._episodes.get(self._pending, {})
                pending = {
                    "index": self._pending,
                    "task": ep.get("task"),
                    "operator": ep.get("operator"),
                    "duration_s": ep.get("duration_s"),
                    "warnings": sorted(ep.get("warnings") or ()),
                }
            idx = self.recorder.episode_index
            current = None
            if idx is not None:
                ep = self._episodes.get(idx, {})
                current = {"index": idx, "task": ep.get("task"), "operator": ep.get("operator")}
            recent = [
                {"position": int(p), **{k: v for k, v in e.items() if k != "recorded_at"}}
                for p, e in sorted(self.log["episodes"].items(), key=lambda kv: -int(kv[0]))[:8]
            ]
            return {
                "state": self.state(),
                "operator": self.operator,
                "prompt": self.prompts.info() if self.prompts.active else None,
                "current": current,
                "pending_take": pending,
                "reset_left_s": (
                    round(max(0.0, self._reset_until - now), 1)
                    if self._reset_until is not None
                    else None
                ),
                "warnings": warns,
                "cameras": self.monitor.cameras(),
                "streams": self.monitor.streams(),
                "stats": operator_stats(self.log),
                "recent": recent,
                "discarded": len(self.log["discarded"]),
            }


def operator_page() -> bytes:
    """The operator app's HTML page."""
    return (Path(__file__).parent / "static" / "operator.html").read_bytes()
