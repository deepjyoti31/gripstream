"""Live checks while recording: frozen cameras, dropped streams, an idle gripper, episode length.

`LiveMonitor` watches every sample a `Recorder` sees (`Recorder.monitor`), whether or not an
episode is open, and keeps a small preview frame per camera. `warnings()` lists what is wrong
right now, each with the time it started, so an operator screen can show it within a poll.

- frozen camera: the camera's frames have been byte-identical (on a sparse grid of pixels) for
  `freeze_s`. Real sensors have noise, so a camera that repeats one frame exactly has stalled;
  a simulator rendering a still scene trips it too.
- dropped stream: a stream that was arriving has been silent for `drop_factor` times its usual
  gap (at least `drop_min_s`) while other streams still arrive. When every stream is silent the
  single warning is `no_data`.
- gripper idle: while an episode records, no column named like a gripper has moved for
  `gripper_idle_s`.
- episode too long: the open episode passed `max_episode_s`. Episode too short: the last episode
  stopped before `min_episode_s` (shown until the next one starts).

Liveness uses the arrival time on this machine's monotonic clock, not the samples' own stamps,
so bag replays with simulated time are judged by when messages actually arrive.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

PREVIEW_MAX = 320  # longest preview side in pixels
PREVIEW_EVERY_S = 0.15  # copy a preview frame at most this often per camera


@dataclass
class LiveChecks:
    """Thresholds for `LiveMonitor`; None turns a check off."""

    freeze_s: float | None = 1.0
    drop_factor: float = 5.0
    drop_min_s: float = 1.0
    gripper_idle_s: float | None = 15.0
    gripper_tol: float = 0.005  # a move is a change of more than this times max(|value|, 1)
    min_episode_s: float | None = None
    max_episode_s: float | None = None


@dataclass
class _StreamState:
    first: float
    last: float
    count: int = 0
    gap: float | None = None  # running estimate of the usual gap between samples
    is_camera: bool = False
    digest: bytes = b""
    changed: float = 0.0  # last time the camera's frame changed
    preview: npt.NDArray[Any] | None = None
    preview_t: float = 0.0
    preview_seq: int = 0


def _is_image(arr: npt.NDArray[Any]) -> bool:
    return arr.ndim == 3 and arr.dtype == np.uint8 and arr.shape[-1] in (1, 3, 4)


def _small(arr: npt.NDArray[Any]) -> npt.NDArray[Any]:
    step = max(1, -(-max(arr.shape[0], arr.shape[1]) // PREVIEW_MAX))
    out = arr[::step, ::step]
    if out.shape[-1] == 4:
        out = out[..., :3]
    return np.ascontiguousarray(out)


class LiveMonitor:
    """Tracks the streams a recorder sees and reports live warnings (thread safe).

    names: column names per low-dim stream (pass the recorder's `names` dict itself, which
        sources fill in as they learn them); columns whose name holds "gripper" are watched
        for the idle check.
    clock: seconds, monotonic (tests pass a fake one).
    """

    def __init__(
        self,
        checks: LiveChecks | None = None,
        names: Mapping[str, list[str]] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.checks = checks or LiveChecks()
        self.names: Mapping[str, list[str]] = names if names is not None else {}
        self.clock = clock
        self._lock = threading.Lock()
        self._streams: dict[str, _StreamState] = {}
        self._grip: dict[tuple[str, int], tuple[float, float]] = {}  # anchor value, moved at
        self._episode_start: float | None = None
        self._short: dict[str, Any] | None = None
        self._since: dict[tuple[str, str], float] = {}  # when each active warning began

    # -- input --------------------------------------------------------------------------------

    def sample(self, stream: str, value: Any, recording: bool) -> None:
        """Note one sample of `stream` (called by the recorder for every sample)."""
        now = self.clock()
        arr = value if isinstance(value, np.ndarray) else np.asarray(value)
        with self._lock:
            s = self._streams.get(stream)
            if s is None:
                s = self._streams[stream] = _StreamState(
                    first=now, last=now, changed=now, is_camera=_is_image(arr)
                )
            else:
                gap = now - s.last
                if gap > 0:
                    s.gap = gap if s.gap is None else 0.9 * s.gap + 0.1 * gap
                s.last = now
            s.count += 1
            if s.is_camera:
                h, w = arr.shape[:2]
                grid = arr[:: max(1, h // 48), :: max(1, w // 64)]
                digest = hashlib.blake2b(grid.tobytes(), digest_size=16).digest()
                if digest != s.digest:
                    s.digest, s.changed = digest, now
                if s.preview is None or now - s.preview_t >= PREVIEW_EVERY_S:
                    s.preview = _small(arr)
                    s.preview_t = now
                    s.preview_seq += 1
            elif recording and self.checks.gripper_idle_s is not None:
                names = self.names.get(stream)
                if names:
                    flat = arr.reshape(-1)
                    for i, n in enumerate(names):
                        if "gripper" not in n.lower() or i >= flat.size:
                            continue
                        v = float(flat[i])
                        key = (stream, i)
                        old = self._grip.get(key)
                        tol = self.checks.gripper_tol * max(abs(v), 1.0)
                        if old is None or abs(v - old[0]) > tol:
                            self._grip[key] = (v, now)

    def episode_started(self) -> None:
        with self._lock:
            self._episode_start = self.clock()
            self._grip.clear()
            self._short = None

    def episode_stopped(self, duration_s: float, index: int | None = None) -> None:
        with self._lock:
            self._episode_start = None
            self._grip.clear()
            lo = self.checks.min_episode_s
            if lo is not None and duration_s < lo:
                self._short = {
                    "check": "episode_too_short",
                    "stream": None,
                    "message": f"episode {index} was {duration_s:.1f} s, under {lo:g} s",
                    "since": self.clock(),
                }

    # -- output -------------------------------------------------------------------------------

    def cameras(self) -> list[str]:
        with self._lock:
            return [n for n, s in self._streams.items() if s.is_camera]

    def preview(self, stream: str) -> tuple[npt.NDArray[Any], int] | None:
        """The newest preview frame of a camera (at most `PREVIEW_MAX` px) and its sequence."""
        with self._lock:
            s = self._streams.get(stream)
            if s is None or s.preview is None:
                return None
            return s.preview, s.preview_seq

    def streams(self) -> dict[str, dict[str, Any]]:
        """Per stream: samples seen, rate (Hz) and seconds since the last sample."""
        now = self.clock()
        with self._lock:
            return {
                n: {
                    "samples": s.count,
                    "rate_hz": round(1.0 / s.gap, 2) if s.gap else None,
                    "age_s": round(now - s.last, 3),
                    "camera": s.is_camera,
                }
                for n, s in self._streams.items()
            }

    def warnings(self) -> list[dict[str, Any]]:
        """What is wrong now: dicts with check, stream, message, for_s (seconds it has lasted)
        and in_episode: whether the open episode has the fault, and not only the time before it
        (a camera that was frozen has sent no frame since the episode started, say)."""
        c = self.checks
        now = self.clock()
        found: list[tuple[str, str | None, str, bool]] = []
        with self._lock:
            start = self._episode_start
            quiet = max(0.5, c.drop_min_s)
            alive = [s for s in self._streams.values() if now - s.last < quiet]
            if self._streams and not alive:
                here = start is not None and now - start >= quiet
                found.append(("no_data", None, "no samples are arriving", here))
            for name, s in (self._streams if alive else {}).items():
                usual = s.gap if s.gap is not None else c.drop_min_s
                silent = now - s.last
                limit = max(c.drop_min_s, c.drop_factor * usual)
                if alive and s.count > 1 and silent > limit:
                    here = start is not None and now - start > limit
                    msg = f"{name}: nothing for {silent:.1f} s"
                    found.append(("dropped_stream", name, msg, here))
                    continue
                if s.is_camera and c.freeze_s is not None and s.count > 1:
                    still = s.last - s.changed  # frames that kept arriving unchanged
                    if still >= c.freeze_s:
                        here = start is not None and s.last > start
                        msg = f"{name}: same frame for {still:.1f} s"
                        found.append(("frozen_camera", name, msg, here))
            if start is not None:
                took = now - start
                if c.max_episode_s is not None and took > c.max_episode_s:
                    found.append(
                        (
                            "episode_too_long",
                            None,
                            f"episode running {took:.0f} s, over {c.max_episode_s:g} s",
                            True,
                        )
                    )
                if c.gripper_idle_s is not None:
                    for (stream, i), (_, moved) in self._grip.items():
                        idle = now - max(moved, start)
                        if idle >= c.gripper_idle_s:
                            col = self.names.get(stream, [str(i)])[i]
                            found.append(
                                (
                                    "gripper_idle",
                                    f"{stream}:{col}",
                                    f"gripper {col} has not moved for {idle:.0f} s",
                                    True,
                                )
                            )
            short = self._short
            active = {(k, s or "") for k, s, _, _ in found}
            for key in list(self._since):
                if key not in active:
                    del self._since[key]
            out = []
            for check, where, msg, here in found:
                began = self._since.setdefault((check, where or ""), now)
                out.append(
                    {
                        "check": check,
                        "stream": where,
                        "message": msg,
                        "for_s": round(now - began, 2),
                        "in_episode": here,
                    }
                )
        if short is not None:
            said = {k: short[k] for k in ("check", "stream", "message")}
            out.append({**said, "for_s": 0.0, "in_episode": False})  # the one before
        return out


def encode_preview(rgb: npt.NDArray[Any]) -> tuple[bytes, str]:
    """A preview frame as JPEG (Pillow or PyAV when installed) or PNG; returns bytes and type."""
    img = rgb if rgb.shape[-1] == 3 else np.repeat(rgb[..., :1], 3, axis=-1)
    try:
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=75)
        return buf.getvalue(), "image/jpeg"
    except ImportError:
        pass
    return _png(img), "image/png"


def _png(rgb: npt.NDArray[Any]) -> bytes:
    import struct
    import zlib

    h, w = rgb.shape[:2]
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, 3))
        + chunk(b"IEND", b"")
    )
