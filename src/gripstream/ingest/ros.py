"""ROS reader: ROS1 `.bag`, ROS2 `.mcap` and `.db3` files, and rosbag2 folders.

One recording is one episode. A folder of recordings is read as one episode per recording.
Built on `rosbags` (pure Python), so no ROS install is needed; message definitions come from
the recording when it embeds them, and from the ROS2 Humble type store otherwise.

Without a topic mapping every topic with a supported message type becomes a stream:

- `sensor_msgs/Image` and `sensor_msgs/CompressedImage`: camera streams.
- `sensor_msgs/JointState`: `position` (plus `velocity` and `effort` when present).
- Any other message whose numeric fields have a fixed size (poses, twists, wrenches,
  `Float64MultiArray`, ...): one flat float vector per message.

Stream timestamps are `header.stamp` when the message has a non-zero one, otherwise the
recording time, in seconds from the earliest message of the episode.
"""

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from gripstream.ingest.base import Reader
from gripstream.schema import Episode, Stream, StreamKind

_IMAGE_TYPES = {"sensor_msgs/msg/Image", "sensor_msgs/Image"}
_COMPRESSED_TYPES = {"sensor_msgs/msg/CompressedImage", "sensor_msgs/CompressedImage"}
_JOINT_TYPES = {"sensor_msgs/msg/JointState", "sensor_msgs/JointState"}
# never streamed by default: variable-sized, static or log data
_SKIP_TYPES = {
    "sensor_msgs/msg/PointCloud2",
    "sensor_msgs/msg/CameraInfo",
    "tf2_msgs/msg/TFMessage",
    "tf/msg/tfMessage",
    "visualization_msgs/msg/Marker",
    "visualization_msgs/msg/MarkerArray",
    "rosgraph_msgs/msg/Log",
    "rcl_interfaces/msg/Log",
    "rcl_interfaces/msg/ParameterEvent",
    "diagnostic_msgs/msg/DiagnosticArray",
    "std_msgs/msg/String",
}
_ACTION_HINTS = ("action", "cmd", "command", "target", "goal")
_RECORDING_SUFFIXES = (".bag", ".mcap", ".db3")


def _rosbags() -> Any:
    try:
        import rosbags.highlevel
    except ImportError as e:  # pragma: no cover
        raise ImportError("ROS support needs rosbags: pip install 'gripstream[ros]'") from e
    return rosbags


def is_ros_recording(path: Path) -> bool:
    if path.is_file():
        return path.suffix in _RECORDING_SUFFIXES
    return path.is_dir() and (path / "metadata.yaml").exists()


def find_recordings(path: Path) -> list[Path]:
    """Recordings at `path`: the path itself, or every recording directly or deeper inside."""
    if is_ros_recording(path):
        return [path]
    if not path.is_dir():
        return []
    found: list[Path] = []
    for p in sorted(path.rglob("*"), key=lambda p: _natural_key(str(p))):
        if p.is_dir() and (p / "metadata.yaml").exists():
            found.append(p)
        elif p.is_file() and p.suffix in _RECORDING_SUFFIXES:
            if not (p.parent / "metadata.yaml").exists():  # part of a rosbag2 folder
                found.append(p)
    return found


def _natural_key(s: str) -> list[object]:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def _norm_type(t: str) -> str:
    return t if "/msg/" in t else t.replace("/", "/msg/", 1)


@dataclass
class TopicMapping:
    """How one topic becomes a stream. `field` is a dotted path into the message."""

    topic: str
    kind: StreamKind
    field: str | None = None


def _stream_name(topic: str, kind: StreamKind, suffix: str = "") -> str:
    clean = re.sub(r"[^0-9A-Za-z_]+", "_", topic.strip("/")).strip("_") or "topic"
    if kind is StreamKind.CAMERA:
        clean = re.sub(r"_(image_raw|image_rect_color|image_color|image)(_compressed)?$", "", clean)
        return f"observation.images.{clean}"
    base = "action" if kind is StreamKind.ACTION else "observation"
    return f"{base}.{clean}{suffix}"


def _guess_kind(topic: str) -> StreamKind:
    low = topic.lower()
    return StreamKind.ACTION if any(h in low for h in _ACTION_HINTS) else StreamKind.STATE


# -- message conversion ----------------------------------------------------------------------


def _get(msg: Any, path: str | None) -> Any:
    if not path:
        return msg
    for part in path.split("."):
        msg = msg[int(part)] if part.isdigit() else getattr(msg, part)
    return msg


def flatten_numeric(value: Any) -> list[float]:
    """Numeric leaves of a message in field order, skipping headers, covariances and strings."""
    if isinstance(value, bool):
        return [float(value)]
    if isinstance(value, (int, float, np.integer, np.floating)):
        return [float(value)]
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "biuf":
            return [float(x) for x in value.ravel()]
        return []
    if isinstance(value, (list, tuple)):
        out: list[float] = []
        for v in value:
            out.extend(flatten_numeric(v))
        return out
    if is_dataclass(value):
        names = {f.name for f in fields(value)}
        if {"layout", "data"} <= names:  # std_msgs/*MultiArray: the layout is not data
            return flatten_numeric(cast(Any, value).data)
        out = []
        for f in fields(value):
            if f.name in ("header", "__msgtype__") or f.name.endswith("covariance"):
                continue
            out.extend(flatten_numeric(getattr(value, f.name)))
        return out
    return []


def _stamp_ns(msg: Any) -> int | None:
    header = getattr(msg, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is None:
        return None
    sec = getattr(stamp, "sec", getattr(stamp, "secs", 0))
    nsec = getattr(stamp, "nanosec", getattr(stamp, "nsecs", 0))
    ns = int(sec) * 1_000_000_000 + int(nsec)
    return ns or None


class UnsupportedImage(ValueError):
    """An Image message that cannot become an RGB camera stream (for example depth)."""


def decode_image_msg(msg: Any) -> npt.NDArray[np.uint8]:
    """sensor_msgs/Image to (H, W, 3) uint8 RGB."""
    h, w, enc = int(msg.height), int(msg.width), str(msg.encoding).lower()
    raw = np.asarray(msg.data, dtype=np.uint8)
    step = int(msg.step) if msg.step else 0
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1, "8uc1": 1, "8uc3": 3}
    if enc in channels:
        c = channels[enc]
        rows = raw.reshape(h, step or w * c)[:, : w * c]
        img: npt.NDArray[np.uint8] = rows.reshape(h, w, c)
    else:
        # depth (16UC1, 32FC1) and other non-colour encodings are not camera streams
        raise UnsupportedImage(f"image encoding {msg.encoding!r} is not a colour image")
    if enc.startswith("bgr"):
        img = img[..., [2, 1, 0]]
    elif img.shape[-1] == 4:
        img = img[..., :3]
    if img.shape[-1] == 1:
        img = np.repeat(img, 3, axis=-1)
    return np.ascontiguousarray(img)


def decode_compressed_msg(msg: Any) -> npt.NDArray[np.uint8]:
    try:
        from PIL import Image
    except ImportError as e:  # pragma: no cover
        raise ImportError("compressed images need Pillow: pip install 'gripstream[ros]'") from e
    data = np.asarray(msg.data, dtype=np.uint8).tobytes()
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


@dataclass
class _Plan:
    name: str
    topic: str
    kind: StreamKind
    convert: str  # "image", "compressed", "field"
    field: str | None = None


# -- reader ----------------------------------------------------------------------------------


@dataclass
class ROSReader(Reader):
    """Read ROS recordings as episodes.

    `topics` maps output stream names to `{"topic": ..., "kind": ..., "field": ...}`; without
    it, streams are picked automatically (see the module docstring). Topics whose name
    contains `action`, `cmd`, `command`, `target` or `goal` become action streams.
    """

    path: Path
    topics: dict[str, dict[str, str]] | None = None
    task: str | None = None
    use_header_stamp: bool = True
    _recordings: list[Path] = field(default_factory=list, init=False, repr=False)
    _plans: list[_Plan] | None = field(default=None, init=False, repr=False)

    format_name = "ros"

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self._recordings = find_recordings(self.path)
        if not self._recordings:
            raise FileNotFoundError(f"no .bag, .mcap, .db3 or rosbag2 folder under {self.path}")
        if self.topics is not None:
            self._plans = [self._plan_from_mapping(n, d) for n, d in self.topics.items()]

    @classmethod
    def from_mapping_json(cls, path: Path, mapping: str | Path) -> ROSReader:
        d = json.loads(Path(mapping).read_text())
        return cls(path, topics=d["topics"], task=d.get("task"))

    @property
    def name(self) -> str:
        return self.path.stem

    @property
    def num_episodes(self) -> int:
        return len(self._recordings)

    def _open(self, rec: Path) -> Any:
        rb = _rosbags()
        from rosbags.typesys import Stores, get_typestore

        paths = [rec]
        return rb.highlevel.AnyReader(paths, default_typestore=get_typestore(Stores.ROS2_HUMBLE))

    @staticmethod
    def _plan_from_mapping(name: str, d: dict[str, str]) -> _Plan:
        kind = StreamKind(d.get("kind", "state"))
        convert = "field"
        if kind is StreamKind.CAMERA:
            convert = d.get("convert", "auto")
        return _Plan(name, d["topic"], kind, convert, d.get("field"))

    def _auto_plans(self, reader: Any) -> list[_Plan]:
        plans: list[_Plan] = []
        seen: set[str] = set()
        for conn in sorted(reader.connections, key=lambda c: c.topic):
            if conn.topic in seen:
                continue
            seen.add(conn.topic)
            t = _norm_type(conn.msgtype)
            if t in _SKIP_TYPES:
                continue
            if t in {_norm_type(x) for x in _IMAGE_TYPES}:
                plans.append(
                    _Plan(
                        _stream_name(conn.topic, StreamKind.CAMERA),
                        conn.topic,
                        StreamKind.CAMERA,
                        "image",
                    )
                )
            elif t in {_norm_type(x) for x in _COMPRESSED_TYPES}:
                plans.append(
                    _Plan(
                        _stream_name(conn.topic, StreamKind.CAMERA),
                        conn.topic,
                        StreamKind.CAMERA,
                        "compressed",
                    )
                )
            elif t in {_norm_type(x) for x in _JOINT_TYPES}:
                kind = _guess_kind(conn.topic)
                plans.append(
                    _Plan(_stream_name(conn.topic, kind), conn.topic, kind, "field", "position")
                )
                for extra in ("velocity", "effort"):
                    plans.append(
                        _Plan(
                            _stream_name(conn.topic, kind, f".{extra}"),
                            conn.topic,
                            kind,
                            "field",
                            extra,
                        )
                    )
            else:
                kind = _guess_kind(conn.topic)
                plans.append(_Plan(_stream_name(conn.topic, kind), conn.topic, kind, "field"))
        # LeRobot-style names when the choice is unambiguous, so loaders find them by default
        actions = [p for p in plans if p.kind is StreamKind.ACTION and p.field is None]
        if len([p for p in plans if p.kind is StreamKind.ACTION]) == 1 and actions:
            actions[0].name = "action"
        joints = [p for p in plans if p.field == "position" and p.kind is StreamKind.STATE]
        if len(joints) == 1:
            joints[0].name = "observation.state"
        return plans

    def plans(self) -> list[_Plan]:
        """The topic to stream plan, from the mapping or from the first recording."""
        if self._plans is None:
            with self._open(self._recordings[0]) as reader:
                self._plans = self._auto_plans(reader)
        return self._plans

    def read_episode(self, index: int) -> Episode:
        rec = self._recordings[index]
        plans = self.plans()
        by_topic: dict[str, list[_Plan]] = {}
        for p in plans:
            by_topic.setdefault(p.topic, []).append(p)
        values: dict[str, list[Any]] = {p.name: [] for p in plans}
        skipped: dict[str, str] = {}
        times: dict[str, list[int]] = {p.name: [] for p in plans}
        with self._open(rec) as reader:
            conns = [c for c in reader.connections if c.topic in by_topic]
            for conn, log_ns, raw in reader.messages(connections=conns):
                if all(p.name in skipped for p in by_topic[conn.topic]):
                    continue
                msg = reader.deserialize(raw, conn.msgtype)
                stamp = _stamp_ns(msg) if self.use_header_stamp else None
                ns = stamp if stamp is not None else log_ns
                for p in by_topic[conn.topic]:
                    if p.name in skipped:
                        continue
                    try:
                        v = self._convert(p, msg, conn.msgtype)
                    except UnsupportedImage as e:
                        skipped[p.name] = str(e)
                        values[p.name].clear()
                        times[p.name].clear()
                        continue
                    values[p.name].append(v)
                    times[p.name].append(ns)
        if not any(times.values()):
            raise ValueError(f"{rec}: no messages on the selected topics")
        t0 = min(min(ts) for ts in times.values() if ts)
        streams: dict[str, Stream] = {}
        for p in plans:
            vals, ts = values[p.name], times[p.name]
            if not vals:
                continue
            order = np.argsort(np.asarray(ts, dtype=np.int64), kind="stable")
            t = (np.asarray(ts, dtype=np.int64)[order] - t0).astype(np.float64) / 1e9
            if p.kind is StreamKind.CAMERA:
                shapes = {v.shape for v in vals}
                if len(shapes) != 1:
                    skipped[p.name] = f"image size changes: {sorted(shapes)}"
                    continue
                data: npt.NDArray[Any] = np.stack(vals)[order]
            else:
                sizes = {len(v) for v in vals}
                if sizes == {0}:  # e.g. JointState without velocity
                    continue
                if len(sizes) != 1 or 0 in sizes:
                    skipped[p.name] = f"message size varies or is empty: {sorted(sizes)}"
                    continue
                data = np.asarray(vals, dtype=np.float32)[order]
            streams[p.name] = Stream(p.name, p.kind, data, t)
        if not streams:
            raise ValueError(f"{rec}: no usable streams ({skipped})")
        return Episode(
            index=index,
            streams=streams,
            task=self.task,
            metadata={
                "source_file": str(rec),
                "start_time_ns": int(t0),
                "topics": {p.name: p.topic for p in plans if p.name in streams},
                "skipped_streams": skipped,
            },
        )

    @staticmethod
    def _convert(p: _Plan, msg: Any, msgtype: str) -> Any:
        if p.kind is StreamKind.CAMERA:
            t = _norm_type(msgtype)
            if p.convert == "compressed" or (
                p.convert == "auto" and t in {_norm_type(x) for x in _COMPRESSED_TYPES}
            ):
                return decode_compressed_msg(_get(msg, p.field))
            return decode_image_msg(_get(msg, p.field))
        return flatten_numeric(_get(msg, p.field))
