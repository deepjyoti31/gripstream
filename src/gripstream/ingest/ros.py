"""ROS reader: ROS1 `.bag`, ROS2 `.mcap` and `.db3` files, and rosbag2 folders.

One recording is one episode. A folder of recordings is read as one episode per recording.
Built on `rosbags` (pure Python), so no ROS install is needed; message definitions come from
the recording when it embeds them, and from the ROS2 Humble type store otherwise.

Without a topic mapping every topic with a supported message type becomes a stream:

- `sensor_msgs/Image` and `sensor_msgs/CompressedImage`: camera streams; images with a depth
  encoding (`16UC1`, `mono16`: millimetres; `32FC1`: metres) become depth streams
  `observation.depth.<topic>`.
- `sensor_msgs/PointCloud2`: point cloud streams `observation.points.<topic>` with x, y, z
  (plus r, g, b in [0, 1] when the cloud has an `rgb` or `rgba` field), when every message of
  the episode has the same number of points (organised clouds from depth cameras do); for
  clouds whose size varies, set `num_points` in a topic mapping.
- `sensor_msgs/JointState`: `position` (plus `velocity` and `effort` when present).
- `geometry_msgs/WrenchStamped` and `Wrench`: wrench streams `observation.wrench.<topic>`
  (force x, y, z, torque x, y, z).
- Image topics named like a tactile sensor (`tactile`, `gelsight`, `digit`, `taxel`): tactile
  streams `observation.tactile.<topic>`, kept as stored (mono8, mono16 or RGB).
- `audio_common_msgs/AudioData` and `AudioDataStamped` (raw PCM, the `wave` coding): one
  audio track `observation.audio.<topic>`; channels, rate and sample format come from the
  first `AudioInfo` message in the recording (default mono, 16 kHz, `S16LE`).
- Any other message whose numeric fields have a fixed size (poses, twists, wrenches,
  `Float64MultiArray`, ...): one flat float vector per message.

The first `sensor_msgs/CameraInfo` next to an image topic (`<namespace>/camera_info`) gives
the stream's pinhole intrinsics, kept in the manifest for point clouds from depth.

Stream timestamps are `header.stamp` when the message has a non-zero one, otherwise the
recording time, in seconds from the earliest message of the episode.
"""

from __future__ import annotations

import io
import itertools
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from gripstream.frames import FrameCountError, Frames
from gripstream.ingest.base import Reader
from gripstream.schema import IMAGE_KINDS, Episode, Stream, StreamKind

_IMAGE_TYPES = {"sensor_msgs/msg/Image", "sensor_msgs/Image"}
_COMPRESSED_TYPES = {"sensor_msgs/msg/CompressedImage", "sensor_msgs/CompressedImage"}
_JOINT_TYPES = {"sensor_msgs/msg/JointState", "sensor_msgs/JointState"}
_CLOUD_TYPES = {"sensor_msgs/msg/PointCloud2", "sensor_msgs/PointCloud2"}
_INFO_TYPE = "sensor_msgs/msg/CameraInfo"
_WRENCH_TYPES = {"geometry_msgs/msg/WrenchStamped", "geometry_msgs/msg/Wrench"}
_AUDIO_TYPES = {"audio_common_msgs/msg/AudioData", "audio_common_msgs/msg/AudioDataStamped"}
_AUDIO_INFO_TYPE = "audio_common_msgs/msg/AudioInfo"
# never streamed by default: static or log data
_SKIP_TYPES = {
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
    _AUDIO_INFO_TYPE,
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


_IMAGE_SUFFIX = r"_(image_raw|image_rect_raw|image_rect_color|image_rect|image_color|image)"


def _stream_name(topic: str, kind: StreamKind, suffix: str = "") -> str:
    clean = re.sub(r"[^0-9A-Za-z_]+", "_", topic.strip("/")).strip("_") or "topic"
    if kind is StreamKind.CAMERA:
        clean = re.sub(_IMAGE_SUFFIX + r"(_compressed)?$", "", clean)
        return f"observation.images.{clean}"
    if kind is StreamKind.DEPTH:
        clean = re.sub(_IMAGE_SUFFIX + "$", "", clean)
        clean = re.sub(r"(^|_)depth(_|$)", r"\1", clean).strip("_") or "depth"
        return f"observation.depth.{clean}"
    if kind is StreamKind.POINTS:
        clean = re.sub(r"_(points|point_cloud|pointcloud|cloud)$", "", clean) or "points"
        return f"observation.points.{clean}"
    if kind is StreamKind.TACTILE:
        clean = re.sub(_IMAGE_SUFFIX + r"(_compressed)?$", "", clean)
        return f"observation.tactile.{clean}"
    if kind in (StreamKind.WRENCH, StreamKind.AUDIO):
        # /ft_sensor/wrench -> observation.wrench.ft_sensor, /audio/audio -> observation.audio.audio
        word = kind.value
        clean = re.sub(rf"_(?:{word}|{word}_stamped|data)$", "", clean) or word
        return f"observation.{word}.{clean}"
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


def leaf_sizes(value: Any) -> list[int]:
    """Lengths of the array and sequence leaves `flatten_numeric` walks, in the same order, so
    a flat vector can be put back into a message of the same shape (`gripstream play`)."""
    if isinstance(value, np.ndarray):
        return [int(value.size)] if value.dtype.kind in "biuf" else []
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(v, (int, float, bool, np.number)) for v in value):
            return [len(value)]
        out: list[int] = []
        for v in value:
            out.extend(leaf_sizes(v))
        return out
    if is_dataclass(value):
        names = {f.name for f in fields(value)}
        if {"layout", "data"} <= names:
            return leaf_sizes(cast(Any, value).data)
        out = []
        for f in fields(value):
            if f.name in ("header", "__msgtype__") or f.name.endswith("covariance"):
                continue
            out.extend(leaf_sizes(getattr(value, f.name)))
        return out
    return []


def ros_origin(p: _Plan, msg: Any, msgtype: str) -> dict[str, Any]:
    """Where a stream came from, kept in the manifest (`"ros"`) so `gripstream play` can
    publish it back with its topic and message type: topic, type, field, frame id, image
    encoding or compressed format, joint names and the flat vector's leaf sizes."""
    out: dict[str, Any] = {"topic": p.topic, "type": _norm_type(msgtype)}
    if p.field:
        out["field"] = p.field
    header = getattr(msg, "header", None)
    frame = getattr(header, "frame_id", None)
    if frame:
        out["frame_id"] = str(frame)
    sub = _get(msg, p.field)
    if p.kind in (StreamKind.CAMERA, StreamKind.DEPTH, StreamKind.TACTILE):
        if hasattr(sub, "encoding"):
            out["encoding"] = str(sub.encoding)
        elif hasattr(sub, "format"):
            out["format"] = str(sub.format)
    elif p.kind not in (StreamKind.POINTS, StreamKind.AUDIO):
        names = getattr(sub, "name", None)
        if isinstance(names, (list, tuple)) and names and all(isinstance(n, str) for n in names):
            out["names"] = [str(n) for n in names]
        out["sizes"] = leaf_sizes(sub)
    return out


class UnsupportedImage(ValueError):
    """An Image message that cannot become the stream it was planned as."""


# depth encodings: numpy dtype (little-endian) and metres per step (None: already metres)
DEPTH_ENCODINGS: dict[str, tuple[str, float | None]] = {
    "16uc1": ("<u2", 0.001),
    "mono16": ("<u2", 0.001),
    "32fc1": ("<f4", None),
}


def is_depth_encoding(encoding: str) -> bool:
    return str(encoding).lower() in DEPTH_ENCODINGS


def decode_depth_msg(msg: Any) -> npt.NDArray[Any]:
    """sensor_msgs/Image with a depth encoding to (H, W): uint16 millimetres or float32 metres
    (REP 118)."""
    h, w, enc = int(msg.height), int(msg.width), str(msg.encoding).lower()
    if enc not in DEPTH_ENCODINGS:
        raise UnsupportedImage(f"image encoding {msg.encoding!r} is not a depth encoding")
    dt = np.dtype(DEPTH_ENCODINGS[enc][0])
    if int(getattr(msg, "is_bigendian", 0)):
        dt = dt.newbyteorder(">")
    raw = np.asarray(msg.data, dtype=np.uint8)
    step = int(msg.step) if msg.step else w * dt.itemsize
    rows = raw.reshape(h, step)[:, : w * dt.itemsize]
    out = np.frombuffer(np.ascontiguousarray(rows).tobytes(), dtype=dt).reshape(h, w)
    return out.astype(dt.newbyteorder("="))


def decode_tactile_msg(msg: Any) -> npt.NDArray[Any]:
    """sensor_msgs/Image of a tactile sensor as stored: (H, W) for mono8 and mono16
    (16UC1), else (H, W, 3) RGB."""
    enc = str(msg.encoding).lower()
    if enc in ("mono8", "8uc1"):
        return decode_image_msg(msg)[..., 0]
    if enc in ("mono16", "16uc1"):
        return decode_depth_msg(msg)
    return decode_image_msg(msg)


# bytes per pixel of the encodings that are colour images
COLOUR_CHANNELS = {
    "rgb8": 3,
    "bgr8": 3,
    "rgba8": 4,
    "bgra8": 4,
    "mono8": 1,
    "8uc1": 1,
    "8uc3": 3,
}


def decode_image_msg(msg: Any) -> npt.NDArray[np.uint8]:
    """sensor_msgs/Image to (H, W, 3) uint8 RGB."""
    h, w, enc = int(msg.height), int(msg.width), str(msg.encoding).lower()
    raw = np.asarray(msg.data, dtype=np.uint8)
    step = int(msg.step) if msg.step else 0
    if enc in COLOUR_CHANNELS:
        c = COLOUR_CHANNELS[enc]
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


_PC2_TYPES = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}


def decode_pointcloud_msg(msg: Any) -> npt.NDArray[np.float32]:
    """sensor_msgs/PointCloud2 to (N, 3) float32 x, y, z, or (N, 6) with r, g, b in [0, 1]
    when the cloud has an `rgb` or `rgba` field (packed as in PCL). Invalid points stay NaN."""
    fields_ = {str(f.name): (int(f.offset), int(f.datatype)) for f in msg.fields}
    if not {"x", "y", "z"} <= set(fields_):
        raise UnsupportedImage(f"point cloud has no x, y, z fields: {sorted(fields_)}")
    order = ">" if int(getattr(msg, "is_bigendian", 0)) else "<"
    n = int(msg.width) * int(msg.height)
    step = int(msg.point_step)
    raw = np.asarray(msg.data, dtype=np.uint8)
    row_bytes = int(msg.width) * step
    if int(msg.row_step) and int(msg.row_step) != row_bytes and int(msg.height) > 1:
        raw = raw.reshape(int(msg.height), int(msg.row_step))[:, :row_bytes]
    buf = np.ascontiguousarray(raw).reshape(-1)[: n * step].reshape(n, step)

    def column(name: str, as_type: str | None = None) -> npt.NDArray[Any]:
        off, code = fields_[name]
        dt = np.dtype(order + (as_type or _PC2_TYPES[code]))
        col: npt.NDArray[Any] = buf[:, off : off + dt.itemsize].copy().view(dt).reshape(n)
        return col

    xyz = np.stack([column("x"), column("y"), column("z")], axis=1).astype(np.float32)
    colour = next((c for c in ("rgb", "rgba") if c in fields_), None)
    if colour is None:
        return xyz
    packed = column(colour, "u4")
    rgb = np.stack([(packed >> 16) & 255, (packed >> 8) & 255, packed & 255], axis=1)
    return np.concatenate([xyz, rgb.astype(np.float32) / 255.0], axis=1)


def resample_points(points: npt.NDArray[np.float32], k: int) -> npt.NDArray[np.float32]:
    """A cloud with exactly `k` points: evenly spaced points when larger, NaN rows appended
    when smaller. Deterministic."""
    n = points.shape[0]
    if n >= k:
        picked: npt.NDArray[np.float32] = points[np.linspace(0, n - 1, k).round().astype(np.intp)]
        return picked
    pad = np.full((k - n, points.shape[1]), np.nan, dtype=np.float32)
    return np.concatenate([points, pad]).astype(np.float32)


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
    convert: str  # "image", "compressed", "depth", "points", "field"
    field: str | None = None
    num_points: int | None = None  # points: resample every cloud to this many
    unit: float | None = None  # depth: metres per step of integer depth (default by encoding)


def _is_tactile_topic(topic: str) -> bool:
    from gripstream.sensors import guess_sensor

    return guess_sensor(topic, (64, 64), True) is StreamKind.TACTILE


def _audio_track(
    blocks: list[bytes], stamps_ns: npt.NDArray[np.int64], t0_ns: int, info: dict[str, Any]
) -> tuple[npt.NDArray[Any], npt.NDArray[np.float64]]:
    """Audio messages (raw PCM blocks, in time order) as one track with a timestamp per
    sample. Samples run on at the sample rate from the first message's time; a message that
    arrives more than half a block away from where the track has got to starts a new run at
    its own time (a gap or a restart)."""
    from gripstream.sensors import even_times, pcm_from_bytes

    rate = float(info["sample_rate"])
    ch = int(info["channels"])
    runs: list[tuple[float, list[npt.NDArray[Any]]]] = []  # (start time, blocks)
    expect: float | None = None
    for raw, ns in zip(blocks, stamps_ns, strict=True):
        pcm = pcm_from_bytes(raw, str(info["sample_format"]), ch)
        if pcm.shape[0] == 0:
            continue
        t = (int(ns) - t0_ns) / 1e9
        if expect is None or abs(t - expect) > pcm.shape[0] / rate / 2:
            runs.append((t, []))
            expect = t
        runs[-1][1].append(pcm)
        expect += pcm.shape[0] / rate
    if not runs:
        return np.zeros((0, ch), dtype=np.int16), np.zeros(0)
    data = np.concatenate([b for _, bl in runs for b in bl])
    times = np.concatenate(
        [even_times(sum(b.shape[0] for b in bl), rate, start) for start, bl in runs]
    )
    return data, times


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
    def _plan_from_mapping(name: str, d: dict[str, Any]) -> _Plan:
        kind = StreamKind(d.get("kind", "state"))
        convert = "field"
        if kind is StreamKind.CAMERA:
            convert = d.get("convert", "auto")
        elif kind is StreamKind.DEPTH:
            convert = "depth"
        elif kind is StreamKind.POINTS:
            convert = "points"
        elif kind is StreamKind.TACTILE:
            convert = d.get("convert", "tactile")
        elif kind is StreamKind.AUDIO:
            convert = "audio"
        num = d.get("num_points")
        unit = d.get("unit")
        return _Plan(
            name,
            d["topic"],
            kind,
            convert,
            d.get("field"),
            int(num) if num is not None else None,
            float(unit) if unit is not None else None,
        )

    @staticmethod
    def _first_message(reader: Any, conn: Any) -> Any:
        for c, _, raw in reader.messages(connections=[conn]):
            return reader.deserialize(raw, c.msgtype)
        return None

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
            if t in _WRENCH_TYPES:
                k = StreamKind.WRENCH
                plans.append(_Plan(_stream_name(conn.topic, k), conn.topic, k, "field"))
                continue
            if t in _AUDIO_TYPES:
                k = StreamKind.AUDIO
                plans.append(_Plan(_stream_name(conn.topic, k), conn.topic, k, "audio"))
                continue
            image_like = _IMAGE_TYPES | _COMPRESSED_TYPES
            if t in {_norm_type(x) for x in image_like} and _is_tactile_topic(conn.topic):
                k = StreamKind.TACTILE
                plans.append(_Plan(_stream_name(conn.topic, k), conn.topic, k, "tactile"))
                continue
            if t in {_norm_type(x) for x in _IMAGE_TYPES}:
                first = self._first_message(reader, conn)
                kind = StreamKind.CAMERA
                if first is not None and is_depth_encoding(first.encoding):
                    kind = StreamKind.DEPTH
                plans.append(
                    _Plan(
                        _stream_name(conn.topic, kind),
                        conn.topic,
                        kind,
                        "depth" if kind is StreamKind.DEPTH else "image",
                    )
                )
            elif t in {_norm_type(x) for x in _CLOUD_TYPES}:
                plans.append(
                    _Plan(
                        _stream_name(conn.topic, StreamKind.POINTS),
                        conn.topic,
                        StreamKind.POINTS,
                        "points",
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

    @staticmethod
    def _audio_info(reader: Any) -> dict[str, Any]:
        """Channels, sample rate and sample format from the first AudioInfo message."""
        out: dict[str, Any] = {"channels": 1, "sample_rate": 16000.0, "sample_format": "S16LE"}
        for c in reader.connections:
            if _norm_type(c.msgtype) != _AUDIO_INFO_TYPE:
                continue
            msg = ROSReader._first_message(reader, c)
            if msg is None:
                continue
            out["channels"] = int(getattr(msg, "channels", 1) or 1)
            out["sample_rate"] = float(getattr(msg, "sample_rate", 16000) or 16000)
            out["sample_format"] = str(getattr(msg, "sample_format", "S16LE") or "S16LE")
            coding = str(getattr(msg, "coding_format", "wave") or "wave").lower()
            if coding not in ("wave", "raw", "pcm", ""):
                raise UnsupportedImage(f"audio coding {coding!r}: only raw PCM (wave) is read")
            break
        return out

    def plans(self) -> list[_Plan]:
        """The topic to stream plan, from the mapping or from the first recording."""
        if self._plans is None:
            with self._open(self._recordings[0]) as reader:
                self._plans = self._auto_plans(reader)
        return self._plans

    def read_episode(self, index: int) -> Episode:
        return self._read(index, whole=True)

    def open_episode(self, index: int) -> Episode:
        return self._read(index, whole=False)

    def _read(self, index: int, whole: bool) -> Episode:
        """`whole`: with all images. Else a first pass takes the other messages and the times
        and sizes of the images, which `_BagFrames` then reads topic by topic."""
        rec = self._recordings[index]
        plans = self.plans()
        by_topic: dict[str, list[_Plan]] = {}
        for p in plans:
            by_topic.setdefault(p.topic, []).append(p)
        values: dict[str, list[Any]] = {p.name: [] for p in plans}
        skipped: dict[str, str] = {}
        times: dict[str, list[int]] = {p.name: [] for p in plans}
        logged: dict[str, list[int]] = {p.name: [] for p in plans}
        intrinsics: dict[str, dict[str, Any]] = {}
        units: dict[str, float] = {}
        audio: dict[str, Any] | None = None
        origin: dict[str, dict[str, Any]] = {}
        with self._open(rec) as reader:
            if any(p.kind is StreamKind.AUDIO for p in plans):
                try:
                    audio = self._audio_info(reader)
                except UnsupportedImage as e:
                    for p in plans:
                        if p.kind is StreamKind.AUDIO:
                            skipped[p.name] = str(e)
            infos = {c.topic: c for c in reader.connections if _norm_type(c.msgtype) == _INFO_TYPE}
            for p in plans:
                if p.kind in (StreamKind.CAMERA, StreamKind.DEPTH):
                    info = self._camera_info(reader, infos, p.topic)
                    if info is not None:
                        intrinsics[p.name] = info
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
                    if p.name not in origin:
                        origin[p.name] = ros_origin(p, msg, conn.msgtype)
                    try:
                        in_windows = not whole and p.kind in IMAGE_KINDS
                        v = (self._describe if in_windows else self._convert)(p, msg, conn.msgtype)
                        if p.kind is StreamKind.DEPTH and p.name not in units:
                            enc_unit = DEPTH_ENCODINGS[str(msg.encoding).lower()][1]
                            if enc_unit is not None:
                                units[p.name] = p.unit or enc_unit
                    except UnsupportedImage as e:
                        skipped[p.name] = str(e)
                        values[p.name].clear()
                        times[p.name].clear()
                        logged[p.name].clear()
                        continue
                    values[p.name].append(v)
                    times[p.name].append(ns)
                    logged[p.name].append(int(log_ns))
        if not any(times.values()):
            raise ValueError(f"{rec}: no messages on the selected topics")
        t0 = min(min(ts) for ts in times.values() if ts)
        streams: dict[str, Stream] = {}
        rates: dict[str, float] = {}
        for p in plans:
            vals, ts = values[p.name], times[p.name]
            if not vals:
                continue
            order = np.argsort(np.asarray(ts, dtype=np.int64), kind="stable")
            t = (np.asarray(ts, dtype=np.int64)[order] - t0).astype(np.float64) / 1e9
            if p.kind is StreamKind.AUDIO:
                assert audio is not None
                pcm, t = _audio_track(
                    [vals[k] for k in order], np.asarray(ts, dtype=np.int64)[order], t0, audio
                )
                if pcm.shape[0] == 0:
                    continue
                rates[p.name] = float(audio["sample_rate"])
                streams[p.name] = Stream(p.name, p.kind, pcm, t)
                continue
            data: Any
            if p.kind in (StreamKind.CAMERA, StreamKind.DEPTH, StreamKind.TACTILE):
                shapes = {v.shape for v in vals}
                if len(shapes) != 1:
                    skipped[p.name] = f"image size changes: {sorted(shapes)}"
                    continue
                if not whole and p.kind in IMAGE_KINDS:
                    data = _BagFrames(self, rec, p, vals, order, logged[p.name])
                else:
                    data = np.stack(vals)[order]
            elif p.kind is StreamKind.POINTS:
                if p.num_points is not None:
                    vals = [resample_points(v, p.num_points) for v in vals]
                sizes = {v.shape for v in vals}
                if len(sizes) != 1:
                    counts = sorted({v.shape[0] for v in vals})
                    skipped[p.name] = (
                        f"point count varies ({counts[0]} to {counts[-1]}); set num_points "
                        "for this topic in a mapping"
                    )
                    continue
                data = np.stack(vals)[order]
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
                "intrinsics": {k: v for k, v in intrinsics.items() if k in streams},
                "depth_units": {k: v for k, v in units.items() if k in streams},
                "ros": {k: v for k, v in origin.items() if k in streams},
                **({"sample_rates": rates} if rates else {}),
            },
        )

    def _camera_info(self, reader: Any, infos: dict[str, Any], topic: str) -> dict[str, Any] | None:
        """Intrinsics from the first CameraInfo in the image topic's namespace, if any."""
        ns = topic.rsplit("/", 1)[0]
        for cand in (f"{ns}/camera_info", f"{ns.rsplit('/', 1)[0]}/camera_info"):
            conn = infos.get(cand)
            if conn is None:
                continue
            msg = self._first_message(reader, conn)
            k = getattr(msg, "k", getattr(msg, "K", None))
            if msg is None or k is None or not float(np.asarray(k)[0]):
                continue
            from gripstream.depth import Intrinsics

            return Intrinsics.from_k(list(np.asarray(k)), int(msg.width), int(msg.height)).to_dict()
        return None

    @staticmethod
    def _describe(p: _Plan, msg: Any, msgtype: str) -> _Image:
        """Shape and dtype of the image `_convert` makes of a message, without decoding it.
        Raises UnsupportedImage where that does."""
        img = _get(msg, p.field)
        if p.kind is StreamKind.DEPTH:
            enc = str(img.encoding).lower()
            if enc not in DEPTH_ENCODINGS:
                raise UnsupportedImage(f"image encoding {img.encoding!r} is not a depth encoding")
            return _Image((int(img.height), int(img.width)), np.dtype(DEPTH_ENCODINGS[enc][0]).str)
        if _is_compressed(p, msgtype):
            return _Image((*_compressed_size(img), 3), "|u1")
        if str(img.encoding).lower() not in COLOUR_CHANNELS:
            raise UnsupportedImage(f"image encoding {img.encoding!r} is not a colour image")
        return _Image((int(img.height), int(img.width), 3), "|u1")

    @staticmethod
    def _convert(p: _Plan, msg: Any, msgtype: str) -> Any:
        if p.kind is StreamKind.AUDIO:
            m = _get(msg, p.field)
            m = getattr(m, "audio", m)  # AudioDataStamped holds an AudioData
            return bytes(np.asarray(m.data, dtype=np.uint8).tobytes())
        if p.kind is StreamKind.TACTILE:
            t = _norm_type(msgtype)
            if p.convert == "compressed" or t in {_norm_type(x) for x in _COMPRESSED_TYPES}:
                return decode_compressed_msg(_get(msg, p.field))
            return decode_tactile_msg(_get(msg, p.field))
        if p.kind is StreamKind.DEPTH:
            return decode_depth_msg(_get(msg, p.field))
        if p.kind is StreamKind.POINTS:
            return decode_pointcloud_msg(_get(msg, p.field))
        if p.kind is StreamKind.CAMERA:
            if _is_compressed(p, msgtype):
                return decode_compressed_msg(_get(msg, p.field))
            return decode_image_msg(_get(msg, p.field))
        return flatten_numeric(_get(msg, p.field))


def _is_compressed(p: _Plan, msgtype: str) -> bool:
    """Whether a camera topic holds compressed images."""
    compressed = _norm_type(msgtype) in {_norm_type(x) for x in _COMPRESSED_TYPES}
    return p.convert == "compressed" or (p.convert == "auto" and compressed)


def _compressed_size(msg: Any) -> tuple[int, int]:
    """(height, width) from the header of a compressed image."""
    from PIL import Image

    w, h = Image.open(io.BytesIO(np.asarray(msg.data, dtype=np.uint8).tobytes())).size
    return int(h), int(w)


@dataclass(frozen=True)
class _Image:
    """What an image message holds, before it is decoded."""

    shape: tuple[int, ...]
    dtype: str


class _BagFrames(Frames):
    """The images of one topic of a recording, in the order of their timestamps.

    order: which message (in the order they were recorded) each frame is.
    logged: when each message was recorded, in ns.
    """

    def __init__(
        self,
        reader: ROSReader,
        recording: Path,
        plan: _Plan,
        images: list[_Image],
        order: npt.NDArray[np.intp],
        logged: list[int],
    ) -> None:
        super().__init__((len(images), *images[0].shape), np.dtype(images[0].dtype))
        self.dtype = self.dtype.newbyteorder("=")
        self.reader = reader
        self.recording = recording
        self.plan = plan
        self.order = order
        self.logged = np.asarray(logged, dtype=np.int64)

    def _frames(self, start: int, stop: int) -> Iterator[npt.NDArray[Any]]:
        """Frames [start, stop). Messages are read as they were recorded; one that comes before
        its turn waits."""
        rank = {int(m): k for k, m in enumerate(self.order[start:stop].tolist())}
        first, last = min(rank), max(rank)
        t0, t1 = int(self.logged[first]), int(self.logged[last])
        at = int(np.searchsorted(self.logged, t0, side="left"))  # the first message read
        early: dict[int, npt.NDArray[Any]] = {}
        due = 0
        with self.reader._open(self.recording) as bag:
            conns = [c for c in bag.connections if c.topic == self.plan.topic]
            for conn, _, raw in bag.messages(connections=conns, start=t0, stop=t1 + 1):
                k = rank.get(at)
                at += 1
                if k is None:
                    continue
                msg = bag.deserialize(raw, conn.msgtype)
                early[k] = self.reader._convert(self.plan, msg, conn.msgtype)
                while due in early:
                    yield early.pop(due)
                    due += 1
        if due < stop - start:
            raise FrameCountError(f"{self.recording}: {self.plan.topic} ended at frame {due}")

    def read(self, start: int, stop: int) -> npt.NDArray[Any]:
        if start == stop:
            return np.empty((0, *self.shape[1:]), dtype=self.dtype)
        return np.stack(list(self._frames(start, stop)))

    def windows(self, size: int) -> Iterator[npt.NDArray[Any]]:
        frames = self._frames(0, len(self)) if len(self) else iter(())
        while part := list(itertools.islice(frames, size)):
            window = [np.stack(part)]
            part.clear()
            yield window.pop()
