"""Turn packed samples back into serialized ROS 2 messages (no ROS install needed).

`plan_topics` decides, for every stream, the topic and message type to publish: the
`"ros"` entry `gripstream pack` keeps in the manifest for streams read from a ROS recording
(topic, type, frame id, encoding, joint names, leaf sizes), else a default by stream kind
(see `default_topic`). `episode_messages` yields one episode's messages in time order, each
as (time from episode start in ns, topic index, CDR bytes), serialized with the same
`rosbags` type store that `gripstream record` decodes with, so a recording of a play gives
back the same samples.
"""

from __future__ import annotations

import heapq
import io
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from gripstream.schema import StreamKind
from gripstream.sensors import pcm_to_float

IMAGE = "sensor_msgs/msg/Image"
COMPRESSED = "sensor_msgs/msg/CompressedImage"
CAMERA_INFO = "sensor_msgs/msg/CameraInfo"
POINTS = "sensor_msgs/msg/PointCloud2"
JOINT_STATE = "sensor_msgs/msg/JointState"
WRENCH_STAMPED = "geometry_msgs/msg/WrenchStamped"
ARRAY = "std_msgs/msg/Float64MultiArray"
AUDIO_STAMPED = "audio_common_msgs/msg/AudioDataStamped"
AUDIO_INFO = "audio_common_msgs/msg/AudioInfo"
CLOCK = "rosgraph_msgs/msg/Clock"

_AUDIO_DEFS = {
    "audio_common_msgs/msg/AudioData": "uint8[] data\n",
    "audio_common_msgs/msg/AudioDataStamped": (
        "std_msgs/Header header\naudio_common_msgs/AudioData audio\n"
    ),
    "audio_common_msgs/msg/AudioInfo": (
        "uint8 channels\nuint32 sample_rate\nstring sample_format\nuint32 bitrate\n"
        "string coding_format\n"
    ),
}
_AUDIO_BLOCK_S = 0.1  # audio goes out in 0.1 s messages


@dataclass
class TopicSpec:
    """One published topic: which stream feeds it and how its messages are built."""

    stream: str
    topic: str
    msgtype: str
    kind: StreamKind
    frame_id: str = ""
    encoding: str | None = None  # Image encoding
    format: str | None = None  # CompressedImage format
    field: str | None = None  # the stream is this field of the message
    names: list[str] | None = None  # JointState names
    sizes: list[int] | None = None  # leaf sizes of the flat vector (see ingest.ros.leaf_sizes)
    info_topic: str | None = None  # CameraInfo published next to an image topic
    intrinsics: dict[str, Any] | None = None  # of the first episode; others can have their own
    sample_rate: float | None = None  # audio, for episodes that do not say theirs
    # more streams that fill other fields of the same message (JointState position,
    # velocity and effort come from one topic as three streams): (stream, field) pairs
    also: list[tuple[str, str]] | None = None
    depth_unit: float | None = None  # metres per value of depth that is not from a ROS message


def _short(name: str, prefixes: Sequence[str]) -> str:
    for p in prefixes:
        if name.startswith(p):
            return name[len(p) :] or "stream"
    return name


def _topic_path(name: str) -> str:
    return "/" + "/".join(re.sub(r"[^0-9A-Za-z_]+", "_", p) for p in name.split(".") if p)


def default_topic(name: str, kind: StreamKind, dtype: str) -> tuple[str, str]:
    """(topic, message type) for a stream with no ROS origin, chosen so that `gripstream
    record` names the stream the same way where the name allows it:

    - camera `observation.images.X` -> `/X/image_raw` (Image rgb8)
    - depth `observation.depth.X` -> `/X/depth/image_raw` (Image 16UC1 or 32FC1)
    - points `observation.points.X` -> `/X/points` (PointCloud2)
    - tactile `observation.tactile.X` -> `/X/image_raw` (Image), under `/tactile/` when X
      does not say tactile
    - wrench `observation.wrench.X` -> `/X/wrench` (WrenchStamped)
    - audio `observation.audio.X` -> `/X/audio` (AudioDataStamped, int16 PCM)
    - `observation.state` -> `/joint_states` (JointState); other streams -> the name as a
      path (`next.reward` -> `/next/reward`), Float64MultiArray
    """
    del dtype
    if kind is StreamKind.CAMERA:
        short = _short(name, ["observation.images.", "observation.image."])
        return _topic_path(short) + "/image_raw", IMAGE
    if kind is StreamKind.DEPTH:
        return _topic_path(_short(name, ["observation.depth."])) + "/depth/image_raw", IMAGE
    if kind is StreamKind.POINTS:
        return _topic_path(_short(name, ["observation.points."])) + "/points", POINTS
    if kind is StreamKind.TACTILE:
        short = _short(name, ["observation.tactile."])
        from gripstream.sensors import guess_sensor

        base = _topic_path(short)
        if guess_sensor(short, (64, 64), True) is not StreamKind.TACTILE:
            base = "/tactile" + base
        return base + "/image_raw", IMAGE
    if kind is StreamKind.WRENCH:
        return _topic_path(_short(name, ["observation.wrench."])) + "/wrench", WRENCH_STAMPED
    if kind is StreamKind.AUDIO:
        return _topic_path(_short(name, ["observation.audio."])) + "/audio", AUDIO_STAMPED
    if name == "observation.state":
        return "/joint_states", JOINT_STATE
    return _topic_path(name), ARRAY


def plan_topics(
    manifest: Mapping[str, Any],
    streams: Sequence[str] | None = None,
    overrides: Mapping[str, Mapping[str, Any] | None] | None = None,
) -> list[TopicSpec]:
    """Topics to publish for a packed dataset.

    streams: only these streams (default: all).
    overrides: per stream, any of `topic`, `type`, `frame_id`, `encoding`, `format`; a stream
        mapped to `null` is not published.
    """
    meta = manifest["streams"]
    names = list(streams) if streams is not None else list(meta)
    missing = [n for n in names if n not in meta]
    if missing:
        raise KeyError(f"unknown streams {missing}; available: {list(meta)}")
    out: list[TopicSpec] = []
    used: dict[str, str] = {}
    for name in names:
        m = meta[name]
        kind = StreamKind(m["kind"])
        if overrides is not None and name in overrides and overrides[name] is None:
            continue
        ros = dict(m.get("ros") or {})
        ov = (overrides or {}).get(name) or {}
        ros.update({k: v for k, v in ov.items() if v is not None})
        topic, msgtype = default_topic(name, kind, m["dtype"])
        spec = TopicSpec(
            stream=name,
            topic=str(ros.get("topic", topic)),
            msgtype=_norm(str(ros.get("type", msgtype))),
            kind=kind,
            frame_id=str(ros.get("frame_id", "")),
            encoding=ros.get("encoding"),
            format=ros.get("format"),
            field=ros.get("field"),
            names=list(ros["names"]) if ros.get("names") else (m.get("names") or None),
            sizes=[int(x) for x in ros["sizes"]] if ros.get("sizes") is not None else None,
            intrinsics=m.get("intrinsics"),
            sample_rate=m.get("sample_rate"),
            depth_unit=None if m.get("ros") else m.get("depth_unit"),
        )
        if kind is StreamKind.POINTS and spec.msgtype != POINTS:
            raise ValueError(f"{name}: point clouds are published as PointCloud2")
        if spec.topic in used:
            first = next(o for o in out if o.topic == spec.topic)
            if (
                first.field is not None
                and spec.field is not None
                and first.msgtype == spec.msgtype
                and spec.kind not in (StreamKind.CAMERA, StreamKind.DEPTH, StreamKind.POINTS)
            ):
                first.also = [*(first.also or []), (name, spec.field)]
                continue
            raise ValueError(
                f"streams {used[spec.topic]!r} and {name!r} both map to {spec.topic}; give one "
                "of them another topic (overrides)"
            )
        used[spec.topic] = name
        if kind in (StreamKind.CAMERA, StreamKind.DEPTH) and _has_intrinsics(manifest, name):
            ns = spec.topic.rsplit("/", 1)[0] or ""
            spec.info_topic = f"{ns}/camera_info"
        out.append(spec)
    return out


def _has_intrinsics(manifest: Mapping[str, Any], name: str) -> bool:
    """Whether any episode has intrinsics for the stream (see `GsxDataset.intrinsics`)."""
    return bool(manifest["streams"][name].get("intrinsics")) or any(
        (e.get("intrinsics") or {}).get(name) for e in manifest.get("episodes", [])
    )


def _norm(msgtype: str) -> str:
    parts = msgtype.split("/")
    return f"{parts[0]}/msg/{parts[1]}" if len(parts) == 2 else msgtype


def typestore(distro: str | None = None) -> Any:
    """The ROS 2 type store messages are built with, with audio_common_msgs registered."""
    from rosbags.typesys import get_types_from_msg

    from gripstream.record.ros2 import typestore_for

    store = typestore_for(distro)
    if "audio_common_msgs/msg/AudioData" not in store.types:
        types: dict[str, Any] = {}
        for name, text in _AUDIO_DEFS.items():
            types.update(get_types_from_msg(text, name))
        store.register(types)
    return store


# -- message builders --------------------------------------------------------------------------


class MessageBuilder:
    """Builds and serializes messages for `TopicSpec`s with one type store."""

    def __init__(self, store: Any | None = None) -> None:
        self.store = store if store is not None else typestore()
        self.T = self.store.types

    def serialize(self, msg: Any, msgtype: str) -> bytes:
        return bytes(self.store.serialize_cdr(msg, msgtype))

    def header(self, stamp_ns: int, frame_id: str) -> Any:
        return self.T["std_msgs/msg/Header"](stamp=self.time(stamp_ns), frame_id=frame_id)

    def time(self, ns: int) -> Any:
        return self.T["builtin_interfaces/msg/Time"](sec=int(ns // 10**9), nanosec=int(ns % 10**9))

    def clock(self, ns: int) -> bytes:
        return self.serialize(self.T[CLOCK](clock=self.time(ns)), CLOCK)

    def message(
        self,
        spec: TopicSpec,
        value: npt.NDArray[Any],
        stamp_ns: int,
        also: Mapping[str, npt.NDArray[Any]] | None = None,
    ) -> bytes:
        """One sample of `spec.stream` as a serialized message stamped `stamp_ns`; `also`
        holds the samples for `spec.also`'s fields, by field."""
        t = spec.msgtype
        if spec.field is not None:
            return self.serialize(self._with_fields(spec, value, stamp_ns, also or {}), t)
        if t == IMAGE:
            return self.serialize(self._image(spec, value, stamp_ns), t)
        if t == COMPRESSED:
            return self.serialize(self._compressed(spec, value, stamp_ns), t)
        if t == POINTS:
            return self.serialize(self._points(spec, value, stamp_ns), t)
        flat = np.asarray(value, dtype=np.float64).reshape(-1)
        if t == JOINT_STATE:
            return self.serialize(self._joint_state(spec, flat, stamp_ns), t)
        if t.endswith("MultiArray"):
            return self.serialize(self._multiarray(t, flat), t)
        return self.serialize(self._generic(t, flat, spec, stamp_ns), t)

    def camera_info(self, spec: TopicSpec, stamp_ns: int, shape: Sequence[int]) -> bytes:
        intr = dict(spec.intrinsics or {})
        fx, fy, cx, cy = (float(intr[k]) for k in ("fx", "fy", "cx", "cy"))
        h = int(intr.get("height") or shape[0])
        w = int(intr.get("width") or shape[1])
        roi = self.T["sensor_msgs/msg/RegionOfInterest"](
            x_offset=0, y_offset=0, height=0, width=0, do_rectify=False
        )
        msg = self.T[CAMERA_INFO](
            header=self.header(stamp_ns, spec.frame_id),
            height=h,
            width=w,
            distortion_model="plumb_bob",
            d=np.zeros(5),
            k=np.array([fx, 0, cx, 0, fy, cy, 0, 0, 1], dtype=np.float64),
            r=np.eye(3).ravel(),
            p=np.array([fx, 0, cx, 0, 0, fy, cy, 0, 0, 0, 1, 0], dtype=np.float64),
            binning_x=0,
            binning_y=0,
            roi=roi,
        )
        return self.serialize(msg, CAMERA_INFO)

    def audio_info(self, spec: TopicSpec, channels: int) -> bytes:
        msg = self.T[AUDIO_INFO](
            channels=int(channels),
            sample_rate=int(round(spec.sample_rate or 16000)),
            sample_format="S16LE",
            bitrate=0,
            coding_format="wave",
        )
        return self.serialize(msg, AUDIO_INFO)

    def audio(self, spec: TopicSpec, block: npt.NDArray[Any], stamp_ns: int) -> bytes:
        pcm = block
        if pcm.dtype != np.int16:
            pcm = pcm_to_float(pcm) if np.issubdtype(pcm.dtype, np.integer) else pcm
            pcm = np.round(np.clip(pcm.astype(np.float64), -1, 1) * 32767.0).astype(np.int16)
        data = np.frombuffer(np.ascontiguousarray(pcm, dtype="<i2").tobytes(), dtype=np.uint8)
        inner = self.T["audio_common_msgs/msg/AudioData"](data=data)
        if spec.msgtype == AUDIO_STAMPED:
            msg = self.T[AUDIO_STAMPED](header=self.header(stamp_ns, spec.frame_id), audio=inner)
            return self.serialize(msg, AUDIO_STAMPED)
        return self.serialize(inner, "audio_common_msgs/msg/AudioData")

    # -- per type ------------------------------------------------------------------------------

    def _image(self, spec: TopicSpec, value: npt.NDArray[Any], stamp_ns: int) -> Any:
        img = np.asarray(value)
        if spec.kind is StreamKind.DEPTH and spec.depth_unit is not None:
            img = _ros_depth(img, spec.depth_unit)
        enc = (spec.encoding or "").lower()
        if spec.kind is StreamKind.DEPTH or (img.ndim == 2 and img.dtype != np.uint8):
            if img.dtype == np.uint16:
                enc = enc if enc in ("16uc1", "mono16") else "16UC1"
                arr = img.astype("<u2")
            else:
                enc = "32FC1"
                arr = img.astype("<f4")
            h, w = arr.shape[:2]
            step = w * arr.dtype.itemsize
            same = spec.encoding is not None and spec.encoding.lower() == enc.lower()
            enc_out = spec.encoding if same and spec.encoding else enc
        else:
            if img.ndim == 2 or (img.ndim == 3 and img.shape[2] == 1):
                arr = img.reshape(img.shape[0], img.shape[1]).astype(np.uint8)
                enc_out = "mono8"
            else:
                arr = img[..., :3].astype(np.uint8)
                if enc == "bgr8":
                    arr = arr[..., ::-1]
                    enc_out = spec.encoding or "bgr8"
                else:
                    enc_out = "rgb8"
            h, w = arr.shape[:2]
            step = w * (arr.size // (h * w))
        data = np.frombuffer(np.ascontiguousarray(arr).tobytes(), dtype=np.uint8)
        return self.T[IMAGE](
            header=self.header(stamp_ns, spec.frame_id),
            height=int(h),
            width=int(w),
            encoding=enc_out,
            is_bigendian=0,
            step=int(step),
            data=data,
        )

    def _compressed(self, spec: TopicSpec, value: npt.NDArray[Any], stamp_ns: int) -> Any:
        """Always PNG, so the frames a recorder decodes are the ones stored (lossless)."""
        img = np.ascontiguousarray(np.asarray(value)[..., :3].astype(np.uint8))
        try:
            from PIL import Image
        except ImportError as e:  # pragma: no cover
            raise ImportError("CompressedImage topics need Pillow") from e
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="PNG", compress_level=1)
        return self.T[COMPRESSED](
            header=self.header(stamp_ns, spec.frame_id),
            format="png",
            data=np.frombuffer(buf.getvalue(), dtype=np.uint8),
        )

    def _points(self, spec: TopicSpec, value: npt.NDArray[Any], stamp_ns: int) -> Any:
        pts = np.asarray(value, dtype=np.float32)
        n = pts.shape[0]
        colour = pts.shape[1] >= 6
        dtype = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")] + ([("rgb", "<u4")] if colour else [])
        rec = np.zeros(n, dtype=dtype)
        rec["x"], rec["y"], rec["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
        if colour:
            rgb = np.nan_to_num(np.round(pts[:, 3:6] * 255.0)).clip(0, 255).astype(np.uint32)
            rec["rgb"] = (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]
        pf = self.T["sensor_msgs/msg/PointField"]
        flds = [pf(name=c, offset=4 * i, datatype=7, count=1) for i, c in enumerate("xyz")]
        if colour:
            flds.append(pf(name="rgb", offset=12, datatype=6, count=1))
        step = rec.dtype.itemsize
        return self.T[POINTS](
            header=self.header(stamp_ns, spec.frame_id),
            height=1,
            width=n,
            fields=flds,
            is_bigendian=False,
            point_step=step,
            row_step=step * n,
            data=np.frombuffer(rec.tobytes(), dtype=np.uint8),
            is_dense=not bool(np.isnan(pts[:, :3]).any()),
        )

    def _joint_state(self, spec: TopicSpec, flat: npt.NDArray[np.float64], stamp_ns: int) -> Any:
        sizes = list(spec.sizes) if spec.sizes and sum(spec.sizes) == flat.size else [flat.size]
        parts, start = [], 0
        for n in sizes[:3]:
            parts.append(flat[start : start + n])
            start += n
        while len(parts) < 3:
            parts.append(np.zeros(0))
        names = spec.names if spec.names and len(spec.names) == parts[0].size else None
        return self.T[JOINT_STATE](
            header=self.header(stamp_ns, spec.frame_id),
            name=list(names) if names else [f"joint_{i}" for i in range(parts[0].size)],
            position=parts[0],
            velocity=parts[1],
            effort=parts[2],
        )

    def _multiarray(self, msgtype: str, flat: npt.NDArray[np.float64]) -> Any:
        base = _base_of_sequence(self.store, msgtype, "data") or "float64"
        layout = self.T["std_msgs/msg/MultiArrayLayout"](dim=[], data_offset=0)
        return self.T[msgtype](layout=layout, data=flat.astype(_NUMPY.get(base, np.float64)))

    def _generic(
        self, msgtype: str, flat: npt.NDArray[np.float64], spec: TopicSpec, stamp_ns: int
    ) -> Any:
        filler = _Filler(self, flat, spec.sizes, stamp_ns, spec.frame_id)
        try:
            msg = filler.build(msgtype)
        except ValueError:
            filler.pos = -1
        if filler.pos != flat.size:
            raise ValueError(
                f"{spec.stream}: {flat.size} values do not fill a {msgtype}"
                "; give the stream another type in the overrides"
            )
        return msg

    def _with_fields(
        self,
        spec: TopicSpec,
        value: npt.NDArray[Any],
        stamp_ns: int,
        also: Mapping[str, npt.NDArray[Any]],
    ) -> Any:
        """A message with zeros everywhere except `spec.field` (and the fields in `also`),
        which get the samples."""
        assert spec.field is not None
        empty = _Filler(self, np.zeros(0), None, stamp_ns, spec.frame_id, strict=False)
        msg = empty.build(spec.msgtype)
        if spec.msgtype == JOINT_STATE and spec.names:
            msg.name = list(spec.names)
        for path_s, val, sizes in [(spec.field, value, spec.sizes)] + [
            (f, v, None) for f, v in also.items()
        ]:
            path = path_s.split(".")
            holder = msg
            for p in path[:-1]:
                holder = getattr(holder, p)
            cur = getattr(holder, path[-1])
            flat = np.asarray(val, dtype=np.float64).reshape(-1)
            if isinstance(cur, np.ndarray):
                setattr(
                    holder,
                    path[-1],
                    flat.astype(cur.dtype if cur.dtype.kind in "biuf" else np.float64),
                )
            elif isinstance(cur, (bool, int, float)) and flat.size == 1:
                setattr(holder, path[-1], type(cur)(flat[0]))
            else:
                sub = _Filler(self, flat, sizes, stamp_ns, spec.frame_id).build(
                    type(cur).__msgtype__
                )
                setattr(holder, path[-1], sub)
        if spec.msgtype == JOINT_STATE and len(msg.name) != len(msg.position):
            msg.name = [f"joint_{i}" for i in range(len(msg.position))]
        return msg


_NUMPY: dict[str, Any] = {
    "float64": np.float64,
    "float32": np.float32,
    "int8": np.int8,
    "uint8": np.uint8,
    "byte": np.uint8,
    "char": np.uint8,
    "int16": np.int16,
    "uint16": np.uint16,
    "int32": np.int32,
    "uint32": np.uint32,
    "int64": np.int64,
    "uint64": np.uint64,
    "bool": np.bool_,
}


def _base_of_sequence(store: Any, msgtype: str, name: str) -> str | None:
    for fname, (node, desc) in store.fielddefs[msgtype][1]:
        if fname == name and int(node) in (3, 4) and int(desc[0][0]) == 1:
            return str(desc[0][1][0])
    return None


class _Filler:
    """Builds a message of any type from a flat vector in `flatten_numeric` order: headers get
    the stamp, covariances zeros, strings "", numbers the next values. Arrays take their fixed
    length; sequences take the next recorded leaf size, or the rest of the vector."""

    def __init__(
        self,
        builder: MessageBuilder,
        flat: npt.NDArray[np.float64],
        sizes: list[int] | None,
        stamp_ns: int,
        frame_id: str,
        strict: bool = True,
    ) -> None:
        self.b = builder
        self.flat = flat
        self.sizes = list(sizes) if sizes is not None else None
        self.stamp_ns = stamp_ns
        self.frame_id = frame_id
        self.pos = 0
        self.strict = strict

    def _take(self, n: int) -> npt.NDArray[np.float64]:
        out = self.flat[self.pos : self.pos + n]
        if out.size < n:
            if self.strict:
                raise ValueError("too few values for the message type")
            out = np.concatenate([out, np.zeros(n - out.size)])
        self.pos += n
        return out

    def _size(self, fixed: int | None) -> int:
        if self.sizes:
            n = self.sizes.pop(0)
            return n
        if fixed is not None:
            return fixed
        return max(0, self.flat.size - self.pos) if self.strict else 0

    def build(self, msgtype: str) -> Any:
        store, T = self.b.store, self.b.T  # noqa: N806
        _, flds = store.fielddefs[msgtype]
        names = {f for f, _ in flds}
        multi = {"layout", "data"} <= names
        kwargs: dict[str, Any] = {}
        for fname, (node, desc) in flds:
            node = int(node)
            if fname == "header" and node == 2:
                kwargs[fname] = self.b.header(self.stamp_ns, self.frame_id)
                continue
            if multi and fname == "layout":
                kwargs[fname] = T["std_msgs/msg/MultiArrayLayout"](dim=[], data_offset=0)
                continue
            skip = fname.endswith("covariance")
            kwargs[fname] = self._value(node, desc, skip)
        return T[msgtype](**kwargs)

    def _value(self, node: int, desc: Any, skip: bool) -> Any:
        if node == 1:  # base type
            base = str(desc[0])
            if base == "string":
                return ""
            if skip:
                return _NUMPY.get(base, float)(0)
            v = float(self._take(1)[0])
            if base == "bool":
                return bool(v)
            if base.startswith(("int", "uint", "byte", "char")):
                return int(round(v))
            return v
        if node == 2:  # nested message
            return self.build(str(desc))
        sub_node, sub_desc = int(desc[0][0]), desc[0][1]
        fixed = int(desc[1]) if node == 3 else None
        if sub_node == 1:
            base = str(sub_desc[0])
            if base == "string":
                return [""] * (fixed or 0)
            dt = _NUMPY.get(base, np.float64)
            if skip:
                return np.zeros(fixed or 0, dtype=dt)
            n = self._size(fixed)
            return self._take(n).astype(dt)
        n = self._size(fixed) if fixed is None else fixed
        return [self._value(sub_node, sub_desc, skip) for _ in range(n)]


# -- episodes ----------------------------------------------------------------------------------


def episode_messages(
    ds: Any,
    pos: int,
    specs: Sequence[TopicSpec],
    base_ns: int,
    builder: MessageBuilder | None = None,
    batch: int = 8,
) -> Iterator[tuple[int, int, bytes]]:
    """Messages of episode `pos` in time order: (stamp in ns, index into the topic list, CDR
    bytes). Topic indices are `specs` order, then one per CameraInfo topic and one per audio
    info topic (see `extra_topics`). Header stamps are `base_ns` plus the sample time."""
    b = builder or MessageBuilder()
    extras = extra_topics(specs)
    extra_index = {t: len(specs) + i for i, (t, _) in enumerate(extras)}
    # (stamp, topic index, tie breaker, the message, the rest of that stream)
    heads: list[tuple[int, int, int, tuple[int, int, bytes], Iterator[tuple[int, int, bytes]]]]
    heads = []
    for k, spec in enumerate(specs):
        it = _stream_messages(ds, pos, spec, k, base_ns, b, batch, extra_index)
        first = next(it, None)
        if first is not None:
            heads.append((first[0], k, 0, first, it))
    heapq.heapify(heads)
    seq = 1
    while heads:
        _, k, _, item, it = heapq.heappop(heads)
        yield item
        nxt = next(it, None)
        if nxt is not None:
            heapq.heappush(heads, (nxt[0], k, seq, nxt, it))
            seq += 1


def _ros_depth(depth: npt.NDArray[Any], unit: float) -> npt.NDArray[Any]:
    """A depth image as ROS has them (REP 118): 16-bit millimetres (16UC1) or float metres (32FC1).
    Depth in any other unit or type becomes float metres, NaN where nothing was measured."""
    from gripstream.depth import depth_in_metres, same_unit

    if same_unit(unit, 0.001) and depth.dtype == np.uint16:
        return depth
    if same_unit(unit, 1.0) and depth.dtype.kind == "f":
        return depth
    metres = depth_in_metres(depth, unit)
    metres[metres == 0] = np.nan
    return metres


def extra_topics(specs: Sequence[TopicSpec]) -> list[tuple[str, str]]:
    """CameraInfo and AudioInfo topics published next to the streams' own topics."""
    out: list[tuple[str, str]] = []
    for s in specs:
        if s.info_topic:
            out.append((s.info_topic, CAMERA_INFO))
        if s.kind is StreamKind.AUDIO:
            out.append((s.topic.rsplit("/", 1)[0] + "/audio_info", AUDIO_INFO))
    return out


def _stream_messages(
    ds: Any,
    pos: int,
    spec: TopicSpec,
    k: int,
    base_ns: int,
    b: MessageBuilder,
    batch: int,
    extra_index: Mapping[str, int],
) -> Iterator[tuple[int, int, bytes]]:
    ts = ds.timestamps(pos, spec.stream)
    stamps = base_ns + np.round(ts * 1e9).astype(np.int64)
    n = ts.shape[0]
    if spec.kind is StreamKind.AUDIO:
        spec = replace(spec, sample_rate=ds.sample_rate(pos, spec.stream) or spec.sample_rate)
        info_k = extra_index[spec.topic.rsplit("/", 1)[0] + "/audio_info"]
        data = ds.read(pos, spec.stream)
        channels = data.shape[1] if data.ndim == 2 else 1
        if n:
            yield int(stamps[0]), info_k, b.audio_info(spec, channels)
        rate = float(spec.sample_rate or 16000)
        block = max(1, int(round(rate * _AUDIO_BLOCK_S)))
        for s in range(0, n, block):
            yield int(stamps[s]), k, b.audio(spec, data[s : s + block], int(stamps[s]))
        return
    if spec.depth_unit is not None:
        spec = replace(spec, depth_unit=ds.depth_unit(pos, spec.stream))
    cam_info = extra_index.get(spec.info_topic or "")
    if cam_info is not None:  # each episode has its own intrinsics, or none
        spec = replace(spec, intrinsics=ds.intrinsics(pos, spec.stream))
        if spec.intrinsics is None:
            cam_info = None
    parts = [
        (stream, fld) for stream, fld in spec.also or [] if ds.timestamps(pos, stream).shape[0] == n
    ]
    for s in range(0, n, batch):
        e = min(n, s + batch)
        values = ds.read(pos, spec.stream, s, e)
        more = {fld: ds.read(pos, stream, s, e) for stream, fld in parts}
        for i, v in enumerate(values):
            stamp = int(stamps[s + i])
            if cam_info is not None:
                yield stamp, cam_info, b.camera_info(spec, stamp, v.shape)
            also = {fld: arr[i] for fld, arr in more.items()}
            yield stamp, k, b.message(spec, v, stamp, also)
