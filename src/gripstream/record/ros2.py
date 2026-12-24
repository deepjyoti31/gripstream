"""ROS 2 topics into a `Recorder`: `gripstream record`.

Topics become streams exactly as `gripstream pack` turns a ROS recording into one (see
`gripstream.ingest.ros`): the same automatic topic choice and stream names, or the same
mapping file; `header.stamp` as the sample time when it is set, otherwise the receive time on
the node's clock (bag time with `use_sim_time`). A bag replayed through `gripstream record`
therefore gives the episodes `gripstream pack` makes from the bag file.

Messages arrive serialized (`raw=True` subscriptions) and are decoded with the same `rosbags`
type store as offline packing, so the conversion code is shared. `RosTopicRecorder` holds that
logic and needs no ROS install; `run_ros2` adds the `rclpy` node: subscriptions, the
`~/start`, `~/stop` and `~/discard` services (`std_srvs/srv/Trigger`) and a timer for the
idle and duration limits.
"""

from __future__ import annotations

import json
import os
import queue
import struct
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from gripstream.ingest.ros import (
    _INFO_TYPE,
    DEPTH_ENCODINGS,
    ROSReader,
    UnsupportedImage,
    _norm_type,
    _Plan,
    _stamp_ns,
    _stream_name,
    is_depth_encoding,
    resample_points,
    ros_origin,
)
from gripstream.record.control import EpisodeControl
from gripstream.record.recorder import Recorder
from gripstream.schema import StreamKind


class _LivePlanner(ROSReader):
    """`ROSReader`'s automatic topic choice without a recording to read: no message is known
    yet, so every Image topic is planned as a colour camera and `RosTopicRecorder` turns it
    into a depth stream when the first message has a depth encoding."""

    def __init__(self) -> None:  # no recording to open
        pass

    @staticmethod
    def _first_message(reader: Any, conn: Any) -> Any:
        return None


def topic_plans(
    topics: Mapping[str, str], mapping: Mapping[str, Mapping[str, Any]] | None = None
) -> list[_Plan]:
    """Stream plans for live topics (`{topic: message type}`), as `ROSReader` makes them."""
    if mapping is not None:
        return [ROSReader._plan_from_mapping(n, dict(d)) for n, d in mapping.items()]
    conns = [SimpleNamespace(topic=t, msgtype=_norm_type(m)) for t, m in sorted(topics.items())]
    return _LivePlanner()._auto_plans(SimpleNamespace(connections=conns))


def info_candidates(topic: str) -> list[str]:
    """CameraInfo topics for an image topic, best first (as `ROSReader` looks them up)."""
    ns = topic.rsplit("/", 1)[0]
    return [f"{ns}/camera_info", f"{ns.rsplit('/', 1)[0]}/camera_info"]


def typestore_for(distro: str | None = None) -> Any:
    """The `rosbags` type store of a ROS 2 distro (default: `$ROS_DISTRO`, else Humble)."""
    from rosbags.typesys import Stores, get_typestore

    name = f"ROS2_{(distro or os.environ.get('ROS_DISTRO') or 'humble').upper()}"
    return get_typestore(getattr(Stores, name, Stores.ROS2_HUMBLE))


def register_types(store: Any, msgtypes: list[str]) -> list[str]:
    """Add message types a store lacks from installed `.msg` files; returns those still missing."""
    from rosbags.typesys import get_types_from_msg

    missing = [_norm_type(m) for m in msgtypes if _norm_type(m) not in store.types]
    left: list[str] = []
    for _ in range(4):  # nested custom types may need a few rounds
        left = []
        for m in missing:
            pkg, _, name = m.split("/")
            path = _find_msg(pkg, name)
            if path is None:
                left.append(m)
                continue
            try:
                store.register(get_types_from_msg(path.read_text(), m))
            except Exception:  # noqa: BLE001
                left.append(m)
        if not left or left == missing:
            break
        missing = left
    return left


def _find_msg(pkg: str, name: str) -> Path | None:
    for prefix in os.environ.get("AMENT_PREFIX_PATH", "").split(os.pathsep):
        p = Path(prefix) / "share" / pkg / "msg" / f"{name}.msg"
        if prefix and p.is_file():
            return p
    return None


@dataclass
class TopicStats:
    received: int = 0
    recorded: int = 0
    last_ns: int | None = None


class RosTopicRecorder:
    """Decode serialized ROS 2 messages and add them to a `Recorder` (no rclpy needed).

    `handle(topic, msgtype, data, recv_ns)` is what a raw subscription callback calls.

    probe_depth: Image topics planned as colour cameras become depth streams when their first
        message has a depth encoding (16UC1, mono16, 32FC1), as offline packing decides it.
    info_topics: CameraInfo topics that are published; the one in an image topic's namespace
        gives that stream's intrinsics (`topics` then lists it, to subscribe to).
    """

    def __init__(
        self,
        recorder: Recorder,
        plans: list[_Plan],
        *,
        control: EpisodeControl | None = None,
        use_header_stamp: bool = True,
        typestore: Any = None,
        log: Callable[[str], None] | None = None,
        probe_depth: bool = True,
        info_topics: Iterable[str] = (),
    ) -> None:
        self.recorder = recorder
        self.control = control
        self.plans = plans
        self.use_header_stamp = use_header_stamp
        self.store = typestore if typestore is not None else typestore_for()
        self.log = log or (lambda _msg: None)
        self.by_topic: dict[str, list[_Plan]] = {}
        for p in plans:
            self.by_topic.setdefault(p.topic, []).append(p)
        recorder.kinds.update({p.name: p.kind for p in plans})
        self.skipped: dict[str, str] = {}  # stream -> reason, for the whole session
        self.stats: dict[str, TopicStats] = {t: TopicStats() for t in self.by_topic}
        self._lock = threading.Lock()
        self._first_stamp: int | None = None  # first header stamp and first receive time seen,
        self._first_recv: int | None = None  # to warn when they come from different clocks
        self._warned_clock = False
        self.lag: dict[str, Any] = {}  # queue peak and slowest message, set by run_ros2
        # image plans whose first message decides camera or depth
        self._probe = {
            id(p)
            for p in plans
            if probe_depth and p.kind is StreamKind.CAMERA and p.convert == "image"
        }
        # CameraInfo topic -> [(image plan, rank)]: rank 0 is the image topic's own namespace
        self._info_for: dict[str, list[tuple[_Plan, int]]] = {}
        published = set(info_topics)
        for p in plans:
            if p.kind in (StreamKind.CAMERA, StreamKind.DEPTH):
                for rank, cand in enumerate(info_candidates(p.topic)):
                    if cand in published:
                        self._info_for.setdefault(cand, []).append((p, rank))
        self._intrinsics: dict[int, tuple[int, dict[str, Any]]] = {}  # id(plan) -> rank, value
        self._units: dict[int, float] = {}  # id(plan) -> metres per depth step
        self._origin: dict[str, dict[str, Any]] = {}  # stream -> ROS origin (manifest "ros")

    @property
    def topics(self) -> list[str]:
        """Topics to subscribe to: the planned ones and the CameraInfo topics they use."""
        return sorted(set(self.by_topic) | set(self._info_for))

    @property
    def info_topics(self) -> list[str]:
        return sorted(self._info_for)

    def handle(self, topic: str, msgtype: str, data: bytes | memoryview, recv_ns: int) -> None:
        if topic in self._info_for:
            self._camera_info(topic, msgtype, data)
            return
        plans = self.by_topic.get(topic)
        if not plans:
            return
        st = self.stats[topic]
        st.received += 1
        msg = None
        if any(id(p) in self._probe for p in plans):  # decide camera or depth, even when idle
            msg = self.store.deserialize_cdr(bytes(data), _norm_type(msgtype))
            self._resolve(plans, msg)
        recording = self.control.on_data() if self.control else self.recorder.recording
        if not recording:
            return
        if all(p.name in self.skipped for p in plans):
            return
        if msg is None:
            msg = self.store.deserialize_cdr(bytes(data), _norm_type(msgtype))
        stamp = _stamp_ns(msg) if self.use_header_stamp else None
        ns = stamp if stamp is not None else recv_ns
        self._check_clocks(stamp, recv_ns)
        for p in plans:
            if p.name in self.skipped:
                continue
            if p.kind is StreamKind.AUDIO:
                self._skip(p.name, "live audio is not recorded yet; pack the bag with the audio")
                continue
            try:
                value = ROSReader._convert(p, msg, msgtype)
            except UnsupportedImage as e:  # e.g. a Bayer image: not a camera stream
                self._skip(p.name, str(e))
                continue
            if p.kind is StreamKind.DEPTH and id(p) not in self._units:
                self._depth_unit(p, msg)
            elif p.kind is StreamKind.POINTS and p.num_points is not None:
                value = resample_points(value, p.num_points)
            elif p.kind in (StreamKind.STATE, StreamKind.ACTION, StreamKind.WRENCH):
                value = np.asarray(value, dtype=np.float32)
                if value.size == 0:  # e.g. JointState without velocity, as offline
                    continue
            if p.name not in self._origin:  # topic and type, for `gripstream play`
                self._origin[p.name] = ros_origin(p, msg, msgtype)
                self.recorder.update_metadata({"ros": {p.name: self._origin[p.name]}})
            try:
                self.recorder.add(p.name, value, t_ns=ns)
            except ValueError as e:  # size changed mid-episode: drop the stream, say so once
                self._skip(p.name, str(e))
                self.recorder.drop_stream(p.name)
                continue
            st.recorded += 1
            st.last_ns = ns

    def _resolve(self, plans: list[_Plan], msg: Any) -> None:
        """First message of an auto-planned Image topic: a depth encoding makes it depth."""
        for p in plans:
            if id(p) not in self._probe:
                continue
            self._probe.discard(id(p))
            if is_depth_encoding(getattr(msg, "encoding", "")):
                self.recorder.kinds.pop(p.name, None)
                p.kind, p.convert = StreamKind.DEPTH, "depth"
                p.name = _stream_name(p.topic, StreamKind.DEPTH)
                self.recorder.kinds[p.name] = StreamKind.DEPTH
            self._push_metadata()

    def _depth_unit(self, p: _Plan, msg: Any) -> None:
        unit = DEPTH_ENCODINGS[str(msg.encoding).lower()][1]  # None: float metres already
        if unit is not None:
            self._units[id(p)] = p.unit or unit
            self._push_metadata()

    def _camera_info(self, topic: str, msgtype: str, data: bytes | memoryview) -> None:
        """Note the intrinsics of the image topics a CameraInfo is for. They may change during a
        session, when a camera is swapped between two episodes."""
        todo = [
            (p, rank)
            for p, rank in self._info_for[topic]
            if id(p) not in self._intrinsics or self._intrinsics[id(p)][0] >= rank
        ]
        if not todo:
            return
        msg = self.store.deserialize_cdr(bytes(data), _norm_type(msgtype))
        k = getattr(msg, "k", getattr(msg, "K", None))
        if k is None or not float(np.asarray(k)[0]):
            return
        from gripstream.depth import Intrinsics

        value = Intrinsics.from_k(list(np.asarray(k)), int(msg.width), int(msg.height)).to_dict()
        if any(self._intrinsics.get(id(p)) != (rank, value) for p, rank in todo):
            self._intrinsics.update({id(p): (rank, value) for p, rank in todo})
            self._push_metadata()

    def _push_metadata(self) -> None:
        """Hand intrinsics and depth units of streams whose kind is settled to the recorder."""
        settled = [p for p in self.plans if id(p) not in self._probe]
        intr = {p.name: self._intrinsics[id(p)][1] for p in settled if id(p) in self._intrinsics}
        units = {p.name: self._units[id(p)] for p in settled if id(p) in self._units}
        meta: dict[str, Any] = {}
        if intr:
            meta["intrinsics"] = intr
        if units:
            meta["depth_units"] = units
        if meta:
            self.recorder.update_metadata(meta)

    def _check_clocks(self, stamp: int | None, recv_ns: int) -> None:
        if self._warned_clock:
            return
        if stamp is not None:
            self._first_stamp = self._first_stamp or stamp
        else:
            self._first_recv = self._first_recv or recv_ns
        if self._first_stamp and self._first_recv:
            gap = abs(self._first_stamp - self._first_recv) / 1e9
            if gap > 60:
                self._warned_clock = True
                self.log(
                    f"header stamps and receive times are {gap:.0f} s apart, so streams without "
                    "a header will not line up with the others; replaying a bag? run ros2 bag "
                    "play with --clock and gripstream record with --use-sim-time"
                )

    def _skip(self, name: str, reason: str) -> None:
        with self._lock:
            if name not in self.skipped:
                self.skipped[name] = reason
                self.log(f"skipping stream {name}: {reason}")

    @property
    def unused_topics(self) -> set[str]:
        """Topics all of whose streams are skipped: their subscriptions can go."""
        return {t for t, ps in self.by_topic.items() if all(p.name in self.skipped for p in ps)}


# -- rclpy node -------------------------------------------------------------------------------


_CALL = object()  # marks a control call in the worker queue
_BIG_TYPES = {
    "sensor_msgs/msg/Image",
    "sensor_msgs/msg/CompressedImage",
    "sensor_msgs/msg/PointCloud2",
}

# never recorded unless asked for by name: ROS plumbing and rosbag2's own topics
INFRA_TOPICS = {
    "/parameter_events",
    "/clock",
    "/rosout",
    "/events/read_split",
    "/events/write_split",
}


def discover_topics(node: Any, wanted: list[str] | None, seconds: float) -> dict[str, str]:
    """`{topic: type}` of published topics (all of them, or `wanted`), waiting up to `seconds`."""
    import rclpy

    end = time.monotonic() + seconds
    found: dict[str, str] = {}
    while True:
        for name, types in node.get_topic_names_and_types():
            if not types or (wanted is not None and name not in wanted):
                continue
            if wanted is None and (name in INFRA_TOPICS or name.startswith("/rosbag2_")):
                continue
            found[name] = types[0]
        if wanted is not None and set(wanted) <= set(found):
            break
        if time.monotonic() >= end:
            break
        rclpy.spin_once(node, timeout_sec=0.1)
    return found


def _qos_for(node: Any, topic: str, depth: int) -> Any:
    from rclpy.qos import (
        DurabilityPolicy,
        HistoryPolicy,
        QoSProfile,
        ReliabilityPolicy,
    )

    infos = node.get_publishers_info_by_topic(topic)
    reliable = bool(infos) and all(
        i.qos_profile.reliability == ReliabilityPolicy.RELIABLE for i in infos
    )
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=depth,
        reliability=ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
    )


def _wanted_topics(
    topics: list[str] | None, mapping: Mapping[str, Mapping[str, str]] | None
) -> list[str] | None:
    if mapping is not None:
        return sorted({d["topic"] for d in mapping.values()})
    return list(topics) if topics else None


def _prepare(
    recorder: Recorder,
    control: EpisodeControl,
    found: dict[str, str],
    every: Mapping[str, str],
    wanted: list[str] | None,
    mapping: Mapping[str, Mapping[str, str]] | None,
    use_header_stamp: bool,
    log: Callable[[str], None],
) -> tuple[RosTopicRecorder, dict[str, str]]:
    """Plans and a `RosTopicRecorder` for discovered topics; returns it and `{topic: type}`
    of everything to subscribe to (CameraInfo topics included)."""
    found = dict(found)
    if wanted is not None and set(wanted) - set(found):
        log(f"waiting on topics with no publisher yet: {sorted(set(wanted) - set(found))}")
    store = typestore_for()
    missing = register_types(store, list(found.values()))
    for t, m in list(found.items()):
        if _norm_type(m) in missing:
            log(f"skipping {t}: no message definition for {m}")
            del found[t]
    plans = topic_plans(found, mapping)
    # camera calibration, also when a mapping or --topic names only the image topics
    for name, msgtype in every.items():
        if _norm_type(msgtype) == _INFO_TYPE:
            found.setdefault(name, msgtype)
    rtr = RosTopicRecorder(
        recorder,
        plans,
        control=control,
        use_header_stamp=use_header_stamp,
        typestore=store,
        log=log,
        probe_depth=mapping is None,
        info_topics=[t for t, m in found.items() if _norm_type(m) == _INFO_TYPE],
    )
    return rtr, found


def run_ros2(
    recorder: Recorder,
    control: EpisodeControl,
    *,
    topics: list[str] | None = None,
    mapping: Mapping[str, Mapping[str, str]] | None = None,
    discover_seconds: float = 2.0,
    use_sim_time: bool = False,
    use_header_stamp: bool = True,
    node_name: str = "gripstream_recorder",
    queue_depth: int = 5000,
    image_queue_depth: int = 300,
    log: Callable[[str], None] = print,
    status_every: float = 0.0,
    on_ready: Callable[[RosTopicRecorder], None] | None = None,
    status_json: Callable[[], dict[str, Any]] | None = None,
    on_tick: Callable[[], None] | None = None,
) -> RosTopicRecorder:
    """Subscribe to topics and record until `control` finishes (or Ctrl-C). Needs `rclpy`.

    Besides the ~/start, ~/stop and ~/discard services, the node takes commands as text on
    ~/command (std_msgs/String: start, stop, toggle, discard, save, drop) and, with
    `status_json`, publishes that status as JSON on ~/status once a second. `on_tick` runs
    once a second (the service's disk guard and uploads).
    """
    try:
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.parameter import Parameter
    except ImportError as e:
        raise ImportError(
            "gripstream record needs rclpy from a ROS 2 install: source /opt/ros/<distro>/"
            "setup.bash and use a Python environment that can import rclpy"
        ) from e

    own_context = not rclpy.ok()
    if own_context:
        rclpy.init()
    node = rclpy.create_node(
        node_name,
        parameter_overrides=[Parameter("use_sim_time", value=use_sim_time)],
    )
    try:
        wanted = _wanted_topics(topics, mapping)
        found = discover_topics(node, wanted, discover_seconds)
        every = {name: types[0] for name, types in node.get_topic_names_and_types() if types}
        rtr, found = _prepare(
            recorder, control, found, every, wanted, mapping, use_header_stamp, log
        )
        plans = rtr.plans
        from rosidl_runtime_py.utilities import get_message

        clock = node.get_clock()
        # Callbacks only queue the serialized message; a worker thread decodes and writes it.
        # The executor then drains DDS at once even when a write or a decode is slow, and
        # control calls from services go through the same queue, in order with the data.
        work: queue.SimpleQueue[Any] = queue.SimpleQueue()
        lag = {"max_queue": 0, "max_handle_ms": 0.0}

        def worker() -> None:
            while True:
                item = work.get()
                if item is None:
                    return
                if item[0] is _CALL:
                    _, fn, fut = item
                    try:
                        fut.set_result(fn())
                    except Exception as e:  # noqa: BLE001
                        fut.set_exception(e)
                    continue
                t = time.perf_counter()
                try:
                    rtr.handle(*item)
                except Exception as e:  # noqa: BLE001
                    log(f"error on {item[0]}: {type(e).__name__}: {e}")
                lag["max_handle_ms"] = max(lag["max_handle_ms"], (time.perf_counter() - t) * 1e3)

        thread = threading.Thread(target=worker, name="gsx-ros2-worker", daemon=True)
        thread.start()
        subs: dict[str, Any] = {}
        for topic in rtr.topics:
            msgtype = found.get(topic)
            if msgtype is None:
                log(f"skipping {topic}: no publisher found to learn its message type")
                continue
            cls = get_message(msgtype)

            def cb(data: bytes, topic: str = topic, msgtype: str = msgtype) -> None:
                control.touch()
                work.put((topic, msgtype, data, clock.now().nanoseconds))
                n = work.qsize()
                if n > lag["max_queue"]:
                    lag["max_queue"] = n

            big = _norm_type(msgtype) in _BIG_TYPES
            depth = image_queue_depth if big else queue_depth
            subs[topic] = node.create_subscription(
                cls, topic, cb, _qos_for(node, topic, depth), raw=True
            )
        log(f"recording {len(plans)} streams from {len(subs)} topics: {', '.join(rtr.topics)}")

        from std_srvs.srv import Trigger

        def service(action: Callable[[], Any], verb: str) -> Callable[[Any, Any], Any]:
            def handler(_req: Any, resp: Any) -> Any:
                fut: Future[Any] = Future()
                work.put((_CALL, action, fut))  # after the messages that arrived before it
                out = fut.result(timeout=30)
                resp.success = out is not None
                idx = out if isinstance(out, int) else getattr(out, "index", None)
                resp.message = f"episode {idx} {verb}" if out is not None else "not recording"
                return resp

            return handler

        node.create_service(Trigger, "~/start", service(control.start, "started"))
        node.create_service(Trigger, "~/stop", service(control.stop, "stopped"))
        node.create_service(Trigger, "~/discard", service(control.discard, "discarded"))
        from gripstream.record.service import run_command

        def text_command(msg: Any) -> None:
            fut: Future[Any] = Future()
            cmd = str(msg.data)
            work.put((_CALL, lambda: log(run_command(control, cmd)["message"]), fut))

        try:
            from std_msgs.msg import String

            node.create_subscription(String, "~/command", text_command, 10)
            status_pub = node.create_publisher(String, "~/status", 10) if status_json else None
        except ImportError:  # pragma: no cover - std_msgs is in every ROS 2 install
            String, status_pub = None, None
        from rclpy.clock import Clock, ClockType

        steady = Clock(clock_type=ClockType.STEADY_TIME)  # sim time stops when a bag does

        def tick() -> None:
            if work.empty():  # not idle while messages wait in the queue
                control.tick()

        node.create_timer(0.1, tick, clock=steady)

        def each_second() -> None:
            if on_tick is not None:
                on_tick()
            if status_pub is not None and status_json is not None:
                m = String()
                m.data = json.dumps(status_json(), default=str)
                status_pub.publish(m)

        node.create_timer(1.0, each_second, clock=steady)
        if status_every > 0:

            def status() -> None:
                s = recorder.status()
                if s["recording"]:
                    counts = ", ".join(
                        f"{k.removeprefix('observation.')}={v}" for k, v in s["samples"].items()
                    )
                    log(f"episode {s['episode']} {s['duration_s']:.1f} s: {counts}")

            node.create_timer(status_every, status, clock=steady)
        if on_ready is not None:
            on_ready(rtr)
        try:  # the C++ events executor takes messages far faster where the distro has it
            from rclpy.experimental import EventsExecutor

            executor = EventsExecutor()
        except ImportError:
            executor = SingleThreadedExecutor()
        executor.add_node(node)
        try:
            while not control.done and rclpy.ok():
                executor.spin_once(timeout_sec=0.05)
                for t in rtr.unused_topics & set(subs):  # e.g. depth images: stop receiving
                    node.destroy_subscription(subs.pop(t))
        except KeyboardInterrupt:
            pass
        work.put(None)  # finish what is queued
        thread.join()
        rtr.lag = dict(lag)
        log(
            f"queue peak {lag['max_queue']} messages, slowest message {lag['max_handle_ms']:.1f} ms"
        )
        return rtr
    finally:
        node.destroy_node()
        if own_context and rclpy.ok():
            rclpy.shutdown()


# -- ROS 2 in another Python (JetPack 5: rclpy for Python 3.8 only) ----------------------------

BRIDGE_SCRIPT = Path(__file__).with_name("ros_bridge.py")


class _BridgeProcess:
    """The `ros_bridge.py` child: JSON requests in, frames out."""

    def __init__(self, python: str, node_name: str, use_sim_time: bool) -> None:
        import subprocess

        cmd = [python, str(BRIDGE_SCRIPT), "--node-name", node_name]
        if use_sim_time:
            cmd.append("--use-sim-time")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.fd = self.proc.stdout.fileno()
        self.buf = bytearray()
        self._wlock = threading.Lock()

    def send(self, **obj: Any) -> None:
        assert self.proc.stdin is not None
        with self._wlock:
            try:
                self.proc.stdin.write(json.dumps(obj).encode() + b"\n")
                self.proc.stdin.flush()
            except (BrokenPipeError, OSError):
                pass

    def next_frame(self, timeout: float) -> tuple[int, bytes] | None:
        """The next frame; None after `timeout` with no complete frame. EOFError at exit."""
        import select

        hdr = _BRIDGE_HEADER.size
        while True:
            if len(self.buf) >= hdr:
                kind, n = _BRIDGE_HEADER.unpack_from(self.buf)
                if len(self.buf) >= hdr + n:
                    payload = bytes(self.buf[hdr : hdr + n])
                    del self.buf[: hdr + n]
                    return kind, payload
            ready, _, _ = select.select([self.fd], [], [], timeout)
            if not ready:
                return None
            chunk = os.read(self.fd, 1 << 20)
            if not chunk:
                raise EOFError("the ROS bridge exited")
            self.buf += chunk

    def event(self, op: str, timeout: float) -> dict[str, Any]:
        """Wait for one JSON event `op`; messages before it are not expected here."""
        end = time.monotonic() + timeout
        while True:
            left = end - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"the ROS bridge sent no {op!r} in {timeout:.0f} s")
            f = self.next_frame(left)
            if f is None or f[0] != 1:
                continue
            ev = json.loads(f[1])
            if ev.get("op") == op:
                return dict(ev)

    def close(self, timeout: float = 10.0) -> None:
        self.send(op="quit")
        assert self.proc.stdin is not None
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout)
        except Exception:  # noqa: BLE001
            self.proc.kill()
            self.proc.wait()


_BRIDGE_HEADER = struct.Struct("<BI")  # ros_bridge.HEADER
_BRIDGE_MSG = struct.Struct("<HQ")  # ros_bridge.MSG_HEADER


def run_ros_bridge(
    recorder: Recorder,
    control: EpisodeControl,
    *,
    python: str,
    topics: list[str] | None = None,
    mapping: Mapping[str, Mapping[str, str]] | None = None,
    discover_seconds: float = 2.0,
    use_sim_time: bool = False,
    use_header_stamp: bool = True,
    node_name: str = "gripstream_recorder",
    queue_depth: int = 5000,
    image_queue_depth: int = 300,
    log: Callable[[str], None] = print,
    status_every: float = 0.0,
    on_ready: Callable[[RosTopicRecorder], None] | None = None,
    status_json: Callable[[], dict[str, Any]] | None = None,
    on_tick: Callable[[], None] | None = None,
) -> RosTopicRecorder:
    """`run_ros2` with `rclpy` in another Python (`python`, e.g. JetPack 5's python3).

    The node runs `ros_bridge.py` in that interpreter and passes serialized messages over a
    pipe; decoding, recording and control stay in this process. Message definitions come
    from the ROS install (`AMENT_PREFIX_PATH`), as for `run_ros2`. Same services, ~/command
    and ~/status topics. Stops when `control` finishes, on Ctrl-C or when the bridge exits.
    """
    from gripstream.record.service import run_command

    bridge = _BridgeProcess(python, node_name, use_sim_time)
    lag = {"max_queue": 0, "max_handle_ms": 0.0}
    try:
        wanted = _wanted_topics(topics, mapping)
        bridge.send(op="discover", wanted=wanted, seconds=discover_seconds)
        ev = bridge.event("topics", discover_seconds + 60)
        rtr, found = _prepare(
            recorder, control, ev["found"], ev["all"], wanted, mapping, use_header_stamp, log
        )
        order = [t for t in rtr.topics if t in found]
        for t in rtr.topics:
            if t not in found:
                log(f"skipping {t}: no publisher found to learn its message type")
        reqs = [
            [t, found[t], image_queue_depth if _norm_type(found[t]) in _BIG_TYPES else queue_depth]
            for t in order
        ]
        bridge.send(op="subscribe", topics=reqs)
        sub = bridge.event("subscribed", 60)
        names: list[str | None] = list(sub["topics"])
        types = {t: found[t] for t in order}
        live = {t for t in names if t}
        log(f"recording {len(rtr.plans)} streams from {len(live)} topics: {', '.join(rtr.topics)}")
        if on_ready is not None:
            on_ready(rtr)
        last_status = last_second = time.monotonic()
        try:
            while not control.done:
                now = time.monotonic()
                if now - last_second >= 1.0:
                    last_second = now
                    if on_tick is not None:
                        on_tick()
                    if status_json is not None:
                        bridge.send(op="status", text=json.dumps(status_json(), default=str))
                if status_every > 0 and now - last_status >= status_every:
                    last_status = now
                    s = recorder.status()
                    if s["recording"]:
                        counts = ", ".join(
                            f"{k.removeprefix('observation.')}={v}" for k, v in s["samples"].items()
                        )
                        log(f"episode {s['episode']} {s['duration_s']:.1f} s: {counts}")
                try:
                    f = bridge.next_frame(0)
                    if f is None:  # nothing waiting: apply the idle and duration limits
                        control.tick()
                        f = bridge.next_frame(0.1)
                except EOFError:
                    log("the ROS bridge exited")
                    break
                if f is None:
                    continue
                kind, payload = f
                if kind == 2:
                    index, recv_ns = _BRIDGE_MSG.unpack_from(payload)
                    topic = names[index] if index < len(names) else None
                    if topic is None:
                        continue
                    control.touch()
                    t0 = time.perf_counter()
                    try:
                        rtr.handle(
                            topic, types[topic], memoryview(payload)[_BRIDGE_MSG.size :], recv_ns
                        )
                    except Exception as e:  # noqa: BLE001
                        log(f"error on {topic}: {type(e).__name__}: {e}")
                    ms = (time.perf_counter() - t0) * 1e3
                    lag["max_handle_ms"] = max(lag["max_handle_ms"], ms)
                    gone = [u for u in rtr.unused_topics if u in live]
                    if gone:  # e.g. depth images: stop receiving
                        live -= set(gone)
                        bridge.send(op="unsubscribe", topics=gone)
                    continue
                ev = json.loads(payload)
                if ev.get("op") == "command":
                    res = run_command(control, str(ev.get("command", "")))
                    log(res["message"])
                    if ev.get("id") is not None:
                        bridge.send(op="reply", id=ev["id"], **res)
                elif ev.get("op") == "log":
                    log(str(ev.get("message")))
        except KeyboardInterrupt:
            pass
        rtr.lag = dict(lag)
        log(f"slowest message {lag['max_handle_ms']:.1f} ms")
        return rtr
    finally:
        bridge.close()
