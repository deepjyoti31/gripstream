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

import os
import queue
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from gripstream.ingest.ros import (
    ROSReader,
    UnsupportedImage,
    _norm_type,
    _Plan,
    _stamp_ns,
)
from gripstream.record.control import EpisodeControl
from gripstream.record.recorder import Recorder
from gripstream.schema import StreamKind


def topic_plans(
    topics: Mapping[str, str], mapping: Mapping[str, Mapping[str, str]] | None = None
) -> list[_Plan]:
    """Stream plans for live topics (`{topic: message type}`), as `ROSReader` makes them."""
    if mapping is not None:
        return [ROSReader._plan_from_mapping(n, dict(d)) for n, d in mapping.items()]
    conns = [SimpleNamespace(topic=t, msgtype=_norm_type(m)) for t, m in sorted(topics.items())]
    stub = SimpleNamespace(connections=conns)
    return ROSReader._auto_plans(None, stub)  # type: ignore[arg-type]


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

    @property
    def topics(self) -> list[str]:
        return sorted(self.by_topic)

    def handle(self, topic: str, msgtype: str, data: bytes | memoryview, recv_ns: int) -> None:
        plans = self.by_topic.get(topic)
        if not plans:
            return
        st = self.stats[topic]
        st.received += 1
        recording = self.control.on_data() if self.control else self.recorder.recording
        if not recording:
            return
        if all(p.name in self.skipped for p in plans):
            return
        msg = self.store.deserialize_cdr(bytes(data), _norm_type(msgtype))
        stamp = _stamp_ns(msg) if self.use_header_stamp else None
        ns = stamp if stamp is not None else recv_ns
        self._check_clocks(stamp, recv_ns)
        for p in plans:
            if p.name in self.skipped:
                continue
            try:
                value = ROSReader._convert(p, msg, msgtype)
            except UnsupportedImage as e:  # e.g. a depth image: not a colour camera stream
                self._skip(p.name, str(e))
                continue
            if p.kind is not StreamKind.CAMERA:
                value = np.asarray(value, dtype=np.float32)
                if value.size == 0:  # e.g. JointState without velocity, as offline
                    continue
            try:
                self.recorder.add(p.name, value, t_ns=ns)
            except ValueError as e:  # size changed mid-episode: keep going, say so once
                self._skip(p.name, str(e))
                continue
            st.recorded += 1
            st.last_ns = ns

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
) -> RosTopicRecorder:
    """Subscribe to topics and record until `control` finishes (or Ctrl-C). Needs `rclpy`."""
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
        wanted = list(topics) if topics else None
        if mapping is not None:
            wanted = sorted({d["topic"] for d in mapping.values()})
        found = discover_topics(node, wanted, discover_seconds)
        if wanted is not None and set(wanted) - set(found):
            log(f"waiting on topics with no publisher yet: {sorted(set(wanted) - set(found))}")
        store = typestore_for()
        missing = register_types(store, list(found.values()))
        for t, m in list(found.items()):
            if _norm_type(m) in missing:
                log(f"skipping {t}: no message definition for {m}")
                del found[t]
        plans = topic_plans(found, mapping)
        rtr = RosTopicRecorder(
            recorder,
            plans,
            control=control,
            use_header_stamp=use_header_stamp,
            typestore=store,
            log=log,
        )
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
        from rclpy.clock import Clock, ClockType

        steady = Clock(clock_type=ClockType.STEADY_TIME)  # sim time stops when a bag does

        def tick() -> None:
            if work.empty():  # not idle while messages wait in the queue
                control.tick()

        node.create_timer(0.1, tick, clock=steady)
        if status_every > 0:

            def status() -> None:
                s = recorder.status()
                if s["recording"]:
                    counts = ", ".join(f"{k.split('.')[-1]}={v}" for k, v in s["samples"].items())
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
