"""A small ROS 2 node that hands serialized messages to `gripstream record` over a pipe.

JetPack 5 ships ROS 2 for the system Python 3.8, and gripstream needs Python 3.10 or newer,
so on a Jetson `rclpy` and gripstream cannot share a process. `gripstream record --ros-python
python3` starts this file with that Python instead (it imports nothing from gripstream and
runs on Python 3.8), and the recorder decodes the messages with `rosbags` as usual.

Protocol (the parent is `gripstream.record.ros_bridge_client`):

- stdin, one JSON object per line: {"op": "discover", "wanted": [...] or null, "seconds": s},
  {"op": "subscribe", "topics": [[topic, type, depth], ...]}, {"op": "unsubscribe",
  "topics": [...]}, {"op": "reply", "id": n, "ok": bool, "message": str},
  {"op": "status", "text": str} (published on ~/status) and {"op": "quit"}.
- stdout, frames of u8 kind, u32 length (little endian) and payload. Kind 1 is a JSON event:
  {"op": "topics", "found": {...}, "all": {...}}, {"op": "command", "id": n or null,
  "command": "start"} (from the ~/start, ~/stop and ~/discard services and the ~/command
  topic), {"op": "subscribed", "topics": [...]} or {"op": "log", "message": ...}. Kind 2 is a
  message: u16 topic index (subscription order), u64 receive time (ns, node clock) and the
  serialized bytes.

The services wait up to 10 s for the recorder's answer; the data subscriptions are on a
second node with its own executor, so a waiting service never holds up messages.
"""

import json
import os
import struct
import sys
import threading
import time

# Run as a file, Python puts this folder first on sys.path; its modules (cli.py, ...) must
# not shadow anything rclpy imports.
if sys.path and os.path.abspath(sys.path[0]) == os.path.dirname(os.path.abspath(__file__)):
    sys.path.pop(0)

HEADER = struct.Struct("<BI")
MSG_HEADER = struct.Struct("<HQ")
KIND_EVENT = 1
KIND_MESSAGE = 2
INFRA_TOPICS = {
    "/parameter_events",
    "/clock",
    "/rosout",
    "/events/read_split",
    "/events/write_split",
}


class Out:
    """Frames to stdout, one write per frame, from any thread."""

    def __init__(self, fd=1):
        self.fd = fd
        self.lock = threading.Lock()
        self.broken = False

    def _write(self, data):
        view = memoryview(data)
        while view:
            n = os.write(self.fd, view)
            view = view[n:]

    def frame(self, kind, payload):
        data = HEADER.pack(kind, len(payload)) + payload
        with self.lock:
            if self.broken:
                return
            try:
                self._write(data)
            except (BrokenPipeError, OSError):
                self.broken = True

    def event(self, **obj):
        self.frame(KIND_EVENT, json.dumps(obj).encode())

    def message(self, index, recv_ns, data):
        self.frame(KIND_MESSAGE, MSG_HEADER.pack(index, recv_ns) + bytes(data))


def qos_for(node, topic, depth):
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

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


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--node-name", default="gripstream_recorder")
    ap.add_argument("--use-sim-time", action="store_true")
    args = ap.parse_args(argv)

    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.parameter import Parameter

    out = Out()
    rclpy.init()
    params = [Parameter("use_sim_time", value=args.use_sim_time)]
    control = rclpy.create_node(args.node_name, parameter_overrides=params)
    data = rclpy.create_node(args.node_name + "_data", parameter_overrides=params)
    clock = data.get_clock()
    stop = threading.Event()
    pending = {}  # command id -> [Event, reply]
    ids = {"next": 1}
    subs = {}
    sub_lock = threading.Lock()
    requests = []  # stdin ops the main thread must run (subscribe needs the data node)
    req_lock = threading.Lock()

    def command(name, wait):
        if not wait:
            out.event(op="command", id=None, command=name)
            return None
        with req_lock:
            cid = ids["next"]
            ids["next"] += 1
            slot = [threading.Event(), None]
            pending[cid] = slot
        out.event(op="command", id=cid, command=name)
        slot[0].wait(10.0)
        with req_lock:
            pending.pop(cid, None)
        return slot[1]

    from std_msgs.msg import String
    from std_srvs.srv import Trigger

    def service(name):
        def handler(_req, resp):
            reply = command(name, True)
            if reply is None:
                resp.success = False
                resp.message = "the recorder did not answer"
            else:
                resp.success = bool(reply.get("ok"))
                resp.message = str(reply.get("message", ""))
            return resp

        return handler

    for name in ("start", "stop", "discard"):
        control.create_service(Trigger, "~/" + name, service(name))
    control.create_subscription(
        String, "~/command", lambda msg: command(msg.data.strip(), False), 10
    )
    status_pub = control.create_publisher(String, "~/status", 10)

    def control_spin():
        ex = SingleThreadedExecutor()
        ex.add_node(control)
        try:
            while not stop.is_set() and rclpy.ok():
                ex.spin_once(timeout_sec=0.1)
        except Exception:  # noqa: BLE001  ExternalShutdownException after a signal
            stop.set()

    def stdin_loop():
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except ValueError:
                out.event(op="log", message="bridge: bad request line")
                continue
            op = req.get("op")
            if op == "reply":
                with req_lock:
                    slot = pending.get(req.get("id"))
                if slot is not None:
                    slot[1] = req
                    slot[0].set()
            elif op == "status":
                msg = String()
                msg.data = str(req.get("text", ""))
                status_pub.publish(msg)
            elif op == "quit":
                break
            else:
                with req_lock:
                    requests.append(req)
        stop.set()  # stdin closed: the recorder is gone

    def discover(wanted, seconds):
        end = time.monotonic() + seconds
        found, every = {}, {}
        ex = SingleThreadedExecutor()
        ex.add_node(data)
        while True:
            for name, types in data.get_topic_names_and_types():
                if not types:
                    continue
                every[name] = types[0]
                if wanted is not None and name not in wanted:
                    continue
                if wanted is None and (name in INFRA_TOPICS or name.startswith("/rosbag2_")):
                    continue
                found[name] = types[0]
            if wanted is not None and set(wanted) <= set(found):
                break
            if time.monotonic() >= end:
                break
            ex.spin_once(timeout_sec=0.1)
        ex.remove_node(data)
        out.event(op="topics", found=found, all=every)

    def subscribe(topics):
        from rosidl_runtime_py.utilities import get_message

        names = []
        with sub_lock:
            for topic, msgtype, depth in topics:
                index = len(subs)

                def cb(raw, index=index):
                    out.message(index, clock.now().nanoseconds, raw)

                try:
                    cls = get_message(msgtype)
                except (AttributeError, ModuleNotFoundError, ValueError) as e:
                    out.event(op="log", message=f"bridge: cannot subscribe to {topic}: {e}")
                    subs[topic] = None
                    names.append(None)
                    continue
                subs[topic] = data.create_subscription(
                    cls, topic, cb, qos_for(data, topic, int(depth)), raw=True
                )
                names.append(topic)
        out.event(op="subscribed", topics=names)

    def unsubscribe(topics):
        with sub_lock:
            for t in topics:
                s = subs.get(t)
                if s is not None:
                    data.destroy_subscription(s)
                    subs[t] = None

    threading.Thread(target=control_spin, name="bridge-control", daemon=True).start()
    threading.Thread(target=stdin_loop, name="bridge-stdin", daemon=True).start()
    try:
        from rclpy.experimental import EventsExecutor  # Jazzy and newer

        executor = EventsExecutor()
    except ImportError:
        executor = SingleThreadedExecutor()
    added = False
    try:
        while not stop.is_set() and rclpy.ok() and not out.broken:
            with req_lock:
                todo, requests[:] = list(requests), []
            for req in todo:
                op = req.get("op")
                if op == "discover":
                    if added:
                        executor.remove_node(data)
                        added = False
                    discover(req.get("wanted"), float(req.get("seconds", 2.0)))
                elif op == "subscribe":
                    subscribe(req.get("topics", []))
                elif op == "unsubscribe":
                    unsubscribe(req.get("topics", []))
            if not added:
                executor.add_node(data)
                added = True
            executor.spin_once(timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    except Exception as e:  # noqa: BLE001  ExternalShutdownException after a signal
        if type(e).__name__ != "ExternalShutdownException":
            raise
    stop.set()
    for slot in list(pending.values()):
        slot[0].set()
    try:
        data.destroy_node()
        control.destroy_node()
    finally:
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
