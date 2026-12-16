"""A small ROS 2 node that publishes what `gripstream play` sends it, on time.

It imports nothing from gripstream (it runs under whichever Python has `rclpy`: Python 3.8
on JetPack 5, 3.12 on Jazzy), and it owns the timing: messages arrive ahead of time over a
pipe and a publisher thread sends each one when the play clock reaches its stamp.

Protocol (the parent is `gripstream.play.Player`), frames of u8 kind, u32 length (little
endian) and payload in both directions:

- to the bridge, kind 1 is a JSON request: {"op": "advertise", "topics": [[topic, type,
  depth], ...]}, {"op": "start", "sim_ns": n, "lead": s, "rate": r, "clock_hz": hz} (the play
  clock reads sim_ns `lead` seconds from now and then runs at `rate`; clock_hz 0 publishes no
  /clock), {"op": "pause"}, {"op": "resume"}, {"op": "rate", "rate": r}, {"op": "end"}
  (answer "done" once everything sent so far is published) and {"op": "quit"}. Kind 2 is a
  message: u16 topic index (advertise order), u64 stamp (ns on the play clock), CDR bytes.
- from the bridge, kind 1 JSON events: {"op": "advertised", "topics": [...]} (null for a
  topic whose type is not installed), {"op": "progress", "published": n, "sim_ns": n},
  {"op": "done", "published": n, "late_ns": [...]} (how late each message went out against
  its due time, a sample of at most 100000) and {"op": "log", "message": ...}.
"""

import json
import os
import queue
import struct
import sys
import threading
import time

if sys.path and os.path.abspath(sys.path[0]) == os.path.dirname(os.path.abspath(__file__)):
    sys.path.pop(0)  # run as a file: keep this folder's modules from shadowing rclpy's

HEADER = struct.Struct("<BI")
MSG_HEADER = struct.Struct("<HQ")
KIND_JSON = 1
KIND_MESSAGE = 2
SPIN_NS = 200_000  # busy-wait only the last 0.2 ms: spinning holds the GIL from the reader


class Out:
    def __init__(self, fd=1):
        self.fd = fd
        self.lock = threading.Lock()

    def event(self, **obj):
        payload = json.dumps(obj).encode()
        data = HEADER.pack(KIND_JSON, len(payload)) + payload
        with self.lock:
            try:
                view = memoryview(data)
                while view:
                    view = view[os.write(self.fd, view) :]
            except OSError:
                pass


def read_exact(f, n):
    buf = b""
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


class Timeline:
    """Play clock: sim time `sim0` at monotonic `wall0`, running at `rate`; can pause."""

    def __init__(self):
        self.lock = threading.Condition()
        self.started = False
        self.paused = False
        self.sim0 = 0
        self.wall0 = 0
        self.rate = 1.0

    def start(self, sim_ns, lead, rate):
        with self.lock:
            self.sim0 = int(sim_ns)
            self.wall0 = time.monotonic_ns() + int(lead * 1e9)
            self.rate = float(rate)
            self.started = True
            self.lock.notify_all()

    def now(self):
        with self.lock:
            return self._now()

    def _now(self):
        if not self.started:
            return None
        if self.paused:
            return self.sim0
        return self.sim0 + int((time.monotonic_ns() - self.wall0) * self.rate)

    def pause(self):
        with self.lock:
            if self.started and not self.paused:
                self.sim0 = self._now()
                self.paused = True

    def resume(self):
        with self.lock:
            if self.paused:
                self.wall0 = time.monotonic_ns()
                self.paused = False
                self.lock.notify_all()

    def set_rate(self, rate):
        with self.lock:
            if self.started and not self.paused:
                self.sim0 = self._now()
                self.wall0 = time.monotonic_ns()
            self.rate = float(rate)
            self.lock.notify_all()

    def due_wall(self, stamp):
        """Monotonic ns at which `stamp` is due, or None while not started or paused."""
        with self.lock:
            while not self.started or self.paused:
                self.lock.wait(0.1)
                return None
            return self.wall0 + int((stamp - self.sim0) / self.rate)


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--node-name", default="gripstream_player")
    ap.add_argument("--queue", type=int, default=20000, help="messages held ahead of time")
    ap.add_argument("--queue-mb", type=float, default=512.0, help="bytes held ahead of time")
    args = ap.parse_args(argv)

    import rclpy
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

    out = Out()
    rclpy.init()
    node = rclpy.create_node(args.node_name)
    pubs = []
    clock_pub = None
    timeline = Timeline()
    pending = queue.Queue(maxsize=args.queue)
    held = {"bytes": 0}
    held_cv = threading.Condition()
    max_bytes = int(args.queue_mb * 1e6)
    stop = threading.Event()
    state = {"published": 0, "clock_hz": 0.0, "late": [], "end_after": None, "received": 0}
    done_lock = threading.Lock()

    def make_clock_pub():
        from rosgraph_msgs.msg import Clock

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        return node.create_publisher(Clock, "/clock", qos), Clock

    def advertise(topics):
        from rosidl_runtime_py.utilities import get_message

        names = []
        for topic, msgtype, depth in topics:
            try:
                cls = get_message(msgtype)
            except (AttributeError, ModuleNotFoundError, ValueError) as e:
                out.event(op="log", message=f"cannot publish {topic} ({msgtype}): {e}")
                pubs.append(None)
                names.append(None)
                continue
            qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=int(depth),
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE,
            )
            pubs.append(node.create_publisher(cls, topic, qos))
            names.append(topic)
        out.event(op="advertised", topics=names)

    def reader():
        stdin = sys.stdin.buffer
        while not stop.is_set():
            head = read_exact(stdin, HEADER.size)
            if head is None:
                break
            kind, n = HEADER.unpack(head)
            payload = read_exact(stdin, n)
            if payload is None:
                break
            if kind == KIND_MESSAGE:
                index, stamp = MSG_HEADER.unpack_from(payload)
                state["received"] += 1
                with held_cv:
                    while held["bytes"] > max_bytes and not stop.is_set():
                        held_cv.wait(0.2)
                    held["bytes"] += len(payload)
                while not stop.is_set():
                    try:
                        pending.put((stamp, index, payload[MSG_HEADER.size :]), timeout=0.2)
                        break
                    except queue.Full:
                        continue
                continue
            req = json.loads(payload.decode())
            op = req.get("op")
            if op == "advertise":
                advertise(req.get("topics", []))
            elif op == "start":
                state["clock_hz"] = float(req.get("clock_hz", 0.0))
                lead = float(req.get("lead", 0.2))
                timeline.start(int(req["sim_ns"]), lead, req.get("rate", 1.0))
            elif op == "pause":
                timeline.pause()
            elif op == "resume":
                timeline.resume()
            elif op == "rate":
                timeline.set_rate(float(req["rate"]))
            elif op == "end":
                with done_lock:
                    state["end_after"] = state["received"]
                pending.put(None)  # marker: answer "done" when reached
            elif op == "quit":
                break
        stop.set()

    def publisher():
        last_progress = time.monotonic()
        while not stop.is_set():
            try:
                item = pending.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                late = state["late"]
                out.event(op="done", published=state["published"], late_ns=late[-100000:])
                continue
            stamp, index, data = item
            with held_cv:
                held["bytes"] -= len(data) + MSG_HEADER.size
                held_cv.notify_all()
            while not stop.is_set():
                due = timeline.due_wall(stamp)
                if due is None:
                    continue
                wait = due - time.monotonic_ns()
                if wait > SPIN_NS:
                    time.sleep(min((wait - SPIN_NS) / 1e9, 0.05))
                    continue  # re-read the due time: pause or rate may have changed
                while time.monotonic_ns() < due:
                    time.sleep(0)  # yield the GIL while waiting out the last moments
                break
            if stop.is_set():
                break
            pub = pubs[index] if index < len(pubs) else None
            if pub is not None:
                pub.publish(data)
            late_ns = time.monotonic_ns() - due
            state["published"] += 1
            if len(state["late"]) < 200000:
                state["late"].append(late_ns)
            now = time.monotonic()
            if now - last_progress > 0.5:
                last_progress = now
                out.event(op="progress", published=state["published"], sim_ns=stamp)

    def clock_loop():
        nonlocal clock_pub
        cls = None
        while not stop.is_set():
            hz = state["clock_hz"]
            now = timeline.now()
            if hz <= 0 or now is None:
                time.sleep(0.01)
                continue
            if clock_pub is None:
                clock_pub, cls = make_clock_pub()
            msg = cls()
            msg.clock.sec = int(now // 1_000_000_000)
            msg.clock.nanosec = int(now % 1_000_000_000)
            clock_pub.publish(msg)
            time.sleep(1.0 / hz)

    threads = [
        threading.Thread(target=reader, name="play-reader", daemon=True),
        threading.Thread(target=publisher, name="play-publisher", daemon=True),
        threading.Thread(target=clock_loop, name="play-clock", daemon=True),
    ]
    for t in threads:
        t.start()
    try:
        while not stop.is_set() and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    except Exception as e:  # noqa: BLE001  ExternalShutdownException after a signal
        if type(e).__name__ != "ExternalShutdownException":
            raise
    stop.set()
    try:
        node.destroy_node()
    finally:
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
