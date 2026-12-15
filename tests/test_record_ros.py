"""ROS 2 live recording without a ROS install: serialized messages from a bag into a Recorder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gripstream.format import GsxDataset
from gripstream.format.writer import PackOptions, pack
from gripstream.record import Recorder
from gripstream.record.control import EpisodeControl, KeyControl
from gripstream.record.ros2 import RosTopicRecorder, register_types, topic_plans, typestore_for

pytest.importorskip("rosbags")
pytest.importorskip("PIL")
pytest.importorskip("av")


def _play(rtr: RosTopicRecorder, bag: Path) -> int:
    """Deliver a bag's messages in log order, as `ros2 bag play` would."""
    from rosbags.highlevel import AnyReader

    n = 0
    with AnyReader([bag]) as reader:
        for conn, log_ns, raw in reader.messages():
            rtr.handle(conn.topic, conn.msgtype, raw, log_ns)
            n += 1
    return n


@pytest.mark.parametrize("depth", [False, True])
def test_replayed_bags_match_offline_pack(tmp_path: Path, depth: bool) -> None:
    from rosbags.highlevel import AnyReader

    from gripstream.ingest.ros import ROSReader
    from gripstream.testing.ros_fake import write_fake_rosbag

    bags = [
        write_fake_rosbag(tmp_path / "bags" / f"run{i}", "mcap", index=i, depth=depth)
        for i in range(2)
    ]
    opts = PackOptions(profile="random_access", codec="ffv1")
    offline = tmp_path / "offline"
    pack(ROSReader(tmp_path / "bags"), offline, opts, name="d")

    with AnyReader([bags[0]]) as r:
        topics = {c.topic: c.msgtype for c in r.connections}
    plans = topic_plans(topics)
    assert {p.name for p in plans} >= {"observation.state", "action"}
    rec = Recorder(tmp_path / "live", name="d", options=opts, quality=None)
    control = EpisodeControl(rec, auto_start=True)
    infos = [t for t, m in topics.items() if m.endswith("CameraInfo")]
    rtr = RosTopicRecorder(rec, plans, control=control, info_topics=infos)
    for bag in bags:
        assert _play(rtr, bag) > 0
        control.stop()  # the idle timer does this in a live session
    rec.close()
    assert rtr.stats["/joint_states"].received == 120 and not rtr.skipped

    a, b = GsxDataset(offline), GsxDataset(tmp_path / "live")
    assert a.num_episodes == b.num_episodes == 2
    if depth:  # decided from the first message live, from the bag offline
        spec = b.manifest["streams"]["observation.depth.camera"]
        assert spec["kind"] == "depth" and spec["dtype"] == "uint16"
        assert spec["depth_unit"] == 0.001 and "intrinsics" in spec
        assert b.manifest["streams"]["observation.points.camera_depth"]["kind"] == "points"
        assert rtr.info_topics == ["/camera/depth/camera_info"]
    assert a.manifest["streams"] == b.manifest["streams"]
    for ep in range(2):
        for name in a.manifest["streams"]:
            x, y = a.read(ep, name), b.read(ep, name)  # points: NaN marks invalid points
            assert np.array_equal(x, y, equal_nan=x.dtype.kind == "f"), (ep, name)
            assert np.array_equal(a.timestamps(ep, name), b.timestamps(ep, name)), (ep, name)
    assert [e["hash"] for e in a.manifest["episodes"]] == [
        e["hash"] for e in b.manifest["episodes"]
    ]
    assert a.manifest["fingerprint"] == b.manifest["fingerprint"]


def test_messages_outside_episodes_and_mapping(tmp_path: Path) -> None:
    from gripstream.testing.ros_fake import write_fake_rosbag

    bag = write_fake_rosbag(tmp_path / "bag", "mcap")
    mapping = {"q": {"topic": "/joint_states", "kind": "state", "field": "position"}}
    rec = Recorder(tmp_path / "d", quality=None)
    rtr = RosTopicRecorder(rec, topic_plans({}, mapping))
    _play(rtr, bag)  # not recording: counted, not stored
    assert rtr.stats["/joint_states"].received == 60 and rtr.stats["/joint_states"].recorded == 0
    rec.start_episode()
    _play(rtr, bag)
    rec.close()
    ds = GsxDataset(tmp_path / "d")
    assert ds.stream_names == ["q"] and ds.episode_length(0) == 60


def test_episode_control_rules(tmp_path: Path) -> None:
    now = [0.0]
    rec = Recorder(tmp_path / "d", quality=None)
    c = EpisodeControl(
        rec,
        auto_start=True,
        idle_stop_s=1.0,
        max_duration_s=5.0,
        max_episodes=2,
        clock=lambda: now[0],
    )
    assert c.on_data() and rec.episode_index == 0
    rec.add("x", [1.0], t=0.0)
    now[0] = 0.5
    c.tick()
    assert rec.recording
    now[0] = 2.0  # idle for 1.5 s
    c.tick()
    assert not rec.recording and c.stopped == 1
    c.on_data()  # next data starts episode 1
    rec.add("x", [2.0], t=0.0)
    for k in range(1, 12):  # data keeps flowing: the duration limit stops it
        now[0] = 2.0 + 0.5 * k
        c.on_data()
        c.tick()
        if not rec.recording:
            break
    assert c.stopped == 2 and c.done
    assert c.on_data() is False and c.start() is None  # session over
    keys = KeyControl(EpisodeControl(rec))
    assert not KeyControl.available(object())
    keys.handle("q")
    assert keys.control.done
    rec.close()


def test_typestore_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = typestore_for("jazzy")
    assert "sensor_msgs/msg/Image" in store.types
    share = tmp_path / "share" / "my_msgs" / "msg"
    share.mkdir(parents=True)
    (share / "Grip.msg").write_text("float64 width\nfloat32[] force\n")
    monkeypatch.setenv("AMENT_PREFIX_PATH", str(tmp_path))
    assert register_types(store, ["my_msgs/msg/Grip", "nope/msg/Missing"]) == ["nope/msg/Missing"]
    msg = store.types["my_msgs/msg/Grip"](width=0.5, force=np.ones(3, np.float32))
    raw = store.serialize_cdr(msg, "my_msgs/msg/Grip")
    rec = Recorder(tmp_path / "d", quality=None)
    rtr = RosTopicRecorder(rec, topic_plans({"/grip": "my_msgs/msg/Grip"}), typestore=store)
    rec.start_episode()
    rtr.handle("/grip", "my_msgs/msg/Grip", raw, 5)
    rec.close()
    assert GsxDataset(tmp_path / "d").read(0, "observation.grip").tolist() == [[0.5, 1, 1, 1]]
