"""`gripstream play`: messages rebuilt from packed samples, and (with ROS 2) a live play."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rosbags")
pytest.importorskip("av")

from gripstream.format import GsxDataset, PackOptions  # noqa: E402
from gripstream.format.writer import pack  # noqa: E402
from gripstream.ingest.ros import ROSReader  # noqa: E402
from gripstream.play import MessageBuilder, Player, default_topic, plan_topics  # noqa: E402
from gripstream.play.messages import typestore  # noqa: E402
from gripstream.schema import StreamKind  # noqa: E402
from gripstream.testing import make_episode  # noqa: E402
from gripstream.testing.ros_fake import write_fake_rosbag  # noqa: E402

LOSSLESS = PackOptions(codec="ffv1")


def _write_bag(player: Player, out: Path, episodes: list[int]) -> list[Path]:
    """Player messages written into MCAP bags (one per episode), the way a live recorder
    would see them on the wire."""
    from rosbags.rosbag2 import StoragePlugin
    from rosbags.rosbag2 import Writer as Writer2

    store = typestore()
    paths = []
    for pos in episodes:
        path = out / f"ep{pos}"
        with Writer2(path, version=9, storage_plugin=StoragePlugin.MCAP) as w:
            conns: dict[str, object] = {}
            for stamp, topic, msgtype, data in player.messages(pos, base_ns=1_800_000_000 * 10**9):
                if topic not in conns:
                    conns[topic] = w.add_connection(topic, msgtype, typestore=store)
                w.write(conns[topic], stamp, data)
        paths.append(path)
    return paths


def test_play_round_trip_same_fingerprint(tmp_path: Path) -> None:
    bags = tmp_path / "bags"
    for i in range(2):
        write_fake_rosbag(bags / f"run{i}", "mcap", index=i, depth=True, sensors=True)
    src = ROSReader(bags)
    original = pack(src, tmp_path / "orig.gsx", LOSSLESS)
    streams = original["streams"]
    assert streams["observation.state"]["ros"]["type"] == "sensor_msgs/msg/JointState"
    assert streams["observation.state"]["ros"]["field"] == "position"
    assert streams["observation.images.wrist"]["ros"]["format"] == "png"
    player = Player(tmp_path / "orig.gsx")
    topics = {t: m for t, m, _ in player.topics()}
    assert topics["/wrist/image/compressed"] == "sensor_msgs/msg/CompressedImage"
    assert topics["/camera/depth/camera_info"] == "sensor_msgs/msg/CameraInfo"
    assert topics["/ft_sensor/wrench"] == "geometry_msgs/msg/WrenchStamped"
    replay_dir = tmp_path / "replay"
    _write_bag(player, replay_dir, [0, 1])
    again = pack(ROSReader(replay_dir), tmp_path / "again.gsx", LOSSLESS)
    assert again["fingerprint"] == original["fingerprint"]
    a, b = GsxDataset(tmp_path / "orig.gsx"), GsxDataset(tmp_path / "again.gsx")
    for pos in range(2):
        for name in a.stream_names:
            np.testing.assert_array_equal(a.timestamps(pos, name), b.timestamps(pos, name))
    assert b.manifest["streams"]["observation.depth.camera"]["intrinsics"] == pytest.approx(
        a.manifest["streams"]["observation.depth.camera"]["intrinsics"]
    )


def test_play_non_ros_dataset(tmp_path: Path) -> None:
    eps = [
        make_episode(i, num_frames=8, image_size=(12, 16), depth_cameras=1, state_dim=4)
        for i in range(2)
    ]
    pack(eps, tmp_path / "ds.gsx", LOSSLESS)
    ds = GsxDataset(tmp_path / "ds.gsx")
    specs = {s.stream: s for s in plan_topics(ds.manifest)}
    assert specs["observation.images.cam0"].topic == "/cam0/image_raw"
    assert specs["observation.state"].msgtype == "sensor_msgs/msg/JointState"
    assert specs["action"].msgtype == "std_msgs/msg/Float64MultiArray"
    assert default_topic("observation.wrench.ft", StreamKind.WRENCH, "float32") == (
        "/ft/wrench",
        "geometry_msgs/msg/WrenchStamped",
    )
    player = Player(tmp_path / "ds.gsx")
    msgs = list(player.messages(0))
    stamps = [m[0] for m in msgs]
    assert stamps == sorted(stamps)
    store = typestore()
    by_topic: dict[str, list[object]] = {}
    for _, topic, msgtype, data in msgs:
        by_topic.setdefault(topic, []).append(store.deserialize_cdr(data, msgtype))
    img = by_topic["/cam0/image_raw"][3]
    src = ds.read(0, "observation.images.cam0", 3, 4)[0]
    assert img.encoding == "rgb8"  # type: ignore[attr-defined]
    np.testing.assert_array_equal(np.asarray(img.data).reshape(src.shape), src)  # type: ignore[attr-defined]
    js = by_topic["/joint_states"][0]
    np.testing.assert_array_equal(
        np.asarray(js.position, dtype=np.float32),  # type: ignore[attr-defined]
        ds.read(0, "observation.state", 0, 1)[0],
    )
    # overrides: another topic and type, and a stream left out
    player2 = Player(
        tmp_path / "ds.gsx",
        overrides={
            "action": {"topic": "/cmd", "type": "std_msgs/Float32MultiArray"},
            "observation.images.cam0": None,
        },
    )
    tops = {t: m for t, m, _ in player2.topics()}
    assert tops["/cmd"] == "std_msgs/msg/Float32MultiArray"
    assert "/cam0/image_raw" not in tops


def test_generic_message_types() -> None:
    b = MessageBuilder()
    from gripstream.ingest.ros import flatten_numeric
    from gripstream.play.messages import TopicSpec

    spec = TopicSpec("observation.imu", "/imu", "sensor_msgs/msg/Imu", StreamKind.STATE)
    vec = np.arange(10, dtype=np.float32)
    data = b.message(spec, vec, 123_000_000_001)
    msg = b.store.deserialize_cdr(data, "sensor_msgs/msg/Imu")
    assert flatten_numeric(msg) == list(vec.astype(float))
    assert msg.header.stamp.sec == 123 and msg.header.stamp.nanosec == 1
    bad = TopicSpec("x", "/x", "sensor_msgs/msg/Imu", StreamKind.STATE)
    with pytest.raises(ValueError, match="do not fill"):
        b.message(bad, np.zeros(4), 0)


@pytest.mark.parametrize(
    ("samples", "want"),
    [
        (np.array([128, 255, 0], np.uint8), [0, 32511, -32767]),  # 8-bit PCM: silence is 128
        (np.array([0, 127, -128], np.int8), [0, 32511, -32767]),
        (np.array([0, 2**31 - 1, -(2**31)], np.int32), [0, 32767, -32767]),
        (np.array([0.0, 1.0, -2.0], np.float32), [0, 32767, -32767]),
        (np.array([5, 32767, -32768], np.int16), [5, 32767, -32768]),
    ],
)
def test_audio_is_published_as_16_bit_pcm(samples: np.ndarray, want: list[int]) -> None:
    from gripstream.play.messages import TopicSpec

    kind = "audio_common_msgs/msg/AudioDataStamped"
    b = MessageBuilder()
    spec = TopicSpec("observation.audio.mic", "/mic/audio", kind, StreamKind.AUDIO)
    msg = b.store.deserialize_cdr(b.audio(spec, samples[:, None], 0), kind)
    got = np.frombuffer(np.asarray(msg.audio.data, np.uint8).tobytes(), dtype="<i2")
    assert got.tolist() == want


def _ros_python() -> str | None:
    """python3.12 with rclpy from /opt/ros/jazzy, if this machine has it."""
    if not Path("/opt/ros/jazzy/setup.bash").exists() or not shutil.which("python3.12"):
        return None
    return "python3.12"


def _ros_env() -> dict[str, str]:
    out = subprocess.run(
        ["bash", "-c", "source /opt/ros/jazzy/setup.bash && env -0"],
        capture_output=True,
        check=True,
    ).stdout
    env = dict(kv.split("=", 1) for kv in out.decode().split("\0") if "=" in kv)
    env["ROS_DOMAIN_ID"] = str(40 + os.getpid() % 50)
    env.pop("VIRTUAL_ENV", None)
    return env


@pytest.mark.skipif(_ros_python() is None, reason="needs ROS 2 Jazzy and python3.12")
def test_live_play_timing(tmp_path: Path) -> None:
    eps = [make_episode(i, num_frames=20, fps=20.0, image_size=(12, 16)) for i in range(2)]
    pack(eps, tmp_path / "ds.gsx", LOSSLESS)
    with Player(
        tmp_path / "ds.gsx", ros_python=_ros_python(), env=_ros_env(), delay=0.3, gap=0.1
    ) as p:
        stats = p.play([0, 1])
        assert stats is not None
        assert stats.published == stats.messages > 0
        assert stats.late_ms(99) < 5.0
        assert 1.9 < stats.seconds < 4.0  # two 1 s episodes and a 0.1 s gap at 1x
        p.set_rate(4.0)
        stats2 = p.play([0])
        assert stats2 is not None and stats2.seconds < 1.0


def test_camera_info_is_that_of_the_episode(tmp_path: Path) -> None:
    """A merged dataset can hold episodes of several cameras, and of some that nobody knows."""
    from gripstream.play import episode_messages
    from gripstream.tools import merge

    name = "observation.depth.cam0"
    roots = []
    for i, fx in enumerate((None, 30.0, 60.0)):
        ep = make_episode(i, num_frames=3, image_size=(24, 32), num_cameras=0, depth_cameras=1)
        intr = ep.metadata["intrinsics"][name]
        ep.metadata["intrinsics"] = {} if fx is None else {name: {**intr, "fx": fx}}
        roots.append(tmp_path / str(i))
        pack([ep], roots[-1], LOSSLESS)
    merge(roots, tmp_path / "all")
    ds = GsxDataset(tmp_path / "all")
    b = MessageBuilder()
    specs = plan_topics(ds.manifest)
    (depth,) = [k for k, s in enumerate(specs) if s.stream == name]
    assert specs[depth].info_topic == "/cam0/depth/camera_info"
    sent = []
    for pos in range(3):
        got = [(k, data) for _, k, data in episode_messages(ds, pos, specs, 0, b)]
        assert sum(k == depth for k, _ in got) == 3
        infos = [data for k, data in got if k >= len(specs)]
        sent.append([b.store.deserialize_cdr(d, "sensor_msgs/msg/CameraInfo").k[0] for d in infos])
    assert sent == [[], [30.0] * 3, [60.0] * 3]


def test_audio_is_played_at_the_rate_of_the_episode(tmp_path: Path) -> None:
    from gripstream.play import episode_messages
    from gripstream.schema import Stream
    from gripstream.sensors import even_times

    name = "observation.audio.mic"
    eps = []
    for i, rate in enumerate((16000, 48000)):
        ep = make_episode(i, num_frames=10, fps=10.0, num_cameras=0)
        pcm = np.arange(rate, dtype=np.int16)[:, None]
        ep.streams[name] = Stream(name, StreamKind.AUDIO, pcm, even_times(rate, float(rate)))
        eps.append(ep)
    pack(eps, tmp_path / "d", LOSSLESS)
    ds = GsxDataset(tmp_path / "d")
    b = MessageBuilder()
    specs = plan_topics(ds.manifest, streams=[name])
    for pos, rate in enumerate((16000, 48000)):
        info, *blocks = [data for _, _, data in episode_messages(ds, pos, specs, 0, b)]
        assert b.store.deserialize_cdr(info, "audio_common_msgs/msg/AudioInfo").sample_rate == rate
        sizes = [
            len(b.store.deserialize_cdr(d, "audio_common_msgs/msg/AudioDataStamped").audio.data)
            // 2
            for d in blocks
        ]
        assert sum(sizes) == rate and len(set(sizes)) == 1
        assert len(sizes) == len(range(0, 16000, sizes[0] * 16000 // rate))  # as long each


@pytest.mark.parametrize(
    ("dtype", "unit", "encoding"),
    [
        (np.uint16, 0.001, "16UC1"),  # stored as ROS has it
        (np.float32, 1.0, "32FC1"),
        (np.uint16, 0.0001, "32FC1"),
        (np.float32, 0.001, "32FC1"),
        (np.int32, 0.001, "32FC1"),
    ],
)
def test_depth_is_played_in_the_units_of_ros(
    dtype: type, unit: float, encoding: str, tmp_path: Path
) -> None:
    """ROS images hold 16-bit millimetres or float metres, whatever the unit of the dataset."""
    from gripstream.play import episode_messages
    from gripstream.schema import Stream

    name = "observation.depth.cam0"
    ep = make_episode(0, num_frames=2, image_size=(8, 8), num_cameras=0, depth_cameras=1)
    wall = np.full((2, 8, 8), round(1.25 / unit) if dtype != np.float32 else 1.25 / unit, dtype)
    wall[:, 0] = 0  # nothing measured
    ep.streams[name] = Stream(name, StreamKind.DEPTH, wall, ep.streams[name].timestamps)
    ep.metadata["depth_units"] = {name: unit}
    pack([ep], tmp_path / "d", LOSSLESS)
    ds = GsxDataset(tmp_path / "d")
    b = MessageBuilder()

    def played(manifest: dict) -> list[np.ndarray]:
        specs = plan_topics(manifest, streams=[name])
        out = []
        for _, k, data in episode_messages(ds, 0, specs, 0, b):
            if k == 0:
                msg = b.store.deserialize_cdr(data, "sensor_msgs/msg/Image")
                assert msg.encoding == encoding or "ros" in manifest["streams"][name]
                kind = "<u2" if msg.encoding == "16UC1" else "<f4"
                out.append(np.frombuffer(msg.data.tobytes(), kind).reshape(8, 8))
        return out

    image = played(ds.manifest)[0]
    metres = image[1:] * (0.001 if encoding == "16UC1" else 1.0)
    np.testing.assert_allclose(metres, 1.25, rtol=1e-6)
    assert not np.nan_to_num(image[0]).any()
    # depth that came from ROS messages goes out with the values it came in with
    m = json.loads(json.dumps(ds.manifest))
    m["streams"][name]["ros"] = {"topic": "/d", "type": "sensor_msgs/msg/Image"}
    np.testing.assert_array_equal(played(m)[0], wall[0])
