"""Write small synthetic ROS recordings (ROS1 bag, ROS2 MCAP or SQLite), for tests."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np

from gripstream.testing.synthetic import make_episode

T0_NS = 1_700_000_000_000_000_000  # header stamps start here


def write_fake_rosbag(
    path: str | Path,
    flavor: str = "mcap",
    index: int = 0,
    num_frames: int = 20,
    fps: float = 10.0,
    image_size: tuple[int, int] = (24, 32),
    joint_rate_mult: int = 3,
) -> Path:
    """Write one episode as a ROS recording and return the path to read it from.

    `flavor` is `"ros1"` (a `.bag` file), `"mcap"` or `"sqlite"` (a rosbag2 folder).
    Topics: `/camera/color/image_raw` (Image, rgb8), `/wrist/image/compressed`
    (CompressedImage, PNG so it is lossless), `/joint_states` (JointState at
    `joint_rate_mult` times the camera rate) and `/cmd/joint_position` (Float64MultiArray).
    Frames and joint values come from `make_episode(index, ...)` with two cameras.
    """
    from PIL import Image
    from rosbags.typesys import Stores, get_typestore

    path = Path(path)
    ros1 = flavor == "ros1"
    store = get_typestore(Stores.ROS1_NOETIC if ros1 else Stores.ROS2_HUMBLE)
    T = store.types  # noqa: N806
    ep = make_episode(
        index,
        num_frames=num_frames,
        fps=fps,
        image_size=image_size,
        num_cameras=2,
        state_dim=6,
        action_dim=6,
    )
    fine = make_episode(
        index,
        num_frames=num_frames * joint_rate_mult,
        fps=fps * joint_rate_mult,
        image_size=(8, 8),
        num_cameras=0,
        state_dim=6,
        action_dim=6,
    )
    h, w = image_size

    def header(ns: int, frame: str) -> Any:
        stamp = T["builtin_interfaces/msg/Time"](sec=ns // 10**9, nanosec=ns % 10**9)
        if ros1:
            return T["std_msgs/msg/Header"](seq=0, stamp=stamp, frame_id=frame)
        return T["std_msgs/msg/Header"](stamp=stamp, frame_id=frame)

    msgs: list[tuple[str, str, int, Any]] = []
    for i in range(num_frames):
        ns = T0_NS + int(round(i / fps * 1e9))
        rgb = ep.streams["observation.images.cam0"].data[i]
        msgs.append(
            (
                "/camera/color/image_raw",
                "sensor_msgs/msg/Image",
                ns,
                T["sensor_msgs/msg/Image"](
                    header=header(ns, "cam"),
                    height=h,
                    width=w,
                    encoding="rgb8",
                    is_bigendian=0,
                    step=w * 3,
                    data=np.ascontiguousarray(rgb).reshape(-1),
                ),
            )
        )
        buf = io.BytesIO()
        Image.fromarray(ep.streams["observation.images.cam1"].data[i]).save(buf, format="PNG")
        msgs.append(
            (
                "/wrist/image/compressed",
                "sensor_msgs/msg/CompressedImage",
                ns,
                T["sensor_msgs/msg/CompressedImage"](
                    header=header(ns, "wrist"),
                    format="png",
                    data=np.frombuffer(buf.getvalue(), dtype=np.uint8),
                ),
            )
        )
        layout = T["std_msgs/msg/MultiArrayLayout"](dim=[], data_offset=0)
        msgs.append(
            (
                "/cmd/joint_position",
                "std_msgs/msg/Float64MultiArray",
                ns + 1000,
                T["std_msgs/msg/Float64MultiArray"](
                    layout=layout,
                    data=ep.streams["action"].data[i].astype(np.float64),
                ),
            )
        )
    for j in range(num_frames * joint_rate_mult):
        ns = T0_NS + int(round(j / (fps * joint_rate_mult) * 1e9))
        msgs.append(
            (
                "/joint_states",
                "sensor_msgs/msg/JointState",
                ns,
                T["sensor_msgs/msg/JointState"](
                    header=header(ns, ""),
                    name=[f"j{k}" for k in range(6)],
                    position=fine.streams["observation.state"].data[j].astype(np.float64),
                    velocity=np.zeros(0),
                    effort=np.zeros(0),
                ),
            )
        )
    msgs.sort(key=lambda m: m[2])

    if ros1:
        from rosbags.rosbag1 import Writer as Writer1

        out = path if path.suffix == ".bag" else path.with_suffix(".bag")
        out.parent.mkdir(parents=True, exist_ok=True)
        with Writer1(out) as writer:
            conns = {}
            for topic, typ, ns, msg in msgs:
                if topic not in conns:
                    conns[topic] = writer.add_connection(topic, typ, typestore=store)
                writer.write(conns[topic], ns, store.serialize_ros1(msg, typ))
        return out

    from rosbags.rosbag2 import StoragePlugin
    from rosbags.rosbag2 import Writer as Writer2

    path.parent.mkdir(parents=True, exist_ok=True)
    plugin = StoragePlugin.MCAP if flavor == "mcap" else StoragePlugin.SQLITE3
    with Writer2(path, version=9, storage_plugin=plugin) as writer2:
        conns2 = {}
        for topic, typ, ns, msg in msgs:
            if topic not in conns2:
                conns2[topic] = writer2.add_connection(topic, typ, typestore=store)
            writer2.write(conns2[topic], ns, store.serialize_cdr(msg, typ))
    return path
