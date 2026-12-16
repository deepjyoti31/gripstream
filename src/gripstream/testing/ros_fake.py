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
    depth: bool = False,
    sensors: bool = False,
) -> Path:
    """Write one episode as a ROS recording and return the path to read it from.

    With `depth`, also writes `/camera/depth/image_rect_raw` (Image, 16UC1 millimetres),
    `/camera/depth/camera_info` (CameraInfo) and `/camera/depth/points` (PointCloud2,
    organised, x y z float32 plus packed rgb), from `make_episode(..., depth_cameras=1)`.

    `flavor` is `"ros1"` (a `.bag` file), `"mcap"` or `"sqlite"` (a rosbag2 folder).
    Topics: `/camera/color/image_raw` (Image, rgb8), `/wrist/image/compressed`
    (CompressedImage, PNG so it is lossless), `/joint_states` (JointState at
    `joint_rate_mult` times the camera rate) and `/cmd/joint_position` (Float64MultiArray).
    Frames and joint values come from `make_episode(index, ...)` with two cameras.

    With `sensors` (ROS 2 flavors), also writes `/ft_sensor/wrench` (WrenchStamped at the
    joint rate), `/gelsight/image_raw` (Image, rgb8, a tactile sensor), `/audio/audio`
    (audio_common_msgs AudioDataStamped, 0.1 s blocks of S16LE mono) and `/audio/audio_info`;
    the values are `fake_sensor_data(...)` with the same arguments.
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
        depth_cameras=1 if depth else 0,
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
        if depth:
            msgs.extend(_depth_messages(T, header, ep, i, ns, ros1))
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
    if sensors:
        if ros1:
            raise ValueError("sensors are written for ROS 2 flavors only")
        store = _register_audio_types(store)
        T = store.types  # noqa: N806
        msgs.extend(_sensor_messages(T, header, index, num_frames, fps, joint_rate_mult))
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


def _depth_messages(
    T: Any,  # noqa: N803
    header: Any,
    ep: Any,
    i: int,
    ns: int,
    ros1: bool,
) -> list[tuple[str, str, int, Any]]:
    """Depth image, camera info and an organised point cloud for frame `i`."""
    from gripstream.depth import Intrinsics, backproject

    d = ep.streams["observation.depth.cam0"].data[i]
    rgb = ep.streams["observation.images.cam0"].data[i]
    h, w = d.shape
    intr = Intrinsics.from_any(ep.metadata["intrinsics"]["observation.depth.cam0"])
    k = np.array([intr.fx, 0, intr.cx, 0, intr.fy, intr.cy, 0, 0, 1], dtype=np.float64)
    image = T["sensor_msgs/msg/Image"](
        header=header(ns, "depth"),
        height=h,
        width=w,
        encoding="16UC1",
        is_bigendian=0,
        step=w * 2,
        data=np.frombuffer(d.astype("<u2").tobytes(), dtype=np.uint8),
    )
    roi = T["sensor_msgs/msg/RegionOfInterest"](
        x_offset=0, y_offset=0, height=0, width=0, do_rectify=False
    )
    info_fields: dict[str, Any] = {
        "header": header(ns, "depth"),
        "height": h,
        "width": w,
        "distortion_model": "plumb_bob",
        "d": np.zeros(5),
        "k": k,
        "r": np.eye(3).ravel(),
        "p": np.array([intr.fx, 0, intr.cx, 0, 0, intr.fy, intr.cy, 0, 0, 0, 1, 0], float),
        "binning_x": 0,
        "binning_y": 0,
        "roi": roi,
    }
    if ros1:  # ROS1 spells the matrices in upper case
        for key in ("d", "k", "r", "p"):
            info_fields[key.upper()] = info_fields.pop(key)
    info = T["sensor_msgs/msg/CameraInfo"](**info_fields)
    # organised cloud: every pixel, NaN where there is no depth
    pts = np.full((h * w, 3), np.nan, dtype=np.float32)
    valid_pts, pix = backproject(d.astype(np.float64) / 1000.0, intr)
    pts[pix] = valid_pts.astype(np.float32)
    packed = (
        (rgb[..., 0].astype(np.uint32) << 16)
        | (rgb[..., 1].astype(np.uint32) << 8)
        | rgb[..., 2].astype(np.uint32)
    ).reshape(-1)
    rec = np.zeros(h * w, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])
    rec["x"], rec["y"], rec["z"], rec["rgb"] = pts[:, 0], pts[:, 1], pts[:, 2], packed
    pf = T["sensor_msgs/msg/PointField"]
    cloud = T["sensor_msgs/msg/PointCloud2"](
        header=header(ns, "depth"),
        height=h,
        width=w,
        fields=[
            pf(name="x", offset=0, datatype=7, count=1),
            pf(name="y", offset=4, datatype=7, count=1),
            pf(name="z", offset=8, datatype=7, count=1),
            pf(name="rgb", offset=12, datatype=6, count=1),
        ],
        is_bigendian=False,
        point_step=16,
        row_step=16 * w,
        data=np.frombuffer(rec.tobytes(), dtype=np.uint8),
        is_dense=False,
    )
    return [
        ("/camera/depth/image_rect_raw", "sensor_msgs/msg/Image", ns, image),
        ("/camera/depth/camera_info", "sensor_msgs/msg/CameraInfo", ns, info),
        ("/camera/depth/points", "sensor_msgs/msg/PointCloud2", ns, cloud),
    ]


AUDIO_RATE = 16000
AUDIO_BLOCK = 1600  # samples per AudioDataStamped message (0.1 s)
TACTILE_SIZE = (12, 16)

_AUDIO_MSGS = {
    "audio_common_msgs/msg/AudioData": "uint8[] data\n",
    "audio_common_msgs/msg/AudioDataStamped": (
        "std_msgs/Header header\naudio_common_msgs/AudioData audio\n"
    ),
    "audio_common_msgs/msg/AudioInfo": (
        "uint8 channels\nuint32 sample_rate\nstring sample_format\nuint32 bitrate\n"
        "string coding_format\n"
    ),
}


def _register_audio_types(store: Any) -> Any:
    from rosbags.typesys import get_types_from_msg

    types: dict[str, Any] = {}
    for name, text in _AUDIO_MSGS.items():
        types.update(get_types_from_msg(text, name))
    if "audio_common_msgs/msg/AudioData" not in store.types:
        store.register(types)
    return store


def fake_sensor_data(
    index: int = 0, num_frames: int = 20, fps: float = 10.0, joint_rate_mult: int = 3
) -> dict[str, Any]:
    """What `write_fake_rosbag(..., sensors=True)` writes: `wrench` (n * mult, 6) float64,
    `tactile` (n, 12, 16, 3) uint8 and `audio` (samples, 1) int16 at `AUDIO_RATE`."""
    rng = np.random.default_rng(1000 + index)
    n_fine = num_frames * joint_rate_mult
    t = np.arange(n_fine) / (fps * joint_rate_mult)
    wrench = np.stack([np.sin(t * (k + 1)) * (k + 1) for k in range(6)], axis=1)
    wrench += rng.normal(0, 0.01, wrench.shape)
    h, w = TACTILE_SIZE
    tactile = rng.integers(0, 256, (num_frames, h, w, 3), dtype=np.uint8)
    blocks = int(round(num_frames / fps / (AUDIO_BLOCK / AUDIO_RATE)))
    n_audio = blocks * AUDIO_BLOCK
    ta = np.arange(n_audio) / AUDIO_RATE
    audio = (np.sin(2 * np.pi * 440 * ta) * 8000 + rng.normal(0, 300, n_audio)).astype(np.int16)
    return {"wrench": wrench, "tactile": tactile, "audio": audio[:, None]}


def _sensor_messages(
    T: Any,  # noqa: N803
    header: Any,
    index: int,
    num_frames: int,
    fps: float,
    joint_rate_mult: int,
) -> list[tuple[str, str, int, Any]]:
    data = fake_sensor_data(index, num_frames, fps, joint_rate_mult)
    out: list[tuple[str, str, int, Any]] = []
    vec = T["geometry_msgs/msg/Vector3"]
    for j, row in enumerate(data["wrench"]):
        ns = T0_NS + int(round(j / (fps * joint_rate_mult) * 1e9))
        wrench = T["geometry_msgs/msg/Wrench"](
            force=vec(x=row[0], y=row[1], z=row[2]), torque=vec(x=row[3], y=row[4], z=row[5])
        )
        out.append(
            (
                "/ft_sensor/wrench",
                "geometry_msgs/msg/WrenchStamped",
                ns,
                T["geometry_msgs/msg/WrenchStamped"](header=header(ns, "ft"), wrench=wrench),
            )
        )
    h, w = TACTILE_SIZE
    for i, frame in enumerate(data["tactile"]):
        ns = T0_NS + int(round(i / fps * 1e9))
        out.append(
            (
                "/gelsight/image_raw",
                "sensor_msgs/msg/Image",
                ns,
                T["sensor_msgs/msg/Image"](
                    header=header(ns, "gel"),
                    height=h,
                    width=w,
                    encoding="rgb8",
                    is_bigendian=0,
                    step=w * 3,
                    data=np.ascontiguousarray(frame).reshape(-1),
                ),
            )
        )
    out.append(
        (
            "/audio/audio_info",
            "audio_common_msgs/msg/AudioInfo",
            T0_NS,
            T["audio_common_msgs/msg/AudioInfo"](
                channels=1,
                sample_rate=AUDIO_RATE,
                sample_format="S16LE",
                bitrate=0,
                coding_format="wave",
            ),
        )
    )
    pcm = data["audio"][:, 0]
    for b in range(len(pcm) // AUDIO_BLOCK):
        ns = T0_NS + int(round(b * AUDIO_BLOCK / AUDIO_RATE * 1e9))
        block = pcm[b * AUDIO_BLOCK : (b + 1) * AUDIO_BLOCK].astype("<i2").tobytes()
        audio = T["audio_common_msgs/msg/AudioData"](data=np.frombuffer(block, dtype=np.uint8))
        out.append(
            (
                "/audio/audio",
                "audio_common_msgs/msg/AudioDataStamped",
                ns,
                T["audio_common_msgs/msg/AudioDataStamped"](header=header(ns, "mic"), audio=audio),
            )
        )
    return out
