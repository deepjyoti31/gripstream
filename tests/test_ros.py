from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gripstream.ingest import detect_format, open_dataset
from gripstream.ingest.ros import ROSReader, flatten_numeric
from gripstream.schema import StreamKind
from gripstream.testing import make_episode

pytest.importorskip("rosbags")
pytest.importorskip("PIL")

from gripstream.testing.ros_fake import write_fake_rosbag  # noqa: E402


@pytest.mark.parametrize("flavor", ["ros1", "mcap", "sqlite"])
def test_auto_topics(tmp_path: Path, flavor: str) -> None:
    rec = write_fake_rosbag(tmp_path / "ep0", flavor)
    assert detect_format(rec) == "ros"
    r = open_dataset(rec)
    assert isinstance(r, ROSReader)
    ep = r.read_episode(0)
    assert set(ep.streams) == {
        "observation.images.camera_color",
        "observation.images.wrist",
        "observation.state",
        "action",
    }
    src = make_episode(
        0, num_frames=20, fps=10.0, image_size=(24, 32), num_cameras=2, state_dim=6, action_dim=6
    )
    color = ep.streams["observation.images.camera_color"]
    assert color.kind is StreamKind.CAMERA
    np.testing.assert_array_equal(color.data, src.streams["observation.images.cam0"].data)
    np.testing.assert_array_equal(
        ep.streams["observation.images.wrist"].data, src.streams["observation.images.cam1"].data
    )
    np.testing.assert_allclose(color.timestamps, np.arange(20) / 10.0, atol=1e-6)
    action = ep.streams["action"]
    assert action.kind is StreamKind.ACTION
    np.testing.assert_array_equal(action.data, src.streams["action"].data)
    state = ep.streams["observation.state"]
    assert state.num_samples == 60 and state.rate_hz == pytest.approx(30.0)
    assert ep.metadata["topics"]["action"] == "/cmd/joint_position"


def test_bare_mcap_and_folder(tmp_path: Path) -> None:
    write_fake_rosbag(tmp_path / "bags" / "a", "mcap", index=0)
    write_fake_rosbag(tmp_path / "bags" / "b.bag", "ros1", index=1)
    mcap = next((tmp_path / "bags" / "a").glob("*.mcap"))
    assert ROSReader(mcap).read_episode(0).streams["action"].num_samples == 20
    r = open_dataset(tmp_path / "bags")
    assert r.num_episodes == 2
    eps = list(r)
    src1 = make_episode(
        1, num_frames=20, fps=10.0, image_size=(24, 32), num_cameras=2, state_dim=6, action_dim=6
    )
    np.testing.assert_array_equal(eps[1].streams["action"].data, src1.streams["action"].data)


def test_topic_mapping(tmp_path: Path) -> None:
    rec = write_fake_rosbag(tmp_path / "ep.bag", "ros1")
    r = ROSReader(
        rec,
        topics={
            "observation.images.top": {"topic": "/camera/color/image_raw", "kind": "camera"},
            "observation.joint0": {
                "topic": "/joint_states",
                "kind": "state",
                "field": "position.0",
            },
        },
        task="stack",
    )
    ep = r.read_episode(0)
    assert set(ep.streams) == {"observation.images.top", "observation.joint0"}
    assert ep.streams["observation.joint0"].data.shape == (60, 1)
    assert ep.task == "stack"


def test_flatten_numeric_skips_layout_and_covariance() -> None:
    from rosbags.typesys import Stores, get_typestore

    T = get_typestore(Stores.ROS2_HUMBLE).types  # noqa: N806
    arr = T["std_msgs/msg/Float64MultiArray"](
        layout=T["std_msgs/msg/MultiArrayLayout"](dim=[], data_offset=7),
        data=np.array([1.0, 2.0]),
    )
    assert flatten_numeric(arr) == [1.0, 2.0]
    stamp = T["builtin_interfaces/msg/Time"](sec=1, nanosec=0)
    pose = T["geometry_msgs/msg/PoseWithCovarianceStamped"](
        header=T["std_msgs/msg/Header"](stamp=stamp, frame_id="map"),
        pose=T["geometry_msgs/msg/PoseWithCovariance"](
            pose=T["geometry_msgs/msg/Pose"](
                position=T["geometry_msgs/msg/Point"](x=1.0, y=2.0, z=3.0),
                orientation=T["geometry_msgs/msg/Quaternion"](x=0.0, y=0.0, z=0.0, w=1.0),
            ),
            covariance=np.zeros(36),
        ),
    )
    assert flatten_numeric(pose) == [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]
