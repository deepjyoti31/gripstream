from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from gripstream.ingest import open_dataset
from gripstream.ingest.hdf5 import HDF5Mapping, HDF5Reader
from gripstream.schema import StreamKind
from gripstream.testing import make_episode

h5py = pytest.importorskip("h5py")


def test_aloha_detect_and_read(aloha_dir: Path) -> None:
    r = open_dataset(aloha_dir)
    assert isinstance(r, HDF5Reader)
    assert r.layout == "aloha"
    assert r.num_episodes == 4
    # natural sort: 0, 1, 2, 10
    files = [Path(str(ep.metadata["source_file"])).name for ep in r]
    assert files == ["episode_0.hdf5", "episode_1.hdf5", "episode_2.hdf5", "episode_10.hdf5"]

    ep = r.read_episode(0)
    assert ep.streams["action"].data.shape == (20, 14)
    assert ep.streams["observation.state"].kind is StreamKind.STATE
    assert ep.streams["observation.images.cam_high"].data.shape == (20, 24, 32, 3)
    assert ep.streams["action"].rate_hz == pytest.approx(50.0)
    src = make_episode(
        0, num_frames=20, image_size=(24, 32), num_cameras=2, state_dim=14, action_dim=14
    )
    np.testing.assert_array_equal(ep.streams["action"].data, src.streams["action"].data)


def test_aloha_compressed_images(aloha_compressed: Path) -> None:
    r = HDF5Reader(aloha_compressed)
    ep = r.read_episode(0)
    src = make_episode(
        0, num_frames=20, image_size=(24, 32), num_cameras=2, state_dim=14, action_dim=14
    )
    np.testing.assert_array_equal(
        ep.streams["observation.images.cam_high"].data, src.streams["observation.images.cam0"].data
    )


def test_robomimic(robomimic_file: Path) -> None:
    r = open_dataset(robomimic_file)
    assert isinstance(r, HDF5Reader)
    assert r.layout == "robomimic"
    assert r.num_episodes == 4
    eps = list(r)
    assert [e.metadata["demo"] for e in eps] == ["demo_0", "demo_1", "demo_2", "demo_11"]
    ep = eps[3]
    assert ep.task == "Lift"
    assert ep.streams["action"].data.shape == (26, 7)
    assert float(ep.streams["action"].data[0, 0]) == 11.0
    assert ep.streams["observation.images.agentview_image"].kind is StreamKind.CAMERA
    assert ep.streams["observation.robot0_eef_pos"].kind is StreamKind.STATE
    assert ep.streams["action"].rate_hz == pytest.approx(20.0)
    spec = r.spec()
    assert spec.num_episodes == 4
    assert spec.source_format == "hdf5"


def test_custom_mapping(tmp_path: Path) -> None:
    p = tmp_path / "custom.h5"
    with h5py.File(p, "w") as f:
        for i in range(3):
            g = f.create_group(f"runs/ep{i}")
            g.attrs["instruction"] = f"pick block {i}"
            g.create_dataset("joints", data=np.ones((10, 6)) * i)
            g.create_dataset("cmd", data=np.ones((10, 6)))
            g.create_dataset("t", data=1000.0 + np.arange(10) * 0.1)
            g.create_dataset("rgb", data=np.zeros((10, 8, 8, 3), dtype=np.uint8))
    mapping_file = tmp_path / "mapping.json"
    mapping_file.write_text(
        json.dumps(
            {
                "episodes": "runs",
                "fps": 10,
                "task_attr": "instruction",
                "streams": {
                    "observation.state": {"path": "joints", "kind": "state", "timestamps": "t"},
                    "action": {"path": "cmd", "kind": "action"},
                    "observation.images.front": {"path": "rgb", "kind": "camera"},
                },
            }
        )
    )
    r = HDF5Reader(p, mapping=HDF5Mapping.from_json(mapping_file))
    assert r.layout == "mapping"
    assert r.num_episodes == 3
    ep = r.read_episode(2)
    assert ep.task == "pick block 2"
    assert ep.streams["observation.state"].timestamps[0] == 0.0
    assert ep.streams["observation.state"].rate_hz == pytest.approx(10.0)
    assert float(ep.streams["observation.state"].data[0, 0]) == 2.0


def test_unknown_layout_raises(tmp_path: Path) -> None:
    p = tmp_path / "weird.h5"
    with h5py.File(p, "w") as f:
        f.create_dataset("x", data=np.zeros(3))
    with pytest.raises(ValueError, match="layout"):
        HDF5Reader(p)
