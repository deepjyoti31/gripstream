from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gripstream.ingest import open_dataset
from gripstream.ingest.lerobot import LeRobotReader
from gripstream.schema import StreamKind
from gripstream.testing import make_episode
from gripstream.video import psnr

pytest.importorskip("pyarrow")
pytest.importorskip("av")


@pytest.mark.parametrize("version", ["v2.1", "v3.0"])
def test_lerobot_reader(tmp_path: Path, version: str) -> None:
    from gripstream.testing.lerobot_fake import write_fake_lerobot

    root = write_fake_lerobot(tmp_path / "ds", version=version, num_episodes=3, num_frames=20)
    r = open_dataset(root)
    assert isinstance(r, LeRobotReader)
    assert r.num_episodes == 3
    for i in range(3):
        ep = r.read_episode(i)
        n = 20 + i
        src = make_episode(i, num_frames=n, fps=10, image_size=(32, 32), state_dim=4, action_dim=4)
        assert ep.index == i
        assert ep.task == src.task
        np.testing.assert_array_equal(ep.streams["action"].data, src.streams["action"].data)
        assert ep.streams["action"].kind is StreamKind.ACTION
        assert ep.streams["observation.state"].kind is StreamKind.STATE
        cam = ep.streams["observation.images.top"]
        assert cam.kind is StreamKind.CAMERA
        assert cam.data.shape == (n, 32, 32, 3)
        assert psnr(cam.data, src.streams["observation.images.cam0"].data) > 30
        assert ep.streams["action"].rate_hz == pytest.approx(10.0)
        assert ep.streams["action"].timestamps[0] == 0.0
