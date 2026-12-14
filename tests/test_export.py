from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from gripstream.export.lerobot import episode_grid, export_lerobot, resample_hold
from gripstream.schema import Episode, Stream, StreamKind
from gripstream.testing import make_episode

pytest.importorskip("pyarrow")
pytest.importorskip("av")


def test_resample_hold() -> None:
    ts = np.array([0.0, 0.1, 0.25])
    data = np.array([[1.0], [2.0], [3.0]])
    grid = np.array([0.0, 0.1, 0.2, 0.3])
    np.testing.assert_array_equal(resample_hold(ts, data, grid)[:, 0], [1, 2, 2, 3])
    assert resample_hold(grid, data[:1].repeat(4, 0), grid) is not None


def test_export_roundtrip(tmp_path: Path) -> None:
    from gripstream.ingest.lerobot import LeRobotReader
    from gripstream.video import psnr

    eps = [
        make_episode(i, num_frames=20 + i, fps=10.0, image_size=(24, 31), state_dim=4, action_dim=4)
        for i in range(3)
    ]
    eps[2].task = "other task"
    info = export_lerobot(eps, tmp_path / "out", episodes_per_file=2)
    assert info["total_episodes"] == 3 and info["total_frames"] == 63 and info["fps"] == 10
    assert info["total_tasks"] == 2
    assert info["features"]["observation.images.cam0"]["shape"] == [24, 32, 3]  # padded to even
    assert (tmp_path / "out" / "data" / "chunk-000" / "file-001.parquet").exists()
    stats = json.loads((tmp_path / "out" / "meta" / "stats.json").read_text())
    assert np.asarray(stats["observation.images.cam0"]["mean"]).shape == (3, 1, 1)
    assert stats["action"]["count"] == [63]

    r = LeRobotReader(tmp_path / "out")
    assert r.num_episodes == 3
    for i, src in enumerate(eps):
        ep = r.read_episode(i)
        np.testing.assert_array_equal(ep.streams["action"].data, src.streams["action"].data)
        np.testing.assert_array_equal(
            ep.streams["observation.state"].data, src.streams["observation.state"].data
        )
        frames = ep.streams["observation.images.cam0"].data[:, :, :31]
        assert psnr(frames, src.streams["observation.images.cam0"].data) > 28
        assert ep.task == src.task
    with pytest.raises(FileExistsError):
        export_lerobot(eps, tmp_path / "out")


def test_export_multirate(tmp_path: Path) -> None:
    t_cam = np.arange(10) / 10.0
    t_fast = np.arange(30) / 30.0
    ep = Episode(
        0,
        {
            "observation.images.top": Stream(
                "observation.images.top",
                StreamKind.CAMERA,
                np.zeros((10, 16, 16, 3), dtype=np.uint8),
                t_cam,
            ),
            "observation.state": Stream(
                "observation.state",
                StreamKind.STATE,
                np.arange(30, dtype=np.float32).reshape(30, 1),
                t_fast,
            ),
        },
    )
    np.testing.assert_allclose(episode_grid(ep, 10), t_cam)
    export_lerobot([ep], tmp_path / "o")
    import pyarrow.parquet as pq

    t = pq.read_table(tmp_path / "o" / "data" / "chunk-000" / "file-000.parquet")
    assert t.column("observation.state").to_pylist() == [float(3 * k) for k in range(10)]
