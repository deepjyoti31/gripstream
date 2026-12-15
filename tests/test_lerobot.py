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


def test_lerobot_v3_task_from_task_index(tmp_path: Path) -> None:
    """Some v3 datasets (e.g. LIBERO ports) leave "tasks" out of meta/episodes."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from gripstream.testing.lerobot_fake import write_fake_lerobot

    root = write_fake_lerobot(tmp_path / "ds", version="v3.0", num_episodes=2, num_frames=12)
    ep_meta = root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    pq.write_table(pq.read_table(ep_meta).drop_columns(["tasks"]), ep_meta)
    data = next((root / "data").rglob("*.parquet"))
    table = pq.read_table(data)
    second = np.asarray(table.column("episode_index").to_pylist()) == 1
    idx = table.column_names.index("task_index")
    table = table.set_column(idx, "task_index", pa.array(second.astype(np.int64)))
    pq.write_table(table, data)
    pq.write_table(
        pa.table({"task_index": [0, 1], "__index_level_0__": ["open the drawer", "close it"]}),
        root / "meta" / "tasks.parquet",
    )
    r = LeRobotReader(root)
    assert r.read_episode(0).task == "open the drawer"
    assert r.read_episode(1).task == "close it"
    assert r.read_episode(1).metadata["tasks"] == ["close it"]
