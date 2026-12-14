from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gripstream.ingest import detect_format, open_dataset
from gripstream.ingest.video_folder import VideoFolderReader
from gripstream.schema import StreamKind
from gripstream.testing import make_episode

pytest.importorskip("av")

from gripstream.video import psnr, write_video_file  # noqa: E402


def _ep(i: int) -> object:
    return make_episode(i, num_frames=15 + i, fps=10.0, image_size=(32, 32), num_cameras=2)


def test_flat_layout(tmp_path: Path) -> None:
    for i in range(2):
        ep = _ep(i)
        write_video_file(
            tmp_path / f"ep{i}.mp4",
            ep.streams["observation.images.cam0"].data,
            10.0,  # type: ignore[attr-defined]
            crf=10,
        )
    np.savez(tmp_path / "ep0.npz", action=_ep(0).streams["action"].data)  # type: ignore[attr-defined]
    (tmp_path / "ep0.txt").write_text("pick the cup\n")
    assert detect_format(tmp_path) == "video"
    r = open_dataset(tmp_path)
    assert isinstance(r, VideoFolderReader)
    assert r.num_episodes == 2
    e0 = r.read_episode(0)
    assert e0.task == "pick the cup"
    cam = e0.streams["observation.images.main"]
    assert cam.kind is StreamKind.CAMERA and cam.num_samples == 15
    assert psnr(cam.data, _ep(0).streams["observation.images.cam0"].data) > 28  # type: ignore[attr-defined]
    np.testing.assert_allclose(cam.timestamps, np.arange(15) / 10.0, atol=1e-3)
    assert e0.streams["action"].kind is StreamKind.ACTION
    np.testing.assert_array_equal(e0.streams["action"].data, _ep(0).streams["action"].data)  # type: ignore[attr-defined]
    assert "action" not in r.read_episode(1).streams


def test_per_episode_layout(tmp_path: Path) -> None:
    for i in range(3):
        d = tmp_path / f"episode_{i}"
        d.mkdir()
        ep = _ep(i)
        for cam in ("cam0", "cam1"):
            write_video_file(d / f"{cam}.mp4", ep.streams[f"observation.images.{cam}"].data, 10.0)  # type: ignore[attr-defined]
        np.savez(
            d / "data.npz",
            state=ep.streams["observation.state"].data,  # type: ignore[attr-defined]
            timestamps=np.arange(15 + i) / 10.0,
        )
    r = VideoFolderReader(tmp_path, fps=20.0)
    assert r.num_episodes == 3
    ep = r.read_episode(2)
    assert set(ep.streams) == {
        "observation.images.cam0",
        "observation.images.cam1",
        "observation.state",
    }
    assert ep.streams["observation.images.cam1"].rate_hz == pytest.approx(20.0)
    assert ep.streams["observation.state"].kind is StreamKind.STATE
