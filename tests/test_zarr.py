from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from gripstream.ingest import detect_format, open_dataset
from gripstream.ingest.zarr import ZarrReader, to_uint8_frames
from gripstream.schema import StreamKind
from gripstream.testing import make_episode

pytest.importorskip("zarr")

from gripstream.testing.zarr_fake import write_fake_zarr  # noqa: E402


@pytest.mark.parametrize("zip_store", [False, True])
def test_replay_buffer(tmp_path: Path, zip_store: bool) -> None:
    p = write_fake_zarr(
        tmp_path / ("pusht.zarr.zip" if zip_store else "pusht.zarr"), zip_store=zip_store
    )
    assert detect_format(p) == "zarr"
    r = open_dataset(p, fps=10.0)
    assert isinstance(r, ZarrReader)
    assert r.name == "pusht"
    assert r.num_episodes == 3
    for i, ep in enumerate(r):
        src = make_episode(i, num_frames=12 + i, image_size=(16, 16), state_dim=5, action_dim=2)
        assert ep.streams["action"].kind is StreamKind.ACTION
        assert ep.streams["observation.state"].kind is StreamKind.STATE
        np.testing.assert_array_equal(ep.streams["action"].data, src.streams["action"].data)
        cam = ep.streams["observation.images.img"]
        assert cam.kind is StreamKind.CAMERA and cam.data.dtype == np.uint8
        np.testing.assert_array_equal(cam.data, src.streams["observation.images.cam0"].data)
        assert cam.rate_hz == pytest.approx(10.0)


def test_mapping(tmp_path: Path) -> None:
    p = write_fake_zarr(tmp_path / "d.zarr", float_images=False)
    m = tmp_path / "m.json"
    m.write_text(
        json.dumps(
            {
                "fps": 5,
                "task": "push",
                "streams": {"cmd": {"key": "action", "kind": "action"}},
            }
        )
    )
    r = ZarrReader.from_mapping_json(p, m)
    ep = r.read_episode(1)
    assert list(ep.streams) == ["cmd"]
    assert ep.task == "push"
    assert ep.streams["cmd"].rate_hz == pytest.approx(5.0)
    with pytest.raises(KeyError):
        ZarrReader(p, streams={"x": {"key": "nope"}})


def test_to_uint8_frames() -> None:
    unit = np.full((2, 8, 8, 1), 0.5, dtype=np.float32)
    out = to_uint8_frames(unit)
    assert out.shape == (2, 8, 8, 3) and int(out[0, 0, 0, 0]) == 128
    big = np.full((1, 8, 8, 4), 200.0, dtype=np.float32)
    assert to_uint8_frames(big).shape == (1, 8, 8, 3)
