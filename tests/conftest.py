from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

from gripstream.testing import make_episode

h5py = pytest.importorskip("h5py")


def _write_aloha(path: Path, index: int, compress: bool = False) -> None:
    ep = make_episode(
        index, num_frames=20, image_size=(24, 32), num_cameras=2, state_dim=14, action_dim=14
    )
    with h5py.File(path, "w") as f:
        f.attrs["sim"] = True
        f.attrs["compress"] = compress
        f.create_dataset("action", data=ep.streams["action"].data)
        obs = f.create_group("observations")
        obs.create_dataset("qpos", data=ep.streams["observation.state"].data)
        obs.create_dataset("qvel", data=np.zeros_like(ep.streams["observation.state"].data))
        imgs = obs.create_group("images")
        for cam, src in (("cam_high", "cam0"), ("cam_wrist", "cam1")):
            frames = ep.streams[f"observation.images.{src}"].data
            if compress:
                from PIL import Image

                rows = []
                for fr in frames:
                    buf = io.BytesIO()
                    Image.fromarray(fr).save(buf, format="PNG")
                    rows.append(np.frombuffer(buf.getvalue(), dtype=np.uint8))
                width = max(r.size for r in rows)
                padded = np.zeros((len(rows), width), dtype=np.uint8)
                for i, r in enumerate(rows):
                    padded[i, : r.size] = r
                imgs.create_dataset(cam, data=padded)
            else:
                imgs.create_dataset(cam, data=frames)


@pytest.fixture
def aloha_dir(tmp_path: Path) -> Path:
    d = tmp_path / "aloha"
    d.mkdir()
    for i in (0, 1, 10, 2):
        _write_aloha(d / f"episode_{i}.hdf5", i)
    return d


@pytest.fixture
def aloha_compressed(tmp_path: Path) -> Path:
    p = tmp_path / "episode_0.hdf5"
    _write_aloha(p, 0, compress=True)
    return p


@pytest.fixture
def robomimic_file(tmp_path: Path) -> Path:
    p = tmp_path / "low_dim.hdf5"
    with h5py.File(p, "w") as f:
        data = f.create_group("data")
        data.attrs["env_args"] = json.dumps({"env_name": "Lift"})
        for i in (0, 1, 2, 11):
            n = 15 + i
            ep = make_episode(i, num_frames=n, image_size=(16, 16), state_dim=3, action_dim=7)
            g = data.create_group(f"demo_{i}")
            g.create_dataset("actions", data=np.zeros((n, 7), dtype=np.float32) + i)
            obs = g.create_group("obs")
            obs.create_dataset("robot0_eef_pos", data=ep.streams["observation.state"].data)
            obs.create_dataset("agentview_image", data=ep.streams["observation.images.cam0"].data)
            g.create_dataset("rewards", data=np.zeros(n))
            g.create_dataset("dones", data=np.zeros(n))
    return p
